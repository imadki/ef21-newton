"""Aligned, lossless MPI frames with reusable storage and legacy decoding.

Values and gradients stay float64. The byte counts cover application buffers,
not transport headers or the implementation of collective routing.
"""
import os
import struct
import time

import numpy as np

from ef21.comms.worker import CorrectionMessage, WorkerResponse
from ef21.solvers.updates_compute import (
  lower_ordinals_to_indices,
  pack_lower,
  symmetric_sparse_positions,
)

METRICS = ("value", "tracking_error", "compression_residual", "gradient_seconds",
           "hessian_seconds", "objective_seconds", "compression_seconds", "compute_seconds", "encoding_seconds")
MAGIC = b'EF2\x00'
HEADER = struct.Struct('<4sB3xQ9d')  # 88 bytes: float64 payloads are aligned.
LEGACY_HEADER = struct.Struct('<BQ9d')
DENSE, SPARSE32, LOWER, DELTA8, DELTA16, DELTA32, BITMAP = range(7)
SYM_DELTA8, SYM_DELTA16, SYM_DELTA32, SYM_BITMAP = range(7, 11)
SYMMETRIC_SPARSE_MODES = (SYM_DELTA8, SYM_DELTA16, SYM_DELTA32, SYM_BITMAP)
WIRE_FORMAT = 'ef21-v3-symmetric-lossless'


def matrix_payload_layout(mode, entries, dimension):
  """Validate a wire mode and return actual value/index byte counts."""
  size = dimension * dimension
  if dimension <= 0 or mode not in range(11) or not 0 <= entries <= size:
    raise ValueError('Invalid correction dimensions or encoding')
  triangular = dimension * (dimension + 1) // 2
  symmetric = mode in SYMMETRIC_SPARSE_MODES
  if (mode == DENSE and entries != size) or (mode == LOWER and entries != triangular):
    raise ValueError('Invalid dense correction length')
  if symmetric and (entries > triangular or size > 2**32):
    raise ValueError('Invalid symmetric sparse correction length')
  width = {SPARSE32: 4, DELTA8: 1, DELTA16: 2, DELTA32: 4,
           SYM_DELTA8: 1, SYM_DELTA16: 2, SYM_DELTA32: 4}.get(mode, 0)
  domain = triangular if symmetric else size
  index_bytes = (domain + 7) // 8 if mode in (BITMAP, SYM_BITMAP) else entries * width
  return entries * 8, index_bytes


def _sparse_positions(indices, domain):
  """Same lossless delta/bitmap choice for full or triangular index domains."""
  entries = len(indices)
  gaps = np.empty(entries, dtype=np.uint32)
  if entries:
    gaps[0] = indices[0]
    np.subtract(indices[1:], indices[:-1], out=gaps[1:], casting='unsafe')
  maximum = int(gaps.max()) if entries else 0
  width = 1 if maximum <= 255 else 2 if maximum <= 65535 else 4
  mode = {1: DELTA8, 2: DELTA16, 4: DELTA32}[width]
  if (domain + 7) // 8 < entries * width:
    mask = np.zeros(domain, dtype=np.uint8)
    mask[indices] = 1
    return BITMAP, np.packbits(mask, bitorder='little')
  return mode, gaps.astype(f'<u{width}', copy=False)


class ResponseEncoder:
  """Views remain valid until the next encode call on this encoder.

  Workers finish blocking Send before reusing the frame. For retained frames
  use encode_response() or copy the returned view.
  """
  def __init__(self, *, symmetric_sparse=None):
    self.buffer = np.empty(0, dtype=np.uint8)
    self.symmetric_sparse = (os.environ.get('EF21_SYMMETRIC_SPARSE','1')!='0'
                             if symmetric_sparse is None else bool(symmetric_sparse))
    self._symmetry_cache = None
    self.symmetry_cache_bytes = 0
    self.symmetry_cache_hits = 0

  def encode(self, response, metrics):
    started = time.perf_counter()
    correction = response.correction
    gradient = np.asarray(response.gradient, dtype=float)
    d = gradient.size
    if gradient.shape != (d,):
      raise ValueError('Expected a vector gradient')
    values = np.asarray(correction.values, dtype=float)
    indices = correction.indices
    positions = None
    if correction.lower_triangle and indices is not None:
      indices = np.asarray(indices)
      if (indices.ndim != 1 or indices.dtype.kind not in 'ui' or values.shape != indices.shape
          or d * d > 2**32
          or (len(indices) and (indices[0] < 0 or indices[-1] >= d * d))
          or np.any(indices[1:] <= indices[:-1])
          or np.any(indices // d < indices % d)):
        raise ValueError('Invalid lower-triangle sparse correction')
      lower = indices.astype(np.uint64)
      row, col = lower // d, lower % d
      ordinals = (row * (row + 1) // 2 + col).astype(np.uint32)
      candidate_mode, positions = _sparse_positions(ordinals, d * (d + 1) // 2)
      mode = {DELTA8: SYM_DELTA8, DELTA16: SYM_DELTA16,
              DELTA32: SYM_DELTA32, BITMAP: SYM_BITMAP}[candidate_mode]
      entries, index_bytes = len(indices), positions.nbytes
    elif correction.lower_triangle:
      if indices is not None or values.shape != (d * (d + 1) // 2,):
        raise ValueError('Invalid packed symmetric correction')
      mode, entries, index_bytes = LOWER, values.size, 0
    elif indices is None:
      if values.shape != (d, d):
        raise ValueError('Invalid dense correction dimensions')
      # Exact equality: packing never changes asymmetric trackers.
      symmetric = np.array_equal(values, values.T)
      mode = LOWER if symmetric else DENSE
      entries = d * (d + 1) // 2 if symmetric else d * d
      index_bytes = 0
    else:
      indices = np.asarray(indices)
      if (indices.ndim != 1 or indices.dtype.kind not in 'ui'
          or values.shape != indices.shape or d * d > 2**32
          or (len(indices) and (indices[0] < 0 or indices[-1] >= d * d))
          or np.any(indices[1:] <= indices[:-1])):
        raise ValueError('Expected sorted unique uint32-range correction indices')
      entries = len(indices)
      mode, positions = _sparse_positions(indices, d * d)
      index_bytes = positions.nbytes
      if self.symmetric_sparse and entries > 1:
        bits = values.view(np.uint64)
        cache = self._symmetry_cache
        if cache is not None and cache[0]==d and np.array_equal(cache[1],indices):
          selected, mirror = cache[2], cache[3]
          symmetric = np.all(np.isfinite(values)) and np.array_equal(bits[selected],bits[mirror])
          self.symmetry_cache_hits += 1
          candidate_mode,candidate_positions = cache[4],cache[5]
        else:
          symmetric, paired = symmetric_sparse_positions(indices, values, bits, d)
          selected, mirror = paired[0], paired[1]
          self._symmetry_cache = None
          self.symmetry_cache_bytes = 0
          candidate_mode,candidate_positions = None,None
        if symmetric and len(selected) < entries:
          if candidate_mode is None:
            lower = indices[selected].astype(np.uint64)
            row, col = lower // d, lower % d
            ordinals = (row * (row + 1) // 2 + col).astype(np.uint32)
            candidate_mode, candidate_positions = _sparse_positions(ordinals, d * (d + 1) // 2)
          if 8 * len(selected) + candidate_positions.nbytes < 8 * entries + index_bytes:
            cache_bytes = indices.nbytes + selected.nbytes + mirror.nbytes + candidate_positions.nbytes
            if self._symmetry_cache is None and cache_bytes<=16*2**20:
              self._symmetry_cache = (d,indices.copy(),selected.copy(),mirror.copy(),
                                      candidate_mode,candidate_positions.copy())
              self.symmetry_cache_bytes = cache_bytes
            mode = {DELTA8: SYM_DELTA8, DELTA16: SYM_DELTA16,
                    DELTA32: SYM_DELTA32, BITMAP: SYM_BITMAP}[candidate_mode]
            positions = candidate_positions
            values = values[selected]
            entries, index_bytes = len(selected), positions.nbytes
    size = HEADER.size + 8 * (d + entries) + index_bytes
    if self.buffer.size < size:
      self.buffer = np.empty(size, dtype=np.uint8)
    frame = self.buffer[:size]
    np.frombuffer(frame, dtype='<f8', count=d, offset=HEADER.size)[:] = gradient
    offset = HEADER.size + 8 * d
    target = np.frombuffer(frame, dtype='<f8', count=entries, offset=offset)
    if mode == LOWER and not correction.lower_triangle:
      pack_lower(values, target)
    else:
      target[:] = values.reshape(-1)
    if positions is not None:
      frame[offset + 8 * entries:] = positions.view(np.uint8)
    fields = [float(metrics.get(name, 0.)) for name in METRICS]
    fields[-1] = time.perf_counter() - started
    HEADER.pack_into(frame, 0, MAGIC, mode, entries, *fields)
    return frame


def encode_response(response, metrics):
  """Keep the public immutable-bytes API; production uses ResponseEncoder."""
  return ResponseEncoder().encode(response, metrics).tobytes()


def decode_response(payload, dimension):
  if len(payload) < LEGACY_HEADER.size:
    raise ValueError('Truncated worker-response header')
  modern = bytes(memoryview(payload)[:4]) == MAGIC
  header = HEADER if modern else LEGACY_HEADER
  if len(payload) < header.size:
    raise ValueError('Truncated worker-response header')
  fields = header.unpack_from(payload)
  mode, entries, *metrics = fields[1:] if modern else fields
  size = dimension * dimension
  if not modern and mode not in (DENSE, SPARSE32):
    raise ValueError('Invalid correction dimensions or encoding')
  _, index_bytes = matrix_payload_layout(mode, entries, dimension)
  symmetric_sparse = mode in SYMMETRIC_SPARSE_MODES
  domain = dimension * (dimension + 1) // 2 if symmetric_sparse else size
  width = {SPARSE32: 4, DELTA8: 1, DELTA16: 2, DELTA32: 4,
           SYM_DELTA8: 1, SYM_DELTA16: 2, SYM_DELTA32: 4}.get(mode, 0)
  expected = header.size + 8 * (dimension + entries) + index_bytes
  if len(payload) != expected:
    raise ValueError('Invalid worker-response length')
  gradient = np.frombuffer(payload, dtype='<f8', count=dimension, offset=header.size)
  offset = header.size + 8 * dimension
  matrix_values = np.frombuffer(payload, dtype='<f8', count=entries, offset=offset)
  indices = None
  if mode in (BITMAP, SYM_BITMAP):
    encoded = np.frombuffer(payload, dtype=np.uint8, count=index_bytes, offset=offset + 8 * entries)
    mask = np.unpackbits(encoded, bitorder='little')
    if np.any(mask[domain:]):
      raise ValueError('Nonzero bitmap padding')
    indices = np.flatnonzero(mask[:domain]).astype(np.uint32)
    if len(indices) != entries:
      raise ValueError('Bitmap and correction length disagree')
  elif width:
    encoded = np.frombuffer(payload, dtype=f'<u{width}', count=entries, offset=offset + 8 * entries)
    if mode == SPARSE32:
      indices = encoded
    else:
      expanded = np.cumsum(encoded, dtype=np.uint64)
      if entries and expanded[-1] >= domain:
        raise ValueError('Sparse correction indices exceed matrix dimensions')
      indices = expanded.astype(np.uint32)
    if entries and (indices[-1] >= domain or np.any(indices[1:] <= indices[:-1])):
      raise ValueError('Invalid sparse correction indices')
  elif mode == DENSE:
    matrix_values = matrix_values.reshape(dimension, dimension)
  if symmetric_sparse:
    indices = lower_ordinals_to_indices(indices, dimension)
  response = WorkerResponse(CorrectionMessage(matrix_values, indices, mode == LOWER or symmetric_sparse), gradient)
  measurements = dict(zip(METRICS, metrics, strict=True))
  measurements.update(header_bytes=header.size, matrix_payload_bytes=len(payload)-header.size-8*dimension,
                      gradient_payload_bytes=8*dimension)
  return response, measurements
