"""Payload counts and timestamp estimates for MPI EF21.

Each worker sends separate gradient and matrix buffers. Matrices reuse the
lossless v2 codec (packed triangle, delta indices or bitmap), with a 16-byte
matrix header. Telemetry is counted separately. Transfer times are delivery/tail estimates, not
hardware wire time. Worker clocks are aligned to the master by minimum-RTT
ping-pong; half that RTT is recorded as offset uncertainty (drift excluded).
Gradient and matrix transfers overlap: their times must not be added.
"""

import struct
import time

import numpy as np

from ef21.comms.protocol import HEADER, MAGIC, ResponseEncoder, decode_response, matrix_payload_layout
from ef21.comms.worker import WorkerResponse

MATRIX_HEADER = struct.Struct('<4sB3xQ')


def matrix_layout(header, dimension):
  magic, mode, entries = MATRIX_HEADER.unpack(header)
  if magic != MAGIC:
    raise ValueError('Invalid matrix header')
  return matrix_payload_layout(mode, entries, dimension)


POINT_TAG, HEADER_TAG, GRADIENT_TAG, VALUES_TAG, INDICES_TAG, TELEMETRY_TAG = range(520, 526)
PING_TAG, PONG_TAG = 526, 527
TELEMETRY_FIELDS = (
  'point_receive_call', 'point_received', 'response_ready', 'value',
  'tracking_error', 'compression_residual', 'gradient_seconds', 'hessian_seconds',
  'objective_seconds', 'compression_seconds', 'encoding_seconds',
  'tracker_diagnostics_seconds', 'compute_seconds',
  'lse_collective_seconds', 'lse_collective_input_bytes',
)
BYTE_FIELDS = ('matrix_values_bytes', 'matrix_indices_bytes', 'matrix_header_bytes',
               'matrix_payload_bytes', 'gradient_payload_bytes', 'telemetry_bytes',
               'point_payload_bytes', 'uplink_bytes', 'downlink_bytes',
               'lse_collective_input_bytes')
TIME_FIELDS = ('communication_time_send_point', 'communication_time_receive_gradient',
               'communication_time_receive_matrix', 'communication_time_receive_response',
               'communication_time_total', 'point_readiness_lag', 'response_phase_seconds',
               'decode_seconds', 'sum_worker_collective_seconds',
               'max_worker_collective_seconds', 'max_worker_compute_seconds',
               'max_worker_gradient_seconds', 'max_worker_hessian_seconds',
               'max_worker_objective_seconds', 'max_worker_compression_seconds',
               'max_worker_encoding_seconds', 'max_worker_tracker_diagnostics_seconds')


def calibrate_clocks(comm, MPI, samples=9):
  """Return this rank's offset and the full offset/uncertainty table."""
  table = [dict(offset_seconds=0., uncertainty_seconds=0.) for _ in range(comm.size)]
  ping, pong = np.zeros(1), np.zeros(1)
  for peer in range(1, comm.size):
    best = None
    for _ in range(samples):
      if comm.rank == 0:
        start = MPI.Wtime()
        comm.Send(ping, dest=peer, tag=PING_TAG)
        comm.Recv(pong, source=peer, tag=PONG_TAG)
        end = MPI.Wtime()
        candidate = (end - start, float(pong[0]) - (start + end) / 2)
        if best is None or candidate[0] < best[0]:
          best = candidate
      elif comm.rank == peer:
        comm.Recv(ping, source=0, tag=PING_TAG)
        pong[0] = MPI.Wtime()
        comm.Send(pong, dest=0, tag=PONG_TAG)
    if comm.rank == 0:
      table[peer] = dict(offset_seconds=best[1], uncertainty_seconds=best[0] / 2)
  table = comm.bcast(table if comm.rank == 0 else None, root=0)
  return table[comm.rank]['offset_seconds'], table


def split_delivery(receive_calls, received, sent):
  """Delivery after worker readiness."""
  gate = int(np.argmax(received))
  ready = max(float(receive_calls[gate]), sent)
  return max(0., float(received[gate]) - ready), max(0., ready - sent)


def tail_delivery(completed, ready):
  """Codes_v1 receive tail, after the last worker has its payload ready."""
  raw = float(max(completed)) - float(max(ready))
  return max(0., raw), raw


def response_buffers(response, encoder=None):
  encoder = ResponseEncoder() if encoder is None else encoder
  frame = encoder.encode(response, {})
  dimension = response.gradient.size
  gradient = frame[HEADER.size:HEADER.size + 8 * dimension].view('<f8')
  return frame[:MATRIX_HEADER.size], gradient, frame[HEADER.size + 8 * dimension:]


def receive_point(comm, MPI, control, clock_offset):
  called = MPI.Wtime() - clock_offset
  comm.Recv(control, source=0, tag=POINT_TAG)
  return called, MPI.Wtime() - clock_offset


def send_worker_response(comm, MPI, worker, x, received_at, clock_offset, initialize=False):
  worker.oracle.reset()
  worker.compressor.seconds = 0.
  local = worker.oracle.oracle
  if hasattr(local, 'reset_communication_metrics'):
    local.reset_communication_metrics()
  start = time.perf_counter()
  response = worker.initialize(x) if initialize else worker.respond(x)
  tracking_error = float(np.linalg.norm(np.subtract(worker.Z, worker.H, out=worker._delta), 'fro'))
  compute = time.perf_counter() - start
  collective = getattr(local, 'collective_seconds', 0.)
  oracle = worker.oracle.seconds
  compression = worker.compressor.seconds
  internal_encoding = getattr(worker, 'message_encoding_seconds', 0.)
  before = time.perf_counter()
  if not hasattr(worker, '_communication_encoder'):
    worker._communication_encoder = ResponseEncoder()
  header, gradient, payload = response_buffers(response, worker._communication_encoder)
  encoding = internal_encoding + time.perf_counter() - before
  metrics = dict(point_receive_call=received_at[0], point_received=received_at[1],
                 response_ready=MPI.Wtime() - clock_offset,
                 value=worker.value, tracking_error=tracking_error,
                 compression_residual=worker.compression_residual,
                 gradient_seconds=max(0., oracle['gradient'] - collective),
                 hessian_seconds=oracle['hessian'], objective_seconds=oracle['objective'],
                 compression_seconds=compression, encoding_seconds=encoding,
                 tracker_diagnostics_seconds=max(0., compute - sum(oracle.values()) - compression - internal_encoding),
                 compute_seconds=max(0., compute - collective - internal_encoding),
                 lse_collective_seconds=collective,
                 lse_collective_input_bytes=getattr(local, 'collective_input_bytes', 0))
  telemetry = np.array([metrics[key] for key in TELEMETRY_FIELDS], dtype=np.float64)
  requests = [comm.Isend(header, dest=0, tag=HEADER_TAG),
              comm.Isend(gradient, dest=0, tag=GRADIENT_TAG),
              comm.Isend([payload, MPI.BYTE], dest=0, tag=VALUES_TAG),
              comm.Isend(telemetry, dest=0, tag=TELEMETRY_TAG)]
  MPI.Request.Waitall(requests)


def send_gradient_round(comm, MPI, worker, x, received_at, clock_offset):
  local = worker.oracle
  local.reset()
  gradient = np.ascontiguousarray(local.gradient(x), dtype=np.float64)
  value = local.value(x)
  fields = dict(point_receive_call=received_at[0], point_received=received_at[1],
                response_ready=MPI.Wtime() - clock_offset, value=value,
                gradient_seconds=local.seconds['gradient'], objective_seconds=local.seconds['objective'],
                compute_seconds=sum(local.seconds.values()))
  telemetry = np.array([fields.get(key, 0.) for key in TELEMETRY_FIELDS])
  requests = [comm.Isend(gradient, dest=0, tag=GRADIENT_TAG),
              comm.Isend(telemetry, dest=0, tag=TELEMETRY_TAG)]
  MPI.Request.Waitall(requests)


def post_round(comm, MPI, control, *, matrix=True):
  workers = comm.size - 1
  headers = [np.zeros(MATRIX_HEADER.size, dtype=np.uint8) for _ in range(workers)] if matrix else []
  requests = [comm.Irecv(header, source=i + 1, tag=HEADER_TAG) for i, header in enumerate(headers)]
  sent = MPI.Wtime()
  # The caller keeps control immutable until all sends have completed.
  point_requests = [comm.Isend(control, dest=i, tag=POINT_TAG) for i in range(1, comm.size)]
  return dict(headers=headers, requests=requests, point_requests=point_requests,
              sent=sent, control=control)


def receive_round(comm, MPI, state, dimension, consume):
  """Stream a single matrix at a time: master memory does not grow as W*d^2."""
  workers = comm.size - 1
  metrics = [None] * workers
  gradient_done, matrix_done = np.zeros(workers), np.zeros(workers)
  per_worker = [None] * workers
  decode = 0.
  # Rank order preserves deterministic floating-point accumulation. Only
  # one full response frame is held at a time, independent of worker count.
  capacity = HEADER.size + 8 * (dimension + dimension ** 2) + (dimension ** 2 + 7) // 8
  frame_buffer = state.get('frame_buffer')
  if frame_buffer is None:
    frame_buffer = np.zeros(capacity, dtype=np.uint8)
    state['frame_buffer'] = frame_buffer
  for index in range(workers):
    has_matrix = bool(state['headers'])
    if has_matrix:
      state['requests'][index].Wait()
    source = index + 1
    value_bytes, index_bytes = matrix_layout(state['headers'][index], dimension) if has_matrix else (0, 0)
    frame_size = HEADER.size + 8 * dimension + value_bytes + index_bytes
    frame = frame_buffer[:frame_size]
    if has_matrix:
      frame[:MATRIX_HEADER.size] = state['headers'][index]
    gradient = frame[HEADER.size:HEADER.size + 8 * dimension].view('<f8')
    comm.Recv(gradient, source=source, tag=GRADIENT_TAG)
    gradient_done[index] = MPI.Wtime()
    payload = frame[HEADER.size + 8 * dimension:]
    if has_matrix:
      comm.Recv([payload, MPI.BYTE], source=source, tag=VALUES_TAG)
    matrix_done[index] = MPI.Wtime()
    telemetry = np.empty(len(TELEMETRY_FIELDS))
    comm.Recv(telemetry, source=source, tag=TELEMETRY_TAG)
    before = time.perf_counter()
    data = dict(zip(TELEMETRY_FIELDS, telemetry.tolist()))
    if not np.all(np.isfinite(telemetry)):
      raise FloatingPointError('Non-finite worker telemetry')
    response = decode_response(frame, dimension)[0] if has_matrix else WorkerResponse(None, gradient)
    decode += time.perf_counter() - before
    counts = dict(matrix_values_bytes=value_bytes,
                  matrix_indices_bytes=index_bytes,
                  matrix_header_bytes=MATRIX_HEADER.size if has_matrix else 0,
                  gradient_payload_bytes=gradient.nbytes, telemetry_bytes=telemetry.nbytes,
                  point_payload_bytes=state['control'].nbytes,
                  lse_collective_input_bytes=int(data['lse_collective_input_bytes']))
    counts['matrix_payload_bytes'] = sum(counts[key] for key in
                                         ('matrix_values_bytes', 'matrix_indices_bytes', 'matrix_header_bytes'))
    counts['uplink_bytes'] = counts['matrix_payload_bytes'] + gradient.nbytes + telemetry.nbytes
    counts['downlink_bytes'] = counts['point_payload_bytes']
    data.update(counts,
                gradient_delivery_seconds=max(0., gradient_done[index] - data['response_ready']),
                matrix_delivery_seconds=max(0., matrix_done[index] - data['response_ready']))
    per_worker[index], metrics[index] = data, data
    consume(response, data)
  MPI.Request.Waitall(state['point_requests'])
  ready = [m['response_ready'] for m in metrics]
  send, readiness = split_delivery([m['point_receive_call'] for m in metrics],
                                   [m['point_received'] for m in metrics], state['sent'])
  gradient_tail, gradient_raw = tail_delivery(gradient_done, ready)
  matrix_tail, matrix_raw = tail_delivery(matrix_done, ready)
  response_tail, response_raw = tail_delivery(np.maximum(gradient_done, matrix_done), ready)
  round_stats = {key: sum(m[key] for m in metrics) for key in BYTE_FIELDS}
  modes=[MATRIX_HEADER.unpack(header)[1] for header in state['headers']]
  for mode in range(11):
    round_stats[f'matrix_mode_{mode}_messages']=modes.count(mode)
  round_stats.update(communication_time_send_point=send,
                     communication_time_receive_gradient=gradient_tail,
                     communication_time_receive_matrix=matrix_tail,
                     communication_time_receive_response=response_tail,
                     communication_time_total=send + response_tail,
                     point_readiness_lag=readiness,
                     response_phase_seconds=MPI.Wtime() - state['sent'], decode_seconds=decode,
                     raw_gradient_receive_tail=gradient_raw, raw_matrix_receive_tail=matrix_raw,
                     raw_response_receive_tail=response_raw,
                     sum_worker_collective_seconds=sum(m['lse_collective_seconds'] for m in metrics),
                     max_worker_collective_seconds=max(m['lse_collective_seconds'] for m in metrics))
  for key in ('compute_seconds', 'gradient_seconds', 'hessian_seconds', 'objective_seconds',
              'compression_seconds', 'encoding_seconds', 'tracker_diagnostics_seconds'):
    round_stats['max_worker_' + key] = max(m[key] for m in metrics)
  return metrics, round_stats


class CommunicationLog:
  def __init__(self, workers):
    self.totals = {key: 0. for key in TIME_FIELDS}
    self.totals.update({key: 0 for key in BYTE_FIELDS})
    self.initialization = None
    self.rounds = 0
    self.codec_counts={f'matrix_mode_{mode}_messages':0 for mode in range(11)}
    self.worker_keys = (*BYTE_FIELDS, 'gradient_seconds', 'hessian_seconds',
                        'objective_seconds', 'compression_seconds', 'encoding_seconds',
                        'tracker_diagnostics_seconds', 'compute_seconds',
                        'lse_collective_seconds', 'gradient_delivery_seconds', 'matrix_delivery_seconds')
    self.workers = [{key: 0. for key in self.worker_keys} for _ in range(workers)]
  def record(self, iteration, workers, stats):
    if self.initialization is None:
      self.initialization = {key: stats[key] for key in self.totals}
    for key in self.totals:
      self.totals[key] += stats[key]
    for key in self.codec_counts:
      self.codec_counts[key] += stats.get(key,0)
    for total, metrics in zip(self.workers, workers, strict=True):
      for key in total:
        total[key] += metrics[key]
    self.rounds += 1

  def finish(self):
    optimization = {key: self.totals[key] - self.initialization[key] for key in self.totals}
    return dict(communication_totals=dict(self.totals),
                initialization_communication=dict(self.initialization),
                optimization_communication=optimization,
                measured_response_rounds=self.rounds,
                matrix_encoding_mode_counts=dict(self.codec_counts),
                communication_per_worker=self.workers)
