import math
from dataclasses import dataclass

import numpy as np

from ef21.solvers.system import IdentityCompressor, TopKCompressor
from ef21.solvers.updates_compute import add_lower, add_sparse, clear_sparse


@dataclass(frozen=True)
class CorrectionMessage:
  """Dense float64 payload or sparse float64 values with fixed-width indices.

  Shapes are known from initialization. Byte counts exclude transport
  headers; sparse index arrays really use uint32 (uint64 for huge matrices).
  """
  values: np.ndarray
  indices: np.ndarray | None = None
  lower_triangle: bool = False

  @property
  def nbytes(self):
    return self.values.nbytes + (0 if self.indices is None else self.indices.nbytes)

  def decode(self, dimension):
    if self.lower_triangle:
      if self.indices is not None:
        result = np.zeros((dimension, dimension))
        result.flat[self.indices] = self.values
        result.T.flat[self.indices] = self.values
        return result
      result = np.zeros((dimension, dimension))
      add_lower(result, self.values, 1.)
      return result
    if self.indices is None:
      return self.values
    result = np.zeros(dimension**2)
    result[self.indices] = self.values
    return result.reshape(dimension, dimension)


@dataclass(frozen=True)
class WorkerResponse:
  correction: CorrectionMessage
  gradient: np.ndarray

  @property
  def nbytes(self):
    return self.correction.nbytes + self.gradient.nbytes


class HessianWorker:
  def __init__(self, oracle, compressor, q):
    self.oracle, self.compressor, self.q = oracle, compressor, q
    if getattr(compressor, "q", q) > q + 1e-15:
      raise ValueError("A declared q_i is smaller than its compressor's contraction factor")

  def _evaluate(self, x):
    gradient = np.asarray(self.oracle.gradient(x), dtype=float)
    hessian = np.asarray(self.oracle.hessian(x), dtype=float)
    value = float(self.oracle.value(x))
    if gradient.shape != x.shape or hessian.shape != (x.size, x.size):
      raise ValueError("Local oracle dimensions do not match x")
    if not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(hessian)) or not math.isfinite(value):
      raise FloatingPointError("A local oracle returned non-finite values")
    return gradient.copy(), hessian.copy(), value

  def initialize(self, x):
    self.gradient, self.H, self.value = self._evaluate(x)
    self.Z = self.H.copy()
    self._delta = np.empty_like(self.Z)
    self.hessian_evaluations, self.compression_calls = 1, 0
    self.compression_residual = 0.0
    return WorkerResponse(CorrectionMessage(self.Z.copy()), self.gradient.copy())

  def respond(self, x):
    gradient, H_new, value = self._evaluate(x)
    delta = np.subtract(H_new, self.Z, out=self._delta)
    if (isinstance(self.compressor, TopKCompressor)
        and self.compressor.supports_sparse_update and self.compressor.keep < delta.size):
      norm = float(np.linalg.norm(delta, "fro"))
      if not math.isfinite(norm):
        raise FloatingPointError('Non-finite Hessian difference norm')
      indices, values = self.compressor.sparse(delta)
      clear_sparse(delta, indices)
      residual = float(np.linalg.norm(delta, "fro"))
      tolerance = 64 * np.finfo(float).eps * max(1.0, norm)
      if not math.isfinite(residual) or residual > self.q * norm + tolerance:
        raise ValueError("A compressor violated its pathwise Frobenius contraction bound")
      message = CorrectionMessage(values, indices)
      # Only the selected entries change; old messages own their arrays.
      add_sparse(self.Z, indices, values, 1.)
      Z_new = self.Z
    elif self.q == 0 and (type(self.compressor) is IdentityCompressor or
                          (isinstance(self.compressor, TopKCompressor)
                           and self.compressor.supports_sparse_update and self.compressor.keep == delta.size)):
      if not np.all(np.isfinite(delta)):
        raise FloatingPointError('Non-finite Hessian difference')
      residual = 0.
      message = CorrectionMessage(delta.copy())
      Z_new = H_new
    else:
      correction = np.asarray(self.compressor(delta.copy()), dtype=float)
      if correction.shape != delta.shape:
        raise ValueError("A compressor changed the matrix dimensions")
      residual = float(np.linalg.norm(correction - delta, "fro"))
      norm = float(np.linalg.norm(delta, "fro"))
      tolerance = 64 * np.finfo(float).eps * max(1.0, norm)
      if not math.isfinite(residual) or residual > self.q * norm + tolerance:
        raise ValueError("A compressor violated its pathwise Frobenius contraction bound")
      Z_new = H_new.copy() if self.q == 0 else self.Z + correction
      if isinstance(self.compressor, TopKCompressor) and self.compressor.keep < correction.size:
        indices = np.flatnonzero(correction.ravel()).astype(
          np.uint32 if correction.size <= 2**32 else np.uint64)
        message = CorrectionMessage(correction.ravel()[indices], indices)
      else:
        message = CorrectionMessage(correction)
    self.gradient, self.H, self.value = gradient, H_new, value
    self.Z = Z_new
    self.hessian_evaluations += 1
    self.compression_calls += 1
    self.compression_residual = residual
    return WorkerResponse(message, gradient.copy())
