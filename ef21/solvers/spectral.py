"""Reuse the PSD eigendecomposition for a shifted Newton solve.

The assembled tracker and its Top-K update are retained. Exact-real
equivalence is conditional on an orthogonal eigendecomposition; numerical
tests independently check the actual shifted system and trajectories.
"""

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import daxpy
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg

from ef21.solvers.system import EF21MemoryAblation, TopKCompressor
from ef21.solvers.updates_compute import add_lower, add_sparse, add_sparse_symmetric, clear_sparse


@dataclass
class SpectralSolve:
  step: np.ndarray
  eigenvectors: np.ndarray | None
  eigenvalues: np.ndarray | None
  clipped: np.ndarray | None
  shift: float
  relative_residual: float
  method: str = 'spectral'
  positivity_certificate: str = 'spectral_projection'
  cg_iterations: int = 0
  cg_attempted: bool = False
  cg_fallback_reason: str | None = None


def _checked_solve_inputs(tracker, gradient, shift):
  tracker, gradient = np.asarray(tracker, dtype=float), np.asarray(gradient, dtype=float)
  if (tracker.ndim != 2 or tracker.shape[0] != tracker.shape[1]
      or gradient.shape != (tracker.shape[0],)):
    raise ValueError('Tracker and gradient dimensions do not match')
  if not np.all(np.isfinite(tracker)) or not np.all(np.isfinite(gradient)):
    raise FloatingPointError('Non-finite tracker or gradient')
  if not math.isfinite(shift) or shift <= 0:
    raise ValueError('The Newton shift must be finite and positive')
  return tracker, gradient


def spectral_psd_solve(tracker, gradient, shift):
  """Solve (Pi_+(tracker)+shift*I)s=-g without constructing Pi_+(tracker)."""
  tracker, gradient = _checked_solve_inputs(tracker, gradient, shift)
  eigenvalues, vectors = np.linalg.eigh((tracker + tracker.T) / 2)
  clipped = np.maximum(eigenvalues, 0.)
  step = -(vectors @ ((vectors.T @ gradient) / (clipped + shift)))
  residual = vectors @ (clipped * (vectors.T @ step)) + shift * step + gradient
  norm = float(np.linalg.norm(gradient))
  relative = float(np.linalg.norm(residual)) / norm if norm else float(np.linalg.norm(residual))
  tolerance = 512 * np.finfo(float).eps * max(1, gradient.size)
  if not np.all(np.isfinite(step)) or not math.isfinite(relative) or relative > tolerance:
    raise ArithmeticError(f'Spectral solve residual {relative:g} exceeds {tolerance:g}')
  return SpectralSolve(step, vectors, eigenvalues, clipped, float(shift), relative)


def shifted_cholesky_solve(tracker, gradient, shift):
  """Solve equation (2) using its full diagonal shift and the raw tracker."""
  tracker, gradient = _checked_solve_inputs(tracker, gradient, shift)
  system = 0.5 * tracker + 0.5 * tracker.T
  system.flat[::gradient.size + 1] += shift
  factor = cho_factor(system, lower=True, check_finite=True)
  step = cho_solve(factor, -gradient, check_finite=False)
  residual = float(np.linalg.norm(system @ step + gradient))
  norm = float(np.linalg.norm(gradient))
  relative = residual / norm if norm else residual
  if not math.isfinite(relative) or relative > 512 * np.finfo(float).eps * max(1, gradient.size):
    raise ArithmeticError(f"Projection-free solve residual {relative:g} exceeds tolerance")
  return SpectralSolve(step, None, None, None, shift, relative, method='cholesky',
                       positivity_certificate='tracking_bound')


def positive_diagonal_dominance_bound(symmetric):
  """Conservative sufficient lower bound, or None when inconclusive.

  For a real symmetric matrix, min_i(A_ii-sum_{j!=i}|A_ij|)>0
  implies positive definiteness. Check the UNSHIFTED tracker. An
  inconclusive test says nothing about its definiteness.

  The summation guard uses a conservative gamma_n roundoff bound plus an
  underflow allowance; nextafter rounds the final bounds outward. Lean
  proves the exact-real implication, not this NumPy/IEEE implementation.
  """
  matrix = np.asarray(symmetric, dtype=float)
  if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
    raise ValueError('Expected a square symmetric matrix')
  n = len(matrix)
  if not n or not np.all(np.isfinite(matrix)) or not np.array_equal(matrix, matrix.T):
    return None
  diagonal = np.diag(matrix)
  limits = np.finfo(float)
  if np.any(diagonal <= limits.tiny):
    return None
  radii = np.abs(matrix)
  np.fill_diagonal(radii, 0.)
  with np.errstate(over='ignore', invalid='ignore', under='ignore'):
    sums = np.sum(radii, axis=1)
    # eps, rather than unit roundoff eps/2, gives an extra safety margin.
    neps = (n + 2) * limits.eps
    if neps >= .5:
      return None
    upper = np.nextafter(sums + (neps / (1 - neps)) * sums + n * limits.tiny, np.inf)
    lower = np.nextafter(diagonal - upper, -np.inf)
  bound = float(np.min(lower))
  return bound if math.isfinite(bound) and bound > 0 else None


def _adaptive_solve(tracker, gradient, shift, *, use_cg=False, try_diagonal=False,
                    tracker_is_psd=False, sparse_pattern=None, rtol=1e-12, max_iterations=None):
  """Certify unshifted positivity before either direct or iterative solve.

  Positive definiteness of Z+shift*I alone does not justify dropping Pi_+(Z).
  If Z is singular/indefinite, or the direct residual is unacceptable, retain
  the spectral projection. The input tracker is never overwritten.
  """
  tracker, gradient = _checked_solve_inputs(tracker, gradient, shift)
  symmetric = (tracker + tracker.T) / 2 if sparse_pattern is None else None
  certificate = 'known_psd' if tracker_is_psd else 'diagonal_dominance'
  if not tracker_is_psd and (not try_diagonal or positive_diagonal_dominance_bound(symmetric) is None):
    certificate = 'cholesky'
    try:
      cho_factor(symmetric, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
      return spectral_psd_solve(tracker, gradient, shift)
  if symmetric is not None:
    symmetric.flat[::gradient.size + 1] += shift
  norm = float(np.linalg.norm(gradient))
  tolerance = 512 * np.finfo(float).eps * max(1, gradient.size)
  cg_iterations = 0
  fallback_reason = None
  if use_cg:
    limit = min(gradient.size, 64) if max_iterations is None else max_iterations
    matrix = symmetric
    if sparse_pattern is not None:
      rows, columns, offsets = sparse_pattern
      data = (tracker[rows, columns] + tracker[columns, rows]) / 2
      data[rows == columns] += shift
      matrix = csr_matrix((data, columns, offsets), shape=tracker.shape)
    inverse_diagonal = 1. / matrix.diagonal()
    operator = LinearOperator(tracker.shape, matvec=lambda v: matrix @ v, dtype=np.float64)
    preconditioner = LinearOperator(tracker.shape,
                                    matvec=lambda v: inverse_diagonal * v,
                                    dtype=np.float64)

    def count_iteration(_):
      nonlocal cg_iterations
      cg_iterations += 1

    try:
      step, info = cg(operator, -gradient, M=preconditioner, rtol=rtol,
                      atol=0., maxiter=limit, callback=count_iteration)
      if symmetric is None:
        residual = 0.5 * (tracker @ step + tracker.T @ step) + shift * step + gradient
      else:
        residual = symmetric @ step + gradient
      relative = float(np.linalg.norm(residual)) / norm if norm else float(np.linalg.norm(residual))
      if info == 0 and np.all(np.isfinite(step)) and math.isfinite(relative) and relative <= min(tolerance, 4 * rtol):
        return SpectralSolve(step, None, None, None, float(shift), relative,
                             method='cg', positivity_certificate=certificate,
                             cg_iterations=cg_iterations, cg_attempted=True)
      fallback_reason = 'iteration_limit_or_breakdown' if info else 'true_residual'
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
      fallback_reason = 'numerical_exception'
  if symmetric is None:
    symmetric = (tracker + tracker.T) / 2
    symmetric.flat[::gradient.size + 1] += shift
  try:
    factor = cho_factor(symmetric, lower=True, check_finite=False)
    step = cho_solve(factor, -gradient, check_finite=False)
  except np.linalg.LinAlgError:
    result = spectral_psd_solve(tracker, gradient, shift)
    result.cg_attempted, result.cg_iterations = use_cg, cg_iterations
    result.cg_fallback_reason = fallback_reason
    return result
  residual = symmetric @ step + gradient
  relative = float(np.linalg.norm(residual)) / norm if norm else float(np.linalg.norm(residual))
  if not np.all(np.isfinite(step)) or not math.isfinite(relative) or relative > tolerance:
    result = spectral_psd_solve(tracker, gradient, shift)
    result.cg_attempted, result.cg_iterations = use_cg, cg_iterations
    result.cg_fallback_reason = fallback_reason
    return result
  return SpectralSolve(step, None, None, None, float(shift), relative, method='cholesky',
                       positivity_certificate=certificate, cg_iterations=cg_iterations,
                       cg_attempted=use_cg, cg_fallback_reason=fallback_reason)


def adaptive_psd_solve(tracker, gradient, shift, *, tracker_is_psd=False):
  """Cholesky solve with a positivity check unless the tracker is known PSD."""
  return _adaptive_solve(tracker, gradient, shift, tracker_is_psd=tracker_is_psd)


def certified_psd_solve(tracker, gradient, shift):
  """Optional sufficient dominance test before the original Cholesky path."""
  return _adaptive_solve(tracker, gradient, shift, try_diagonal=True)


def adaptive_cg_solve(tracker, gradient, shift, *, rtol=1e-12, max_iterations=None, sparse_pattern=None):
  """Jacobi-PCG on a certified positive tracker, with checked direct fallback.

  This retains the assembled tracker and the exact projected target system.
  The iterative result is accepted only after an independent true-residual
  check. It is an optional mode; its speed depends on conditioning and size.
  A sparse pattern supplies CSR row indices, column indices, and offsets.
  It requires an independently certified PSD tracker and includes its diagonal.
  """
  if not math.isfinite(rtol) or not 0 < rtol < 1:
    raise ValueError('CG tolerance must be finite and between zero and one')
  if max_iterations is not None and (not isinstance(max_iterations, (int, np.integer))
                                     or isinstance(max_iterations, bool) or max_iterations < 1):
    raise ValueError('CG iteration limit must be a positive integer')
  return _adaptive_solve(tracker, gradient, shift, use_cg=True, try_diagonal=True,
                         tracker_is_psd=sparse_pattern is not None, sparse_pattern=sparse_pattern, rtol=rtol,
                         max_iterations=max_iterations)


class SpectralEF21Newton(EF21MemoryAblation):
  """Sequential EF21, optionally using certified Cholesky before spectral fallback."""

  def __init__(self, loss, parameters, compressor=None, *, memory_mode='memory',
               diagnostics=True, solve_mode=None, residual_shift=False):
    if residual_shift and not parameters.projection_free:
      raise ValueError('A residual shift requires the projection-free model')
    self.residual_shift = residual_shift
    solve_mode = solve_mode or ('shifted_cholesky' if parameters.projection_free else 'spectral')
    if parameters.projection_free != (solve_mode == 'shifted_cholesky'):
      raise ValueError('Solver and projection-free model must agree')
    if solve_mode not in ('shifted_cholesky', 'spectral', 'adaptive_cholesky', 'certified_cholesky', 'adaptive_cg'):
      raise ValueError('Expected spectral, adaptive_cholesky, certified_cholesky or adaptive_cg solve mode')
    super().__init__(loss, parameters, compressor, memory_mode=memory_mode, diagnostics=diagnostics,
                     residual_shift_ablation=residual_shift)
    self.solve_mode = solve_mode
    self.memory_decay = parameters.theta

  def initialize(self, x0):
    self.tracking_residual = 0.0
    self.solve_seconds = 0.0
    self.spectral_decompositions = 0
    self.cholesky_solves = 0
    self.cg_solves = 0
    self.cg_iterations = 0
    self.cg_fallbacks = 0
    self.diagonal_dominance_certificates = 0
    self.maximum_true_relative_residual = 0.0
    self.last_spectral_solve = None
    super().initialize(x0)
    self._delta = np.empty_like(self.Z)
    return self

  def step(self):
    p = self.parameters
    old_norm = float(np.linalg.norm(self.gradient))
    if old_norm == 0:
      raise StopIteration('Zero gradient: stop before the next solve')
    old_t, old_value = self.t, self.value
    solve = {'shifted_cholesky': shifted_cholesky_solve, 'spectral': spectral_psd_solve, 'adaptive_cholesky': adaptive_psd_solve,
             'certified_cholesky': certified_psd_solve,
             'adaptive_cg': adaptive_cg_solve}[self.solve_mode]
    started = time.perf_counter()
    error_bound = self.tracking_residual if self.residual_shift else None
    solved = solve(self.Z, self.gradient, p.shift(old_t, error_bound))
    self.solve_seconds += time.perf_counter() - started
    x_new = self.x + solved.step
    g_new = np.asarray(self.loss.gradient(x_new), dtype=float)
    H_new = np.asarray(self.loss.hessian(x_new), dtype=float)
    if g_new.shape != self.gradient.shape or H_new.shape != self.Z.shape:
      raise ValueError('Oracle changed dimensions')
    delta = np.subtract(H_new, self.Z, out=self._delta)
    delta_norm = float(np.linalg.norm(delta, 'fro'))
    if not math.isfinite(delta_norm):
      raise FloatingPointError('Non-finite Hessian difference norm')
    sparse = (isinstance(self.compressor, TopKCompressor)
              and self.compressor.supports_sparse_update
              and self.compressor.keep < delta.size)
    if sparse:
      indices, values = self.compressor.sparse(delta)
      clear_sparse(delta, indices)
      error = float(np.linalg.norm(delta, 'fro'))
    else:
      # A custom compressor may overwrite its input. Retain the
      # original difference for the contraction check and next shift.
      correction = np.asarray(self.compressor(delta.copy()), dtype=float)
      if correction.shape != delta.shape:
        raise ValueError('Compressor changed the matrix dimensions')
      error = float(np.linalg.norm(correction - delta, 'fro'))
    if not math.isfinite(error) or error > p.q * delta_norm + 64 * np.finfo(float).eps * max(1., delta_norm):
      raise ValueError('Compressor violated its pathwise Frobenius contraction bound')
    value_new = float(self.loss.value(x_new))
    if (not np.all(np.isfinite(x_new)) or not np.all(np.isfinite(g_new))
        or not np.all(np.isfinite(H_new)) or not math.isfinite(value_new)):
      raise FloatingPointError('Non-finite EF21 iterate or oracle value')
    if sparse:
      add_sparse(self.Z, indices, values, 1.)
      Z_new = self.Z
    else:
      Z_new = self.Z + correction if p.q else H_new.copy()
    instantaneous_t = math.sqrt(float(np.linalg.norm(g_new)))
    candidate = self.memory_decay * old_t
    t_new = max(instantaneous_t, candidate) if self.memory_mode == 'memory' else instantaneous_t
    self.memory_active_steps += int(old_t > math.sqrt(old_norm))
    self.memory_active_updates += int(t_new > instantaneous_t)
    self.x, self.gradient, self.H = x_new, g_new, H_new
    self.Z, self.t, self.value = Z_new, t_new, value_new
    # In exact arithmetic H_new - Z_new equals delta - C(delta).
    self.tracking_residual = error
    self.iteration += 1
    self.hessian_evaluations += 1
    self.compression_calls += 1
    self.spectral_decompositions += int(solved.method == 'spectral')
    self.cholesky_solves += int(solved.method == 'cholesky')
    self.cg_solves += int(solved.method == 'cg')
    self.cg_iterations += solved.cg_iterations
    self.cg_fallbacks += int(solved.cg_attempted and solved.method != 'cg')
    self.diagonal_dominance_certificates += int(solved.positivity_certificate == 'diagonal_dominance')
    self.last_spectral_solve = solved
    self.maximum_true_relative_residual = max(self.maximum_true_relative_residual, solved.relative_residual)
    radius = float(np.linalg.norm(solved.step))
    record = self._record(shift_used=solved.shift, step_norm=radius, step_bound=old_t / p.a,
                          objective_decrease=old_value - value_new,
                          minimum_descent=p.c * p.a * old_t * radius ** 2,
                          endpoint_gradient_bound=p.b * p.a * old_t * radius,
                          compression_residual=error, memory_candidate=candidate,
                          linear_solver=solved.method,
                          positivity_certificate=solved.positivity_certificate,
                          cg_iterations=solved.cg_iterations,
                          cg_fallback_reason=solved.cg_fallback_reason,
                          true_relative_residual=solved.relative_residual)
    self.history.append(record)
    return record


def apply_correction_in_place(aggregate, weight, message):
  """Accumulate a trusted Top-K message using O(K) temporary storage.

  Sparse indices must be strictly increasing, as emitted by flatnonzero in
  HessianWorker. Dense C-contiguous messages use BLAS axpy without a scaled
  dense temporary; other layouts use a single row-sized buffer.
  """
  if not math.isfinite(weight):
    raise ValueError('Non-finite worker weight')
  if aggregate.ndim != 2 or aggregate.shape[0] != aggregate.shape[1]:
    raise ValueError('Expected a square aggregate')
  values = np.asarray(message.values)
  if not np.all(np.isfinite(values)):
    raise FloatingPointError('Non-finite correction')
  if message.lower_triangle:
    if message.indices is not None:
      indices = np.asarray(message.indices)
      d = len(aggregate)
      if (indices.ndim != 1 or values.shape != indices.shape or indices.dtype.kind not in 'iu'
          or (len(indices) and (indices[0] < 0 or indices[-1] >= aggregate.size))
          or np.any(indices[1:] <= indices[:-1])
          or np.any(indices // d < indices % d)):
        raise ValueError('Invalid symmetric sparse correction indices')
      add_sparse_symmetric(aggregate, indices, values, weight)
      return aggregate
    if message.indices is not None or values.shape != (len(aggregate) * (len(aggregate) + 1) // 2,):
      raise ValueError('Invalid packed symmetric correction')
    add_lower(aggregate, values, weight)
  elif message.indices is not None:
    indices = np.asarray(message.indices)
    if (indices.ndim != 1 or values.shape != indices.shape or indices.dtype.kind not in 'iu'
        or (len(indices) and (indices[0] < 0 or indices[-1] >= aggregate.size))
        or np.any(indices[1:] <= indices[:-1])):
      raise ValueError('Sparse correction indices must be sorted, unique and in range')
    if aggregate.dtype == values.dtype == np.float64:
      add_sparse(aggregate, indices, values, weight)
    else:
      aggregate.flat[indices] += weight * values
  else:
    if values.shape != aggregate.shape:
      raise ValueError('Dense correction changed dimensions')
    if (aggregate.dtype == values.dtype == np.float64
        and aggregate.flags.c_contiguous and values.flags.c_contiguous):
      updated = daxpy(values.ravel(), aggregate.ravel(), a=weight)
      if not np.shares_memory(updated, aggregate):
        raise RuntimeError('BLAS axpy unexpectedly copied the aggregate')
    else:
      buffer = np.empty(aggregate.shape[1], dtype=aggregate.dtype)
      for row in range(len(aggregate)):
        np.multiply(values[row], weight, out=buffer)
        np.add(aggregate[row], buffer, out=aggregate[row])
  return aggregate
