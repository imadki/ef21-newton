"""Log-sum-exp covariance operator and sparse Newton solves."""


import math
import time

import numpy as np
from scipy.linalg import cho_factor
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg, spsolve

from ef21.solvers.oracles import LogSumExpShard
from ef21.solvers.spectral import SpectralSolve


class _LogSumExpHessianOperator(LinearOperator):
  """Frozen-point covariance action with linear workspace outside A."""

  def __init__(self, A, probabilities, rho, l2):
    self.A = A
    self.probabilities = np.array(probabilities, dtype=np.float64, copy=True)
    self.rho, self.l2 = float(rho), float(l2)
    self.matvec_calls = 0
    self.matvec_cpu_seconds = 0.0
    dimension = self.A.shape[1]
    super().__init__(dtype=np.dtype(np.float64), shape=(dimension, dimension))

  def _matvec(self, vector):
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    if vector.shape != (self.shape[1],) or not np.all(np.isfinite(vector)):
      raise ValueError('Expected a finite vector matching the feature dimension')
    start = time.process_time()
    product = self.A @ vector
    product -= self.probabilities @ product
    product *= self.probabilities
    result = self.A.T @ product / self.rho + self.l2 * vector
    self.matvec_calls += 1
    self.matvec_cpu_seconds += time.process_time() - start
    return result

  def _rmatvec(self, vector):
    return self._matvec(vector)


class SparseNewtonSolver:
  def __init__(self, pattern, *, pacgr, known_psd, stats):
    pattern.sort_indices()
    self.rows = np.repeat(np.arange(pattern.shape[0]), np.diff(pattern.indptr))
    self.columns, self.offsets = pattern.indices, pattern.indptr
    self.pacgr, self.known_psd, self.stats = pacgr, known_psd, stats

  def __call__(self, tracker, gradient, shift):
    data = tracker[self.rows, self.columns]
    eigenvalues = eigenvectors = clipped = None
    if not self.pacgr:
      data = (data + tracker[self.columns, self.rows]) / 2
    matrix = csr_matrix((data, self.columns, self.offsets), shape=tracker.shape)
    if not self.pacgr and not self.known_psd:
      # Check the unshifted symmetric tracker. The shifted matrix being
      # positive definite does not permit dropping EF21's projection.
      dense = matrix.toarray()
      self.stats['dense_psd_checks'] += 1
      try:
        cho_factor(dense, lower=True, check_finite=False)
      except np.linalg.LinAlgError:
        eigenvalues, eigenvectors = np.linalg.eigh(dense)
        clipped = np.maximum(eigenvalues, 0)
        self.stats['dense_psd_projections'] += 1

    matrix.setdiag(matrix.diagonal() + shift)
    diagonal = matrix.diagonal()
    operator = matrix
    if eigenvalues is not None:
      negative = eigenvalues < 0
      directions = eigenvectors[:, negative]
      weights = -eigenvalues[negative]
      diagonal += (directions ** 2) @ weights
      operator = LinearOperator(matrix.shape, dtype=np.float64,
                                matvec=lambda v: matrix @ v + directions @ (weights * (directions.T @ v)))

    norm = max(float(np.linalg.norm(gradient)), np.finfo(float).tiny)
    iterations = 0
    attempted = bool(np.all(diagonal > 0) and (not self.pacgr or (matrix - matrix.T).nnz == 0))

    def on_iteration(_):
      nonlocal iterations
      iterations += 1

    if attempted:
      preconditioner = LinearOperator(matrix.shape, matvec=lambda v: v / diagonal, dtype=np.float64)
      step, status = cg(operator, -gradient, M=preconditioner, rtol=1e-12, atol=0,
                        maxiter=128, callback=on_iteration)
      residual = float(np.linalg.norm(operator @ step + gradient)) / norm
      if status == 0 and math.isfinite(residual) and residual <= 4e-12:
        self.stats['sparse_cg_solves'] += 1
        return SpectralSolve(step, None, None, None, shift, residual, method='cg',
                             cg_iterations=iterations, cg_attempted=True)

    if eigenvalues is None:
      step = spsolve(matrix.tocsc(), -gradient)
      method = 'sparse_lu'
      self.stats['sparse_lu_solves'] += 1
    else:
      step = -(eigenvectors @ ((eigenvectors.T @ gradient) / (clipped + shift)))
      method = 'spectral'
      self.stats['spectral_solve_fallbacks'] += 1
    residual = float(np.linalg.norm(operator @ step + gradient)) / norm
    if not np.all(np.isfinite(step)) or not math.isfinite(residual) or residual > 1e-8:
      raise ArithmeticError(f'{method} residual {residual:g} exceeds tolerance')
    return SpectralSolve(step, None, None, None, shift, residual, method=method,
                         cg_iterations=iterations, cg_attempted=attempted)


def make_sparse_solver(comm, rank, support, keep, pacgr_period, run_info):
  gathered = comm.gather((support, support.nnz <= keep) if rank else None, root=0)
  if rank:
    return None
  parts = gathered[1:]
  pattern = parts[0][0]
  for local_pattern, _ in parts[1:]:
    pattern = pattern.maximum(local_pattern)
  lossless = all(exact for _, exact in parts)
  stats = dict(dense_psd_checks=0, dense_psd_projections=0, sparse_cg_solves=0,
               sparse_lu_solves=0, spectral_solve_fallbacks=0)
  run_info.update(topk_support_lossless=lossless, sparse_matrix_support_nnz=pattern.nnz,
                  sparse_solver_stats=stats)
  return SparseNewtonSolver(pattern, pacgr=pacgr_period is not None, known_psd=lossless, stats=stats)


class PaperLogSumExp(LogSumExpShard):
  def hessian_operator(self, x):
    self.update(x)
    return _LogSumExpHessianOperator(self.A, self.probabilities, self.rho, self.l2)
