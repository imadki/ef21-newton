import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg.blas import dsyrk
from scipy.sparse import csr_matrix
from scipy.special import expit

from ef21.solvers.hessian_compute import (
  _group_binary_supports,
  binary_indexed_hessian,
  binary_pair_index,
  mirror_lower,
  sparse_dense_hessian,
)


@dataclass(frozen=True)
class ScaledOracle:
  oracle: object
  factor: float

  def __post_init__(self):
    if not math.isfinite(self.factor) or self.factor <= 0:
      raise ValueError("The oracle scale must be finite and positive")

  def value(self, x):
    return self.factor * self.oracle.value(x)

  def gradient(self, x):
    return self.factor * self.oracle.gradient(x)

  def hessian(self, x):
    return self.factor * self.oracle.hessian(x)


class SparseLogisticOracle:
  def __init__(self, A, labels, l2=1e-10):
    self.A = csr_matrix(A, dtype=float)
    self.labels = np.asarray(labels, dtype=float)
    if self.labels.shape != (self.A.shape[0],) or not np.all(np.isin(self.labels, (0, 1))):
      raise ValueError("One normalized binary label is required per sample")
    self.l2 = l2
    self.n, self.dim = self.A.shape
    self._x, self._Ax = None, None

  def product(self, x):
    if self._x is None or not np.array_equal(self._x, x):
      self._Ax = self.A @ x
      self._x = x.copy()
    return self._Ax

  def value(self, x):
    margin = (2*self.labels-1) * self.product(x)
    return float(np.mean(np.logaddexp(0, -margin)) + self.l2/2*(x@x))

  def gradient(self, x):
    return np.asarray(self.A.T @ (expit(self.product(x))-self.labels)).ravel()/self.A.shape[0]+self.l2*x

  def hessian(self, x):
    p = expit(self.product(x))
    result = sparse_dense_hessian(self.A.indptr, self.A.indices, self.A.data, p*(1-p), self.dim)
    result /= self.n
    result.flat[::self.dim + 1] += self.l2
    return result


class FastLogisticOracle(SparseLogisticOracle):
  """Exact dense logistic Hessian with an optional binary incidence cache.

  Cache construction costs O(sum_i nnz(a_i)^2) time and memory. The cache
  is built only for canonical binary features and within max_cache_bytes;
  other inputs fall back to the same exact general-purpose compiled kernel.
  """

  def __init__(self, A, labels, l2=1e-10,
               max_cache_bytes=128 * 2**20):
    start = time.process_time()
    canonical = csr_matrix(A, dtype=float, copy=True)
    canonical.sum_duplicates()
    canonical.eliminate_zeros()
    canonical.sort_indices()
    super().__init__(canonical, labels, l2=l2)
    self.pair_offsets, self.pair_samples, self.pair_groups = None, None, None
    self.backend = 'compiled_general'
    self.hessian_cache_bytes = 0
    counts = np.diff(self.A.indptr).astype(np.int64)
    pairs = int(np.sum(counts * (counts + 1) // 2))
    size = (self.dim * (self.dim + 1) // 2 + 1) * 8 + pairs * 4
    if (self.n < 2**31 and size <= max_cache_bytes and
        np.all(self.A.data == 1)):
      offsets, samples = binary_pair_index(self.A.indptr, self.A.indices, self.dim)
      self.pair_offsets, self.pair_samples, self.pair_groups = _group_binary_supports(
        offsets, samples)
      self.hessian_cache_bytes = self.pair_offsets.nbytes + self.pair_samples.nbytes
      if self.pair_groups is not None:
        self.hessian_cache_bytes += self.pair_groups.nbytes
      self.backend = 'binary_incidence'
    self.hessian_preprocessing_cpu_seconds = time.process_time() - start

  def hessian(self, x):
    if self.pair_samples is None:
      return super().hessian(x)
    p = expit(self.product(x))
    return binary_indexed_hessian(self.pair_offsets, self.pair_samples,
                                  p * (1 - p), self.dim, self.l2, self.pair_groups)


def row_blocks(samples, workers, *, preserve_order=False):
  if not 1 <= workers <= samples:
    raise ValueError('Each worker needs at least one data row')
  indices = np.arange(samples) if preserve_order else np.random.default_rng(0).permutation(samples)
  return np.array_split(indices, workers)


def covariance_contribution(A, probabilities, mean, rho, workers, l2=0.):
  centered = (A - mean) * np.sqrt(workers * probabilities / rho)[:, None]
  matrix = mirror_lower(dsyrk(1., centered.T, lower=1))
  matrix.flat[::matrix.shape[0] + 1] += l2
  return matrix


class LogSumExpShard:
  """One row block; all workers call gradient/hessian/value at the same x."""

  def __init__(self, A, b, rho, workers, comm, MPI, l2=0.):
    self.A, self.b = np.asarray(A), np.asarray(b)
    self.rho, self.workers, self.comm, self.MPI, self.l2 = rho, workers, comm, MPI, l2
    self._x = None

  def _allreduce(self, value, operation):
    source = np.ascontiguousarray(np.atleast_1d(value), dtype=float)
    result = np.empty_like(source)
    self.comm.Allreduce(source, result, op=operation)
    return result

  def update(self, x):
    if self._x is not None and np.array_equal(self._x, x):
      return
    scores = (self.A @ x - self.b) / self.rho
    maximum = float(scores.max())
    if self.workers > 1:
      maximum = self._allreduce(maximum, self.MPI.MAX)[0]
    exponential = np.exp(scores - maximum)
    # The normalizer and unnormalized first moment share one collective.
    # Communicated scalars are unchanged (d+2 per round), with two global
    # synchronization points instead of three.
    local_statistics = np.empty(self.A.shape[1] + 1)
    local_statistics[0] = exponential.sum()
    local_statistics[1:] = exponential @ self.A
    statistics = local_statistics
    if self.workers > 1:
      statistics = self._allreduce(local_statistics, self.MPI.SUM)
    total = statistics[0]
    self.probabilities = exponential / total
    self.local_mean = local_statistics[1:] / total
    self.mean = statistics[1:] / total
    self.objective = self.rho * (maximum + math.log(total)) + self.l2 / 2 * float(x @ x)
    self._x = x.copy()

  def gradient(self, x):
    self.update(x)
    return self.workers * self.local_mean + self.l2 * x

  def hessian(self, x):
    self.update(x)
    return covariance_contribution(self.A, self.probabilities, self.mean,
                                   self.rho, self.workers, self.l2)

  def value(self, x):
    self.update(x)
    # Every worker knows the global value; averaging returns that value.
    return self.objective


def make_local(shard, metadata, workers, comm=None, MPI=None):
  A, b = shard
  if metadata['experiment'] == 'logistic':
    factor = workers * len(A) / metadata['n']
    loss = FastLogisticOracle(A, b, l2=metadata['l2'] / factor)
    return ScaledOracle(loss, factor)
  return LogSumExpShard(A, b, metadata['rho'], workers, comm, MPI, metadata['l2'])
