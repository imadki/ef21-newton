"""Dense objectives used by the OptMethods baselines."""

import numpy as np
import scipy
from numba import njit


@njit
def logsig(x):
  """
  Compute the log-sigmoid function component-wise.
  See http://fa.bianp.net/blog/2019/evaluate_logistic/ for more details.
  """
  out = np.zeros_like(x)
  idx0 = x < -33
  out[idx0] = x[idx0]
  idx1 = (x >= -33) & (x < -18)
  out[idx1] = x[idx1] - np.exp(x[idx1])
  idx2 = (x >= -18) & (x < 37)
  out[idx2] = -np.log1p(np.exp(-x[idx2]))
  idx3 = x >= 37
  out[idx3] = -np.exp(-x[idx3])
  return out


class Oracle:
  norm = staticmethod(np.linalg.norm)
  inner_prod = staticmethod(np.dot)
  is_equal = staticmethod(np.array_equal)

  def __init__(self, A, b):
    self.A, self.b = A, b
    self.n, self.dim = A.shape
    self.x_last = None

  def mat_vec_product(self, x):
    if not np.array_equal(x, self.x_last):
      self._Ax = self.A @ x
      self.x_last = x.copy()
    return self._Ax


class LogisticRegression(Oracle):
  def __init__(self, A, b, l2):
    super().__init__(A, b)
    self.l2 = l2
    # The published GD step uses smoothness before adding the ridge.
    s = scipy.sparse.linalg.svds(A, k=1, return_singular_vectors=False, rng=42)[0]
    self.smoothness = 0.25*s**2/self.n

  def value(self, x):
    Ax = self.mat_vec_product(x)
    return np.mean((1-self.b)*Ax - logsig(Ax)) + self.l2/2 * self.norm(x)**2

  def gradient(self, x):
    p = scipy.special.expit(self.mat_vec_product(x))
    return self.A.T @ (p-self.b)/self.n + self.l2*x

  def hessian(self, x):
    p = scipy.special.expit(self.mat_vec_product(x))
    return (self.A.T * (p*(1-p))) @ self.A/self.n + self.l2*np.eye(self.dim)


class LogSumExp(Oracle):
  def __init__(self, A, b, rho):
    super().__init__(A, b)
    self.rho = rho

  @property
  def smoothness(self):
    s = scipy.sparse.linalg.svds(self.A, k=1, return_singular_vectors=False, rng=42)[0]
    return s**2

  def value(self, x):
    return self.rho * scipy.special.logsumexp((self.mat_vec_product(x)-self.b)/self.rho)

  def gradient(self, x):
    p = scipy.special.softmax((self.mat_vec_product(x)-self.b)/self.rho)
    return p @ self.A

  def hessian(self, x):
    p = scipy.special.softmax((self.mat_vec_product(x)-self.b)/self.rho)
    grad = p @ self.A
    return (self.A.T * (p/self.rho)) @ self.A - np.outer(grad, grad)/self.rho
