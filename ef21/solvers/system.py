"""Regularized Newton with one EF21 Hessian correction per iteration.

Z is the raw tracker and B its PSD projection. L bounds Hessian variation
in Frobenius norm and sigma bounds the gradient Taylor remainder.
"""

import math
import time
from dataclasses import asdict, dataclass

import numpy as np


def model_constants(sigma, tracking_budget, projection_free):
  if projection_free:
    return sigma / 3, sigma + 2 * tracking_budget
  return sigma / 3 + tracking_budget / 2, sigma + tracking_budget


def model_shift(a, tracking_budget, memory, projection_free, tracking_error=None):
  if tracking_error is not None:
    if not projection_free or not 0 <= tracking_error < float('inf'):
      raise ValueError('Expected a finite nonnegative error for a projection-free step')
    delta = min(tracking_error, (tracking_budget / a) * memory)
    return a * memory + delta
  if projection_free:
    return (a + tracking_budget / a) * memory
  return a * memory


@dataclass(frozen=True)
class EF21Parameters:
  L: float
  sigma: float | None = None
  q: float = 0.0
  theta: float | None = None
  a: float | None = None
  projection_free: bool = False

  def __post_init__(self):
    sigma = self.L / 2 if self.sigma is None else self.sigma
    theta = (1 + 2 * self.q) / 3 if self.theta is None else self.theta
    if not math.isfinite(self.L) or self.L <= 0:
      raise ValueError("L must be finite and positive")
    if not math.isfinite(sigma) or sigma <= 0:
      raise ValueError("sigma must be finite and positive")
    if self.projection_free and sigma < self.L / 2:
      raise ValueError("Projection-free EF21 requires sigma >= L/2")
    if not math.isfinite(self.q) or not 0 <= self.q < 1:
      raise ValueError("q must belong to [0, 1)")
    if not math.isfinite(theta) or not self.q < theta < 1:
      raise ValueError("The EF21 algorithm requires q < theta < 1")
    m = self.q * self.L / (theta - self.q)
    S, T = model_constants(sigma, m, self.projection_free)
    a = self.a
    if a is None:
      a = math.sqrt((3 * (S + T) + math.sqrt(9 * (S + T) ** 2 - 4 * S * T)) / 2)
    if not math.isfinite(a) or a <= 0 or a * a <= S:
      raise ValueError(f"a must be positive and satisfy a^2 > {S:g} for this model")
    object.__setattr__(self, "sigma", float(sigma))
    object.__setattr__(self, "theta", float(theta))
    object.__setattr__(self, "a", float(a))

  @property
  def m(self):
    return self.q * self.L / (self.theta - self.q)

  @property
  def c(self):
    S, _ = model_constants(self.sigma, self.m, self.projection_free)
    return 1 - S / self.a**2

  @property
  def b(self):
    _, T = model_constants(self.sigma, self.m, self.projection_free)
    return 1 + T / self.a**2

  def shift(self, t, tracking_error=None):
    return model_shift(self.a, self.m, t, self.projection_free, tracking_error)

  def to_dict(self):
    return {**asdict(self), "m": self.m, "c": self.c, "b": self.b}


class IdentityCompressor:
  q = 0.0

  def __call__(self, matrix):
    return np.array(matrix, dtype=float, copy=True)


class TopKCompressor:
  """Entrywise top-K on all d^2 entries, including both matrix triangles."""

  def __init__(self, dimension, keep):
    if not isinstance(dimension, int) or dimension <= 0:
      raise ValueError("dimension must be a positive integer")
    if not isinstance(keep, int) or not 1 <= keep <= dimension**2:
      raise ValueError("keep must belong to {1,...,dimension^2}")
    self.dimension, self.keep = dimension, keep
    self.q = math.sqrt(1 - keep / dimension**2)
    self._check_exact_sparsity = True

  def _already_sparse(self, flat):
    # A failed shortcut disables its extra scan for this compressor. This
    # is only a performance hint: argpartition remains correct if a later
    # correction becomes sparse. Dense log-sum-exp pays this scan once.
    if self._check_exact_sparsity and self.keep >= max(1, flat.size // 20):
      if np.count_nonzero(flat) <= self.keep:
        return True
      self._check_exact_sparsity = False
    return False

  def __call__(self, matrix):
    if matrix.shape != (self.dimension, self.dimension):
      raise ValueError("Unexpected matrix dimensions")
    if self.keep == matrix.size:
      return matrix.copy()
    flat = matrix.ravel()
    # High-retention sparse corrections are often already exact. Preserve
    # the old argpartition tie rule whenever selection is actually needed.
    if self._already_sparse(flat):
      return matrix.copy()
    indices = np.argpartition(np.abs(flat), flat.size - self.keep)[-self.keep:]
    result = np.zeros_like(flat)
    result[indices] = flat[indices]
    return result.reshape(matrix.shape)

  @property
  def supports_sparse_update(self):
    # An arbitrary subclass overriding __call__ must retain the generic
    # contraction check; timed wrappers explicitly opt into the fast path.
    return (type(self).__call__ is TopKCompressor.__call__
            or type(self).__dict__.get('exact_topk_sparse', False))

  def sparse(self, matrix):
    """Return owned, sorted nonzero indices/values without a dense correction.

    Selection uses the same full-array argpartition as __call__, including
    its boundary-tie behavior. The caller may reuse or overwrite matrix
    after this call. No symmetry or smaller contraction factor is assumed.
    """
    if matrix.shape != (self.dimension, self.dimension):
      raise ValueError("Unexpected matrix dimensions")
    flat = matrix.ravel()
    exact = self.keep == flat.size
    if not exact:
      exact = self._already_sparse(flat)
    if exact:
      indices = np.flatnonzero(flat)
    else:
      chosen = np.argpartition(np.abs(flat), flat.size - self.keep)[-self.keep:]
      if self.keep <= flat.size // 16:
        indices = np.sort(chosen[flat[chosen] != 0])
      else:
        # One byte per entry, instead of an eight-byte dense correction
        # or sorting K indices at high retention.
        mask = np.zeros(flat.size, dtype=bool)
        mask[chosen] = flat[chosen] != 0
        indices = np.flatnonzero(mask)
    index_dtype = np.uint32 if flat.size <= 2**32 else np.uint64
    return indices.astype(index_dtype), flat[indices]


def project_psd(matrix):
  """Frobenius projection: symmetrize, then clip negative eigenvalues."""
  matrix = np.asarray(matrix, dtype=float)
  if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
    raise ValueError("PSD projection requires a square matrix")
  if not np.all(np.isfinite(matrix)):
    raise FloatingPointError("Non-finite Hessian tracker")
  symmetric = (matrix + matrix.T) / 2
  eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
  if eigenvalues[0] >= 0:
    return symmetric
  result = (eigenvectors * np.maximum(eigenvalues, 0)) @ eigenvectors.T
  return (result + result.T) / 2


class EF21Newton:
  def __init__(self, loss, parameters, compressor=None):
    self.loss, self.parameters = loss, parameters
    self.compressor = IdentityCompressor() if compressor is None else compressor
    if getattr(self.compressor, "q", parameters.q) > parameters.q + 1e-15:
      raise ValueError("The declared q is smaller than the compressor's contraction factor")

  def initialize(self, x0):
    self.x = np.array(x0, dtype=float, copy=True)
    if self.x.ndim != 1 or self.x.size == 0 or not np.all(np.isfinite(self.x)):
      raise ValueError("x0 must be a finite vector")
    self.gradient = np.asarray(self.loss.gradient(self.x), dtype=float)
    self.H = np.asarray(self.loss.hessian(self.x), dtype=float).copy()
    if self.H.shape != (self.x.size, self.x.size) or self.gradient.shape != self.x.shape:
      raise ValueError("Oracle dimensions do not match x0")
    if not np.all(np.isfinite(self.H)) or not np.all(np.isfinite(self.gradient)):
      raise FloatingPointError("Non-finite initial derivatives")
    self.Z = self.H.copy()
    self.t = math.sqrt(float(np.linalg.norm(self.gradient)))
    self.value = float(self.loss.value(self.x))
    if not math.isfinite(self.value):
      raise FloatingPointError("Non-finite initial objective")
    self.iteration, self.hessian_evaluations, self.compression_calls = 0, 1, 0
    self.started = time.perf_counter()
    self.history = [self._record()]
    return self

  def _record(self, **transition):
    p = self.parameters
    return {"iteration": self.iteration, "value": self.value,
            "gradient_norm": float(np.linalg.norm(self.gradient)), "t": self.t,
            "tracking_error": float(np.linalg.norm(self.Z - self.H, "fro")),
            "tracking_bound": p.m / p.a * self.t,
            "hessian_evaluations": self.hessian_evaluations,
            "compression_calls": self.compression_calls,
            "seconds": time.perf_counter() - self.started, **transition}

  def step(self):
    p = self.parameters
    if np.linalg.norm(self.gradient) == 0:
      raise StopIteration("Zero gradient: stop before the next linear solve")
    B = (self.Z + self.Z.T) / 2 if p.projection_free else project_psd(self.Z)
    lam = p.shift(self.t)
    step = np.linalg.solve(B + lam * np.eye(self.x.size), -self.gradient)
    x_new = self.x + step
    g_new = np.asarray(self.loss.gradient(x_new), dtype=float)
    u_new = float(np.linalg.norm(g_new))
    t_new = max(math.sqrt(u_new), p.theta * self.t)
    H_new = np.asarray(self.loss.hessian(x_new), dtype=float)
    self.hessian_evaluations += 1
    delta = H_new - self.Z
    correction = np.asarray(self.compressor(delta), dtype=float)
    self.compression_calls += 1
    if correction.shape != delta.shape:
      raise ValueError("Compressor changed the matrix dimensions")
    error = float(np.linalg.norm(correction - delta, "fro"))
    scale = max(1.0, float(np.linalg.norm(delta, "fro")))
    if not math.isfinite(error) or error > p.q * np.linalg.norm(delta, "fro") + 64 * np.finfo(float).eps * scale:
      raise ValueError("Compressor violated its pathwise Frobenius contraction bound")
    Z_new = self.Z + correction
    if p.q == 0:
      # Equivalent identity update, avoiding cancellation in Z + (H - Z).
      Z_new = H_new.copy()
    value_new = float(self.loss.value(x_new))
    if not np.all(np.isfinite(x_new)) or not np.all(np.isfinite(g_new)) or not math.isfinite(value_new):
      raise FloatingPointError("Non-finite EF21 iterate or oracle value")
    radius = float(np.linalg.norm(step))
    old_t, decrease = self.t, self.value - value_new
    self.x, self.gradient, self.H = x_new, g_new, H_new
    self.Z, self.t, self.value = Z_new, t_new, value_new
    self.iteration += 1
    record = self._record(shift_used=lam, step_norm=radius, step_bound=old_t / p.a,
                          objective_decrease=decrease,
                          minimum_descent=p.c * p.a * old_t * radius**2,
                          endpoint_gradient_bound=p.b * p.a * old_t * radius,
                          compression_residual=error)
    self.history.append(record)
    return record

  def run(self, x0, iterations=200, gradient_tolerance=0.0):
    if iterations < 0 or gradient_tolerance < 0:
      raise ValueError("Iteration count and gradient tolerance must be nonnegative")
    self.initialize(x0)
    self.status = "iteration_limit"
    for _ in range(iterations):
      if np.linalg.norm(self.gradient) <= gradient_tolerance:
        self.status = "converged"
        break
      self.step()
    if np.linalg.norm(self.gradient) <= gradient_tolerance:
      self.status = "converged"
    return self


class HeuristicEF21Parameters(EF21Parameters):
  """Explicitly labelled, positive coefficients below the admissibility bound."""

  def __post_init__(self):
    checked = EF21Parameters(L=self.L, sigma=self.sigma, q=self.q, theta=self.theta)
    object.__setattr__(self, 'sigma', checked.sigma)
    object.__setattr__(self, 'theta', checked.theta)
    if self.a is None or not math.isfinite(self.a) or self.a <= 0:
      raise ValueError('The heuristic coefficient must be finite and positive')
    if self.a ** 2 >= self.sigma / 3 + self.m / 2:
      raise ValueError('This heuristic class requires a coefficient strictly below the threshold')
    object.__setattr__(self, 'a', float(self.a))

  def to_dict(self):
    return dict(super().to_dict(), heuristic=True, admissible=False)


class EF21MemoryAblation(EF21Newton):
  """Keep the original solve and compressor, changing only the next scale.

  The base transition uses the current t for its solve and updates Z at
  the new iterate. Its newly computed t is used only for records and the
  following solve, so replacing it after that transition isolates the
  instantaneous rule without copying or changing the tracker algorithm.
  The instantaneous variant does not claim the EF21 memory theorem.
  """

  def __init__(self, loss, parameters, compressor=None, *, memory_mode='memory', diagnostics=True,
               residual_shift_ablation=False):
    if memory_mode not in ('memory', 'instantaneous'):
      raise ValueError("memory_mode must be 'memory' or 'instantaneous'")
    if parameters.projection_free and memory_mode != 'memory' and not residual_shift_ablation:
      raise ValueError("Projection-free EF21 requires the scalar memory update")
    super().__init__(loss, parameters, compressor)
    self.memory_mode = memory_mode
    self.diagnostics = diagnostics

  def initialize(self, x0):
    self.memory_active_updates = self.memory_active_steps = 0
    return super().initialize(x0)

  def _record(self, **transition):
    if self.diagnostics:
      record = super()._record(**transition)
    else:
      record = dict(iteration=self.iteration, value=self.value,
                    gradient_norm=float(np.linalg.norm(self.gradient)), t=self.t,
                    tracking_error=None, tracking_bound=self.parameters.m / self.parameters.a * self.t,
                    hessian_evaluations=self.hessian_evaluations,
                    compression_calls=self.compression_calls,
                    seconds=time.perf_counter() - self.started, **transition)
    instantaneous_t = math.sqrt(record['gradient_norm'])
    record.update(memory_mode=self.memory_mode, instantaneous_t=instantaneous_t,
                  memory_active=self.t > instantaneous_t,
                  memory_active_updates=self.memory_active_updates,
                  memory_active_steps=self.memory_active_steps)
    return record

  def step(self):
    old_t = self.t
    used_memory = old_t > math.sqrt(float(np.linalg.norm(self.gradient)))
    record = super().step()
    instantaneous_t = math.sqrt(record['gradient_norm'])
    candidate = self.parameters.theta * old_t
    if self.memory_mode == 'instantaneous':
      self.t = instantaneous_t
    self.memory_active_steps += int(used_memory)
    self.memory_active_updates += int(self.t > instantaneous_t)
    record.update(t=self.t, tracking_bound=self.parameters.m / self.parameters.a * self.t,
                  memory_active=self.t > instantaneous_t, memory_candidate=candidate,
                  memory_active_updates=self.memory_active_updates,
                  memory_active_steps=self.memory_active_steps)
    return record
