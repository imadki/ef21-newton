"""Uncompressed EF21 using exact-formula logistic Hessian-vector products.

The logistic Hessian is represented by ``A.T @ (w * (A @ v)) / n + l2*v``.
Neither the Hessian nor its identity tracker is assembled. The linear solve
is iterative and is validated by its true residual; this is not a formal
certificate of floating-point execution. Parameters and full EF21 steps are
the same as in the convex, uncompressed specialization.
"""

import math
import time

import numpy as np
from scipy.sparse.linalg import LinearOperator, aslinearoperator, cg
from scipy.special import expit


class LogisticHessianOperator(LinearOperator):
  """Full-data Hessian action with O(n+d) workspace per multiplication.

  ``weights`` contains the unnormalized probabilities ``p*(1-p)``. The
  matrix A is shared and must be treated as immutable by callers. The
  weights are copied, so later preparation at another point cannot alter
  an operator which is still in use by an iterative solver.
  """

  def __init__(self, A, weights, l2=0.0):
    self.A = np.asarray(A, dtype=np.float64)
    if self.A.ndim != 2 or not all(self.A.shape):
      raise ValueError("Expected a nonempty data matrix")
    self.n, self.dim = self.A.shape
    self.weights = np.array(weights, dtype=np.float64, copy=True)
    if (self.weights.shape != (self.n,) or
        not np.all(np.isfinite(self.weights)) or np.any(self.weights < 0)):
      raise ValueError("Expected one finite nonnegative curvature weight per observation")
    self.l2 = float(l2)
    if not math.isfinite(self.l2) or self.l2 < 0:
      raise ValueError("Expected finite nonnegative regularization")
    self.matvec_calls = 0
    self.matvec_cpu_seconds = 0.0
    super().__init__(dtype=np.dtype(np.float64), shape=(self.dim, self.dim))

  def _matvec(self, vector):
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    if vector.shape != (self.dim,) or not np.all(np.isfinite(vector)):
      raise ValueError("Expected a finite vector matching the Hessian dimension")
    start = time.process_time()
    product = self.A @ vector
    product *= self.weights
    result = (self.A.T @ product) / self.n + self.l2 * vector
    self.matvec_calls += 1
    self.matvec_cpu_seconds += time.process_time() - start
    return result

  def _rmatvec(self, vector):
    return self._matvec(vector)

  def shifted(self, shift):
    return ShiftedHessianOperator(self, shift)


class ShiftedHessianOperator(LinearOperator):
  """H+shift*I without an identity matrix allocation.

  Public data attributes allow a native solver adapter to implement the
  same operator directly. ``regularization`` includes both ridge and
  Newton regularization; ``weights`` remains unnormalized.
  """

  def __init__(self, base, shift):
    self.base = base
    self.shift = float(shift)
    if not math.isfinite(self.shift) or self.shift <= 0:
      raise ValueError("Expected a finite positive Newton shift")
    self.A = base.A
    self.weights = base.weights
    self.n, self.dim = base.n, base.dim
    self.regularization = base.l2 + self.shift
    super().__init__(dtype=np.dtype(np.float64), shape=base.shape)

  def _matvec(self, vector):
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    return self.base.matvec(vector) + self.shift * vector

  def _rmatvec(self, vector):
    return self._matvec(vector)


class MatrixFreeLogisticOracle:
  """Stable logistic values/gradients and implicit full Hessians.

  The only persistent data-sized array is A itself; there is no weighted
  n-by-d buffer. Labels must already use the binary {0,1} convention.
  """

  def __init__(self, A, labels, l2=1e-10):
    self.A = np.asarray(A, dtype=np.float64)
    if self.A.ndim != 2 or not all(self.A.shape):
      raise ValueError("Expected a nonempty data matrix")
    self.n, self.dim = self.A.shape
    self.labels = np.array(labels, dtype=np.float64, copy=True)
    if self.labels.shape != (self.n,) or not np.all(np.isin(self.labels, (0, 1))):
      raise ValueError("Expected one binary label per observation")
    self.l2 = float(l2)
    if not math.isfinite(self.l2) or self.l2 < 0 or not np.all(np.isfinite(self.A)):
      raise ValueError("Expected finite data and finite nonnegative regularization")
    self._x, self._Ax = None, None
    self.operator_preparations = 0
    self.operator_preparation_cpu_seconds = 0.0

  def product(self, x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (self.dim,) or not np.all(np.isfinite(x)):
      raise ValueError("Expected a finite parameter vector of the data dimension")
    if self._x is None or not np.array_equal(self._x, x):
      self._Ax = self.A @ x
      self._x = x.copy()
    return self._Ax

  def value(self, x):
    margin = (2 * self.labels - 1) * self.product(x)
    return float(np.mean(np.logaddexp(0, -margin)) + self.l2 / 2 * (x @ x))

  def gradient(self, x):
    return self.A.T @ (expit(self.product(x)) - self.labels) / self.n + self.l2 * x

  def hessian_operator(self, x):
    start = time.process_time()
    probabilities = expit(self.product(x))
    result = LogisticHessianOperator(self.A, probabilities * (1 - probabilities), self.l2)
    self.operator_preparations += 1
    self.operator_preparation_cpu_seconds += time.process_time() - start
    return result


class MatrixFreeEF21Newton:
  """The q=0 EF21 iteration with a validated implicit linear solve.

  A custom solve callback receives ``(operator, rhs, rtol, max_iterations)``.
  It returns a vector, ``(vector, integer_info)`` with zero meaning success,
  or ``(vector, {"converged": True, "iterations": integer})``. The true
  relative residual is checked independently for every returned vector.
  A generic loss may supply any square ``hessian_operator(x)``; convexity
  is an explicit caller contract, as in the dense specialization.
  ``memory_mode='instantaneous'`` replaces only the scalar memory update
  by sqrt(||gradient||); it is an ablation, not a claim of the EF21 theorem.
  """

  def __init__(self, loss, parameters, rtol=1e-14, max_iterations=10000,
               solve_callback=None, *, memory_mode="memory"):
    if parameters.q != 0:
      raise ValueError("Matrix-free EF21 requires q=0 and a convex objective")
    if not math.isfinite(rtol) or not 0 < rtol < 1:
      raise ValueError("Expected a relative tolerance in (0,1)")
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
      raise ValueError("Expected a positive CG iteration limit")
    if memory_mode not in ("memory", "instantaneous"):
      raise ValueError("memory_mode must be 'memory' or 'instantaneous'")
    self.loss, self.parameters = loss, parameters
    self.rtol, self.max_iterations = float(rtol), int(max_iterations)
    self.solve_callback = solve_callback
    self.memory_mode = memory_mode

  @staticmethod
  def _norm(vector):
    value = float(np.linalg.norm(vector))
    if not math.isfinite(value):
      raise FloatingPointError("Non-finite gradient norm")
    return value

  def _prepare(self, x):
    start = time.process_time()
    operator = aslinearoperator(self.loss.hessian_operator(x))
    if operator.shape != (x.size, x.size):
      raise ValueError("Oracle operator dimensions do not match the iterate")
    elapsed = time.process_time() - start
    self.operator_preparation_cpu_seconds += elapsed
    return operator

  def initialize(self, x0):
    self.x = np.array(x0, dtype=float, copy=True)
    if self.x.ndim != 1 or self.x.size == 0 or not np.all(np.isfinite(self.x)):
      raise ValueError("x0 must be a nonempty finite vector")
    self.gradient = np.asarray(self.loss.gradient(self.x), dtype=float)
    if self.gradient.shape != self.x.shape or not np.all(np.isfinite(self.gradient)):
      raise ValueError("Expected a finite gradient matching x0")
    self.t = math.sqrt(self._norm(self.gradient))
    self.value = float(self.loss.value(self.x))
    if not math.isfinite(self.value):
      raise FloatingPointError("Non-finite initial objective")
    self.iteration = 0
    self.operator_preparation_cpu_seconds = 0.0
    self.solve_cpu_seconds = 0.0
    self.hvp_cpu_seconds = 0.0
    self.hvp_evaluations = 0
    self.linear_iterations = 0
    self.maximum_true_relative_residual = 0.0
    self.memory_active_updates = 0
    self.memory_active_steps = 0
    # These count actual dense Hessian and compressor invocations.
    self.hessian_evaluations = 0
    self.compression_calls = 0
    self.operator = self._prepare(self.x)
    self.operator_preparations = 1
    self.started = time.perf_counter()
    self.history = [self._record()]
    return self

  def _record(self, **transition):
    instantaneous_t = math.sqrt(self._norm(self.gradient))
    return dict(iteration=self.iteration, value=self.value,
                gradient_norm=self._norm(self.gradient), t=self.t,
                memory_mode=self.memory_mode, instantaneous_t=instantaneous_t,
                memory_active=self.t > instantaneous_t,
                memory_active_updates=self.memory_active_updates,
                memory_active_steps=self.memory_active_steps,
                tracking_error=0.0, tracking_bound=0.0,
                hessian_evaluations=self.hessian_evaluations,
                compression_calls=self.compression_calls,
                operator_preparations=self.operator_preparations,
                hvp_evaluations=self.hvp_evaluations,
                linear_iterations=self.linear_iterations,
                operator_preparation_cpu_seconds=self.operator_preparation_cpu_seconds,
                solve_cpu_seconds=self.solve_cpu_seconds,
                hvp_cpu_seconds=self.hvp_cpu_seconds,
                seconds=time.perf_counter() - self.started, **transition)

  def _shifted_operator(self, shift):
    if hasattr(self.operator, "shifted"):
      return self.operator.shifted(shift)
    return LinearOperator(self.operator.shape, dtype=np.dtype(float),
                          matvec=lambda v: self.operator.matvec(v) + shift * v,
                          rmatvec=lambda v: self.operator.rmatvec(v) + shift * v)

  def _solve(self, shifted, rhs):
    count = 0
    if self.solve_callback is None:
      def counted(_):
        nonlocal count
        count += 1
      result, info = cg(shifted, rhs, x0=np.zeros_like(rhs), rtol=self.rtol,
                        atol=0.0, maxiter=self.max_iterations, callback=counted)
    else:
      answer = self.solve_callback(shifted, rhs, self.rtol, self.max_iterations)
      if isinstance(answer, tuple):
        if len(answer) != 2:
          raise ValueError("Expected a vector or a (vector, solver-info) pair")
        result, info = answer
      else:
        result, info = answer, 0
      count = None
    if isinstance(info, dict):
      if not info.get("converged", False):
        raise ArithmeticError("Iterative solver did not converge")
      count = info.get("iterations")
    elif info != 0:
      raise ArithmeticError(f"CG did not converge: info={info}")
    result = np.asarray(result, dtype=float)
    if result.shape != rhs.shape or not np.all(np.isfinite(result)):
      raise FloatingPointError("Linear solver returned an invalid step")
    relative = self._norm(shifted.matvec(result) - rhs) / self._norm(rhs)
    limit = max(10 * self.rtol, 256 * np.finfo(float).eps)
    if not math.isfinite(relative) or relative > limit:
      raise ArithmeticError(f"True relative residual {relative:g} exceeds {limit:g}")
    return result, relative, count

  def step(self):
    if self._norm(self.gradient) == 0:
      raise StopIteration("Zero gradient: stop before the next linear solve")
    p = self.parameters
    shift = p.a * self.t
    if not math.isfinite(shift) or shift <= 0:
      raise FloatingPointError("Expected a finite positive Newton shift")
    old_operator = self.operator
    before_calls = getattr(old_operator, "matvec_calls", 0)
    before_cpu = getattr(old_operator, "matvec_cpu_seconds", 0.0)
    shifted = self._shifted_operator(shift)
    start = time.process_time()
    step, residual, linear_iterations = self._solve(shifted, -self.gradient)
    solve_cpu = time.process_time() - start
    x_new = self.x + step
    g_new = np.asarray(self.loss.gradient(x_new), dtype=float)
    if (g_new.shape != self.x.shape or not np.all(np.isfinite(g_new)) or
        not np.all(np.isfinite(x_new))):
      raise FloatingPointError("Non-finite or invalid EF21 iterate")
    u_new = self._norm(g_new)
    instantaneous_t = math.sqrt(u_new)
    memory_candidate = p.theta * self.t
    t_new = (max(instantaneous_t, memory_candidate)
             if self.memory_mode == "memory" else instantaneous_t)
    value_new = float(self.loss.value(x_new))
    if not math.isfinite(value_new):
      raise FloatingPointError("Non-finite objective")
    new_operator = self._prepare(x_new)
    old_t, decrease = self.t, self.value - value_new
    self.memory_active_steps += int(old_t > math.sqrt(self._norm(self.gradient)))
    self.memory_active_updates += int(t_new > instantaneous_t)
    self.x, self.gradient, self.t, self.value = x_new, g_new, t_new, value_new
    self.operator = new_operator
    self.iteration += 1
    self.operator_preparations += 1
    self.solve_cpu_seconds += solve_cpu
    self.hvp_evaluations += getattr(old_operator, "matvec_calls", before_calls) - before_calls
    self.hvp_cpu_seconds += getattr(old_operator, "matvec_cpu_seconds", before_cpu) - before_cpu
    if linear_iterations is not None:
      self.linear_iterations += int(linear_iterations)
    self.maximum_true_relative_residual = max(self.maximum_true_relative_residual, residual)
    radius = self._norm(step)
    record = self._record(shift_used=shift, step_norm=radius, step_bound=old_t / p.a,
                          objective_decrease=decrease,
                          minimum_descent=p.c * p.a * old_t * radius ** 2,
                          endpoint_gradient_bound=p.b * p.a * old_t * radius,
                          compression_residual=0.0, true_relative_residual=residual,
                          memory_candidate=memory_candidate,
                          cg_iterations=linear_iterations,
                          solve_step_cpu_seconds=solve_cpu)
    self.history.append(record)
    return record

  def run(self, x0, iterations=200, gradient_tolerance=0.0):
    if iterations < 0 or gradient_tolerance < 0:
      raise ValueError("Iteration count and gradient tolerance must be nonnegative")
    self.initialize(x0)
    self.status = "iteration_limit"
    for _ in range(iterations):
      if self._norm(self.gradient) <= gradient_tolerance:
        self.status = "converged"
        break
      self.step()
    if self._norm(self.gradient) <= gradient_tolerance:
      self.status = "converged"
    return self


UncompressedMatrixFreeEF21Newton = MatrixFreeEF21Newton
