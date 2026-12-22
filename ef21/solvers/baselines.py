"""Deterministic first- and second-order methods adapted from OptMethods."""

import copy

import numpy as np
import numpy.linalg as la

from ef21.solvers.line_search import NestArmijo


class Optimizer:
  def __init__(self, loss, line_search=None):
    self.loss = loss
    self.line_search = line_search
    self.ls_it_max = np.inf
    self.use_prox = False

  def init_run(self, x0):
    self.x = x0.copy()
    self.it = 0
    if self.line_search is not None:
      self.line_search.reset(self)


class Gd(Optimizer):
  """Gradient descent with constant learning rate or a line search procedure."""
  def __init__(self, lr=None, *args, **kwargs):
    super(Gd, self).__init__(*args, **kwargs)
    self.lr = lr

  def step(self):
    self.grad = self.loss.gradient(self.x)
    if self.line_search is None:
      self.x -= self.lr * self.grad

    else:
      self.x = self.line_search(x=self.x, direction=-self.grad)

  def init_run(self, *args, **kwargs):
    super(Gd, self).init_run(*args, **kwargs)
    if self.lr is None:
      self.lr = 1 / self.loss.smoothness


class RestNest(Optimizer):
  """Accelerated gradient descent with constant learning rate."""
  def __init__(self, lr=None, it_before_first_rest=10, func_condition=False, doubling=False, *args, **kwargs):
    super(RestNest, self).__init__(*args, **kwargs)
    self.lr = lr
    self.it_before_first_rest = it_before_first_rest
    self.func_condition = func_condition
    self.doubling = doubling

  def step(self):
    self.x_old = copy.deepcopy(self.x)
    self.grad = self.loss.gradient(self.x_nest)
    self.x = self.x_nest - self.lr*self.grad

    if self.restart_condition():
      self.n_restarts += 1
      self.alpha = 1.
      self.it_without_rest = 0
      self.potential_old = np.inf
    else:
      self.it_without_rest += 1
    alpha_new = 0.5 * (1 + np.sqrt(1 + 4*self.alpha**2))
    self.momentum = (self.alpha - 1) / alpha_new
    self.alpha = alpha_new
    self.x_nest = self.x + self.momentum*(self.x-self.x_old)

  def restart_condition(self):
    if self.it_without_rest < self.it_before_first_rest:
      return False
    if self.doubling:
      if self.it_without_rest >= self.it_until_rest:
        self.it_until_rest *= 2
        return True
      return False
    if self.func_condition:
      potential = self.loss.value(self.x)
      restart = potential > self.potential_old
      self.potential_old = potential
      return restart
    direction_is_bad = self.loss.inner_prod(self.x - self.x_old, self.grad) > 0
    return direction_is_bad

  def init_run(self, *args, **kwargs):
    super(RestNest, self).init_run(*args, **kwargs)
    if self.lr is None:
      self.lr = 1 / self.loss.smoothness
    self.x_nest = self.x
    self.alpha = 1.
    self.it_without_rest = 0
    self.potential_old = np.inf
    self.n_restarts = 0
    if self.doubling:
      self.it_until_rest = self.it_before_first_rest


class NestLine(Optimizer):
  """Accelerated gradient descent with line search proposed by Nesterov."""
  def __init__(self, line_search=None, lr=None, mu=0, start_with_small_momentum=True, *args, **kwargs):
    if mu < 0:
      raise ValueError("Invalid mu: {}".format(mu))
    if line_search is None:
      line_search = NestArmijo(mu=mu, start_with_small_momentum=start_with_small_momentum)
    super(NestLine, self).__init__(line_search=line_search, *args, **kwargs)
    self.lr = lr
    self.mu = mu
    self.start_with_small_momentum = start_with_small_momentum

  def step(self):
    self.x, a = self.line_search(self.x, self.v, self.A)
    self.A += a
    self.grad = self.loss.gradient(self.x)
    self.v -= a * self.grad

  def init_run(self, *args, **kwargs):
    super(NestLine, self).init_run(*args, **kwargs)
    self.v = copy.deepcopy(self.x)
    self.A = 0


class Newton(Optimizer):
  """Newton algorithm for convex minimization."""
  def __init__(self, lr=1, *args, **kwargs):
    super(Newton, self).__init__(*args, **kwargs)
    self.lr = lr

  def step(self):
    self.grad = self.loss.gradient(self.x)
    self.hess = self.loss.hessian(self.x)
    inv_hess_grad_prod = np.linalg.solve(self.hess, self.grad)
    if self.line_search is None:
      self.x -= self.lr * inv_hess_grad_prod
    else:
      self.x = self.line_search(x=self.x, direction=-inv_hess_grad_prod)


def ls_cubic_solver(x, g, H, M, it_max=100, epsilon=1e-8, loss=None):
  """Solve min_z <g, z-x> + 1/2<z-x, H(z-x)> + M/3 ||z-x||^3"""
  solver_it = 1
  newton_step = -np.linalg.solve(H, g)
  if M == 0:
    return x + newton_step, solver_it
  def cauchy_point(g, H, M):
    if la.norm(g) == 0 or M == 0:
      return 0 * g
    g_dir = g / la.norm(g)
    H_g_g = H @ g_dir @ g_dir
    R = -H_g_g / (2*M) + np.sqrt((H_g_g/M)**2/4 + la.norm(g)/M)
    return -R * g_dir

  def conv_criterion(s, r):
    """The convergence criterion is increasing and concave in r."""
    s_norm = la.norm(s)
    return 1/s_norm - 1/r

  # Solution s satisfies ||s|| >= Cauchy_radius
  r_min = la.norm(cauchy_point(g, H, M))

  if loss is not None:
    x_new = x + newton_step
    if loss.value(x) > loss.value(x_new):
      return x_new, solver_it

  r_max = la.norm(newton_step)
  if r_max - r_min < epsilon:
    return x + newton_step, solver_it
  id_matrix = np.eye(len(g))
  for _ in range(it_max):
    r_try = (r_min + r_max) / 2
    lam = r_try * M
    s_lam = -np.linalg.solve(H + lam*id_matrix, g)
    solver_it += 1
    crit = conv_criterion(s_lam, r_try)
    if np.abs(crit) < epsilon:
      return x + s_lam, solver_it
    if crit < 0:
      r_min = r_try
    else:
      r_max = r_try
    if r_max - r_min < epsilon:
      break
  return x + s_lam, solver_it


class Cubic(Optimizer):
  """Newton method with cubic regularization for global convergence."""
  def __init__(self, reg_coef=None, solver_it_max=100, solver_eps=1e-8, cubic_solver=None, *args, **kwargs):
    super(Cubic, self).__init__(*args, **kwargs)
    self.reg_coef = reg_coef
    self.cubic_solver = cubic_solver
    self.solver_it = 0
    self.solver_it_max = solver_it_max
    self.solver_eps = solver_eps
    if reg_coef is None:
      self.reg_coef = self.loss.hessian_lipschitz
    if cubic_solver is None:
      self.cubic_solver = ls_cubic_solver

  def step(self):
    self.grad = self.loss.gradient(self.x)
    self.hess = self.loss.hessian(self.x)
    self.x, solver_it = self.cubic_solver(self.x, self.grad, self.hess, self.reg_coef/2, self.solver_it_max, self.solver_eps)
    self.solver_it += solver_it


class RegNewton(Optimizer):
  """Regularized Newton step with a fixed Hessian Lipschitz bound."""

  def __init__(self, loss, hess_lip):
    super().__init__(loss)
    self.H = hess_lip / 2

  def step(self):
    grad = self.loss.gradient(self.x)
    hess = self.loss.hessian(self.x)
    shift = (self.H * self.loss.norm(grad))**0.5
    self.x -= np.linalg.solve(hess + shift*np.eye(self.loss.dim), grad)
