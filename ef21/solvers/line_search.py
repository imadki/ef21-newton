import copy
import math

import numpy as np


class LineSearch():
  """Shared step size and iteration count for line searches."""

  def __init__(self, lr0=1.0, count_first_it=False, count_last_it=True, it_max=50, tolerance=0):
    self.lr0 = lr0
    self.lr = lr0
    self.count_first_it = count_first_it
    self.count_last_it = count_last_it
    self.it = 0
    self.it_max = it_max
    self.tolerance = tolerance

  @property
  def it_per_call(self):
    return self.count_first_it + self.count_last_it

  def reset(self, optimizer):
    self.lr = self.lr0
    self.it = 0
    self.optimizer = optimizer
    self.loss = optimizer.loss
    self.use_prox = optimizer.use_prox


class Armijo(LineSearch):
  """Armijo backtracking."""

  def __init__(self, armijo_const=0.5, start_with_prev_lr=True, increase_lr=True, backtracking=0.5, *args, **kwargs):
    super(Armijo, self).__init__(*args, **kwargs)
    self.armijo_const = armijo_const
    self.start_with_prev_lr = start_with_prev_lr
    self.increase_lr = increase_lr
    self.backtracking = backtracking
    self.x_prev = None
    self.val_prev = None

  def condition(self, gradient, x, x_new):
    value_new = self.loss.value(x_new)
    self.val_prev = value_new
    descent = self.armijo_const * self.loss.inner_prod(gradient, x - x_new)
    return value_new <= self.current_value - descent + self.tolerance

  def __call__(self, x=None, x_new=None, gradient=None, direction=None):
    if gradient is None:
      gradient = self.optimizer.grad
    if x is None:
      x = self.optimizer.x
    if direction is None:
      direction = (x_new - x) / self.lr
    if self.start_with_prev_lr:
      self.lr = self.lr / self.backtracking if self.increase_lr else self.lr
    else:
      self.lr = self.lr0
    if x_new is None:
      x_new = x + self.lr * direction
    if self.loss.is_equal(x, self.x_prev):
      self.current_value = self.val_prev
    else:
      self.current_value = self.loss.value(x)

    armijo_condition_met = self.condition(gradient, x, x_new)
    it_extra = 0
    it_max = min(self.it_max, self.optimizer.ls_it_max - self.it)
    while not armijo_condition_met and it_extra < it_max:
      self.lr *= self.backtracking
      x_new = x + self.lr * direction
      armijo_condition_met = self.condition(gradient, x, x_new)
      it_extra += 1

    self.x_prev = copy.deepcopy(x_new)
    self.it += self.it_per_call + it_extra
    return x_new


class NestArmijo(LineSearch):
  """Nesterov line search, equation (4.9) in his 2007 paper."""

  def __init__(self, mu=0, start_with_prev_lr=True, backtracking=0.5, start_with_small_momentum=True, *args, **kwargs):
    super(NestArmijo, self).__init__(count_first_it=True, *args, **kwargs)
    self.mu = mu
    self.start_with_prev_lr = start_with_prev_lr
    self.backtracking = backtracking
    self.start_with_small_momentum = start_with_small_momentum
    self.global_calls = 0

  def condition(self, y, x_new):
    grad_new = self.loss.gradient(x_new)
    return self.loss.inner_prod(grad_new, y - x_new) >= self.lr * self.loss.norm(grad_new)**2 - self.tolerance

  def __call__(self, x, v, A):
    self.global_calls += 1
    self.lr = self.lr / self.backtracking if self.start_with_prev_lr else self.lr0
    # Find $a$ from quadratic equation a^2/(A+a) = 2*lr*(1 + mu*A)
    discriminant = (self.lr * (1+self.mu*A)) ** 2 + A * self.lr * (1 + self.mu*A)
    a = self.lr * (1+self.mu*A) + np.sqrt(discriminant)
    if self.start_with_small_momentum:
      a_small = self.lr + np.sqrt(self.lr**2 + A * self.lr)
      a = min(a, a_small)
    y = (A*x + a*v) / (A+a)
    gradient = self.loss.gradient(y)
    x_new = y - self.lr * gradient
    nest_condition_met = self.condition(y, x_new)

    it_extra = 0
    it_max = min(2 * self.it_max, self.optimizer.ls_it_max - self.it)
    while not nest_condition_met and it_extra < it_max:
      self.lr *= self.backtracking
      discriminant = (self.lr * (1+self.mu*A)) ** 2 + A * self.lr * (1+self.mu*A)
      a = self.lr * (1+self.mu*A) + np.sqrt(discriminant)
      if self.start_with_small_momentum:
        a_small = self.lr + np.sqrt(self.lr**2 + A * self.lr)
        a = min(a, a_small)
      y = A / (A+a) * x + a / (A+a) *v
      gradient = self.loss.gradient(y)
      x_new = y - self.lr * gradient
      nest_condition_met = self.condition(y, x_new)
      it_extra += 2
      if self.lr * self.backtracking == 0:
        break

    self.it += self.it_per_call + it_extra
    return x_new, a

  def reset(self, *args, **kwargs):
    super(NestArmijo, self).reset(*args, **kwargs)
    self.global_calls = 0


class ArmijoSearchFailure(RuntimeError):
  """No acceptable trial was found within the available search budget."""


class StrictArmijo(Armijo):
  """Preserve upstream trial selection and return only an accepted trial.

  The caller assigns its next iterate only after this method returns. Raising
  therefore leaves its current iterate unchanged. Every condition evaluation
  is performed by the upstream implementation; no extra evaluations are added.
  """

  def condition(self, gradient, x, x_new):
    accepted = super().condition(gradient, x, x_new)
    self.last_condition_satisfied = bool(accepted) and (
      math.isfinite(float(self.current_value))
      and math.isfinite(float(self.val_prev))
    )
    return self.last_condition_satisfied

  def __call__(self, *args, **kwargs):
    self.last_condition_satisfied = False
    candidate = super().__call__(*args, **kwargs)
    if not self.last_condition_satisfied:
      self.x_prev = None
      self.val_prev = None
      raise ArmijoSearchFailure(
        f"Armijo condition unsatisfied after {self.it} search steps; "
        "the current iterate was preserved"
      )
    return candidate
