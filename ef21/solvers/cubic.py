"""Piecewise cubic objective for the scalar memory experiment."""
import numpy as np
from scipy.interpolate import PPoly


class Objective:
  # The four rows are the affine directions of the ridge functions.
  c = np.sqrt(1.5)
  directions = np.array([[1, 2, 0], [1, -2, 0], [1, 0, c], [1, 0, -c]])
  L = 112 * np.mean(np.linalg.norm(directions, axis=1)**3)

  def __init__(self):
    # The outer intervals continue the constant tails.
    knots = np.array([-12, -23/2, -31/4, -4, -11/4, -2, -5/4, -5/8,
                      -3/8, 0, 13/16, 7/8, 15/16, 1])
    heights = np.array([0, 0, 187/20, 0, 0, 4, 0, 0, 2, 2, 6, 39/5, 4/5, 4/5])
    slopes = np.diff(heights) / np.diff(knots)
    self.h = PPoly(np.vstack((slopes, heights[:-1])), knots)
    self.g = self.h.antiderivative()
    self.g.c[-1] -= self.g(0.)
    self.F = self.g.antiderivative()
    self.F.c[-1] -= self.F(0.)

  def value(self, x):
    z = self.directions @ x
    values = self.F(z)
    # Evaluate the two cubic pieces meeting the minimizer about z=0.
    # Subtracting the integration constant there loses small positive gaps.
    central = (z >= -3/8) & (z <= 13/16)
    t = z[central]
    values[central] = t**2 + (64/13) * np.maximum(t, 0)**3 / 6
    return np.mean(values)

  def gradient(self, x):
    a, b, c, d = self.g(self.directions @ x)
    return np.array([a+b+c+d, 2*(a-b), self.c*(c-d)]) / 4

  def hessian(self, x):
    a, b, c, d = self.h(self.directions @ x)
    u, v = 2*(a-b), self.c*(c-d)
    return np.array([[a+b+c+d, u, v], [u, 4*(a+b), 0],
                     [v, 0, self.c**2*(c+d)]]) / 4
