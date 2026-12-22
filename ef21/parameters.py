"""Published iteration budgets, Hessian bounds and Top-K parameters."""

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext


def logistic(n, dim, l2, budget, L, L_primary, reference, floor):
  return dict(experiment="logistic", n=n, dim=dim, l2=l2, budget=budget,
              L=L, L_primary=L_primary, reference=reference, floor=floor)


def logsumexp(rho, budget, L, reference):
  return dict(experiment="logsumexp", n=500, dim=200, l2=0., rho=rho, budget=budget,
              L=L, L_primary=L, reference=reference, floor=0.)


# The matrix-free comparison uses a separate Hessian bound. The reference
# objective and its uncertainty are used only to report the objective gap.
CASES = {
  "w8a": logistic(49749, 300, 1e-10, 200, 5.025029917042514, 2.7172711630242077,
                  0.11081173195447823, 9.014614730732797e-9),
  "mushrooms": logistic(8124, 112, 1e-10, 200, 9.260129588735326, 4.5616531333689325,
                        1.8705918032497872e-7, 2.4193142276099734e-14),
  "ad": logistic(3279, 1558, 1e-3, 500, 5.9542850731989345, 1.9183076786951776,
                 0.13525642173125407, 2.1763897082002318e-17),
  "lse0.5": logsumexp(.5, 5000, 5800.823613911623, 4.947045454619506),
  "lse0.25": logsumexp(.25, 4000, 23203.294455646494, 3.917697151701559),
  "lse0.05": logsumexp(.05, 4000, 580082.3613911622, 3.5676479024770753),
}

LOGISTIC = ("w8a", "mushrooms", "ad")
RATES = (0.1, 10, 50, 100)
# In the 0.1% MPI runs, beta comes from the 1% column of Table 3.
BETA = {
  "w8a": {0.1: 0.9, 1: 0.9, 10: 0.7, 50: 0.8, 100: 0.1},
  "mushrooms": {0.1: 0.9, 1: 0.9, 10: 0.6, 50: 0.8, 100: 0.1},
  "ad": {0.1: 0.9, 1: 0.4, 10: 0.8, 50: 0.9, 100: 0.1},
  "lse0.5": {0.1: 0.6, 10: 0.9, 50: 0.9, 100: 0.1},
  "lse0.25": {0.1: 0.6, 10: 0.9, 50: 0.9, 100: 0.1},
  "lse0.05": {0.1: 0.9, 10: 0.9, 50: 0.9, 100: 0.1},
}

# Relative gradient targets for accuracy-based comparisons.
TARGETS = {"solvers": 1e-4, "timing": 1e-4, "communication": 1e-4,
           "pacgr": 1e-8, "coefficient": 1e-3}

BOTH = ("EF21", "EF21-PF")
SOLVERS = (
  *BOTH,
  "Global Newton",
  "Cubic Newton",
  "Newton-Armijo",
  "GD",
  "Nesterov",
  "GD-Armijo",
  "Nesterov-Armijo",
)
MATCHED = {
  "exact-m": "Exact",
  "proj-m": "EF21 (aP)",
  "high-m": "EF21-PF (aP)",
  "pf-m": "EF21-PF (aF)",
}


@dataclass(frozen=True)
class Experiment:
  study: str
  case: str
  rate: float | Decimal | None = None
  workers: int = 0
  norm: float | None = None
  max_iter: int | None = None

  @property
  def rate_label(self):
    return str(self.rate).removesuffix(".0")

  @property
  def iterations(self):
    if self.max_iter is not None:
      return self.max_iter
    if self.study == "solvers":
      return 5_000_000
    if self.study == "timing":
      return 10_000_000 if self.rate == 0.1 else 100_000_000
    return CASES[self.case]["budget"]

  @property
  def target(self):
    return TARGETS.get(self.study) if self.norm is None else self.norm

  @property
  def key(self):
    suffix = f"_{self.rate_label}pct" if self.rate is not None else ""
    if self.workers:
      suffix += f"_{self.workers}w"
    if self.max_iter is not None:
      suffix += f"_{self.max_iter}it"
    return f"{self.study}_{self.case}{suffix}"

  @property
  def command(self):
    args = ["python3", "run.py", self.study, "--case", self.case]
    if self.rate is not None:
      args.extend(["--rate", self.rate_label])
    if self.workers:
      args.extend(["--workers", str(self.workers)])
    if self.norm is not None:
      args.extend(["--norm", str(self.norm)])
    if self.max_iter is not None:
      args.extend(["--max-iter", str(self.max_iter)])
    return " ".join(args)

  @property
  def methods(self):
    if self.study == "solvers":
      return SOLVERS
    if self.study == "heterogeneous":
      return ("Uniform", "Heterogeneous")
    if self.study == "pacgr":
      return (*BOTH, "PACGR-Newton", "Exact Newton")
    if self.study == "coefficient":
      return tuple(MATCHED.values())
    return BOTH

  @property
  def mpi(self):
    return self.study in ("communication", "heterogeneous", "pacgr")

  @property
  def repeats(self):
    return 3 if self.workers else 1


def configurations():
  yield Experiment("memory", "cubic")
  for rate in (0.1, 10):
    yield Experiment("alpha", "mushrooms", rate)
  yield Experiment("theta", "mushrooms", 10)
  for case in CASES:
    yield Experiment("solvers", case)
  for study in ("compression", "timing"):
    for case in CASES:
      for rate in RATES:
        yield Experiment(study, case, rate)
  for case in LOGISTIC:
    for rate in (0.1, 1, 10, 50, 100):
      yield Experiment("communication", case, rate, 8)
  for n in (2, 4, 8, 16, 32, 64):
    yield Experiment("heterogeneous", "mushrooms", workers=n)
  for rate in (10, 50, 100):
    yield Experiment("pacgr", "ad", rate, 8)
  yield Experiment("coefficient", "mushrooms", 10, 4)


def top_k_size(dim, rate):
  """Round the requested percentage of the full Hessian up to an integer."""
  percent = Decimal(str(rate))
  size = dim**2
  with localcontext() as ctx:
    ctx.prec = len(percent.as_tuple().digits) + len(str(size))
    ctx.rounding = ROUND_CEILING
    return math.ceil(percent * size / 100)


def parameters(experiment, pf, *, beta=None, ratio=1.01, role=None):
  from ef21.solvers.system import EF21Parameters, HeuristicEF21Parameters

  meta = CASES[experiment.case]
  L = meta["L"]
  if experiment.study == "solvers" and experiment.rate in (None, 100):
    L = meta["L_primary"]
    ratio = 1.01 if pf else 1.05
  rate = 1 if experiment.study == "heterogeneous" else experiment.rate or 100
  size = meta["dim"] ** 2
  keep = top_k_size(meta["dim"], rate)
  q = 0.0 if experiment.study == "pacgr" else math.sqrt(1 - keep / size)
  if beta is None:
    col = 1 if experiment.mpi and rate == 0.1 else rate
    # Use the reference memory factor when there is no tuned value in Table 3.
    beta = 0.1 if pf or experiment.study == "pacgr" else BETA[experiment.case].get(col, 1 / 3)
  theta = q + beta * (1 - q)
  m = q * L / (theta - q)
  S = L / 6 + (0 if pf else m / 2)
  a = ratio * math.sqrt(S)
  if role in ("opt", "double"):
    # Keep a fixed across the three beta values in Figure 2.
    base = EF21Parameters(L=L, q=q, theta=q + (1 - q) / 3, projection_free=pf)
    a = base.a * (2 if role == "double" else 1)
  cls = HeuristicEF21Parameters if a * a <= S else EF21Parameters
  return cls(L=L, q=q, theta=theta, a=a, projection_free=pf), keep
