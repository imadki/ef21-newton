import math
from time import perf_counter, process_time

import numpy as np

from ef21.parameters import BOTH, CASES, SOLVERS, parameters
from ef21.problems import inputs
from ef21.solvers.baselines import Cubic, Gd, NestLine, Newton, RegNewton, RestNest
from ef21.solvers.cubic import Objective
from ef21.solvers.line_search import ArmijoSearchFailure, StrictArmijo
from ef21.solvers.losses import LogisticRegression, LogSumExp
from ef21.solvers.matrix_free import MatrixFreeEF21Newton, MatrixFreeLogisticOracle
from ef21.solvers.oracles import make_local
from ef21.solvers.sparse import PaperLogSumExp
from ef21.solvers.spectral import SpectralEF21Newton
from ef21.solvers.system import HeuristicEF21Parameters, TopKCompressor, project_psd
from ef21.solvers.updates_compute import warm_update_kernels


def baseline(method, A, b, meta):
  if meta["experiment"] == "logistic":
    loss = LogisticRegression(np.asfortranarray(A), b, meta["l2"])
  else:
    loss = LogSumExp(A, b, meta["rho"])
  L = meta["L_primary"]
  build = {
    "Global Newton": lambda: RegNewton(loss=loss, hess_lip=L),
    "Cubic Newton": lambda: Cubic(loss=loss, reg_coef=L),
    "Newton-Armijo": lambda: Newton(loss=loss, line_search=StrictArmijo()),
    "GD": lambda: Gd(loss=loss),
    "Nesterov": lambda: RestNest(loss=loss, doubling=True),
    "GD-Armijo": lambda: Gd(loss=loss, line_search=StrictArmijo()),
    "Nesterov-Armijo": lambda: NestLine(loss=loss),
  }
  return build[method]()


def replay_tracking(opt, x0, trace):
  """Recover EF21 tracking errors after the timed run, using the same iterates."""
  replay = SpectralEF21Newton(
    opt.loss, opt.parameters, TopKCompressor(len(x0), opt.compressor.keep),
    memory_mode=opt.memory_mode, solve_mode="spectral",
  ).initialize(x0)
  for point in trace:
    if point["k"] != replay.iteration or point["base_shift"] != opt.parameters.a * replay.t:
      raise ArithmeticError("EF21 diagnostic replay diverged from the timed run")
    hessian = replay.H
    if replay.iteration < opt.iteration:
      # The step from k to k+1 factors the tracker at k.
      replay.step()
      solve = replay.last_spectral_solve
      model = (solve.eigenvectors * solve.clipped) @ solve.eigenvectors.T
      replay.history[:] = replay.history[-1:]
    else:
      model = project_psd(replay.Z)
    point["tracking"] = float(np.linalg.norm(model - hessian, "fro"))
  if not np.array_equal(replay.x, opt.x) or not np.array_equal(replay.Z, opt.Z):
    raise ArithmeticError("EF21 diagnostic replay changed the final iterate or tracker")


def pf_tracking_error(opt):
  p = opt.parameters
  error = (opt.Z + opt.Z.T) / 2 - opt.H
  error.flat[:: len(opt.x) + 1] += min(opt.tracking_residual, p.m / p.a * opt.t)
  return float(np.linalg.norm(error, "fro"))


def run(opt, x0, meta, budget, target, *, ablation=False, **fields):
  ef = isinstance(opt, (MatrixFreeEF21Newton, SpectralEF21Newton))
  if ablation:
    diagnostics_cpu = diagnostics_wall = 0.0
    start_cpu = process_time()
  if ef:
    opt.initialize(x0)
    p = opt.parameters
    fields.update(a=p.a, theta=p.theta, L=p.L, q=p.q)
  else:
    opt.init_run(x0)
  trace = []
  failure = False
  next_sample = 0
  for k in range(budget + 1):
    value = float(opt.value if ef else opt.loss.value(opt.x))
    norm = float(np.linalg.norm(opt.gradient if ef else opt.loss.gradient(opt.x)))
    if not math.isfinite(value) or not math.isfinite(norm):
      raise ArithmeticError(f"Non-finite objective or gradient at iteration {k}")
    if not k:
      initial = norm
      cpu0, wall0 = process_time(), perf_counter()
      if ablation:
        init_cpu = cpu0 - start_cpu
    relative = norm / initial if initial else 0.0
    hit = relative <= target if target else norm <= 1e-12
    gap = value - meta["reference"]
    if k >= next_sample or hit or k == budget:
      entry = dict(
        k=k, gap=gap, relative=relative, gradient=norm, cpu_s=process_time() - cpu0
      )
      if ablation:
        entry["cpu_s"] -= diagnostics_cpu
        entry["cpu_with_initialization_s"] = init_cpu + entry["cpu_s"]
        elapsed_s = perf_counter() - wall0 - diagnostics_wall
        cpu, wall = process_time(), perf_counter()
      if isinstance(opt, SpectralEF21Newton):
        entry.update(
          shift=p.shift(opt.t, opt.tracking_residual if opt.residual_shift else None),
          base_shift=p.a * opt.t,
          residual=opt.tracking_residual,
          active=bool(opt.t > math.sqrt(norm)),
        )
        if ablation:
          if opt.residual_shift:
            entry["tracking"] = pf_tracking_error(opt)
          diagnostics_cpu += process_time() - cpu
          diagnostics_wall += perf_counter() - wall
        elif len(x0) == 3:
          entry["z"] = float(opt.x[0])
          diag = opt.Z.diagonal()
          model = (
            diag + min(opt.tracking_residual, p.m / p.a * opt.t)
            if opt.residual_shift
            else np.maximum(diag, 0)
          )
          entry["tracking"] = float(np.linalg.norm(model - opt.H.diagonal()))
      trace.append(entry)
      next_sample = k + 1 if k < 500 or not target else math.ceil(k * 1.02)
    if hit or k == budget:
      break
    try:
      opt.step()
    except ArmijoSearchFailure:
      failure = True
      if trace[-1]["k"] != k:
        trace.append(
          dict(
            k=k, gap=gap, relative=relative, gradient=norm, cpu_s=process_time() - cpu0
          )
        )
      break
    if ef:
      opt.history[:] = opt.history[-1:]
    else:
      opt.it += 1
  status = "line_search_failed" if failure else ("target" if hit else "limit" if target else "budget")
  if isinstance(opt, SpectralEF21Newton):
    fields.update(shift=trace[-1]["shift"], memory_steps=int(opt.memory_active_steps))
  if ablation:
    cpu_s = trace[-1]["cpu_s"]
    fields["cpu_with_initialization_s"] = trace[-1]["cpu_with_initialization_s"]
    if not opt.residual_shift:
      replay_tracking(opt, x0, trace)
  else:
    cpu_s, elapsed_s = process_time() - cpu0, perf_counter() - wall0
  return dict(
    **fields,
    k=k,
    repeat=0,
    relative=relative,
    gap=gap,
    gradient=norm,
    cpu_s=cpu_s,
    elapsed_s=elapsed_s,
    status=status,
    target=target,
    budget=budget,
    trace=trace,
  )


def memory():
  obj = Objective()
  for K in (1, 9):
    compressor = TopKCompressor(3, K)
    for method in BOTH:
      pf = method == "EF21-PF"
      p = HeuristicEF21Parameters(
        L=obj.L, q=compressor.q, a=0.5, theta=0.96, projection_free=pf
      )
      for mode in ("memory", "instantaneous"):
        solver = SpectralEF21Newton(
          obj, p, compressor, memory_mode=mode, residual_shift=pf, diagnostics=False
        )
        yield run(
          solver,
          [-11.5, 0.0, 0.0],
          {"reference": 0},
          4000,
          None,
          method=method,
          K=K,
          mode=mode,
        )


def sensitivity(experiment):
  if experiment.study == "alpha":
    for role in ("opt", "near", "double", "heuristic"):
      for mode in ("memory", "instantaneous"):
        yield role, mode, 1 / 3
  elif experiment.study == "theta":
    for beta in (0.1, 1 / 3, 0.99):
      yield "opt", "memory", beta
  else:
    yield "selected", "memory", None


def assembled(experiment, A, b, x0, meta):
  """Run the two EF21 methods with a Top-K Hessian tracker."""
  warm_update_kernels()
  budget = experiment.iterations
  ablation = experiment.study in ("alpha", "theta")
  for role, mode, beta in sensitivity(experiment):
    for method in BOTH:
      variant = f", {role}, {mode}, beta={beta:.5g}" if beta else ""
      print(f"Running {method}{variant}", flush=True)
      pf = method == "EF21-PF"
      ratio = {"heuristic": 0.8, "near": 1.01 if pf else 1.05}.get(role, 1.01)
      p, K = parameters(experiment, pf, beta=beta, role=role, ratio=ratio)
      loss = make_local((A, b), meta, 1)
      loss.hessian(x0)
      solve = "spectral" if ablation else "adaptive_cholesky"
      opt = SpectralEF21Newton(
        loss,
        p,
        TopKCompressor(meta["dim"], K),
        solve_mode="shifted_cholesky" if pf else solve,
        memory_mode=mode,
        diagnostics=False,
        residual_shift=pf,
      )
      yield run(
        opt,
        x0,
        meta,
        budget,
        experiment.target,
        ablation=ablation,
        method=method,
        role=role,
        mode=mode,
        K=K,
        beta=beta if beta is not None else (p.theta - p.q) / (1 - p.q),
      )


def calculate(experiment):
  if experiment.study == "memory":
    yield from memory()
    return

  meta = CASES[experiment.case]
  A, b, x0 = inputs(experiment.case)
  if experiment.study != "solvers":
    yield from assembled(experiment, A, b, x0, meta)
    return

  if experiment.rate in (None, 100):
    # The published nine-solver comparison uses exact Hessian-vector products.
    for method in BOTH:
      print(f"Running {method}", flush=True)
      p, _ = parameters(experiment, method == "EF21-PF")
      if meta["experiment"] == "logistic":
        oracle = MatrixFreeLogisticOracle(A, b, meta["l2"])
      else:
        oracle = PaperLogSumExp(A, b, meta["rho"], 1, None, None)
      opt = MatrixFreeEF21Newton(oracle, p, rtol=1e-14)
      yield run(opt, x0, meta, experiment.iterations, experiment.target, method=method)
  else:
    yield from assembled(experiment, A, b, x0, meta)

  for method in SOLVERS:
    if method in BOTH:
      continue
    print(f"Running {method}", flush=True)
    opt = baseline(method, A, b, meta)
    yield run(opt, x0, meta, experiment.iterations, experiment.target, method=method)
