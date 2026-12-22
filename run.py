#!/usr/bin/env python3
import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from pathlib import Path

from ef21.parameters import CASES, TARGETS, Experiment, configurations


def percentage(text):
  try:
    value = Decimal(text)
  except InvalidOperation:
    raise argparse.ArgumentTypeError("expected a percentage") from None
  if not value.is_finite() or not 0 < value <= 100:
    raise argparse.ArgumentTypeError("must be greater than 0 and at most 100")
  # Keep the published rate keys and preserve extra digits near Top-K boundaries.
  rate = float(value)
  return rate if Decimal(str(rate)) == value else value


def parse_args():
  cases = list(configurations())
  studies = sorted({c.study for c in cases})
  parser = argparse.ArgumentParser(description="Run one EF21 Newton experiment.",
                                   allow_abbrev=False)
  parser.add_argument("study", nargs="?", choices=studies)
  parser.add_argument("--case", help="problem name, e.g. mushrooms or lse0.5")
  parser.add_argument("--rate", type=percentage, metavar="PCT",
                      help="percentage of Hessian entries retained by Top-K (solvers default 100)")
  parser.add_argument("--max-iter", type=int, metavar="N",
                      help="iteration limit for solvers, compression and timing")
  parser.add_argument("--workers", type=int, default=0, help="number of worker blocks")
  parser.add_argument("--norm", type=float, metavar="TOL",
                      help="relative gradient tolerance (0 < TOL < 1) for " + ", ".join(TARGETS))
  parser.add_argument("--output", type=Path, default=Path("results"), help="output directory")
  parser.add_argument("--list", action="store_true", help="print published commands and exit")
  args = parser.parse_args()

  if args.list:
    if args.norm is not None or args.max_iter is not None or args.rate is not None:
      parser.error("--list shows published configurations only. Omit parameter overrides.")
    for case in cases:
      if args.study is None or args.study == case.study:
        print(case.command)
    parser.exit()

  experiment = Experiment(args.study, args.case, args.rate, args.workers)
  if args.study in ("solvers", "compression", "timing"):
    if args.case not in CASES:
      parser.error("Select --case from " + ", ".join(CASES))
    if args.workers:
      parser.error(f"{args.study} is sequential. Omit --workers.")
    if args.study != "solvers" and args.rate is None:
      parser.error(f"{args.study} requires --rate in percent.")
    if args.max_iter is not None:
      if args.max_iter < 1:
        parser.error("--max-iter must be a positive integer.")
      experiment = replace(experiment, max_iter=args.max_iter)
  elif args.max_iter is not None:
    parser.error("--max-iter applies to solvers, compression and timing.")
  elif experiment not in cases:
    hint = f"{args.study} " if args.study else ""
    parser.error(f"Select a published configuration with 'python3 run.py {hint}--list'.")
  if args.norm is not None:
    if args.study not in TARGETS:
      parser.error(f"{args.study} uses a fixed iteration budget. --norm does not apply.")
    if not 0 < args.norm < 1:
      parser.error("--norm must be strictly between 0 and 1.")
    experiment = replace(experiment, norm=args.norm)
  return experiment, args.output


def main():
  experiment, output = parse_args()
  for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
               "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
  cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
  os.environ.setdefault("NUMBA_CACHE_DIR", str(cache / "ef21-newton" / "numba"))

  print(experiment.command, flush=True)
  if experiment.study == "solvers":
    if experiment.rate in (None, 100):
      print("EF21 and EF21-PF use exact Hessian updates.", flush=True)
    else:
      print(f"Custom comparison. Top-K retention of {experiment.rate_label}% applies only to EF21 and EF21-PF.",
            flush=True)
  if experiment.study in ("solvers", "compression", "timing"):
    print(f"Iteration limit = {experiment.iterations}", flush=True)
  if experiment.target is not None:
    print(f"Relative gradient tolerance = {experiment.target}", flush=True)
  if experiment.mpi:
    launcher = shlex.split(os.environ.get("MPIEXEC", "mpiexec"))
    cmd = launcher + ["-n", str(experiment.workers + 1), sys.executable,
                      "-m", "mpi4py", "-m", "ef21.distributed", experiment.key,
                      str(output.resolve())]
    if experiment.norm is not None:
      cmd.append(str(experiment.norm))
    subprocess.run(cmd, cwd=Path(__file__).resolve().parent, check=True)
    return

  if experiment.study == "coefficient":
    from ef21.coefficient import calculate
  else:
    from ef21.sequential import calculate
  from ef21.results import save_results

  records = list(calculate(experiment))
  save_results(experiment, records, output)


if __name__ == "__main__":
  main()
