from mpi4py import MPI

from ef21.comms.parallel import distribute, run_trial
from ef21.parameters import CASES, parameters
from ef21.problems import inputs
from ef21.solvers.sparse import make_sparse_solver


def trial(experiment, method, rep, comm, peers, mpi, shard, meta):
  w = experiment.workers
  pf = method == "EF21-PF"
  p, keep = parameters(experiment, pf)
  counts = [keep] * w
  budget, target, period = 100_000_000, experiment.target, None
  sparse = experiment.study == "pacgr"
  if experiment.study == "heterogeneous":
    counts = [690] * w if method == "Uniform" else [126, 1255] * (w // 2)
    budget = 200
  elif sparse:
    budget = 100_000
    if method == "PACGR-Newton":
      period = meta["dim"]
    if method == "Exact Newton":
      period = 1
      counts = [meta["dim"] ** 2] * w
  # Check each local Hessian support before using q = 0.
  result = run_trial(
    comm,
    peers,
    mpi,
    shard,
    meta,
    p,
    counts[max(0, comm.rank - 1)],
    budget,
    target,
    dict(case=experiment.case, workers=w, repeat=rep),
    residual_shift=pf,
    exact_topk=sparse,
    pacgr_period=period,
    pacgr_M=p.L,
    sparse_support_solver=make_sparse_solver if sparse else None,
  )
  if comm.rank:
    return
  k = result["iterations"]
  net = result["optimization_communication"]
  total = result["communication_totals"]
  trace = [
    dict(
      k=x["iteration"],
      relative=x["relative_gradient"],
      best=x["best_relative_gradient"],
      matrix_MiB=x["matrix_payload_bytes"] / 2**20,
      total_MiB=(x["uplink_bytes"] + x["downlink_bytes"]) / 2**20,
      elapsed_s=x["seconds"],
      gap=x["value"] - meta["reference"],
    )
    for x in result["trace"]
  ]
  row = dict(
    method=method,
    repeat=rep,
    k=k,
    K=counts[0] if len(set(counts)) == 1 else "126/1255",
    L=p.L,
    target=target,
    budget=budget,
    period=period,
    status="budget" if target is None else "target" if result["target_reached"] else "limit",
    relative=result["final_relative_gradient"],
    gap=result["final_value"] - meta["reference"],
    matrix_MiB=total["matrix_payload_bytes"] / 2**20,
    matrix_update_MiB=net["matrix_payload_bytes"] / 2**20 / k,
    total_MiB=(result["uplink_bytes"] + result["downlink_bytes"]) / 2**20,
    mpi_s=total["communication_time_total"],
    mpi_update_ms=1e3 * net["communication_time_total"] / k,
    elapsed_s=result["elapsed_seconds"],
    trace=trace,
  )
  if not period:
    row.update(a=p.a, q=p.q, theta=p.theta)
  return row


def calculate(experiment):
  comm = MPI.COMM_WORLD
  if comm.size != experiment.workers + 1:
    raise ValueError("Expected one coordinator and one rank per worker")

  A = b = meta = None
  if comm.rank == 0:
    A, b, x0 = inputs(experiment.case)
    meta = dict(CASES[experiment.case], initial_x=x0.tolist())
  peers = comm.Split(1 if comm.rank else MPI.UNDEFINED, comm.rank)
  shard, meta = distribute(comm, A, b, meta, experiment.workers)
  del A, b

  # Rotate the method order between repeats.
  names = experiment.methods
  for rep in range(experiment.repeats):
    first = rep % len(names)
    for method in names[first:] + names[:first]:
      if comm.rank == 0:
        print(f"Running {method}, repeat {rep+1}/3", flush=True)
      result = trial(experiment, method, rep, comm, peers, MPI, shard, meta)
      if comm.rank == 0:
        yield result
  if comm.rank:
    peers.Free()


if __name__ == "__main__":
  import sys
  from dataclasses import replace
  from pathlib import Path

  from ef21.parameters import configurations

  experiment = next(c for c in configurations() if c.key == sys.argv[1])
  if len(sys.argv) == 4:
    experiment = replace(experiment, norm=float(sys.argv[3]))
  records = list(calculate(experiment))
  if MPI.COMM_WORLD.rank == 0:
    from ef21.results import save_results
    save_results(experiment, records, Path(sys.argv[2]))
