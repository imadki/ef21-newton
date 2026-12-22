"""MPI EF21 iteration loop: one master, weighted row-partition workers."""

import math
import os
import time
from functools import partial
from itertools import count

import numpy as np

from ef21.comms.communication import (
  POINT_TAG,
  CommunicationLog,
  calibrate_clocks,
  post_round,
  receive_point,
  receive_round,
  send_gradient_round,
  send_worker_response,
)
from ef21.comms.protocol import WIRE_FORMAT
from ef21.comms.worker import HessianWorker
from ef21.solvers.oracles import make_local, row_blocks
from ef21.solvers.spectral import (
  adaptive_cg_solve,
  adaptive_psd_solve,
  apply_correction_in_place,
  certified_psd_solve,
  shifted_cholesky_solve,
  spectral_psd_solve,
)
from ef21.solvers.system import TopKCompressor
from ef21.solvers.updates_compute import warm_update_kernels


class TimedTopK(TopKCompressor):
  seconds = 0.0
  exact_topk_sparse = True

  def __call__(self, matrix):
    started = time.perf_counter()
    result = super().__call__(matrix)
    self.seconds += time.perf_counter() - started
    return result

  def sparse(self, matrix):
    started = time.perf_counter()
    result = super().sparse(matrix)
    self.seconds += time.perf_counter() - started
    return result


class TimedOracle:
  def __init__(self, oracle):
    self.oracle = oracle
    self.reset()

  def reset(self):
    self.seconds = {name: 0.0 for name in ("gradient", "hessian", "objective")}

  def _call(self, name, function, x):
    started = time.perf_counter()
    result = function(x)
    self.seconds[name] += time.perf_counter() - started
    return result

  def value(self, x):
    return self._call("objective", self.oracle.value, x)

  def gradient(self, x):
    return self._call("gradient", self.oracle.gradient, x)

  def hessian(self, x):
    return self._call("hessian", self.oracle.hessian, x)


TARGETS = (.1, .01, .001, .0001)


def run_trial(comm, worker_comm, MPI, shard, metadata, p, keep, iterations,
              target, run_info, *, solve_mode=None, instantaneous=False, pacgr_period=None, pacgr_M=0.1, objective_stop=None, exact_topk=False, residual_shift=False,
              sparse_support_solver=None):
  if iterations is None and objective_stop is None:
    raise ValueError('An open-ended run requires an objective stopping criterion')
  if objective_stop is not None:
    reference_value, gap_target = objective_stop
    if iterations is not None or target is not None or not math.isfinite(reference_value) or not (0 < gap_target < math.inf):
      raise ValueError('Expected only an objective reference and a positive gap target')
  solve_mode = solve_mode or ('shifted_cholesky' if p.projection_free else 'adaptive_cholesky')
  if residual_shift and not p.projection_free:
    raise ValueError('A residual shift requires the projection-free model')
  lossless_pf_cg = p.projection_free and exact_topk and solve_mode == 'adaptive_cg'
  if not lossless_pf_cg and p.projection_free != (solve_mode == 'shifted_cholesky'):
    raise ValueError('Solver and projection-free model must agree')
  if p.projection_free and (instantaneous or pacgr_period is not None):
    raise ValueError('Projection-free EF21 requires the EF21 tracker and scalar memory')
  solvers = {'shifted_cholesky': shifted_cholesky_solve, 'adaptive_cholesky': adaptive_psd_solve, 'adaptive_cg': adaptive_cg_solve,
             'certified_cholesky': certified_psd_solve, 'spectral': spectral_psd_solve}
  if solve_mode not in solvers:
    raise ValueError('Unknown linear solver')
  solve = solvers[solve_mode]
  rank, workers, d = comm.rank, comm.size - 1, metadata['dim']
  if pacgr_period is not None and (pacgr_period < 1 or pacgr_M <= 0 or metadata['experiment'] != 'logistic'):
    raise ValueError('PACGR requires a positive period and regularizer, and independent convex worker objectives')
  if exact_topk:
    if p.q != 0 or metadata['experiment'] != 'logistic' or metadata['l2'] < 0:
      raise ValueError('An exact Top-K certificate requires a convex logistic objective and q=0')
    if pacgr_period is not None and solve_mode != 'adaptive_cg' and sparse_support_solver is None:
      raise ValueError('Sparse PACGR requires the certified adaptive CG solver')
    if solve_mode == 'adaptive_cholesky':
      solve = partial(adaptive_psd_solve, tracker_is_psd=True)
  if sparse_support_solver is not None and not (exact_topk and p.q == 0):
    raise ValueError('The common sparse solver requires certified lossless updates')
  # The EF21 memory proof does not cover instantaneous shifts under compression.
  certified = pacgr_period is None and (not instantaneous or p.q == 0)
  tracking_violations = progress_violations = 0
  x0 = np.asarray(metadata['initial_x'])
  worker = None
  warm_update_kernels()
  if rank:
    if exact_topk:
      from scipy.sparse import csr_matrix

      # With diagonal ridge, only feature pairs that co-occur can be nonzero.
      incidence = csr_matrix(shard[0] != 0)
      support = (incidence.T @ incidence).tocsr()
      support.setdiag(True)
      if support.nnz > keep:
        raise ValueError(f'Rank {rank}: Top-K keeps {keep} entries but the Hessian support has {support.nnz}')
    local = make_local(shard, metadata, workers, worker_comm, MPI)
    # Compile/warm numerical kernels before measuring each fresh run.
    local.gradient(x0)
    local.hessian(x0)
    local.value(x0)
    compressor = TimedTopK(d, keep)
    if exact_topk:
      compressor.q = 0.0
    compressor(np.zeros((d, d)))
    compressor.sparse(np.zeros((d, d)))
    local = make_local(shard, metadata, workers, worker_comm, MPI)
    worker = HessianWorker(TimedOracle(local), compressor, p.q)
  if sparse_support_solver is not None:
    solve = sparse_support_solver(comm, rank, support if rank else None, keep, pacgr_period, run_info)
  elif exact_topk and solve_mode == 'adaptive_cg':
    supports = comm.gather(support if rank else None, root=0)
    if rank == 0:
      pattern = supports[1]
      for worker_support in supports[2:]:
        pattern = pattern.maximum(worker_support)
      pattern.sort_indices()
      rows = np.repeat(np.arange(d), np.diff(pattern.indptr))
      solve = partial(adaptive_cg_solve, sparse_pattern=(rows, pattern.indices, pattern.indptr),
                      max_iterations=128)
  clock_offset, clocks = calibrate_clocks(comm, MPI)
  communication = CommunicationLog(workers) if rank == 0 else None
  comm.Barrier()
  started, cpu_started = time.perf_counter(), time.process_time()
  control = np.empty(d + 1)
  if rank:
    k = 0
    while True:
      received = receive_point(comm, MPI, control, clock_offset)
      if control[-1] == 0:
        break
      if pacgr_period is not None and k == 0:
        # Algorithm 1 starts each local tracker at zero.
        worker.Z = np.zeros((d, d))
        worker._delta = np.empty_like(worker.Z)
        worker.hessian_evaluations = worker.compression_calls = 0
      if pacgr_period is None or k % pacgr_period == 0:
        send_worker_response(comm, MPI, worker, control[:-1], received, clock_offset,
                             initialize=k == 0 and pacgr_period is None)
      else:
        send_gradient_round(comm, MPI, worker, control[:-1], received, clock_offset)
      k += 1
    comm.Barrier()
    comm.reduce(time.process_time() - cpu_started, op=MPI.SUM, root=0)
    return
  Z = np.zeros((d, d))
  x, trace, crossings = x0.copy(), [], {}
  totals = dict(aggregation_seconds=0., solve_seconds=0.)
  cholesky = spectral = cg_solves = cg_iterations = cg_fallbacks = 0
  maximum_residual = 0.
  next_sample = 0
  previous_value = previous_t = previous_step = None
  receive_buffer = None
  best_previous_gap = math.inf
  best_relative = math.inf
  for k in count():
    gradient = np.zeros(d)
    round_aggregation = 0.

    def consume(response, data):
      nonlocal round_aggregation
      before = time.perf_counter()
      if response.correction is not None:
        apply_correction_in_place(Z, 1 / workers, response.correction)
      gradient[:] += response.gradient / workers
      round_aggregation += time.perf_counter() - before

    control[:-1], control[-1] = x, 1.
    refresh = pacgr_period is None or k % pacgr_period == 0
    state = post_round(comm, MPI, control, matrix=refresh)
    state['frame_buffer'] = receive_buffer
    metrics, round_stats = receive_round(comm, MPI, state, d, consume)
    receive_buffer = state['frame_buffer']
    round_stats['master_aggregation_seconds'] = round_aggregation
    communication.record(k, metrics, round_stats)
    totals['aggregation_seconds'] += round_aggregation
    value = math.fsum(m['value'] for m in metrics) / workers
    norm = float(np.linalg.norm(gradient))
    if refresh:
      error = math.fsum(m['tracking_error'] for m in metrics) / workers
    if k == 0:
      initial, t = norm, math.sqrt(norm)
    else:
      t = math.sqrt(norm) if instantaneous or pacgr_period is not None else max(math.sqrt(norm), p.theta * t)
    bound = p.m / p.a * t
    tolerance = 2048 * np.finfo(float).eps * max(1., norm, bound, abs(value),
                                                 abs(previous_value or 0.))
    if pacgr_period is None and error > bound + tolerance:
      tracking_violations += 1
      if certified:
        raise AssertionError(f'Aggregate tracking budget violated: {error} > {bound}')
    if pacgr_period is None and previous_step is not None:
      radius = float(np.linalg.norm(previous_step))
      if (radius > previous_t / p.a + tolerance or
          previous_value - value + tolerance < p.c * p.a * previous_t * radius ** 2 or
          norm > p.b * p.a * previous_t * radius + tolerance):
        progress_violations += 1
        if certified:
          raise AssertionError('An aggregate EF21 progress certificate was violated')
    relative = norm / initial if initial else 0.
    wall, master_cpu = time.perf_counter() - started, time.process_time() - cpu_started
    best_relative = min(best_relative, relative)
    row = dict(iteration=k, value=value, gradient_norm=norm, relative_gradient=relative,
               best_relative_gradient=best_relative,
               t=t, weighted_tracking_error=error, tracking_bound=bound, seconds=wall,
               master_cpu_seconds=master_cpu, **communication.totals, **totals)
    if pacgr_period is not None:
      row.pop('tracking_bound')
      row.update(hessian_refresh=refresh, mean_refresh_error=error, shift=math.sqrt(pacgr_M * norm) + error)
    crossed = False
    for threshold in TARGETS:
      if relative <= threshold and str(threshold) not in crossings:
        crossings[str(threshold)] = dict(row)
        crossed = True
    if objective_stop is None:
      terminal = k >= iterations or (relative <= target if target is not None else norm <= 1e-12)
    else:
      gap = value - reference_value
      terminal = gap <= gap_target
      if not terminal:
        best_previous_gap = min(best_previous_gap, gap)
      row['objective_gap'] = gap
    if sparse_support_solver is not None or k >= next_sample or terminal or crossed:
      trace.append(row)
      next_sample = k + 1 if k < 100 else math.ceil(k * 1.02)

    if terminal:
      break
    previous_value, previous_t = value, t
    before = time.perf_counter()
    if pacgr_period is not None and not exact_topk:
      # Equation (8) uses the aggregate tracker itself, including top-k boundary ties.
      system = Z.copy()
      system.flat[::d+1] += row['shift']
      previous_step = np.linalg.solve(system, -gradient)
      residual = np.linalg.norm(system @ previous_step + gradient) / max(norm, np.finfo(float).tiny)
      if not np.isfinite(residual) or residual > 1e-8:
        raise ArithmeticError('PACGR linear residual exceeds tolerance')
      maximum_residual = max(maximum_residual, float(residual))
      totals['solve_seconds'] += time.perf_counter() - before
      x += previous_step
      continue
    shift = row['shift'] if pacgr_period is not None else p.shift(t, error if residual_shift else None)
    solved = solve(Z, gradient, shift)
    if lossless_pf_cg and solved.method == 'spectral':
      raise ArithmeticError('Lossless PF common solve required a spectral fallback')
    previous_step = solved.step
    cholesky += int(solved.method == 'cholesky')
    spectral += int(solved.method == 'spectral')
    cg_solves += int(solved.method == 'cg')
    cg_iterations += solved.cg_iterations
    cg_fallbacks += int(solved.cg_attempted and solved.method != 'cg')
    maximum_residual = max(maximum_residual, solved.relative_residual)
    totals['solve_seconds'] += time.perf_counter() - before
    x += solved.step
  control[-1] = 0.
  stop_started = time.perf_counter()
  requests = [comm.Isend(control, dest=i, tag=POINT_TAG) for i in range(1, comm.size)]
  MPI.Request.Waitall(requests)
  stop_seconds = time.perf_counter() - stop_started
  stop_bytes = workers * control.nbytes
  comm.Barrier()
  elapsed = time.perf_counter() - started
  cpu = comm.reduce(time.process_time() - cpu_started, op=MPI.SUM, root=0)
  communication_result = communication.finish()
  status = ('target_reached' if relative <= target else 'iteration_limit') if target is not None else (
    'gradient_tolerance' if norm <= 1e-12 else 'fixed_budget_complete')
  result = dict(run_info, status=status, iterations=k, target=target,
                target_reached=relative <= target if target is not None else None,
                initial_gradient_norm=initial, final_relative_gradient=relative,
                final_value=value, final_x=x.tolist(), elapsed_seconds=elapsed,
                total_cpu_seconds=cpu, reserved_rank_seconds=elapsed * comm.size,
                cholesky_solves=cholesky, spectral_decompositions=spectral,
                linear_solver=solve_mode, cg_solves=cg_solves,
                cg_iterations=cg_iterations, cg_fallbacks=cg_fallbacks,
                maximum_true_relative_residual=maximum_residual,
                uplink_bytes=communication.totals['uplink_bytes'],
                downlink_bytes=communication.totals['downlink_bytes'] + stop_bytes,
                lse_collective_input_bytes=communication.totals['lse_collective_input_bytes'],
                stop_control_bytes=stop_bytes, stop_send_seconds=stop_seconds,
                parameters=p.to_dict(), trace=trace, crossings=crossings,
                **communication_result,
                clock_calibration=clocks,
                wire_format=WIRE_FORMAT,
                symmetric_sparse_encoding_enabled=os.environ.get('EF21_SYMMETRIC_SPARSE','1')!='0',
                communication_timing='Calibrated timestamp delivery/tail estimates; compute excluded; gradient/matrix times overlap and are not additive; no hardware wire-time claim',
                clock_uncertainty_seconds=max(c['uncertainty_seconds'] for c in clocks),
                total_master_solve_seconds=totals['solve_seconds'],
                total_master_aggregation_seconds=totals['aggregation_seconds'])
  if sparse_support_solver is not None:
    result['linear_solver'] = 'certified_sparse_cg_lu'
  if objective_stop is not None:
    result.update(status='objective_target_reached', target_reached=True, objective_reference=reference_value,
                  objective_gap_target=gap_target, final_objective_gap=gap, iteration_limit=None,
                  best_prior_objective_gap=best_previous_gap if k else None)
  if instantaneous and pacgr_period is None:
    result.update(tracking_bound_exceedances=tracking_violations, progress_bound_exceedances=progress_violations)
  if pacgr_period is not None:
    result['parameters'] = dict(M=pacgr_M, period=pacgr_period)
    if not exact_topk:
      result['linear_solver'] = 'numpy_solve_equation_8'
  if exact_topk:
    result['exact_topk_hessian_support'] = True

  return result


def distribute(comm, A, b, metadata, workers):
  if comm.rank == 0:
    blocks = row_blocks(len(A), workers, preserve_order=metadata.get('preserve_row_order', False))
    shards = [None] + [(A[indices], b[indices]) for indices in blocks]
  else:
    shards = None
  metadata = comm.bcast(metadata, root=0)
  shard = comm.scatter(shards, root=0)
  return shard, metadata
