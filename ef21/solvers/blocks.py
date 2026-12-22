"""Single-core simulation of the four Hessian blocks in Table 8."""
import math
import time

import numpy as np


def pack_correction(delta, compressor, exact):
  if exact:
    indices = np.flatnonzero(delta)
  else:
    # Keep the original Top-K selection, resolving boundary ties in the
    # row-major order specified by Table 8.
    indices, selected = compressor.sparse(delta)
    if len(indices) == compressor.keep:
      magnitude = np.abs(delta.ravel())
      threshold = np.min(np.abs(selected))
      above = np.flatnonzero(magnitude > threshold)
      ties = np.flatnonzero(magnitude == threshold)
      if len(above) + len(ties) > compressor.keep:
        indices = np.concatenate((above, ties[:compressor.keep - len(above)]))
  index_bytes = indices.astype("<u4").tobytes()
  value_bytes = delta.ravel()[indices].astype("<f8").tobytes()
  raw = np.zeros_like(delta, order="C")
  raw.flat[np.frombuffer(index_bytes, dtype="<u4")] = np.frombuffer(value_bytes, dtype="<f8")
  return raw, len(index_bytes) + len(value_bytes)


def run(case, oracles, meta, limit):
  from ef21.solvers.spectral import shifted_cholesky_solve, spectral_psd_solve
  from ef21.solvers.system import TopKCompressor, model_shift

  wall_start, cpu_start = time.perf_counter(), time.process_time()
  d, n = meta["d"], len(oracles)
  x = np.full(d, 0.5)
  tracker = np.zeros((n, d, d))
  aggregate = np.zeros((d, d))
  gradients = np.empty((n, d))
  errors = np.zeros(n)
  compressors = [TopKCompressor(d, case["budget"]) for _ in oracles]
  projected = case["projection"]
  period = case["period"]
  solve = spectral_psd_solve if projected else shifted_cholesky_solve
  a = case["a"]
  m = meta["q"] * meta["L"] / (meta["theta"] - meta["q"])
  t = peak_loss = max_residual = 0.
  refreshes = up = down = caps = 0

  for k in range(limit + 1):
    point_bytes = x.tobytes()
    point = np.frombuffer(point_bytes, dtype=np.float64)
    down += n * len(point_bytes)
    refresh = k % period == 0
    if refresh:
      refreshes += 1
    for i, oracle in enumerate(oracles):
      gradient_bytes = oracle.gradient(point).tobytes()
      gradients[i] = np.frombuffer(gradient_bytes, dtype=np.float64)
      up += len(gradient_bytes)
      if refresh:
        hessian = oracle.hessian(point)
        delta = hessian - tracker[i]
        exact = case["budget"] == d*d or (k == 0 and case["initial"] == "exact")
        raw, size = pack_correction(delta, compressors[i], exact)
        up += size
        if np.count_nonzero(raw) < np.count_nonzero(delta):
          peak_loss = max(peak_loss, np.linalg.norm(delta - raw) / np.linalg.norm(delta))
        correction = (raw + raw.T) / 2
        tracker[i] += correction
        aggregate += correction / n
        errors[i] = np.linalg.norm(hessian - tracker[i])
    if refresh and not projected and case["budget"] < d*d:
      error_bytes = errors.tobytes()
      up += len(error_bytes)
      error = np.frombuffer(error_bytes, dtype=np.float64).mean()
    elif refresh:
      error = errors.mean()

    gradient = gradients.mean(axis=0)
    norm = np.linalg.norm(gradient)
    if k == 0:
      initial_norm = norm
    relative = norm / initial_norm
    if relative <= meta["target"] or k == limit:
      break
    base = math.sqrt(norm)
    t = max(base, meta["theta"] * t) if case["memory"] else base
    if not projected and period > 1:
      shift = a*t + error  # Periodic comparator freezes the full mean error.
    else:
      shift = model_shift(a, m, t, not projected, None if projected else error)
      if not projected and error > m*t/a:
        caps += 1
    step = solve(aggregate, gradient, shift)
    max_residual = max(max_residual, step.relative_residual)
    x += step.step
  return dict(k=k, hessians=refreshes, relative=float(relative), hit=bool(relative <= meta["target"]),
              loss=float(peak_loss), up_bytes=up, down_bytes=down, cap_activations=caps,
              max_residual=float(max_residual), wall_s=time.perf_counter()-wall_start,
              cpu_s=time.process_time()-cpu_start)
