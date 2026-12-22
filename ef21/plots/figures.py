import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ef21.parameters import BOTH, CASES, RATES
from ef21.plots import ablations, memory
from ef21.plots import paper_plot_style as style


def method_label(row):
  status = row["status"]
  if status == "target":
    label = "Target reached"
  elif status == "limit":
    label = "Iteration limit"
  elif status == "budget":
    label = "Budget used"
  else:
    label = f"{row['targets_reached']}/{row['repeats']} reached target"
  return f"{row['method']}\n{label}"


def runtime_bars(ax, rows, timing):
  key = "cpu_s" if timing else "elapsed_s"
  values = [row[key] for row in rows]
  style.bars(ax, [method_label(row) for row in rows], values)
  ax.tick_params(axis="x", labelsize=15)
  ax.set_ylabel("CPU time (s)" if timing else "Median elapsed time (s)")
  if timing:
    ax.set_yscale("linear")
    ax.set_ylim(0, 1.2 * max(values))
    ax.patches[1].set_facecolor("#bb491a")
  for bar, row in zip(ax.patches, rows, strict=True):
    if row["status"] != "target":
      bar.set(facecolor="white", edgecolor=bar.get_facecolor(), hatch="///")


def solver_runtime(rows, title):
  labels = ("GD", "Nesterov", "Cubic Newton", "Global Newton", "EF21",
            "GD-Armijo", "Nesterov-Armijo", "Newton-Armijo", "EF21-PF")
  colors = ["#2563eb", "#e58a00", "#0baa4b", "#ed2024", "#222222", *style.COLORS[5:], "#087b76"]
  runs = {row["method"]: row for row in rows}
  times = [row["cpu_s"] for row in rows if row["status"] != "line_search_failed"]
  xmin = min(times) / 5
  fig, grid = style.figure(1, 1)
  fig.set_size_inches(13, 8)
  ax = grid[0, 0]
  ax.set(xscale="log", xlim=(xmin, max(times)*7), ylim=(len(labels)-.4, -.7), xlabel="CPU time (s)")
  ax.set_yticks(range(len(labels)), labels)
  for i, (method, color) in enumerate(zip(labels, colors)):
    run = runs[method]
    if run["status"] == "line_search_failed":
      ax.text(xmin, i, "Armijo search failed", va="center")
      continue
    seconds = run["cpu_s"]
    bar = ax.barh(i, seconds-xmin, left=xmin, height=.78, color=color, zorder=3)[0]
    if run["status"] == "limit":
      bar.set(facecolor="white", edgecolor=color, hatch="///")
    label = f"{seconds:,.2f}" if seconds >= .01 else f"{seconds:.3g}"
    ax.annotate(label, (seconds, i), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=18)
  handles = [Patch(facecolor="#888888"), Patch(facecolor="white", edgecolor="#555555", hatch="///")]
  target = rows[0]["target"]
  style.finish(fig, grid, title + f" — relative gradient target {target}",
               handles, ["Target reached", "Iteration limit"], ncol=2)
  fig.subplots_adjust(left=.24, right=.97, top=.81, bottom=.13)
  ax.grid(False, which="both", axis="y")
  return fig


def convergence(ax, records, experiment):
  meta = CASES[experiment.case]
  floor = max(meta["floor"], np.finfo(float).eps * max(1, abs(meta["reference"])))
  color, marker = style.RETENTION.get(experiment.rate, ("#245c88", "o"))
  slot = RATES.index(experiment.rate) if experiment.rate in RATES else 0
  for row in records:
    trace = row["trace"]
    x = [p["k"] for p in trace]
    y = np.maximum([p["gap"] for p in trace], floor)
    if row["method"] == "EF21":
      style.curve(ax, x, y, color=color, marker=marker, slot=slot)
    else:
      style.line(ax, x, y, color)
    style.mark_gradient_tolerance(ax, x[-1], y[-1], trace[-1]["gradient"])
  ax.set(xlabel="Iterations", ylabel=r"$f(x_k)-f_{\mathrm{ref}}$", yscale="log")


def matrix_budget_figure(ax, records, experiment):
  color, marker = style.RETENTION[experiment.rate]
  ax.axhline(experiment.target, color="#777777", lw=1.3, ls=":", zorder=1)
  ax.axvline(100, color="#888888", lw=1.2, ls=":", zorder=1)
  for method in BOTH:
    runs = []
    for row in records:
      if row["method"] == method:
        runs.append(np.array([(p["matrix_MiB"], p["best"]) for p in row["trace"]]).T)

    # At a given budget, take the last iterate each run could afford.
    budgets = np.unique(np.concatenate([v for v, _ in runs]))
    start = max(v[0] for v, _ in runs)
    stop = np.median([v[-1] for v, _ in runs])
    budgets = budgets[(budgets >= start) & (budgets <= stop)]
    values = [best[np.searchsorted(v, budgets, side="right")-1] for v, best in runs]
    curve = np.median(values, axis=0)
    if method == "EF21":
      ax.step(budgets, curve, where="post", lw=2, color=color)
      ax.plot(budgets[-1], curve[-1], marker=marker, color=color, ls="none", ms=6)
    else:
      style.pf_curve(ax, budgets, curve, color, drawstyle="steps-post", marks=[len(budgets)-1], size=7)
  ax.set(xscale="log", yscale="log", xlabel="Cumulative matrix volume (MiB)",
         ylabel="Best relative gradient norm")


def comparison(experiment, records, rows, title):
  fig, axes = style.figure(1, 1)
  fig.set_size_inches(12, 7)
  ax = axes[0, 0]
  names = list(experiment.methods)
  if experiment.study in ("compression", "communication"):
    color, marker = style.RETENTION.get(experiment.rate, ("#245c88", "o"))
    if experiment.study == "compression":
      convergence(ax, records, experiment)
    else:
      matrix_budget_figure(ax, records, experiment)
    if experiment.study == "compression" or any(r["status"] != "target" for r in rows):
      names = [method_label(r) for r in rows]
    handles = [Line2D([], [], color=color, marker=marker, lw=2.2),
               Line2D([], [], color=style.pf_tint(color), marker="+", ls="--",
                      markeredgecolor=color, lw=1.5)]
  elif experiment.study in ("timing", "coefficient"):
    runtime_bars(ax, rows, experiment.study == "timing")
    handles = None
  else:
    style.bars(ax, ["Total communication (MiB)"], [rows[0]["total_MiB"]], [rows[1]["total_MiB"]])
    handles = list(ax.containers)
    ax.set_yscale("linear")
    ax.set_ylim(0, 1.2*max(r["total_MiB"] for r in rows))
  style.finish(fig, axes, title, handles, names, ncol=2)
  top = .71 if any("\n" in name for name in names) else .77
  fig.subplots_adjust(left=.14, top=.86 if handles is None else top)
  return fig


def plot(experiment, records, rows, path):
  title = experiment.case
  if title.startswith("lse"):
    title = rf"Log-sum-exp, $\rho={title[3:]}$"
  if experiment.study == "solvers" and experiment.rate not in (None, 100):
    title += f" — EF21 and EF21-PF at {experiment.rate_label}% retention"
  elif experiment.rate:
    title += f" — Top-K {experiment.rate_label}% retained"
  if experiment.workers:
    title += f" — {experiment.workers} workers"
  if experiment.study in ("timing", "coefficient") or (experiment.norm is not None and experiment.study != "solvers"):
    title += f" — relative gradient target {experiment.target}"
  style.setup()
  if experiment.study == "memory":
    fig = memory.plot(records)
  elif experiment.study in ("alpha", "theta"):
    fig = ablations.ablation(experiment, records, CASES[experiment.case])
  elif experiment.study == "solvers":
    fig = solver_runtime(rows, title)
  elif experiment.study == "pacgr":
    from ef21.plots.ad_gradient import plot as ad_gradient
    labels = {}
    if any(row["status"] != "target" for row in rows):
      labels = {row["method"]: method_label(row) for row in rows}
    fig = ad_gradient(records, title, labels)
  else:
    fig = comparison(experiment, records, rows, title)
  fig.savefig(path, bbox_inches="tight")
  plt.close(fig)
