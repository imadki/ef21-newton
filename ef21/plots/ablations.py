import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter

from .paper_plot_style import COLORS, curve, figure, figure_footer, finish, line


def proxy(color, marker, label, mode="memory"):
  return Line2D(
    [],
    [],
    color=color,
    marker=marker,
    markersize=5,
    markerfacecolor=color if mode == "memory" else "white",
    linestyle="-" if mode == "memory" else "--",
    label=label,
  )


def panels(run, resolution):
  trace = run["trace"]
  x = np.asarray([p["k"] for p in trace])
  grad = np.maximum([p["relative"] for p in trace], np.finfo(float).tiny)
  return [(x, grad),
          (x, np.maximum([p["gap"] for p in trace], resolution)),
          (x, np.maximum([p["base_shift"] for p in trace], 1e-30)),
          (np.asarray([p["cpu_with_initialization_s"] for p in trace]), grad),
          (x, np.maximum([p["tracking"] for p in trace], 1e-30))]


def add_diagnostics(axes, run, color, resolution, linestyle):
  for ax, (xx, yy) in zip(axes, panels(run, resolution)):
    line(ax, xx, yy, color, mode=run["mode"], size=6, linestyle=linestyle)
  if run["mode"] == "memory":
    active = [p for p in run["trace"][:-1] if p["active"]]
    axes[2].scatter([p["k"] for p in active], [p["base_shift"] for p in active],
                    marker="+", s=15, color=color, linewidths=.8, zorder=25)


def ablation(experiment, records, meta):
  resolution = max(meta["floor"], 64*np.finfo(float).eps)
  percent = experiment.rate
  study = experiment.study
  budget = meta["budget"]
  titles = [
    "Relative gradient",
    "Objective gap",
    "Regularization shift",
    "Gradient versus CPU time",
    "Tracking error",
  ]
  labels = [
    r"$\|g_k\|/\|g_0\|$",
    r"$f(x_k)-f_{\mathrm{ref}}$",
    r"$\lambda_k=a t_k$",
    r"$\|g_k\|/\|g_0\|$",
    r"$\|B_k-H_k\|_F$",
  ]
  titles[2] = r"Base shift $a t_k$"
  labels[2] = r"$a t_k$"
  fig, grid = figure(2, 3)
  axes = grid.ravel()[:-1]
  handles = []
  factors = {"opt": r"$a_{\mathrm{opt}}$", "near": r"$r\sqrt{S}$",
             "double": r"$2a_{\mathrm{opt}}$", "heuristic": r"$0.8\sqrt{S}$ (heuristic)"}

  projected = [run for run in records if run["method"] == "EF21"]
  free = {(r["role"], r["mode"], r["beta"]): r for r in records if r["method"] == "EF21-PF"}
  for index, result in enumerate(projected):
    role, mode, beta = result["role"], result["mode"], result["beta"]
    pf = free[role, mode, beta]
    linestyle = "--" if mode == "instantaneous" else "-"
    if study == "alpha":
      marker = "o"
      color = COLORS[list(factors).index(role)]
      if mode == "memory":
        handles.append(Line2D([], [], color=color, lw=2.5, label=factors[role]))
    else:
      color, marker = COLORS[index], ("D", "o", "s")[index]
      label = rf"$\theta={result['theta']:.6g}$"
      if beta == 1 / 3:
        label += " (reference)"
      handles.append(proxy(color, marker, label, mode))

    for ax, (xx, yy) in zip(axes, panels(result, resolution)):
      curve(ax, xx, yy, color=color, marker=marker, linestyle=linestyle,
            slot=index, slots=len(projected), filled=mode == "memory", count=10)
      ax.set_yscale("log")
    add_diagnostics(axes, pf, color, resolution, linestyle if study == "alpha" else None)
    active = [p for p in result["trace"] if p["active"]]
    axes[2].scatter([p["k"] for p in active], [p["base_shift"] for p in active],
                    color=color, marker="|", s=28, linewidths=1.1, zorder=24)
  for i, (ax, title, label) in enumerate(zip(axes, titles, labels, strict=True)):
    ax.set(title=title, ylabel=label, xlabel="Iterations")
    if i != 3:
      ax.set_xlim(0, budget)
  axes[2].set_xlabel("Iterations (memory ticks)")
  axes[3].set_xlabel("CPU time (s)")
  if any(p["gap"] <= 10*resolution for r in projected for p in r["trace"]):
    axes[1].axhline(resolution, color="#aaaaaa", linestyle=":", linewidth=.8)
  for ax in axes:
    ymin, ymax = ax.get_ylim()
    if ymax / ymin < 20:
      ticks = MaxNLocator(nbins=4).tick_values(ymin, ymax)
      ticks = ticks[(ticks >= ymin) & (ticks <= ymax)]
      precision = 4
      while len({format(tick, f".{precision}g") for tick in ticks}) < len(ticks):
        precision += 1
      ax.yaxis.set_major_locator(FixedLocator(ticks))
      ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, pos, digits=precision: format(value, f".{digits}g"))
      )
      ax.yaxis.set_minor_formatter(NullFormatter())
  if study == "alpha":
    parameter = "shift coefficient a"
    handles.extend([
      Line2D([], [], color="#444", ls="-", label="Scalar memory"),
      Line2D([], [], color="#444", ls="--", label="Instantaneous"),
      Line2D([], [], color="#444", ls="none", marker="o", label="EF21"),
      Line2D([], [], color="#444", ls="none", marker="+", markersize=8, label="EF21-PF"),
    ])
    footer = (r"Blue curves use $a=r\sqrt{S}$, with $r=1.05$ for EF21 and $r=1.01$ for EF21-PF. "
              r"Each method uses its own $S$ and $a_{\mathrm{opt}}$.")
  else:
    parameter = r"memory factor $\theta$"
    handles.extend([
      Line2D([], [], color="#444", lw=1.8, label="EF21"),
      Line2D([], [], color="#444", marker="+", ls="--", lw=1.8, ms=7, label="EF21-PF"),
    ])
    a, a_pf = projected[0]["a"], next(iter(free.values()))["a"]
    footer = (r"For all three values of $\beta$, we fix $a$ at each method's $a_{\mathrm{opt}}$ computed at $\beta=1/3$ "
              rf"($a\approx {a:.2f}$ for EF21 and $a\approx {a_pf:.2f}$ for EF21-PF).")
  title = f"{experiment.case} — {parameter} — Top-K {percent:g}% retained"
  finish(fig, grid, title, handles, [h.get_label() for h in handles], ncol=4 if study == "alpha" else 5)
  figure_footer(fig, footer)
  grid[1, 2].remove()
  offset = (grid[0, 1].get_position().x0 - grid[0, 0].get_position().x0) / 2
  for ax in grid[1, :2]:
    ax.set_position(ax.get_position().translated(offset, 0))
  return fig
