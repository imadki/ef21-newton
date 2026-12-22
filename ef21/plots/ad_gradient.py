import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter

from ef21.plots import paper_plot_style as style


def plot(records, title, method_labels=None):
  fig, axes = plt.subplots(1, 3, figsize=(18, 6.8), sharey=True)
  fig.subplots_adjust(left=.08, right=.98, bottom=.15, top=.74, wspace=.31)
  fig.suptitle(title, y=.986, fontsize=24)

  methods = (("EF21", "#2166ac", "-", "o"),
             ("PACGR-Newton", "#b2471b", "--", "s"),
             ("Exact Newton", "#26805b", "-.", "D"),
             ("EF21-PF", "#087b76", "--", "+"))
  labels = ("Iteration", "Cumulative communication (MiB)", "Elapsed time (s)")
  handles = []
  for method, color, line_style, marker in methods:
    runs = [r["trace"] for r in records if r["method"] == method]
    # PACGR records every iteration. Use only steps available in all repeats.
    common = min(map(len, runs))
    samples = np.array([[[p[key] for key in ("k", "total_MiB", "elapsed_s", "relative")]
                         for p in run[:common]] for run in runs])
    steps, volumes, times, gradient = np.median(samples, axis=0).T
    for axis, data in zip(axes, (steps, volumes, times)):
      if method == "EF21-PF":
        style.line(axis, data, gradient, color)
      else:
        axis.plot(data, gradient, color=color, linestyle=line_style, linewidth=2.5)
        axis.plot(data[-1], gradient[-1], color=color, marker=marker, markersize=6, zorder=4)
    name = method_labels.get(method, method) if method_labels else method
    handles.append(Line2D([], [], label=name, color=color, linestyle=line_style,
                          linewidth=2.5, marker=marker, markersize=6))

  target = records[0]["target"]
  axes[0].set(yscale="log", ylabel="Relative gradient norm")
  if target == 1e-8 and all(r["status"] == "target" for r in records):
    axes[0].set(ylim=(8e-10, 1.6), xlim=(0, 800), xticks=(0, 200, 400, 600, 800))
    decades = range(0, -10, -1)
    axes[0].yaxis.set_major_locator(FixedLocator([10.**e for e in decades]))
    axes[0].yaxis.set_major_formatter(FixedFormatter([rf"$10^{{{e}}}$" if e % 2 == 0 else "" for e in decades]))
    axes[0].yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5), numticks=100))
    axes[0].yaxis.set_minor_formatter(NullFormatter())

  for axis, label in zip(axes, labels):
    axis.set_xlabel(label, labelpad=6)
    axis.tick_params(axis="y", which="major", labelleft=True, pad=4)
    axis.axhline(target, color="#626a72", linestyle=":", linewidth=1.8, zorder=1)
    style.axes_style(axis)
  for axis in axes[1:]:
    axis.set_xscale("log")
    axis.xaxis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10)), numticks=100))
  fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .905),
             ncol=4, frameon=False, columnspacing=1.25, handlelength=2.1)
  return fig
