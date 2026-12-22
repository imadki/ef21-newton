import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#222222", "#2563eb", "#ed2024", "#0baa4b", "#e58a00", "#8651b7", "#0097a7", "#d84d96"]

RETENTION = {
  100: ("#222222", "D"),
  50: ("#2563eb", "o"),
  20: ("#2563eb", "o"),
  10: ("#ed2024", "s"),
  1: ("#0baa4b", "^"),
  0.1: ("#8651b7", "v"),
}


def setup():
  plt.rcParams.update(
    {
      "font.family": "DejaVu Sans",
      "font.size": 18,
      "axes.titlesize": 21,
      "axes.labelsize": 22,
      "xtick.labelsize": 18,
      "ytick.labelsize": 18,
      "legend.fontsize": 21,
      "figure.facecolor": "white",
      "axes.facecolor": "white",
      "savefig.facecolor": "white",
      "axes.edgecolor": "#cccccc",
      "axes.linewidth": 0.8,
      "pdf.fonttype": 42,
      "ps.fonttype": 42,
    }
  )


def figure(rows=1, cols=3):
  setup()
  return plt.subplots(rows, cols, figsize=(6 * cols, 5.6 if rows == 1 else 10), squeeze=False)


def axes_style(ax):
  ax.grid(True, which="major", color="#d4d4d4", linewidth=0.65)
  ax.grid(True, which="minor", color="#eeeeee", linewidth=0.45)
  ax.set_axisbelow(True)
  for s in ax.spines.values():
    s.set_color("#cccccc")


def marker_indices(xs, slot=0, slots=4, count=12):
  xs = np.asarray(xs)
  if len(xs) <= 2:
    return list(range(len(xs)))
  span = xs[-1] - xs[0]
  if span == 0:
    return [0]
  step = span / count
  targets = xs[0] + (np.arange(count) + (slot % slots + 0.5) / slots) * step
  return sorted({int(np.argmin(abs(xs - v))) for v in targets if v <= xs[-1]})


def curve(
  ax,
  xs,
  ys,
  *,
  color,
  marker="o",
  label=None,
  linestyle="-",
  slot=0,
  slots=4,
  linewidth=1.7,
  filled=True,
  count=12,
):
  (line,) = ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=linewidth, label=label)
  indices = marker_indices(xs, slot, slots, count)
  xx, yy = np.asarray(xs), np.asarray(ys)
  ax.plot(
    xx[indices],
    yy[indices],
    linestyle="none",
    color=color,
    marker=marker,
    markersize=4.4,
    markerfacecolor=color if filled else "white",
    markeredgewidth=0.9,
    zorder=20,
  )
  return line


def mark_gradient_tolerance(ax, iteration, gap, gradient_norm):
  if gradient_norm <= 1e-12:
    ax.plot(
      iteration,
      gap,
      marker="o",
      linestyle="none",
      markersize=9,
      markerfacecolor="none",
      markeredgecolor="#222222",
      markeredgewidth=1.1,
      zorder=26,
      clip_on=False,
      gid="gradient-tolerance",
    )


def finish(fig, axes, title, handles=None, labels=None, ncol=4):
  for ax in np.asarray(axes).flat:
    axes_style(ax)
  rows, cols = np.asarray(axes).shape
  legend_rows = 0 if handles is None else int(np.ceil(len(handles) / ncol))
  fig.suptitle(title, fontsize=24, y=0.985)
  if handles is not None:
    legend = fig.legend(
      handles,
      labels,
      loc="upper center",
      bbox_to_anchor=(0.5, 0.91 if rows == 1 else 0.945),
      ncol=ncol,
      frameon=False,
      handlelength=1.6,
      columnspacing=0.95,
      labelspacing=0.65,
    )
    # Fit long ablation labels within the page at the paper legend size.
    renderer = fig.canvas.get_renderer()
    while legend.get_window_extent(renderer).width > 0.96 * fig.bbox.width and ncol > 1:
      ncol -= 1
      legend.remove()
      legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91 if rows == 1 else 0.945),
        ncol=ncol,
        frameon=False,
        handlelength=1.6,
        columnspacing=0.95,
      )
    legend_rows = int(np.ceil(len(handles) / ncol))
  top = (
    (0.69 - max(0, legend_rows - 1) * 0.055)
    if rows == 1
    else (0.82 - max(0, legend_rows - 1) * 0.056)
  )
  fig.subplots_adjust(
    left=0.085,
    right=0.985,
    top=top,
    bottom=0.18 if rows == 1 else 0.095,
    wspace=0.34,
    hspace=0.53 if rows > 1 else 0.2,
  )


def figure_footer(fig, text):
  fig.subplots_adjust(bottom=0.13)
  # Near-unit gradients can require six-digit tick labels on the left.
  left_edge = fig.axes[0].get_tightbbox(fig.canvas.get_renderer()).x0 / fig.bbox.width
  if left_edge < 0.012:
    fig.subplots_adjust(left=fig.subplotpars.left + 0.012 - left_edge)
  fig.text(0.5, 0.012, text, ha="center", va="bottom", fontsize=17)


def pf_tint(color):
  from matplotlib.colors import to_rgb

  return 0.72 * np.asarray(to_rgb(color)) + 0.28


def pf_curve(
  ax, x, y, color, *, slot=0, marker="+", ls="--", size=5, drawstyle="default", marks=None
):
  from matplotlib import patheffects

  x, y = np.asarray(x), np.asarray(y)
  (line,) = ax.plot(x, y, color=pf_tint(color), ls=ls, lw=1.65, drawstyle=drawstyle, zorder=4)
  line.set_path_effects([patheffects.withStroke(linewidth=2.7, foreground="white")])
  if marks is None:
    marks = marker_indices(x, 2 * slot + 1, 8, 8)
  ax.plot(x[marks], y[marks], ls="none", color=color, marker=marker, ms=size, mew=1.3, zorder=22)
  return line


def line(ax, x, y, color, *, mode="memory", marker="+", linestyle=None, size=6):
  x, y = np.asarray(x), np.asarray(y)
  assert len(x) == len(y) and len(x) and np.isfinite(x).all()
  slot = sum(line.get_gid() == "pf-trace" for line in ax.lines)
  artist = pf_curve(
    ax,
    x,
    y,
    color,
    slot=slot,
    marker=marker,
    ls=linestyle or ("--" if mode == "memory" else ":"),
    size=size,
  )
  artist.set_gid("pf-trace")
  return artist


def bars(ax, labels, old, new=None, ranges=None):
  x = np.arange(len(labels))
  series = (old,) if new is None else (old, new)
  for v, values in enumerate(series):
    err = None if ranges is None else ranges[v]
    positions = x if new is None else x + (v - 0.5) * 0.35
    ax.bar(
      positions,
      values,
      0.34,
      color=("#245c88", "#bb491a")[v],
      alpha=0.92,
      yerr=err,
      error_kw={"elinewidth": 1, "capsize": 2},
    )
    if ranges is None:
      for pos, value in zip(positions, values):
        label = f"{value / 1000:.3g}k" if value >= 1000 else f"{value:.3g}"
        ax.annotate(
          label,
          (pos, value),
          xytext=(0, 3),
          textcoords="offset points",
          ha="center",
          fontsize=15,
        )
  ax.set_xticks(x, labels)
  ax.set_yscale("log")
  ax.margins(y=0.17)
