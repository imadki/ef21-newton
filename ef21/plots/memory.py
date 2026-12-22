import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import paper_plot_style as style

LABELS = (
  r"$f(x_k)-f^\star$",
  r"$\|\nabla f(x_k)\|_2$",
  r"Base shift $a t_k$",
  r"$\|B_k-H(x_k)\|_F$",
)

MODES = ("memory", "instantaneous")
BUDGETS = (1, 9)

STYLES = {
  ("Top-K", "memory"): ("#147567", "-"),
  ("Top-K", "instantaneous"): ("#b14b14", "--"),
  ("Exact", "memory"): ("#304b83", ":"),
  ("Exact", "instantaneous"): ("#694077", "-."),
}


def plot(records):
  style.setup()
  paths = {}
  for run in records:
    key = run["method"] == "EF21-PF", run["mode"], run["K"]
    fields = ("gap", "gradient", "base_shift", "tracking", "z")
    paths[key] = np.asarray([[p[name] for name in fields] for p in run["trace"]])

  fig, axes = plt.subplots(4, 2, figsize=(17, 16.2), sharex="col", sharey="row")
  fig.subplots_adjust(left=0.10, right=0.98, top=0.828, bottom=0.075, wspace=0.18, hspace=0.30)
  fig.suptitle("Effect of scalar memory on the piecewise-cubic objective", fontsize=24, y=0.986)
  for col, keep in enumerate(BUDGETS):
    rate = f"{100 * keep / 9:.1f}".removesuffix(".0")
    axes[0, col].set_title(f"{rate}% retention\n$K={keep}$", pad=12)
    for row, ax in enumerate(axes[:, col]):
      for (tracker, mode), (color, ls) in STYLES.items():
        if keep == 9 and tracker == "Top-K":
          continue
        for pf, marker in ((False, "o"), (True, "+")):
          path = paths[pf, mode, 9 if tracker == "Exact" else keep]
          y = path[:-1, row] if row == 2 else path[:, row]
          if row == 0:
            y = np.maximum(y, 1e-16)
          x = np.arange(len(y))
          if keep == 1 and tracker == "Top-K" and mode == "instantaneous":
            # Beyond the linear portion, show both measured phases separately.
            # Joining alternating points would fill the panel with vertical lines.
            for parity in (0, 1):
              indices = x[(x > 10) & (x % 2 == parity)]
              ax.plot(
                indices,
                y[indices],
                color=color,
                ls=ls,
                lw=0.95,
                marker=marker,
                ms=4,
                mfc="none",
                markevery=np.unique(
                  np.geomspace(1, len(indices), 10).astype(int) - 1
                ).tolist(),
              )
            x, y = x[:11], y[:11]
          marks = list(range(1 if pf else 0, len(x), 3 if pf else 4))
          ax.plot(
            x,
            y,
            color=color,
            ls=ls,
            lw=1.55 if pf else 2.1,
            marker=marker,
            mfc="none",
            ms=6 if pf else 4,
            markevery=marks,
          )
      style.axes_style(ax)
      ax.tick_params(labelbottom=True)
      if row in (0, 1, 2):
        ax.set_yscale("log")
    axes[1, col].axhline(1e-12, color=".35", ls=":", lw=1.2)
    if keep == 1:
      axes[-1, col].set_xscale("symlog", linthresh=10, linscale=1.25)
      axes[-1, col].set(
        xlim=(-0.7, 5200),
        xticks=[0, 2, 10, 100, 4000],
        xticklabels=["0", "2", "10", "100", "4000"],
      )
    else:
      axes[-1, col].set(xlim=(-1, 35), xticks=[0, 10, 20, 30])
  for ax, label in zip(axes[:, 0], LABELS):
    ax.set_ylabel(label)
  axes[0, 0].set(ylim=(4e-17, 1e3), yticks=[1e-16, 1e-12, 1e-8, 1e-4, 1])
  axes[1, 0].set(ylim=(1e-19, 1e2), yticks=[1e-16, 1e-12, 1e-8, 1e-4, 1])
  axes[2, 0].set(ylim=(3e-7, 5), yticks=[1e-5, 1e-3, 1e-1, 1])
  for row, metric, title, box in [
    (1, 4, r"Coordinate $z_k$", [0.46, 0.15, 0.51, 0.46]),
    (3, 3, "Tracking error", [0.41, 0.39, 0.48, 0.49]),
  ]:
    inset = axes[row, 0].inset_axes(box, zorder=6)
    for pf, marker, ls in ((False, "o", "--"), (True, "+", ":")):
      tail = paths[pf, "instantaneous", 1][-5:, metric]
      inset.plot(
        range(3996, 4001),
        tail,
        marker=marker,
        ms=6,
        ls=ls,
        lw=1.4,
        mfc="white",
        color="#76350d" if pf else "#b14b14",
      )
    inset.set_xticks([3996, 4000], labels=["3996", "4000"])
    inset.tick_params(labelsize=12, pad=1)
    inset.set_title(title, fontsize=14, pad=2)
    inset.get_xticklabels()[0].set_ha("left")
    inset.get_xticklabels()[-1].set_ha("right")
    if row == 1:
      inset.set(yticks=[-3, -1, 1], ylim=(-3.5, 1.5))
    else:
      inset.set(yticks=[0, 1], ylim=(-0.13, 1.25))
      right = inset.secondary_yaxis("right")
      right.set_yticks([np.sqrt(6 / 5)], labels=["1.095"])
      right.tick_params(labelsize=10, length=2, pad=1)
  fig.legend(
    [Line2D([], [], color=color, ls=ls, lw=2) for color, ls in STYLES.values()],
    [f"{tracker}, {mode}" for tracker, mode in STYLES],
    loc="upper center",
    ncol=4,
    bbox_to_anchor=(0.5, 0.950),
    frameon=False,
  )
  fig.legend(
    [Line2D([], [], color=".2", marker=m, ls="none", mfc="none") for m in ("o", "+")],
    ["EF21", "EF21-PF"],
    loc="upper center",
    ncol=2,
    bbox_to_anchor=(0.5, 0.915),
    frameon=False,
  )
  fig.supxlabel("Iteration $k$", y=0.022, fontsize=22)
  return fig
