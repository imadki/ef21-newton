# EF21 Newton

Numerical experiments for regularized Newton methods with error feedback.

## Run

Use Python 3.11 or later. From this directory, run

```bash
python3 -m pip install -r requirements.txt
python3 run.py solvers --case mushrooms
```

Each run computes one configuration with all its comparison methods,
prints a table and writes a CSV and a PDF under `results/`. For example,
the command above creates `solvers_mushrooms.csv` and `solvers_mushrooms.pdf`.
Use `--output PATH` to choose another directory. A new run replaces the two
files for that configuration.

```bash
python3 run.py --list
python3 run.py memory --case cubic
python3 run.py alpha --case mushrooms --rate 0.1
python3 run.py theta --case mushrooms --rate 10
python3 run.py compression --case lse0.5 --rate 100
python3 run.py timing --case mushrooms --rate 10
python3 run.py coefficient --case mushrooms --rate 10 --workers 4
```

`--list` only prints commands. `--rate` is the percentage of Hessian entries
retained by Top-K. For a Hessian of dimension `d`, the code computes
`K = ceil(d² × rate / 100)` using decimal arithmetic. For example,
`--case w8a --rate 0.07` retains 63 of 90,000 entries.
The coefficient comparison simulates four blocks on one core.

## Reading the results

In runtime plots, solid bars indicate that the method reached the target.
Hatched bars show time spent before the iteration limit. When only some
repeats reach the target, the label gives the count. Fixed-budget runs
use a separate `budget` status.

For three repeats, the time columns in the CSV report medians. The minimum
and maximum come from the same three runs of each method.

| Measure | Median | Minimum | Maximum |
| --- | --- | --- | --- |
| Wall time (s) | `elapsed_s` | `elapsed_min_s` | `elapsed_max_s` |
| CPU time (s) | `cpu_s` | `cpu_min_s` | `cpu_max_s` |
| MPI time (s) | `mpi_s` | `mpi_min_s` | `mpi_max_s` |
| MPI time per update (ms) | `mpi_update_ms` | `mpi_update_min_ms` | `mpi_update_max_ms` |

Each study exports only the measures it collects. For repeated runs with a
gradient target, `targets_reached` counts the successful repeats.

## Timing for alpha and theta

The table and CSV report CPU and wall time from the initial point (`cpu_s`
and `elapsed_s`). The gradient curves include solver initialization, as in
the original experiments. The CSV gives the endpoint of each curve in
`cpu_with_initialization_s`. Both measurements exclude tracking diagnostics.
EF21 replays the trajectory after timing. EF21-PF measures the diagnostic
at each iteration and subtracts its cost.

## Retention and iteration limits

The default `solvers` command runs the nine methods from Table 2 with exact
Hessian updates, a relative gradient tolerance of `1e-4` and an iteration
limit of 5,000,000 per solver. Use `--rate` for a custom comparison.

```bash
python3 run.py solvers --case mushrooms --rate 10
python3 run.py solvers --case mushrooms --rate 10 --norm 1e-3 --max-iter 5000
```

Below 100%, EF21 and EF21-PF use the assembled Hessian and Top-K updates
from the timing experiment. The seven other methods keep their original
updates and share the same stopping rule. The rate applies only to the
two EF21 methods. The first example writes `solvers_mushrooms_10pct.csv`
and `solvers_mushrooms_10pct.pdf`. Omitting `--rate` or setting it to 100
selects the original Hessian-vector products.

For `solvers`, `compression` and `timing`, choose any percentage in (0, 100]
and optionally pass `--max-iter N` to cap iterations. The published settings
use the values in Table 3. At rates without a table entry, the reference
value of beta is 1/3 for EF21 and 0.1 for EF21-PF. The `--list` command
continues to show only the published configurations.

## Relative gradient tolerance

Use `--norm` to change the stopping rule for all methods in a comparison.
For example, this runs all nine solvers until the gradient norm falls
to at most 0.1% of its initial value, subject to each solver's limits.

```bash
python3 run.py solvers --case mushrooms --norm 1e-3
```

The tolerance must be strictly between 0 and 1. The published defaults
are `1e-4` for `solvers`, `timing` and `communication`, `1e-8` for `pacgr`
and `1e-3` for `coefficient`. Fixed-budget experiments do not accept `--norm`.

The CSV records the tolerance in `target` and the final ratio in `relative`.
Explicit tolerances add a suffix to both filenames, for example
`solvers_mushrooms_norm0.001.csv` and `solvers_mushrooms_norm0.001.pdf`.

## MPI

Install Open MPI or MPICH with a matching mpi4py build. The launcher starts
one coordinator plus the requested number of workers. Set `MPIEXEC` to change
the launcher or its options. MPI and four-block comparisons report medians
over three runs.

```bash
python3 run.py communication --case mushrooms --rate 100 --workers 8
python3 run.py heterogeneous --case mushrooms --workers 2
python3 run.py pacgr --case ad --rate 10 --workers 8
```

## Inputs

The first run downloads only the requested dataset. The loader verifies its
SHA-256 checksum and reuses it from `~/.cache/ef21-newton/` on later runs.
It respects `XDG_CACHE_HOME`. Set `EF21_DATA_DIR` to select another directory.

- [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html) provides `mushrooms` and `w8a`.
- [UCI Internet Advertisements](https://archive.ics.uci.edu/dataset/51/internet+advertisements) provides `ad.data`. The loader scales the first three columns and fills missing values with zero.
- The cubic and log-sum-exp cases run offline. Log-sum-exp uses seed 42 for the problem and seed 0 for the initial point.

The objective references in `ef21/parameters.py` serve to measure the gap.
The comparison methods are adapted from OptMethods. See [LICENSE](LICENSE).
