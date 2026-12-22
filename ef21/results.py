import csv
from statistics import median

from ef21.parameters import BOTH


def summary(experiment, records):
  groups = {}
  for row in records:
    key = (row["method"], row.get("K"), row.get("mode"), row.get("role"), row.get("beta"))
    groups.setdefault(key, []).append(row)

  if set(experiment.methods) != {key[0] for key in groups}:
    raise ValueError("Missing or unexpected method in the results")

  for method in experiment.methods:
    for key, runs in groups.items():
      if method != key[0]:
        continue
      if sorted(r["repeat"] for r in runs) != list(range(experiment.repeats)):
        raise ValueError(f"Incomplete run for {method}")
      result = dict(method=method, repeats=len(runs))
      for name, value in runs[0].items():
        if name in ("trace", "repeat"):
          continue
        values = [r[name] for r in runs]
        if name == "status":
          result[name] = ", ".join(sorted(set(values)))
          if len(runs) > 1 and experiment.target is not None:
            result["targets_reached"] = values.count("target")
        elif isinstance(value, (int, float)):
          result[name] = median(values)
          if len(runs) > 1 and name.endswith(("_s", "_ms")):
            metric, unit = name.rsplit("_", 1)
            result[f"{metric}_min_{unit}"] = min(values)
            result[f"{metric}_max_{unit}"] = max(values)
        else:
          result[name] = value
      yield result


def print_table(rows):
  columns = ["method", "K", "mode", "role", "beta", "k", "relative", "gap",
             "cpu_s", "elapsed_s", "total_MiB", "status"]
  columns = [key for key in columns if key in rows[0]]
  for key in ("role", "mode", "beta"):
    if key in columns and len({row[key] for row in rows if key in row}) == 1:
      columns.remove(key)
  labels = {"k": "iterations", "relative": "rel_grad", "cpu_s": "CPU (s)", "elapsed_s": "wall (s)"}
  table = [[labels.get(key, key) for key in columns]]
  for row in rows:
    values = [row.get(key, "") for key in columns]
    table.append([f"{v:.5g}" if isinstance(v, float) else str(v) for v in values])
  widths = [max(map(len, col)) for col in zip(*table)]
  print()
  for line in table:
    print("  ".join(value.ljust(width) for value, width in zip(line, widths)).rstrip())


def save_results(experiment, records, output):
  rows = list(summary(experiment, records))
  print_table(rows)
  output.mkdir(parents=True, exist_ok=True)
  stem = experiment.key
  if experiment.norm is not None:
    stem += f"_norm{experiment.norm}"
  csv_path = output / f"{stem}.csv"
  pdf_path = output / f"{stem}.pdf"

  with csv_path.open("w", newline="") as stream:
    config = dict(study=experiment.study, case=experiment.case, rate_pct=experiment.rate,
                  workers=experiment.workers)
    columns = list(config) + list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for row in rows:
      entry = {**config, **row}
      if experiment.study == "solvers" and row["method"] not in BOTH:
        entry["rate_pct"] = None
      writer.writerow(entry)
  print(f"\nSaved {csv_path}")

  from ef21.plots.figures import plot
  plot(experiment, records, rows, pdf_path)
  print(f"Saved {pdf_path}")
