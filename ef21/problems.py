"""Inputs for binary logistic regression and log-sum-exp."""

import hashlib
import os
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.special import softmax
from sklearn.datasets import load_svmlight_file

LIBSVM = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/"
UCI = "https://archive.ics.uci.edu/static/public/51/internet+advertisements.zip"

CHECKSUMS = {
  "mushrooms": "f39a4eb628dc61a7d43760815b061c9e497aa728ce1ad8bde57a09ef6043b538",
  "w8a": "6a9fa8fd5f524303240a5db07d4b3d4a51e8b7b4b20a914105d8e3e8c81640f2",
  "ad.data": "4841bab145e0b2df2bc17893ecd9d62f8fbeac2c389b41ca59d77da682c0c4eb",
}


def data_file(name):
  cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
  folder = Path(os.environ.get("EF21_DATA_DIR", cache / "ef21-newton"))
  path = folder / name
  if path.is_file():
    data = path.read_bytes()
  else:
    url = UCI if name == "ad.data" else LIBSVM + name
    print(f"Downloading {name} from {url}", flush=True)
    with urlopen(url, timeout=90) as response:
      data = response.read()
    if name == "ad.data":
      with ZipFile(BytesIO(data)) as archive:
        data = archive.read(name)

  if hashlib.sha256(data).hexdigest() != CHECKSUMS[name]:
    raise ValueError(f"Unexpected contents for {name}. Check the file in {folder}.")
  if not path.exists():
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
      stream.write(data)
    Path(stream.name).replace(path)
  return path


def advertisements():
  A = np.empty((3279, 1558), order="F")
  b = np.empty(len(A))
  with data_file("ad.data").open() as stream:
    for i, line in enumerate(stream):
      fields = line.strip().split(",")
      A[i] = [np.nan if value.strip() == "?" else float(value) for value in fields[:-1]]
      b[i] = float(fields[-1].strip() == "ad.")

  # Only height, width and aspect ratio are continuous. The original
  # LIBSVM conversion stored these three columns with ten significant digits.
  for column in A[:, :3].T:
    low, high = np.nanmin(column), np.nanmax(column)
    column[:] = 2 * (column - low) / (high - low) - 1
    column[:] = [float(f"{value:.10g}") for value in column]
  A[~np.isfinite(A)] = 0.
  return A, b, np.zeros(A.shape[1])


def logsumexp(rho):
  rng = np.random.default_rng(42)
  b = rng.normal(-1, 1, size=500)
  A = rng.uniform(-1, 1, size=(500, 200))
  # Center the rows so x = 0 minimizes the smoothed maximum.
  A -= softmax(-b / rho) @ A
  x0 = np.random.default_rng(0).normal(scale=.5, size=A.shape[1])
  return A, b, x0


def inputs(case):
  if case.startswith("lse"):
    return logsumexp(float(case[3:]))
  if case == "ad":
    return advertisements()

  A, b = load_svmlight_file(str(data_file(case)), zero_based=False)
  b = b - 1 if case == "mushrooms" else (b + 1) / 2
  return A.toarray(order="F"), b, np.full(A.shape[1], .5)
