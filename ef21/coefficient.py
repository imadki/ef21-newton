import math
import random

import numpy as np

from ef21.parameters import MATCHED, top_k_size
from ef21.problems import inputs
from ef21.solvers.blocks import run
from ef21.solvers.oracles import make_local


def calculate(experiment):
  A, labels, _ = inputs(experiment.case)
  d, n = A.shape[1], experiment.workers
  K = top_k_size(d, experiment.rate)
  L = np.mean(np.linalg.norm(A, axis=1) ** 3) / (6 * math.sqrt(3))
  q = math.sqrt(1 - K / d**2)
  theta = (1 + 2 * q) / 3
  m = q * L / (theta - q)
  a_p, a_f = 1.01 * math.sqrt(L / 6 + m / 2), 1.01 * math.sqrt(L / 6)
  info = dict(experiment="logistic", l2=1e-10, n=len(labels))
  order = np.random.default_rng(0).permutation(len(labels))
  blocks = [make_local((A[i], labels[i]), info, n) for i in np.split(order, n)]
  meta = dict(d=d, L=L, theta=theta, q=q, target=experiment.target)
  for rep in range(experiment.repeats):
    tags = list(MATCHED)
    random.Random(123 + rep).shuffle(tags)
    for tag in tags:
      print(f"Running {MATCHED[tag]}, repeat {rep+1}/3", flush=True)
      spec = dict(
        projection=tag == "proj-m",
        period=1,
        initial="exact",
        memory=True,
        budget=d * d if tag == "exact-m" else K,
        a=a_p if tag in ("proj-m", "high-m") else a_f,
      )
      r = run(spec, blocks, meta, 4500)
      yield dict(
        method=MATCHED[tag],
        repeat=rep,
        k=r["k"],
        hessians=r["hessians"],
        K=spec["budget"],
        a=spec["a"],
        theta=theta,
        q=q,
        L=L,
        relative=r["relative"],
        error=r["loss"],
        target=meta["target"],
        up_MiB=r["up_bytes"] / 2**20,
        down_MiB=r["down_bytes"] / 2**20,
        elapsed_s=r["wall_s"],
        cpu_s=r["cpu_s"],
        status="target" if r["hit"] else "limit",
      )
