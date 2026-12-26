"""Pairwise co-location throughput of 26 DNN workloads on K80, P100 and V100 GPUs.

Source: ``scheduler/simulation_throughputs.json`` of the Gavel repository
(https://github.com/stanford-futuredata/gavel). For each GPU type, the file lists the solo throughput
of every workload and the throughputs of both partners for every co-located pair; pairs that do not
fit in memory are recorded with zero throughput.
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass

import numpy as np

GPU_TYPES = ("k80", "p100", "v100")


@dataclass
class GavelData:
    names: list[str]
    families: list[str]
    batch_sizes: list[int]
    accelerator_types: list[str]
    solo: np.ndarray        # [n, G] seconds per step
    throughput: np.ndarray  # [G, n, n] co-located over solo throughput of row i next to column j (0 = infeasible)


def _family_batch(name: str) -> tuple[str, int]:
    family = name.split(" (")[0]
    batch = int(name.split("batch size ")[1].rstrip(")")) if "batch size" in name else 1
    return family, batch


def load_gavel(path, gpu_types=GPU_TYPES) -> GavelData:
    with open(path) as f:
        d = json.load(f)
    keys = [k for k in d[gpu_types[-1]] if ast.literal_eval(k)[1] == 1]  # single-worker jobs
    names = [ast.literal_eval(k)[0] for k in keys]
    n, G = len(keys), len(gpu_types)
    solo = np.zeros((n, G))
    N = np.full((G, n, n), np.nan)
    for g, gpu in enumerate(gpu_types):
        for i, k in enumerate(keys):
            s = d[gpu][k]["null"]
            solo[i, g] = 1.0 / s
            for j, k2 in enumerate(keys):
                if k2 in d[gpu][k]:
                    N[g, i, j] = d[gpu][k][k2][0] / s
    fb = [_family_batch(x) for x in names]
    return GavelData(names, [f for f, _ in fb], [b for _, b in fb], list(gpu_types), solo, N)
