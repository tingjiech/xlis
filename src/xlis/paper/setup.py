from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..catalog import Catalog, ModelSpec
from ..datasets import data_dir, load_arrivals, load_capacity, load_gavel
from ..interference import from_normalized_throughput, with_compat
from ..predict import SPFX, AdditiveSP, DeviceMean, log_slowdown, pair_features, pair_mask, shrunk_group_margin
from ..scenario import Network, Scenario, Topology
from ..traces import rescale_arrivals

# (Gavel workload, payload of one batched request in bytes)
MODELS = [
    ("ResNet-18 (batch size 32)", 32 * 32 * 32 * 3),       # CIFAR-10 images, uint8
    ("ResNet-50 (batch size 16)", 16 * 224 * 224 * 3),     # ImageNet images, uint8
    ("Transformer (batch size 32)", 32 * 50 * 4),          # 50-token sequences, int32
    ("LM (batch size 20)", 20 * 35 * 4),                   # 35-token windows, int32
    ("LM (batch size 80)", 80 * 35 * 4),
    ("Recommendation (batch size 1024)", 1024 * 144 * 8),  # sparse rating vectors
    ("A3C", 4 * 84 * 84),                                  # stacked Atari frames
    ("CycleGAN", 256 * 256 * 3),                           # 256x256 image
]
EDGE = ["k80"] * 5 + ["p100"] * 3
CLOUD = ["v100"] * 4 + ["p100"] * 2
NETWORKS = {
    "default": ["Verizon-LTE-driving.up", "TMobile-LTE-driving.up", "Verizon-LTE-short.up", "TMobile-LTE-short.up"],
    "harsh": ["ATT-LTE-driving.up", "ATT-LTE-driving-2016.up", "Verizon-LTE-driving.up", "TMobile-LTE-driving.up"],
}


@dataclass
class PaperData:
    gavel: object
    Y: np.ndarray            # [G, 26, 26] log-slowdowns of all measured workloads
    valid: np.ndarray        # measured and feasible
    features: np.ndarray     # pair features for the predictors
    catalog: Catalog
    index: list[int]         # positions of the served models among the 26 workloads
    slowdown: np.ndarray     # [G, 8, 8] ground-truth slowdowns of the served models
    capacity: dict           # trace name -> per-second Mbps
    root: Path


@lru_cache(maxsize=4)
def load_data(path=None) -> PaperData:
    root = data_dir(path)
    gv = load_gavel(root / "gavel" / "simulation_throughputs.json")
    Y, valid = log_slowdown(gv.throughput)
    idx = [gv.names.index(name) for name, _ in MODELS]
    models = [ModelSpec(name, float(payload), {g: float(gv.solo[i, k]) for k, g in enumerate(gv.accelerator_types)},
                        gv.families[i], gv.batch_sizes[i]) for (name, payload), i in zip(MODELS, idx)]
    catalog = Catalog(models, gv.accelerator_types)
    S = from_normalized_throughput(gv.throughput[:, idx][:, :, idx])
    names = sorted({t for v in NETWORKS.values() for t in v})
    capacity = {t: load_capacity(root / "mahimahi" / t) for t in names}
    feats = pair_features(gv.solo, gv.families, gv.batch_sizes)
    return PaperData(gv, Y, valid, feats, catalog, idx, S, capacity, root)


def build_scenario(data: PaperData, slo_scale=3.0, mean_mbps=200.0, max_colocation=2, network="default",
                   floor_fraction=0.0, ewma=0.3, scale=1, propagation_delay=0.01) -> Scenario:
    topo = Topology(EDGE * scale, CLOUD * scale, max_colocation, propagation_delay)
    net = Network([data.capacity[t] for t in NETWORKS[network]], mean_mbps, floor_fraction, ewma)
    return Scenario(data.catalog, data.slowdown, topo, net, slo_scale)


@lru_cache(maxsize=8)
def _trace(root: Path, name: str) -> np.ndarray:
    if name == "train2024":
        return np.load(root / "azure" / "train_2024_conv.npy")
    return load_arrivals(root / "azure" / f"AzureLLMInferenceTrace_{name}.csv")


def arrival_trace(data: PaperData, name: str) -> np.ndarray:
    """Full arrival trace: ``conv`` or ``code`` (Azure 2023) or ``train2024`` (training window of Azure 2024)."""
    return _trace(data.root, name)


def arrival_window(data: PaperData, trace: str, rate: float, duration: float, seed: int) -> np.ndarray:
    """Window of an Azure trace scaled to ``rate``; each seed starts at a different point of the trace."""
    return rescale_arrivals(arrival_trace(data, trace), rate, duration, offset=seed * 0.29 % 1.0)


class EstimateStore:
    """Slowdown tables available to schedulers, cached on disk.

    For a profiling fraction ``rho`` and a seed, a random set of unordered pairs of all 26 workloads is
    profiled on every GPU type; profiled pairs keep their measured values and all others are predicted.
    Kinds: ``spfx`` (SPF-X point estimate), ``spfx_env`` (device-level conformal envelope),
    ``hacc_env`` (group-conditional envelope with shrinkage), ``additive`` and ``mean`` (baseline predictors).
    """

    KINDS = ("spfx", "spfx_env", "hacc_env", "additive", "mean")

    def __init__(self, data: PaperData, cache_dir="cache", alpha: float = 0.1):
        self.data, self.alpha = data, alpha
        self.cache = Path(cache_dir)
        self._mem: dict = {}

    def _path(self, rho, seed):
        return self.cache / f"estimates_rho{rho}_seed{seed}.npz"

    def get(self, rho: float, seed: int, kind: str = "spfx") -> np.ndarray:
        key = (rho, seed)
        if key not in self._mem:
            p = self._path(rho, seed)
            if p.exists():
                with np.load(p) as z:
                    self._mem[key] = dict(z)
            else:
                self._mem[key] = self._compute(rho, seed)
                self.cache.mkdir(parents=True, exist_ok=True)
                np.savez(p, **self._mem[key])
        return self._mem[key][kind]

    def _compute(self, rho, seed) -> dict:
        d = self.data
        obs = d.valid & pair_mask(np.random.default_rng(10 + seed), d.Y.shape, rho)
        m = SPFX(seed=seed, alpha=self.alpha).fit(d.Y, obs, d.features)
        groups = np.array([sorted(set(d.gavel.families)).index(f) for f in d.gavel.families])
        logs = dict(spfx=m.predict(), spfx_env=m.upper(),
                    hacc_env=m.predict() + shrunk_group_margin(m.residuals, obs, groups, self.alpha)[:, :, None],
                    additive=AdditiveSP().fit(d.Y, obs).predict(), mean=DeviceMean().fit(d.Y, obs).predict())
        out = {}
        for k, P in logs.items():
            Yh = np.where(obs, d.Y, np.maximum(P, 0))
            out[k] = with_compat(np.exp(Yh)[:, d.index][:, :, d.index], np.isfinite(d.slowdown))
        return out
