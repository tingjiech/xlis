"""Scenario description: hardware, network and workload of a cloud-edge deployment."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np

from .catalog import Catalog


@dataclass
class Topology:
    """Edge sites and cloud pool.

    ``edge[e]`` is the accelerator type of edge site ``e``; every site has its own uplink to the cloud.
    ``cloud`` lists the accelerator types of the cloud pool.
    """

    edge: Sequence[str]
    cloud: Sequence[str]
    max_colocation: int = 2
    propagation_delay: float = 0.01

    def scaled(self, factor: int) -> "Topology":
        return replace(self, edge=list(self.edge) * factor, cloud=list(self.cloud) * factor)


@dataclass
class Network:
    """Uplink model.

    ``traces`` are per-second capacity series (in Mbps) that are assigned to edge sites cyclically.
    Each assigned series is started at a random offset, normalized to its mean and scaled to
    ``mean_mbps``. ``floor_fraction`` keeps the capacity above that fraction of the mean, and
    ``ewma`` is the weight of the online capacity estimator that schedulers may use.
    """

    traces: Sequence[np.ndarray]
    mean_mbps: float = 200.0
    floor_fraction: float = 0.0
    ewma: float = 0.3


@dataclass
class Scenario:
    """Everything the simulator needs besides the scheduler and the arrival process."""

    catalog: Catalog
    slowdown: np.ndarray
    topology: Topology
    network: Network
    slo_scale: float = 3.0
    compat: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.slowdown = np.asarray(self.slowdown, dtype=float)
        G, M = len(self.catalog.accelerator_types), len(self.catalog)
        if self.slowdown.shape != (G, M, M):
            raise ValueError(f"slowdown table must have shape {(G, M, M)}, got {self.slowdown.shape}")
        self.compat = np.isfinite(self.slowdown)

    @property
    def slo(self) -> np.ndarray:
        return self.catalog.slo(self.slo_scale)

    def with_(self, **changes) -> "Scenario":
        """Copy with selected fields of the scenario, topology or network replaced."""
        topo_keys = {"edge", "cloud", "max_colocation", "propagation_delay"}
        net_keys = {"traces", "mean_mbps", "floor_fraction", "ewma"}
        topo = replace(self.topology, **{k: v for k, v in changes.items() if k in topo_keys})
        net = replace(self.network, **{k: v for k, v in changes.items() if k in net_keys})
        rest = {k: v for k, v in changes.items() if k not in topo_keys | net_keys}
        return replace(self, topology=topo, network=net, **rest)
