"""AdaptiveGate-XL: a two-tier TD3 scheduler for cloud-edge inference.

The architecture follows AdaptiveGate (hierarchical reinforcement learning for API traffic
optimization), transferred to inference placement:

* the upper agent scores {local, offload, reject} for each arriving request and grants or withholds
  permission to co-locate it;
* the lower agent scores every cloud accelerator when an offloaded request arrives in the cloud and
  grants or withholds co-location permission.

States contain queue lengths and backlog, accelerator type, predicted interference with the current
co-runners, the SLO budget, the uplink capacity estimate and the number of active uploads.
Rewards: +1 for an on-time completion, ``late_penalty`` for a late or expired request, 0 for a rejection.
"""
from __future__ import annotations

import numpy as np
import torch

from ...interference import compatible
from ..base import LOCAL, OFFLOAD, REJECT, Scheduler
from .td3 import TD3

torch.set_num_threads(1)


def state_dims(n_models: int, n_types: int, n_cloud: int) -> tuple[int, int]:
    return n_models + n_types + 12, n_models + 1 + 4 * n_cloud


class AdaptiveGateXL(Scheduler):
    name = "AdaptiveGate-XL"
    discipline = "edf"

    def __init__(self, slowdown, upper: TD3, lower: TD3, train: bool = False, sigma: float = 0.0,
                 epsilon: float = 0.0, late_penalty: float = -0.3, seed: int = 0):
        self.S = np.asarray(slowdown, dtype=float).tolist()
        self.upper, self.lower = upper, lower
        self.train, self.sigma, self.epsilon, self.late_penalty = train, sigma, epsilon, late_penalty
        self.rng = np.random.default_rng(seed)
        self.colocate: dict[int, bool] = {}
        self._upper_log: list = []
        self._lower_log: list = []

    # ------------------------------------------------------------------ observations
    def _interference(self, acc, m: int) -> float:
        if not acc.running:
            return 0.0
        v = [self.S[acc.type][m][r.model] for r in acc.running]
        return 3.0 if not all(np.isfinite(v)) else min(max(v) - 1.0, 3.0)

    @staticmethod
    def _backlog(sim, acc) -> float:
        return sum(r.work for r in acc.running) + sum(sim.solo[r.model, acc.type] for r in acc.queue)

    def upper_state(self, sim, req) -> np.ndarray:
        M, G = sim.solo.shape
        L = sim.slo[req.model]
        acc, link = sim.local[req.site], sim.uplinks[req.site]
        f = np.zeros(M + G + 12, np.float32)
        f[req.model] = 1
        f[M + acc.type] = 1
        o = M + G
        f[o] = len(acc.running) / sim.K
        f[o + 1] = min(len(acc.queue) / 10, 3)
        f[o + 2] = np.log1p(self._backlog(sim, acc) / L)
        f[o + 3] = sim.solo[req.model, acc.type] / L
        f[o + 4] = self._interference(acc, req.model)
        f[o + 5] = np.log1p(sim.payload[req.model] / max(sim.capacity_estimate[req.site], 1.0) / L)
        f[o + 6] = min(len(link.flows) / 10, 3)
        cloud = sim.cloud
        f[o + 7] = min((len(c.running) + len(c.queue)) / sim.K for c in cloud)
        f[o + 8] = np.log1p(min(self._backlog(sim, c) for c in cloud) / L)
        f[o + 9] = min(sim.solo[req.model, c.type] for c in cloud) / L
        f[o + 10] = np.mean([self._interference(c, req.model) for c in cloud])
        f[o + 11] = np.log(L)
        return f

    def lower_state(self, sim, req) -> np.ndarray:
        M = sim.solo.shape[0]
        L = sim.slo[req.model]
        f = np.zeros(M + 1 + 4 * len(sim.cloud), np.float32)
        f[req.model] = 1
        f[M] = (req.deadline - sim.now) / L
        for k, c in enumerate(sim.cloud):
            f[M + 1 + 4 * k: M + 5 + 4 * k] = [(len(c.running) + len(c.queue)) / sim.K, np.log1p(self._backlog(sim, c) / L),
                                               sim.solo[req.model, c.type] / L, self._interference(c, req.model)]
        return f

    def _act(self, agent: TD3, s: np.ndarray) -> np.ndarray:
        d = agent.action_dim
        if self.train and (self.sigma >= 1.0 or self.rng.random() < self.epsilon):
            return self.rng.uniform(-1, 1, d).astype(np.float32)
        a = agent.act(s)
        if self.train:
            a = np.clip(a + self.rng.normal(0, self.sigma, d), -1, 1).astype(np.float32)
        return a

    # ------------------------------------------------------------------ decisions
    def dispatch(self, sim, req):
        s = self.upper_state(sim, req)
        a = self._act(self.upper, s)
        if self.train:
            self._upper_log.append((req.id, s, a))
        self.colocate[req.id] = a[3] > 0
        return (LOCAL, OFFLOAD, REJECT)[int(np.argmax(a[:3]))]

    def bind(self, sim, req):
        s = self.lower_state(sim, req)
        a = self._act(self.lower, s)
        if self.train:
            self._lower_log.append((req.id, s, a))
        self.colocate[req.id] = a[-1] > 0
        return sim.cloud[int(np.argmax(a[:len(sim.cloud)]))]

    def select(self, sim, acc):
        running = [r.model for r in acc.running]
        for req in sorted(acc.queue, key=lambda r: r.deadline):
            if not compatible(sim.compat, acc.type, req.model, running):
                continue
            if acc.running and not self.colocate.get(req.id, True) and sim.now <= req.deadline:
                continue
            return req
        return None

    # ------------------------------------------------------------------ learning
    def store_episode(self, sim) -> int:
        """Moves the transitions of a finished episode into the replay buffers; returns their number."""
        def reward(req):
            if req.state == "rejected":
                return 0.0
            return 1.0 if req.on_time else self.late_penalty

        for log, agent in ((self._upper_log, self.upper), (self._lower_log, self.lower)):
            if len(log) < 2:
                continue
            S = np.stack([x[1] for x in log])
            A = np.stack([x[2] for x in log])
            R = np.array([[reward(sim.requests[x[0]])] for x in log], np.float32)
            S2 = np.vstack([S[1:], S[-1:]])
            D = np.zeros((len(log), 1), np.float32)
            D[-1] = 1
            agent.add(S, A, R, S2, D)
        n = len(self._upper_log) + len(self._lower_log)
        self._upper_log, self._lower_log = [], []
        return n


def save_agents(upper: TD3, lower: TD3, path, **meta) -> None:
    torch.save(dict(upper=upper.actor.state_dict(), lower=lower.actor.state_dict(),
                    upper_dims=(upper.state_dim, upper.action_dim), lower_dims=(lower.state_dim, lower.action_dim), meta=meta), path)


def load_agents(path) -> tuple[TD3, TD3]:
    ckpt = torch.load(path)
    upper, lower = TD3(*ckpt["upper_dims"]), TD3(*ckpt["lower_dims"])
    upper.actor.load_state_dict(ckpt["upper"])
    lower.actor.load_state_dict(ckpt["lower"])
    return upper, lower
