"""Earliest-finish-time planners and the XLIS scheduler.

``EFTPlanner`` places every request on the option (local accelerator or offload) with the smallest
normalized projected finish time. Its options switch on the components studied in the paper:

* ``slowdown``: slowdown table used for projections (``interference.oblivious`` for solo-latency planning);
* ``network``: ``"nominal"`` treats the uplink as uncontended at its mean capacity, ``"ps"`` projects
  processor sharing among the active uploads under the online capacity estimate;
* ``externality``: price per unit of harm imposed on requests already admitted (0 disables pricing);
* ``gate``: slowdown table for the co-location gate (``None`` disables the gate);
* ``early_reject``: reject requests that are projected to miss their deadline everywhere;
* ``discipline``: ``"fifo"`` or ``"edf"`` start order on every accelerator.

``XLIS`` is the configuration with all components enabled.
"""
from __future__ import annotations

import numpy as np

from ..interference import INF, compatible, oblivious
from .base import LOCAL, OFFLOAD, REJECT, Scheduler
from .projection import colocation_gate, project_accelerator, ps_completion_times

_NEW = -1  # key of the hypothetical request in projections


class EFTPlanner(Scheduler):
    def __init__(self, slowdown, network="nominal", externality=0.0, squeeze=0.25, gate=None,
                 early_reject=False, discipline="fifo", name="EFT"):
        if network not in ("nominal", "ps"):
            raise ValueError("network must be 'nominal' or 'ps'")
        self.S = np.asarray(slowdown, dtype=float).tolist()
        self.gate = None if gate is None else np.asarray(gate, dtype=float).tolist()
        self.network, self.externality, self.squeeze = network, externality, squeeze
        self.early_reject, self.discipline, self.name = early_reject, discipline, name

    # ------------------------------------------------------------------ accelerator side
    def select(self, sim, acc):
        running = [r.model for r in acc.running]
        queue = sorted(acc.queue, key=lambda r: r.deadline) if self.discipline == "edf" else acc.queue
        for req in queue:
            if not compatible(sim.compat, acc.type, req.model, running):
                continue
            if self.gate is not None and acc.running and sim.now <= req.deadline:
                cand = (req.model, sim.solo[req.model, acc.type], req.deadline)
                if not colocation_gate(self.gate, acc.type, [(r.model, r.work, r.deadline) for r in acc.running], cand, sim.now):
                    return None
            return req
        return None

    # ------------------------------------------------------------------ externality
    def _harm(self, before: dict, after: dict, deadlines: dict) -> float:
        """Victims made late count 1; victims that stay on time pay the fraction of slack they lose."""
        h = 0.0
        for k, fb in before.items():
            if k == _NEW:
                continue
            fa, dl = after.get(k, INF), deadlines[k]
            if fb <= dl < fa:
                h += 1.0
            elif fb <= dl and fa > fb:
                h += self.squeeze * min(1.0, (fa - fb) / max(dl - fb, 1e-3))
        return h

    def _accelerator_option(self, sim, acc, req, t_join):
        after = project_accelerator(sim, acc, self.S, extra=(_NEW, req.model, req.deadline), t_join=t_join,
                                    discipline=self.discipline, gate=self.gate)
        harm = 0.0
        if self.externality > 0:
            before = project_accelerator(sim, acc, self.S, discipline=self.discipline, gate=self.gate)
            harm = self._harm(before, after, {r.id: r.deadline for r in acc.running + acc.queue})
        return after[_NEW], harm

    def _uplink_option(self, sim, req):
        """Projected upload completion of ``req`` and the harm it imposes on concurrent uploads."""
        t, link, b = sim.now, sim.uplinks[req.site], sim.payload[req.model]
        if self.network == "nominal":
            return t + b / link.capacity.mean(), 0.0
        C = sim.capacity_estimate[req.site]
        rem = np.array([x.bytes for x in link.flows] + [b])
        with_new = ps_completion_times(rem, C, t)
        harm = 0.0
        if self.externality > 0 and link.flows:
            without = ps_completion_times(rem[:-1], C, t)
            for x, a0, b0 in zip(link.flows, without, with_new[:-1]):
                est = b0 + 2 * sim.delay + sim.solo[x.model].min()
                est0 = a0 + 2 * sim.delay + sim.solo[x.model].min()
                if est0 <= x.deadline < est:
                    harm += 1.0
                elif est0 <= x.deadline:
                    harm += self.squeeze * min(1.0, (b0 - a0) / max(x.deadline - est0, 1e-3))
        return with_new[-1], harm

    def _cost(self, finish, harm, req):
        return (finish - req.arrival) / (req.deadline - req.arrival) + self.externality * harm

    def _best_cloud(self, sim, req, t_join):
        best = None
        for acc in sim.cloud:
            f, h = self._accelerator_option(sim, acc, req, t_join)
            f += sim.delay
            key = (f > req.deadline, self._cost(f, h, req) if f <= req.deadline else f)
            if best is None or key < best[0]:
                best = (key, acc, f, h)
        return best

    # ------------------------------------------------------------------ decisions
    def dispatch(self, sim, req):
        options = []
        f, h = self._accelerator_option(sim, sim.local[req.site], req, None)
        options.append((LOCAL, f, h))
        upload_done, h_net = self._uplink_option(sim, req)
        _, _, f_cloud, h_cloud = self._best_cloud(sim, req, upload_done + sim.delay)
        options.append((OFFLOAD, f_cloud, h_cloud + h_net))
        feasible = [o for o in options if o[1] <= req.deadline]
        if feasible:
            return min(feasible, key=lambda o: self._cost(o[1], o[2], req))[0]
        if self.early_reject:
            return REJECT
        return min(options, key=lambda o: o[1])[0]

    def bind(self, sim, req):
        _, acc, f, _ = self._best_cloud(sim, req, None)
        if f > req.deadline and self.early_reject:
            return None
        return acc


class XLIS(EFTPlanner):
    """Cross-layer interference-aware scheduler.

    Args:
        slowdown: Predicted slowdown table used for latency projection.
        envelope: Upper envelope of the slowdowns used by the co-location gate (defaults to ``slowdown``).
        externality: Price per unit of victim harm.
        squeeze: Weight of the slack-consumption term of the harm.
    """

    def __init__(self, slowdown, envelope=None, externality=1.0, squeeze=0.25, name="XLIS"):
        super().__init__(slowdown, network="ps", externality=externality, squeeze=squeeze,
                         gate=slowdown if envelope is None else envelope, early_reject=True,
                         discipline="edf", name=name)


def heft_solo(compat):
    return EFTPlanner(oblivious(compat), name="HEFT-Solo")


def compute_ia(slowdown):
    return EFTPlanner(slowdown, name="Compute-IA")


def net_aware(compat):
    return EFTPlanner(oblivious(compat), network="ps", name="Net-Aware")


def crosslayer_eft(slowdown, envelope=None):
    return XLIS(slowdown, envelope, externality=0.0, name="CrossLayer-EFT")
