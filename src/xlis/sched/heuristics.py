"""Placement heuristics that use no latency model."""
from __future__ import annotations

from .base import LOCAL, OFFLOAD, Scheduler


class EdgeOnly(Scheduler):
    """Serves every request on its local edge accelerator."""

    name = "Edge-Only"

    def dispatch(self, sim, req):
        return LOCAL


class CloudOnly(Scheduler):
    """Offloads every request and binds it to the least-loaded cloud accelerator."""

    name = "Cloud-Only"

    def dispatch(self, sim, req):
        return OFFLOAD


class JoinShortestQueue(Scheduler):
    """Joins the shorter of the local queue and the shortest cloud queue (counting uploads in flight)."""

    name = "JSQ"

    def dispatch(self, sim, req):
        acc = sim.local[req.site]
        local = len(acc.running) + len(acc.queue)
        inflight = sum(len(u.flows) for u in sim.uplinks) / len(sim.cloud)
        cloud = min(len(a.running) + len(a.queue) for a in sim.cloud) + inflight
        return LOCAL if local <= cloud else OFFLOAD
