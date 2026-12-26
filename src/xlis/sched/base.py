"""Scheduler interface.

A scheduler makes three kinds of decisions, each called by the simulator:

* ``dispatch(sim, req)`` when a request arrives at its edge site: returns ``"local"``,
  ``"cloud"`` (offload over the site's uplink) or ``"reject"``.
* ``bind(sim, req)`` when an offloaded request reaches the cloud: returns a cloud accelerator,
  or ``None`` to reject it.
* ``select(sim, acc)`` whenever accelerator ``acc`` has a free co-location slot: returns the queued
  request to start next, or ``None`` to leave the slot idle for now.

Requests whose deadline has passed when they are selected are discarded by the simulator.
"""
from __future__ import annotations

from ..interference import compatible
from ..sim.engine import LOCAL, OFFLOAD, REJECT

__all__ = ["Scheduler", "LOCAL", "OFFLOAD", "REJECT"]


class Scheduler:
    """Base class with FIFO (or EDF) start order and least-loaded cloud binding."""

    name = "scheduler"
    discipline = "fifo"

    def dispatch(self, sim, req) -> str:
        raise NotImplementedError

    def select(self, sim, acc):
        running = [r.model for r in acc.running]
        queue = sorted(acc.queue, key=lambda r: r.deadline) if self.discipline == "edf" else acc.queue
        for req in queue:
            if compatible(sim.compat, acc.type, req.model, running):
                return req
        return None

    def bind(self, sim, req):
        # least-loaded cloud accelerator; ties go to the faster accelerator for this model
        return min(sim.cloud, key=lambda a: (len(a.running) + len(a.queue), sim.solo[req.model, a.type]))
