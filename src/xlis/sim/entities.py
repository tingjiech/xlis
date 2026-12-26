"""State objects manipulated by the simulator and inspected by schedulers."""
from __future__ import annotations

from ..interference import INF

# request states
NEW, QUEUED, RUNNING, UPLOADING, DONE, EXPIRED, REJECTED = (
    "new", "queued", "running", "uploading", "done", "expired", "rejected")


class Request:
    """One inference request.

    ``work`` is the remaining solo execution time on the accelerator it is bound to and
    ``bytes`` the remaining upload volume while it is being offloaded.
    """

    __slots__ = ("id", "model", "site", "arrival", "deadline", "work", "bytes", "accelerator",
                 "finish", "state", "path", "rate")

    def __init__(self, rid: int, model: int, site: int, arrival: float, deadline: float):
        self.id, self.model, self.site, self.arrival, self.deadline = rid, model, site, arrival, deadline
        self.work = 0.0
        self.bytes = 0.0
        self.accelerator = None
        self.finish = None
        self.state = NEW
        self.path = None
        self.rate = 0.0

    @property
    def on_time(self) -> bool:
        return self.finish is not None and self.finish <= self.deadline + 1e-9


class Accelerator:
    """An accelerator with a set of co-running requests and a wait queue.

    ``site`` is the edge site index, or -1 for accelerators in the cloud pool.
    """

    def __init__(self, index: int, type_index: int, site: int):
        self.index, self.type, self.site = index, type_index, site
        self.running: list[Request] = []
        self.queue: list[Request] = []
        self.next_event = INF

    @property
    def in_cloud(self) -> bool:
        return self.site == -1


class Uplink:
    """Edge-to-cloud link of one site; concurrent uploads share the capacity equally."""

    def __init__(self, site: int, capacity_Bps):
        self.site = site
        self.capacity = capacity_Bps
        self.flows: list[Request] = []
        self.next_event = INF

    def capacity_at(self, t: float) -> float:
        return self.capacity[int(t) % len(self.capacity)]
