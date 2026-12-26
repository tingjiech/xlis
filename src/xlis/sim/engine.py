"""Event-driven fluid simulator of cloud-edge inference with co-location and uplink sharing.

Between events every running request progresses at rate ``1 / slowdown`` (slowdowns taken from the
scenario's ground-truth table) and every upload at an equal share of its uplink's current capacity.
The integration is exact between events: request starts and completions, upload completions,
capacity changes at second boundaries, arrivals, and arrivals of offloaded requests in the cloud.
"""
from __future__ import annotations

import heapq
import math
import time
from typing import Sequence

import numpy as np

from ..interference import INF, compose
from ..scenario import Scenario
from .entities import (DONE, EXPIRED, QUEUED, REJECTED, RUNNING, UPLOADING, Accelerator, Request,
                       Uplink)
from .metrics import summarize

LOCAL, OFFLOAD, REJECT = "local", "cloud", "reject"


class Simulator:
    """Runs one scheduler on one scenario and one arrival sequence.

    Args:
        scenario: Hardware, network and workload description.
        scheduler: Object implementing ``dispatch``, ``bind`` and ``select`` (see ``xlis.sched.Scheduler``).
        arrivals: Sorted arrival times in seconds.
        seed: Seeds the assignment of requests to models and sites and the uplink trace offsets.
        model_mix: Optional popularity distribution over the catalog (uniform by default).
    """

    def __init__(self, scenario: Scenario, scheduler, arrivals: Sequence[float], seed: int = 0,
                 model_mix: Sequence[float] | None = None):
        self.scenario, self.scheduler = scenario, scheduler
        cat, topo, net = scenario.catalog, scenario.topology, scenario.network
        rng = np.random.default_rng(seed)
        self.accelerators: list[Accelerator] = []
        for e, g in enumerate(topo.edge):
            self.accelerators.append(Accelerator(len(self.accelerators), cat.type_index(g), e))
        for g in topo.cloud:
            self.accelerators.append(Accelerator(len(self.accelerators), cat.type_index(g), -1))
        self.local = {e: self.accelerators[e] for e in range(len(topo.edge))}
        self.cloud = [a for a in self.accelerators if a.in_cloud]
        self.uplinks: list[Uplink] = []
        for e in range(len(topo.edge)):
            raw = net.traces[e % len(net.traces)]
            off = rng.integers(0, len(raw))
            cap = np.roll(raw, -off) / raw.mean() * net.mean_mbps * 1e6 / 8
            self.uplinks.append(Uplink(e, np.maximum(cap, net.floor_fraction * cap.mean() + 1.0)))
        self.K = topo.max_colocation
        self.delay = topo.propagation_delay
        self.solo = cat.solo
        self.payload = cat.payload
        self.compat = scenario.compat
        self.slo = scenario.slo
        n, M = len(arrivals), len(cat)
        models = rng.integers(0, M, n) if model_mix is None else rng.choice(M, n, p=model_mix)
        sites = rng.integers(0, len(topo.edge), n)
        self.requests = [Request(i, int(models[i]), int(sites[i]), float(arrivals[i]),
                                 float(arrivals[i] + self.slo[models[i]])) for i in range(n)]
        self.now = 0.0
        self._cloud_arrivals: list = []
        self.completed: list[Request] = []
        self.n_expired = 0
        self.n_rejected = 0
        self.capacity_estimate = [u.capacity_at(0) for u in self.uplinks]
        self._ewma = net.ewma
        self._S = scenario.slowdown
        self.decision_times: list[float] = []

    # ------------------------------------------------------------------ dynamics
    def _set_rates(self, acc: Accelerator) -> None:
        ms = [r.model for r in acc.running]
        for k, r in enumerate(acc.running):
            r.rate = 1.0 / compose(self._S, acc.type, r.model, ms[:k] + ms[k + 1:])
        acc.next_event = self.now + min((r.work / r.rate for r in acc.running), default=INF)

    def _set_flow_rates(self, link: Uplink) -> None:
        c = link.capacity_at(self.now)
        n = len(link.flows)
        for r in link.flows:
            r.rate = c / n
        nxt = math.floor(self.now + 1e-9) + 1.0
        link.next_event = min(nxt, self.now + min((r.bytes / r.rate for r in link.flows), default=INF)) if link.flows else INF

    def _advance(self, t1: float) -> None:
        dt = t1 - self.now
        if dt > 0:
            for acc in self.accelerators:
                for r in acc.running:
                    r.work -= r.rate * dt
            for link in self.uplinks:
                for r in link.flows:
                    r.bytes -= r.rate * dt
            if math.floor(t1) > math.floor(self.now):
                a = self._ewma
                for e, link in enumerate(self.uplinks):
                    self.capacity_estimate[e] = (1 - a) * self.capacity_estimate[e] + a * link.capacity_at(math.floor(t1) - 1)
        self.now = t1

    def _enqueue(self, req: Request, acc: Accelerator) -> None:
        req.accelerator = acc
        req.state = QUEUED
        req.work = self.solo[req.model, acc.type]
        acc.queue.append(req)
        self._start(acc)

    def _start(self, acc: Accelerator) -> None:
        while len(acc.running) < self.K and acc.queue:
            req = self.scheduler.select(self, acc)
            if req is None:
                break
            acc.queue.remove(req)
            if self.now > req.deadline:
                self.n_expired += 1
                req.state = EXPIRED
                continue
            req.state = RUNNING
            acc.running.append(req)
        self._set_rates(acc)

    def _complete(self, acc: Accelerator, req: Request) -> None:
        acc.running.remove(req)
        req.state = DONE
        req.finish = self.now + (self.delay if acc.in_cloud else 0.0)
        self.completed.append(req)

    def _timed(self, fn, req):
        t0 = time.perf_counter()
        out = fn(self, req)
        self.decision_times.append(time.perf_counter() - t0)
        return out

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict:
        reqs, i, n = self.requests, 0, len(self.requests)
        while True:
            ta = reqs[i].arrival if i < n else INF
            th = self._cloud_arrivals[0][0] if self._cloud_arrivals else INF
            td = min(a.next_event for a in self.accelerators)
            tl = min(u.next_event for u in self.uplinks) if any(u.flows for u in self.uplinks) else INF
            t = min(ta, th, td, tl)
            if t == INF:
                break
            self._advance(t)
            for acc in self.accelerators:
                if acc.next_event <= t + 1e-12:
                    for r in [r for r in acc.running if r.work <= 1e-9]:
                        self._complete(acc, r)
                    self._start(acc)
            for link in self.uplinks:
                if link.flows and link.next_event <= t + 1e-12:
                    for r in [r for r in link.flows if r.bytes <= 1e-3]:
                        link.flows.remove(r)
                        heapq.heappush(self._cloud_arrivals, (t + self.delay, r.id))
                    self._set_flow_rates(link)
            while self._cloud_arrivals and self._cloud_arrivals[0][0] <= t + 1e-12:
                _, rid = heapq.heappop(self._cloud_arrivals)
                req = reqs[rid]
                acc = self._timed(self.scheduler.bind, req)
                if acc is None:
                    self.n_rejected += 1
                    req.state = REJECTED
                else:
                    self._enqueue(req, acc)
            if ta <= t:
                req = reqs[i]
                i += 1
                decision = self._timed(self.scheduler.dispatch, req)
                if decision == REJECT:
                    self.n_rejected += 1
                    req.state = REJECTED
                elif decision == LOCAL:
                    req.path = LOCAL
                    self._enqueue(req, self.local[req.site])
                else:
                    req.path = OFFLOAD
                    link = self.uplinks[req.site]
                    req.bytes = self.payload[req.model]
                    req.state = UPLOADING
                    link.flows.append(req)
                    self._set_flow_rates(link)
        return summarize(self)
