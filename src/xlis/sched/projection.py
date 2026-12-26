"""Latency projections used by the model-based schedulers.

* ``project_accelerator`` integrates the co-location fluid model of one accelerator forward in time
  under predicted slowdowns, honouring the accelerator's start order and co-location gate.
* ``ps_completion_times`` gives the completion times of uploads that share a link fairly.
* ``colocation_gate`` decides whether a queued request should start next to the running ones now
  or wait for the earliest running request to finish.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..interference import INF, compatible, compose


def colocation_gate(S, g: int, running: Sequence[tuple], cand: tuple, t: float) -> bool:
    """True if starting ``cand`` now is preferable to waiting.

    ``running`` holds ``(model, remaining_work, deadline)`` of the co-running requests and ``cand`` the
    same triple for the candidate. The option that keeps more requests on time wins; ties go to the
    option with the smaller sum of completion times. With one running request the two-request fluid
    model is solved exactly; otherwise co-located completion times use the joint slowdown.
    """
    mc, wc, dc = cand
    if not running:
        return True
    ms = [r[0] for r in running]
    f_co = [t + r[1] * compose(S, g, r[0], [x for k, x in enumerate(ms) if k != i] + [mc]) for i, r in enumerate(running)]
    sc = compose(S, g, mc, ms)
    f_cand_co = t + wc * sc
    if len(running) == 1:
        tr, tc = f_co[0] - t, f_cand_co - t
        if tr <= tc:
            f_cand_co = t + tr + (wc - tr / sc)
        else:
            f_co[0] = t + tc + (running[0][1] - tc / S[g][running[0][0]][mc])
    f_wait = [t + r[1] * compose(S, g, r[0], [x for k, x in enumerate(ms) if k != i]) for i, r in enumerate(running)]
    first = min(f_wait)
    rest = [r[0] for r, f in zip(running, f_wait) if f > first]
    f_cand_wait = first + wc * compose(S, g, mc, rest)
    on_co = sum(f <= r[2] for f, r in zip(f_co, running)) + (f_cand_co <= dc)
    on_wait = sum(f <= r[2] for f, r in zip(f_wait, running)) + (f_cand_wait <= dc)
    if on_co != on_wait:
        return on_co > on_wait
    return sum(f_co) + f_cand_co <= sum(f_wait) + f_cand_wait


def project_accelerator(sim, acc, S, extra=None, t_join=None, discipline="fifo", gate=None, max_events=200) -> dict:
    """Projected completion time of every request on ``acc`` (``inf`` if it would expire).

    ``extra = (key, model, deadline)`` adds a hypothetical request that joins the queue at ``t_join``.
    """
    K, t, g = sim.K, sim.now, acc.type
    run = [[r.id, r.model, r.work, r.deadline] for r in acc.running]
    queue = [[r.id, r.model, sim.solo[r.model, g], r.deadline] for r in acc.queue]
    pending = None if extra is None else [extra[0], extra[1], sim.solo[extra[1], g], extra[2]]
    tj = t if t_join is None else max(t, t_join)
    fin = {}
    for _ in range(max_events):
        if pending is not None and tj <= t:
            queue.append(pending)
            pending = None
        while len(run) < K and queue:
            ms = [r[1] for r in run]
            cands = [x for x in queue if compatible(sim.compat, g, x[1], ms)]
            if not cands:
                break
            c = min(cands, key=lambda x: x[3]) if discipline == "edf" else cands[0]
            if t > c[3]:
                queue.remove(c)
                fin[c[0]] = INF
                continue
            if gate is not None and run and not colocation_gate(gate, g, [(r[1], r[2], r[3]) for r in run], (c[1], c[2], c[3]), t):
                break
            queue.remove(c)
            run.append(c)
        if not run:
            if pending is None:
                break
            t = tj
            continue
        ms = [r[1] for r in run]
        sds = [compose(S, g, r[1], ms[:k] + ms[k + 1:]) for k, r in enumerate(run)]
        dt = min(r[2] * sd for r, sd in zip(run, sds))
        if pending is not None and tj < t + dt:
            dt = tj - t
        for r, sd in zip(run, sds):
            r[2] -= dt / sd
        t += dt
        keep = []
        for r in run:
            if r[2] <= 1e-9:
                fin[r[0]] = t
            else:
                keep.append(r)
        run = keep
    for x in run + queue:
        fin.setdefault(x[0], INF)
    if pending is not None:
        fin[pending[0]] = INF
    return fin


def ps_completion_times(remaining: np.ndarray, capacity: float, t: float) -> np.ndarray:
    """Completion times of flows sharing a link of constant ``capacity`` under processor sharing."""
    order = np.argsort(remaining)
    out = np.empty(len(remaining))
    prev, tt, n = 0.0, t, len(remaining)
    for k, i in enumerate(order):
        tt += (remaining[i] - prev) * (n - k) / capacity
        prev = remaining[i]
        out[i] = tt
    return out
