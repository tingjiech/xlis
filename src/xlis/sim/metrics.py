"""Summary metrics of a finished simulation."""
from __future__ import annotations

import numpy as np


def summarize(sim) -> dict:
    """SLO attainment, goodput, latency percentiles and violation breakdown (percentages of all requests)."""
    reqs = sim.requests
    n = len(reqs)
    lat = np.array([r.finish - r.arrival for r in sim.completed])
    ok = np.array([r.finish <= r.deadline + 1e-9 for r in sim.completed])
    span = max(r.arrival for r in reqs) - min(r.arrival for r in reqs)
    pct = (lambda q: float(np.percentile(lat, q))) if len(lat) else (lambda q: 0.0)

    def class_attainment(m):
        hits = [r.on_time for r in reqs if r.model == m]
        return 100.0 * np.mean(hits) if hits else float("nan")

    return dict(
        n=n,
        slo=100.0 * ok.sum() / n,
        goodput=ok.sum() / span if span > 0 else 0.0,
        p50=pct(50), p95=pct(95), p99=pct(99),
        mean=float(lat.mean()) if len(lat) else 0.0,
        drop=100.0 * (sim.n_expired + sim.n_rejected) / n,
        late=100.0 * (len(sim.completed) - ok.sum()) / n,
        offload=100.0 * np.mean([r.path == "cloud" for r in reqs]),
        per_class=[class_attainment(m) for m in range(len(sim.solo))],
        decision_us=1e6 * float(np.mean(sim.decision_times)) if sim.decision_times else 0.0,
    )


def request_log(sim) -> dict:
    """Per-request records: latency of served requests and (arrival, on-time) for every request."""
    return dict(latency=[float(r.finish - r.arrival) for r in sim.completed],
                ontime=[[float(r.arrival), bool(r.on_time)] for r in sim.requests])
