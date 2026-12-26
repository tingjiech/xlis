"""Compare schedulers on a small synthetic deployment; runs without any downloads.

Two accelerator types, three models, three edge sites with fluctuating uplinks and a two-GPU cloud pool.
"""
import numpy as np

from xlis import Catalog, ModelSpec, Network, Scenario, Simulator, Topology
from xlis.sched import XLIS, CloudOnly, EdgeOnly, JoinShortestQueue, compute_ia, heft_solo
from xlis.traces import markov_capacity, poisson_arrivals


def build_scenario():
    catalog = Catalog(
        models=[
            ModelSpec("detector", payload_bytes=600_000, solo_time={"edge-gpu": 0.045, "dc-gpu": 0.015}),
            ModelSpec("classifier", payload_bytes=150_000, solo_time={"edge-gpu": 0.020, "dc-gpu": 0.008}),
            ModelSpec("ranker", payload_bytes=40_000, solo_time={"edge-gpu": 0.012, "dc-gpu": 0.010}),
        ],
        accelerator_types=["edge-gpu", "dc-gpu"],
    )
    # slowdown[g, i, j]: factor by which model i slows down next to model j on accelerator type g
    # (use np.inf for pairs that cannot share an accelerator)
    slowdown = np.array([
        [[1.9, 1.6, 1.3], [1.7, 1.5, 1.2], [1.4, 1.2, 1.1]],
        [[1.5, 1.3, 1.2], [1.3, 1.2, 1.1], [1.2, 1.1, 1.05]],
    ])
    return Scenario(
        catalog,
        slowdown,
        Topology(edge=["edge-gpu"] * 3, cloud=["dc-gpu"] * 2, max_colocation=2, propagation_delay=0.01),
        # relative capacity levels; each site's series is normalized to its mean and scaled to mean_mbps
        Network(traces=[markov_capacity([0.3, 1.0, 1.7], seed=1), markov_capacity([0.5, 1.5], seed=2)], mean_mbps=200),
        slo_scale=5.0,
    )


if __name__ == "__main__":
    scenario = build_scenario()
    S = scenario.slowdown
    arrivals = poisson_arrivals(rate=140, duration=120, seed=0)
    schedulers = [EdgeOnly(), CloudOnly(), JoinShortestQueue(), heft_solo(scenario.compat), compute_ia(S), XLIS(S)]
    print(f"{'scheduler':12s} {'SLO %':>6s} {'late %':>7s} {'dropped %':>9s} {'offload %':>9s} {'P99 ms':>7s}")
    for s in schedulers:
        m = Simulator(scenario, s, arrivals, seed=0).run()
        print(f"{s.name:12s} {m['slo']:6.1f} {m['late']:7.1f} {m['drop']:9.1f} {m['offload']:9.1f} {1000 * m['p99']:7.0f}")
