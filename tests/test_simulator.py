import numpy as np
import pytest

from xlis import Simulator
from xlis.sched import XLIS, CloudOnly, EdgeOnly, JoinShortestQueue, compute_ia, heft_solo, net_aware
from xlis.traces import poisson_arrivals

from conftest import make_scenario


def test_single_request_runs_at_solo_speed(scenario):
    sim = Simulator(scenario, EdgeOnly(), [1.0], seed=3)
    sim.run()
    r = sim.requests[0]
    acc = sim.local[r.site]
    assert r.finish - r.arrival == pytest.approx(scenario.catalog.solo[r.model, acc.type])


def test_offload_latency_is_upload_plus_execution_plus_delays():
    scn = make_scenario(edge=("a",), cloud=("b",), mbps=80.0)
    sim = Simulator(scn, CloudOnly(), [0.25], seed=1)
    sim.run()
    r = sim.requests[0]
    upload = scn.catalog.payload[r.model] / (80.0 * 1e6 / 8)
    expected = upload + 2 * scn.topology.propagation_delay + scn.catalog.solo[r.model, 1]
    assert r.finish - r.arrival == pytest.approx(expected, rel=1e-9)


def test_colocated_pair_of_same_model_shares_slowdown():
    scn = make_scenario(edge=("b",), cloud=("b",), infeasible=False)
    sim = Simulator(scn, EdgeOnly(), [0.0, 0.0], seed=0, model_mix=[1.0, 0.0, 0.0])
    sim.run()
    s, w = scn.slowdown[1, 0, 0], scn.catalog.solo[0, 1]
    for r in sim.requests:
        assert r.finish == pytest.approx(w * s)


@pytest.mark.parametrize("make", [EdgeOnly, CloudOnly, JoinShortestQueue,
                                  lambda s: heft_solo(s.compat), lambda s: compute_ia(s.slowdown),
                                  lambda s: net_aware(s.compat), lambda s: XLIS(s.slowdown)])
def test_every_request_reaches_a_terminal_state(scenario, make):
    policy = make() if make in (EdgeOnly, CloudOnly, JoinShortestQueue) else make(scenario)
    sim = Simulator(scenario, policy, poisson_arrivals(60, 20, seed=4), seed=4)
    m = sim.run()
    states = [r.state for r in sim.requests]
    assert set(states) <= {"done", "expired", "rejected"}
    assert m["slo"] == pytest.approx(100 * np.mean([r.on_time for r in sim.requests]))
    assert m["slo"] + m["late"] + m["drop"] == pytest.approx(100.0)


def test_simulation_is_deterministic(scenario):
    arr = poisson_arrivals(50, 15, seed=2)
    a = Simulator(scenario, XLIS(scenario.slowdown), arr, seed=9).run()
    b = Simulator(scenario, XLIS(scenario.slowdown), arr, seed=9).run()
    a.pop("decision_us"), b.pop("decision_us")  # wall-clock time
    assert a == b


def test_infeasible_pairs_are_never_colocated():
    scn = make_scenario(edge=("a",), cloud=("b",), infeasible=True)

    class Watch(EdgeOnly):
        def select(self, sim, acc):
            req = super().select(sim, acc)
            if req is not None:
                for r in acc.running:
                    assert sim.compat[acc.type][req.model][r.model]
            return req

    Simulator(scn, Watch(), poisson_arrivals(80, 10, seed=5), seed=5, model_mix=[0.0, 0.2, 0.8]).run()
