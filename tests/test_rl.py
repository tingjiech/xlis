import pytest

torch = pytest.importorskip("torch")

from xlis import Simulator  # noqa: E402
from xlis.sched.rl import TD3, AdaptiveGateXL, load_agents, save_agents, state_dims  # noqa: E402
from xlis.traces import poisson_arrivals  # noqa: E402


def test_agent_runs_learns_and_round_trips(scenario, tmp_path):
    du, dl = state_dims(len(scenario.catalog), 2, len(scenario.topology.cloud))
    upper, lower = TD3(du, 4, seed=0), TD3(dl, len(scenario.topology.cloud) + 1, seed=1)
    policy = AdaptiveGateXL(scenario.slowdown, upper, lower, train=True, sigma=0.3, epsilon=0.1)
    sim = Simulator(scenario, policy, poisson_arrivals(40, 10, seed=0), seed=0)
    sim.run()
    assert policy.store_episode(sim) > 0
    upper.update(5, batch=16)
    path = tmp_path / "agent.pt"
    save_agents(upper, lower, path)
    u2, l2 = load_agents(path)
    s = policy.upper_state(sim, sim.requests[0])
    assert (u2.act(s) == upper.act(s)).all()
