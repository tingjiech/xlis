import numpy as np
import pytest

from xlis import Catalog, ModelSpec, Network, Scenario, Topology
from xlis.traces import constant_capacity


def make_scenario(edge=("a", "b"), cloud=("b", "b"), K=2, mbps=100.0, slo_scale=3.0, seed=0, infeasible=True):
    models = [
        ModelSpec("m0", 200_000, {"a": 0.040, "b": 0.020}, "f0", 8),
        ModelSpec("m1", 20_000, {"a": 0.015, "b": 0.010}, "f1", 16),
        ModelSpec("m2", 1_000_000, {"a": 0.080, "b": 0.030}, "f0", 32),
    ]
    cat = Catalog(models, ["a", "b"])
    rng = np.random.default_rng(seed)
    S = 1.0 + 1.5 * rng.random((2, 3, 3))
    if infeasible:
        S[0, 2, 2] = np.inf
    return Scenario(cat, S, Topology(list(edge), list(cloud), K, 0.01), Network([constant_capacity(mbps)], mbps), slo_scale)


@pytest.fixture
def scenario():
    return make_scenario()
