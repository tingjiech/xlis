"""Reproduces recorded results of the paper. Needs the datasets (``xlis download``); skipped otherwise."""
import os
from pathlib import Path

import pytest

DATA = Path(os.environ.get("XLIS_DATA", "data"))
CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "adaptivegate_xl.pt"
pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not (DATA / "gavel" / "simulation_throughputs.json").exists(), reason="datasets not downloaded")]

EXPECTED = {  # conversation trace, 120 req/s, seed 0
    "XLIS": 77.01775815089731,
    "Compute-IA": 62.97096683265996,
    "HEFT-Solo": 54.79188198816123,
    "CrossLayer-EFT": 73.61646152400638,
    "AdaptiveGate-XL": 70.63797801371794,
}


@pytest.mark.parametrize("policy", list(EXPECTED))
def test_main_result(policy, tmp_path_factory):
    if policy == "AdaptiveGate-XL":
        pytest.importorskip("torch")
    from xlis.experiments.sweep import DEFAULTS, run_point
    cache = tmp_path_factory.getbasetemp() / "cache"
    p = {**DEFAULTS, "study": "regression", "policy": policy, "trace": "conv", "rate": 120, "seed": 0}
    rec = run_point(p, data_dir=DATA, cache_dir=cache, checkpoint=str(CHECKPOINT))
    assert rec["slo"] == EXPECTED[policy]
