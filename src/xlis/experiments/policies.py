"""Named schedulers of the paper's evaluation, built from the estimates a deployment would have."""
from __future__ import annotations

import numpy as np

from ..interference import oblivious, perturb
from ..sched import XLIS, CloudOnly, EdgeOnly, EFTPlanner, JoinShortestQueue, compute_ia, heft_solo, net_aware

POLICIES = [
    "Edge-Only", "Cloud-Only", "JSQ", "HEFT-Solo", "Compute-IA", "Net-Aware", "AdaptiveGate-XL", "CrossLayer-EFT",
    "HACC-SPF", "XLIS", "XLIS-Oracle",
    # ablations of XLIS
    "w/o externality", "w/o co-location gate", "w/o early rejection", "w/o EDF (FIFO)", "w/o network model",
    "w/o compute model", "point-estimate gate", "envelope planning", "predictor: Device-Mean", "predictor: Additive-SP",
]

_agents: dict = {}


def make_policy(name: str, scenario, store, seed: int = 0, rho: float = 0.3, externality: float = 1.0,
                squeeze: float = 0.25, noise: float = 0.0, checkpoint: str | None = None):
    """Builds scheduler ``name``.

    Interference estimates come from ``store`` (profiling fraction ``rho``; three profiling draws are
    rotated over seeds). ``noise`` perturbs the point estimate and the envelope with the same
    log-normal draw.
    """
    est = lambda kind: store.get(rho, seed % 3, kind)  # noqa: E731
    S_hat, S_env = est("spfx"), est("spfx_env")
    if noise > 0:
        S_hat = perturb(S_hat, noise, np.random.default_rng(999 + seed))
        S_env = perturb(S_env, noise, np.random.default_rng(999 + seed))
    ones = oblivious(scenario.compat)
    full = dict(network="ps", externality=externality, squeeze=squeeze, gate=S_env, early_reject=True, discipline="edf")

    def variant(label, S=S_hat, **changes):
        return EFTPlanner(S, **{**full, **changes}, name=label)

    if name == "Edge-Only":
        return EdgeOnly()
    if name == "Cloud-Only":
        return CloudOnly()
    if name == "JSQ":
        return JoinShortestQueue()
    if name == "HEFT-Solo":
        return heft_solo(scenario.compat)
    if name == "Compute-IA":
        return compute_ia(S_hat)
    if name == "Net-Aware":
        return net_aware(scenario.compat)
    if name == "XLIS":
        return XLIS(S_hat, S_env, externality, squeeze)
    if name == "XLIS-Oracle":
        return XLIS(scenario.slowdown, scenario.slowdown, externality, squeeze, name="XLIS-Oracle")
    if name in ("CrossLayer-EFT", "w/o externality"):
        return variant(name, externality=0.0)
    if name == "HACC-SPF":
        return variant(name, gate=est("hacc_env"))
    if name == "AdaptiveGate-XL":
        from ..sched.rl import AdaptiveGateXL, load_agents
        if checkpoint not in _agents:
            _agents[checkpoint] = load_agents(checkpoint)
        return AdaptiveGateXL(S_hat, *_agents[checkpoint])
    if name == "w/o co-location gate":
        return variant(name, gate=None)
    if name == "w/o early rejection":
        return variant(name, early_reject=False)
    if name == "w/o EDF (FIFO)":
        return variant(name, discipline="fifo")
    if name == "w/o network model":
        return variant(name, network="nominal")
    if name == "w/o compute model":
        return variant(name, S=ones, gate=ones)
    if name == "point-estimate gate":
        return variant(name, gate=S_hat)
    if name == "envelope planning":
        return variant(name, S=S_env)
    if name == "predictor: Device-Mean":
        return variant(name, S=est("mean"), gate=est("mean"))
    if name == "predictor: Additive-SP":
        return variant(name, S=est("additive"), gate=est("additive"))
    raise KeyError(f"unknown policy {name!r}; known: {POLICIES}")
