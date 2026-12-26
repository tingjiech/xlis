"""Training loop of AdaptiveGate-XL with validation-based checkpoint selection."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ...sim import Simulator
from ...traces import rescale_arrivals
from .adaptivegate import AdaptiveGateXL, save_agents, state_dims
from .td3 import TD3


@dataclass
class TrainConfig:
    episodes: int = 70
    episode_seconds: float = 60.0
    rates: Sequence[float] = (20, 40, 60, 80, 100, 120)
    warmup_episodes: int = 3
    sigma: tuple[float, float] = (0.3, 0.05)
    epsilon: tuple[float, float] = (0.2, 0.02)
    anneal_fraction: float = 0.7
    late_penalty: float = -0.3
    validate_every: int = 3
    validate_after: int = 5
    validation: Sequence[tuple[int, float, float]] = ((9001, 60, 0.71), (9002, 100, 0.37))
    seed: int = 7
    sim_seed_base: int = 1000
    td3: dict = field(default_factory=dict)


def train(scenario, slowdown_for_episode: Callable[[int], np.ndarray], arrival_trace: np.ndarray,
          checkpoint: str, cfg: TrainConfig = TrainConfig(), log_path: str | None = None, verbose: bool = True) -> list[dict]:
    """Trains both agents and saves the best checkpoint according to held-out validation runs.

    Args:
        scenario: Scenario to train on.
        slowdown_for_episode: Returns the predicted slowdown table seen by the agents in episode ``k``.
        arrival_trace: Arrival times of the training trace (kept disjoint from evaluation traces).
        checkpoint: Output path of the best checkpoint.
    """
    M, G, C = len(scenario.catalog), len(scenario.catalog.accelerator_types), len(scenario.topology.cloud)
    du, dl = state_dims(M, G, C)
    upper = TD3(du, 4, seed=1, **cfg.td3)
    lower = TD3(dl, C + 1, seed=2, **cfg.td3)
    rng = np.random.default_rng(cfg.seed)
    log, best, t0 = [], -1.0, time.time()

    def run(policy, sim_seed, rate, offset):
        sim = Simulator(scenario, policy, rescale_arrivals(arrival_trace, rate, cfg.episode_seconds, offset), seed=sim_seed)
        return sim, sim.run()

    for ep in range(cfg.episodes):
        rate = int(rng.choice(list(cfg.rates)))
        frac = min(1.0, ep / (cfg.anneal_fraction * cfg.episodes))
        sigma = 1.0 if ep < cfg.warmup_episodes else cfg.sigma[0] + (cfg.sigma[1] - cfg.sigma[0]) * frac
        eps = cfg.epsilon[0] + (cfg.epsilon[1] - cfg.epsilon[0]) * frac
        policy = AdaptiveGateXL(slowdown_for_episode(ep), upper, lower, train=True, sigma=sigma, epsilon=eps,
                                late_penalty=cfg.late_penalty, seed=ep)
        sim, m = run(policy, cfg.sim_seed_base + ep, rate, float(rng.random()))
        n = policy.store_episode(sim)
        if ep >= cfg.warmup_episodes - 1:
            upper.update(min(n // 2, 6000))
            lower.update(min(n // 4, 3000))
        rec = dict(episode=ep, rate=rate, sigma=sigma, epsilon=eps, train_slo=m["slo"])
        if ep >= cfg.validate_after and (ep % cfg.validate_every == cfg.validate_every - 1 or ep == cfg.episodes - 1):
            scores = [run(AdaptiveGateXL(slowdown_for_episode(0), upper, lower), s, r, o)[1]["slo"] for s, r, o in cfg.validation]
            rec["val_slo"] = float(np.mean(scores))
            if rec["val_slo"] > best:
                best = rec["val_slo"]
                save_agents(upper, lower, checkpoint, episode=ep, val_slo=best)
                rec["saved"] = True
        rec["elapsed"] = time.time() - t0
        log.append(rec)
        if verbose:
            print(json.dumps(rec), flush=True)
    if log_path:
        with open(log_path, "w") as f:
            json.dump(log, f, indent=1)
    return log
