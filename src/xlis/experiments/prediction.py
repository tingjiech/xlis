"""Evaluation protocols of interference predictors and envelope calibrators on the Gavel tensor.

* ``random``: a random fraction of unordered pairs is profiled on every GPU type;
* ``new-device``: one GPU type has a small fraction of its pairs profiled, the others half;
* ``new-workload``: one workload has only a few profiled partners per GPU type, the others half;
* ``conformal``: empirical coverage of the SPF-X envelope for several target levels;
* ``calibration``: device-level, Mondrian and shrunk group-conditional envelopes under the
  ``random``, ``new-device`` and ``new-workload`` protocols.
"""
from __future__ import annotations

import json

import numpy as np

from ..predict import (SPFX, AdditiveSP, DeviceMean, FeatureGBT, PerDeviceMF, coverage_report, device_margin,
                       mondrian_margin, pair_mask, prediction_metrics, shrunk_group_margin)


def _predictors(seed):
    return [DeviceMean(), AdditiveSP(), PerDeviceMF(seed=seed), FeatureGBT(), SPFX(seed=seed)]


def _plans(protocol, data, cfg):
    """Yields (tag, observed, test, seed) for a protocol."""
    Y, valid = data.Y, data.valid
    G, n, _ = Y.shape
    if protocol == "random":
        for rho in cfg["fractions"]:
            for seed in cfg["seeds"]:
                obs = valid & pair_mask(np.random.default_rng(cfg.get("seed_offset", 0) + seed), Y.shape, rho)
                yield f"{rho}", obs, valid & ~obs, seed
    elif protocol == "new-device":
        for g in range(G):
            for rho in cfg["fractions"]:
                for seed in cfg["seeds"]:
                    rng = np.random.default_rng(100 + seed)
                    obs = valid & pair_mask(rng, Y.shape, 0.5)
                    obs[g] = valid[g] & pair_mask(rng, Y.shape, rho)[g]
                    test = np.zeros_like(valid)
                    test[g] = valid[g] & ~obs[g]
                    yield f"{data.gavel.accelerator_types[g]}|{rho}", obs, test, seed
    elif protocol == "new-workload":
        for seed in cfg["seeds"]:
            rng = np.random.default_rng(200 + seed)
            for w in range(n):
                obs = valid & pair_mask(rng, Y.shape, 0.5)
                obs[:, w, :] = False
                obs[:, :, w] = False
                partners = rng.choice(n, cfg.get("partners", 3), replace=False)
                for g in range(G):
                    obs[g, w, partners] = valid[g, w, partners]
                    obs[g, partners, w] = valid[g, partners, w]
                test = np.zeros_like(valid)
                test[:, w, :] = valid[:, w, :]
                test[:, :, w] |= valid[:, :, w]
                test &= ~obs
                yield "", obs, test, seed
    else:
        raise ValueError(protocol)


def evaluate_predictors(data, protocol, cfg) -> dict:
    out = {}
    for tag, obs, test, seed in _plans(protocol, data, cfg):
        for model in _predictors(seed):
            P = model.fit(data.Y, obs, data.features).predict()
            out.setdefault("|".join(x for x in (tag, model.name) if x), []).append(prediction_metrics(data.Y, P, test))
    return out


def evaluate_conformal(data, cfg) -> dict:
    out = {}
    for rho in cfg["fractions"]:
        for seed in cfg["seeds"]:
            obs = data.valid & pair_mask(np.random.default_rng(300 + seed), data.Y.shape, rho)
            test = data.valid & ~obs
            for alpha in cfg["alphas"]:
                m = SPFX(seed=seed, alpha=alpha).fit(data.Y, obs, data.features)
                U = np.maximum(m.upper(), 0)
                out.setdefault(f"{rho}|{alpha}", []).append(dict(
                    cov=float(np.mean(data.Y[test] <= U[test])),
                    width=float(np.mean(np.exp(U[test]) - np.exp(np.maximum(m.predict()[test], 0))))))
    return out


def evaluate_calibration(data, cfg) -> dict:
    groups = np.array([sorted(set(data.gavel.families)).index(f) for f in data.gavel.families])
    alpha, out = cfg.get("alpha", 0.1), {}
    plans = [("random", dict(fractions=cfg["fractions"], seeds=cfg["seeds"], seed_offset=300)),
             ("new-device", dict(fractions=[cfg.get("new_device_fraction", 0.1)], seeds=cfg["seeds"])),
             ("new-workload", dict(seeds=cfg["workload_seeds"]))]
    for protocol, pc in plans:
        for tag, obs, test, seed in _plans(protocol, data, pc):
            m = SPFX(seed=seed, alpha=alpha).fit(data.Y, obs, data.features)
            margins = dict(device=device_margin(m.residuals, obs, alpha),
                           mondrian=mondrian_margin(m.residuals, obs, groups, alpha),
                           hacc=shrunk_group_margin(m.residuals, obs, groups, alpha))
            for name, Q in margins.items():
                key = "|".join(x for x in (protocol, tag, name) if x)
                out.setdefault(key, []).append(coverage_report(data.Y, m.predict(), Q, test, groups))
    return out


def run(data, protocol, cfg, out_path) -> dict:
    if protocol == "conformal":
        res = evaluate_conformal(data, cfg)
    elif protocol == "calibration":
        res = evaluate_calibration(data, cfg)
    else:
        res = evaluate_predictors(data, protocol, cfg)
    with open(out_path, "w") as f:
        json.dump(res, f)
    return res


def summary(res: dict, metric: str = "mape") -> dict:
    return {k: float(np.nanmean([x[metric] for x in v])) for k, v in res.items()}
