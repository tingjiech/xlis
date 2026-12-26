"""Grid sweeps of scheduling experiments driven by YAML configurations.

A configuration contains global ``defaults`` and a list of ``studies``; each study defines a ``grid``
whose Cartesian product is run. Every grid point is a flat dictionary of parameters:

* workload: ``trace`` (``conv``, ``code`` or ``train2024``), ``rate`` (req/s), ``duration`` (s), ``seed``,
  ``mix`` (``uniform`` or ``zipf``);
* scenario: ``slo_scale``, ``mean_mbps``, ``max_colocation``, ``network`` (``default`` or ``harsh``),
  ``floor_fraction``, ``ewma``, ``scale`` (replicates the topology and multiplies the rate);
* policy: ``policy``, ``rho``, ``externality``, ``squeeze``, ``noise``.

Results are appended to ``<out>/<config name>.jsonl``; points already present are skipped, so an
interrupted sweep resumes where it stopped.
"""
from __future__ import annotations

import itertools
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import yaml

from ..paper import EstimateStore, arrival_window, build_scenario, load_data
from ..sim import Simulator, request_log
from .policies import make_policy

SCENARIO_KEYS = ("slo_scale", "mean_mbps", "max_colocation", "network", "floor_fraction", "ewma", "scale")
POLICY_KEYS = ("rho", "externality", "squeeze", "noise")
DEFAULTS = dict(trace="conv", rate=80, duration=180, seed=0, mix="uniform", slo_scale=3.0, mean_mbps=200.0,
                max_colocation=2, network="default", floor_fraction=0.0, ewma=0.3, scale=1, rho=0.3,
                externality=1.0, squeeze=0.25, noise=0.0)

_ctx: dict = {}


def _context(data_dir, cache_dir):
    key = (str(data_dir), str(cache_dir))
    if key not in _ctx:
        data = load_data(data_dir)
        _ctx[key] = (data, EstimateStore(data, cache_dir))
    return _ctx[key]


def expand(config: dict) -> list[dict]:
    points = []
    base = {**DEFAULTS, **config.get("defaults", {})}
    for study in config["studies"]:
        grid = study["grid"]
        keys = list(grid)
        for values in itertools.product(*(v if isinstance(v, list) else [v] for v in grid.values())):
            p = {**base, **study.get("defaults", {}), **dict(zip(keys, values)), "study": study["name"]}
            if "save_requests" in study and all(p.get(k) == v for k, v in study["save_requests"].items()):
                p["save_requests"] = True
            points.append(p)
    return points


def _key(p: dict) -> str:
    return json.dumps({k: v for k, v in sorted(p.items()) if k != "save_requests"}, sort_keys=True)


def run_point(p: dict, data_dir=None, cache_dir="cache", checkpoint=None, requests_dir=None) -> dict:
    data, store = _context(data_dir, cache_dir)
    scenario = build_scenario(data, **{k: p[k] for k in SCENARIO_KEYS})
    rate = p["rate"] * p["scale"]
    arrivals = arrival_window(data, p["trace"], rate, p["duration"], p["seed"])
    mix = None
    if p["mix"] == "zipf":
        mix = np.arange(1, len(scenario.catalog) + 1) ** -1.0
        mix = list(mix / mix.sum())
    policy = make_policy(p["policy"], scenario, store, p["seed"], checkpoint=checkpoint,
                         **{k: p[k] for k in POLICY_KEYS})
    sim = Simulator(scenario, policy, arrivals, seed=p["seed"], model_mix=mix)
    metrics = sim.run()
    if p.get("save_requests") and requests_dir is not None:
        Path(requests_dir).mkdir(parents=True, exist_ok=True)
        name = f"{p['study']}_{p['trace']}_{p['rate']}_{p['seed']}_{p['policy']}".replace("/", "-").replace(" ", "_")
        with open(Path(requests_dir) / f"{name}.json", "w") as f:
            json.dump(request_log(sim), f)
    return {**{k: v for k, v in p.items() if k != "save_requests"}, **metrics}


def _worker(args):
    p, kw = args
    return run_point(p, **kw)


def run_config(config_path, out_dir="results", data_dir=None, cache_dir="cache", checkpoint=None, workers: int = 1,
               verbose: bool = True) -> Path:
    with open(config_path) as f:
        config = yaml.safe_load(f)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{config['name']}.jsonl"
    done = set()
    if out.exists():
        with open(out) as f:
            done = {_key({k: v for k, v in json.loads(line).items() if k in DEFAULTS or k in ("policy", "study")})
                    for line in f}
    pending = [p for p in expand(config) if _key(p) not in done]
    if verbose:
        print(f"{config['name']}: {len(pending)} runs to do, {len(done)} already in {out}")
    checkpoint = checkpoint or config.get("checkpoint")
    kw = dict(data_dir=data_dir, cache_dir=cache_dir, checkpoint=checkpoint, requests_dir=out_dir / "requests")
    store = _context(data_dir, cache_dir)[1]
    for rho, s in sorted({(p["rho"], p["seed"] % 3) for p in pending}):
        store.get(rho, s)  # compute shared estimates before any worker starts
    jobs = [(p, kw) for p in pending]
    pool = mp.get_context("fork").Pool(workers) if workers > 1 and jobs else None
    try:
        results = pool.imap_unordered(_worker, jobs) if pool else map(_worker, jobs)
        with open(out, "a") as f:
            for k, rec in enumerate(results, 1):
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if verbose:
                    print(f"  [{k}/{len(pending)}] {rec['study']} {rec['policy']} {rec['trace']} rate={rec['rate']} "
                          f"seed={rec['seed']} slo={rec['slo']:.1f}", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    return out
