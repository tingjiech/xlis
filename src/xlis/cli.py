"""Command-line interface: ``xlis <command> --help`` for details."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def _download(a):
    from .datasets import download
    download(a.data, training_trace=a.training_trace, keep_raw=a.keep_raw, force=a.force)


def _estimates(a):
    from .paper import EstimateStore, load_data
    store = EstimateStore(load_data(a.data), a.cache)
    for rho in a.rho:
        for seed in range(a.seeds):
            store.get(rho, seed)
            print(f"estimates rho={rho} seed={seed} ready")


def _predict(a):
    from .experiments import prediction
    from .paper import load_data
    cfg = yaml.safe_load(open(a.config))
    data = load_data(a.data)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for protocol in a.protocol:
        res = prediction.run(data, protocol, cfg[protocol], Path(a.out) / f"prediction_{protocol}.json")
        metric = {"conformal": "cov", "calibration": "cov"}.get(protocol, "mape")
        for k, v in prediction.summary(res, metric).items():
            print(f"{protocol:12s} {k:40s} {metric}={v:.3f}")


def _run(a):
    from .experiments import run_config
    for cfg in a.config:
        run_config(cfg, a.out, a.data, a.cache, a.checkpoint, a.workers)


def _train(a):
    from .paper import EstimateStore, arrival_trace, build_scenario, load_data
    from .sched.rl.train import TrainConfig, train
    cfg = yaml.safe_load(open(a.config)) if a.config else {}
    data = load_data(a.data)
    store = EstimateStore(data, a.cache)
    rho = cfg.pop("rho", 0.3)
    tc = TrainConfig(**cfg)
    Path(a.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    train(build_scenario(data), lambda ep: store.get(rho, ep % 3), arrival_trace(data, "train2024"), a.checkpoint, tc,
          log_path=a.log)


def _report(a):
    from .experiments import load_records, pivot, to_markdown
    where = dict(kv.split("=", 1) for kv in a.where)
    table, rows, cols = pivot(load_records(*a.results), a.rows, a.cols, a.metric, where)
    print(to_markdown(table, rows, cols, fmt="{:." + str(a.digits) + "f}", rows_label=a.rows))


def _figures(a):
    from . import plotting
    from .experiments import load_records
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def have(*names):
        return all((res / n).exists() for n in names)

    if a.data_figure:
        from .paper import load_data
        plotting.measurements(load_data(a.data), out / "measurements.png")
    if have("main.jsonl"):
        main = [r for r in load_records(res / "main.jsonl") if r["duration"] == 180]
        plotting.main_results(main, out / "main_results.png")
        if (res / "requests").exists():
            plotting.request_traces(res / "requests", out / "request_traces.png")
    if have("ablation.jsonl"):
        plotting.ablation(load_records(res / "ablation.jsonl"), out / "ablation.png")
    if have("sensitivity.jsonl"):
        plotting.sensitivity(load_records(res / "sensitivity.jsonl"), out / "sensitivity.png")
    if have("robustness.jsonl"):
        plotting.robustness(load_records(res / "robustness.jsonl"), out / "robustness.png")
    if have("prediction_random.json", "prediction_new-device.json", "prediction_conformal.json"):
        load = lambda n: json.load(open(res / n))  # noqa: E731
        plotting.prediction(load("prediction_random.json"), load("prediction_new-device.json"),
                            load("prediction_conformal.json"), out / "prediction.png")
    if have("agent_training.json"):
        plotting.training_curve(json.load(open(res / "agent_training.json")), out / "agent_training.png")
    print(f"figures written to {out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="xlis", description="Cross-layer interference-aware scheduling for cloud-edge inference")
    p.add_argument("--data", default=None, help="data directory (default: $XLIS_DATA or ./data)")
    p.add_argument("--cache", default="cache", help="directory for cached interference estimates")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("download", help="fetch the public datasets")
    s.add_argument("--training-trace", action="store_true", help="also fetch the 2024 Azure trace used to train RL agents")
    s.add_argument("--keep-raw", action="store_true", help="keep the raw 2024 trace after extracting the training window")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=_download)

    s = sub.add_parser("estimates", help="precompute the interference estimates used by schedulers")
    s.add_argument("--rho", type=float, nargs="+", default=[0.3])
    s.add_argument("--seeds", type=int, default=3)
    s.set_defaults(fn=_estimates)

    s = sub.add_parser("predict", help="evaluate interference predictors and envelope calibration")
    s.add_argument("--config", default="configs/paper/prediction.yaml")
    s.add_argument("--protocol", nargs="+", default=["random", "new-device", "new-workload", "conformal", "calibration"],
                   choices=["random", "new-device", "new-workload", "conformal", "calibration"])
    s.add_argument("--out", default="results")
    s.set_defaults(fn=_predict)

    s = sub.add_parser("run", help="run scheduling sweeps from YAML configs")
    s.add_argument("config", nargs="+")
    s.add_argument("--out", default="results")
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--checkpoint", default=None, help="AdaptiveGate-XL checkpoint (overrides the config)")
    s.set_defaults(fn=_run)

    s = sub.add_parser("train-agent", help="train the AdaptiveGate-XL baseline")
    s.add_argument("--config", default="configs/paper/agent.yaml")
    s.add_argument("--checkpoint", default="checkpoints/adaptivegate_xl.pt")
    s.add_argument("--log", default="results/agent_training.json")
    s.set_defaults(fn=_train)

    s = sub.add_parser("report", help="pivot table of sweep results")
    s.add_argument("results", nargs="+")
    s.add_argument("--rows", default="policy")
    s.add_argument("--cols", default="rate")
    s.add_argument("--metric", default="slo")
    s.add_argument("--where", nargs="*", default=[], help="filters such as trace=conv study=main")
    s.add_argument("--digits", type=int, default=1)
    s.set_defaults(fn=_report)

    s = sub.add_parser("figures", help="render figures from results")
    s.add_argument("--results", default="results")
    s.add_argument("--out", default="figures")
    s.add_argument("--data-figure", action="store_true", help="also plot the measurement overview (needs the data)")
    s.set_defaults(fn=_figures)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
