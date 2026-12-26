"""Figures of the paper, generated from sweep results and prediction results."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

COLORS = {"Edge-Only": "#9e9e9e", "Cloud-Only": "#795548", "JSQ": "#607d8b", "HEFT-Solo": "#2196f3",
          "Compute-IA": "#4caf50", "Net-Aware": "#9c27b0", "AdaptiveGate-XL": "#ff9800", "CrossLayer-EFT": "#00897b",
          "HACC-SPF": "#8d6e63", "XLIS": "#d32f2f", "XLIS-Oracle": "#000000"}
MARKERS = {"Edge-Only": "x", "Cloud-Only": "+", "JSQ": "v", "HEFT-Solo": "s", "Compute-IA": "^", "Net-Aware": "D",
           "AdaptiveGate-XL": "P", "CrossLayer-EFT": "X", "HACC-SPF": "h", "XLIS": "o", "XLIS-Oracle": "*"}
MAIN = ["HEFT-Solo", "Compute-IA", "Net-Aware", "AdaptiveGate-XL", "CrossLayer-EFT", "XLIS", "XLIS-Oracle"]
PREDICTORS = ["Additive-SP", "Per-Device MF", "Feature-GBT", "SPF-X"]
PRED_COLORS = dict(zip(PREDICTORS, ["#ff9800", "#2196f3", "#4caf50", "#d32f2f"]))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
                         "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 200})
    return plt


def _agg(records, by, metric="slo", **where):
    d = defaultdict(list)
    for r in records:
        if all(r.get(k) == v for k, v in where.items()):
            d[(r["policy"], r[by])].append(r[metric])
    return {k: float(np.mean(v)) for k, v in d.items()}


def _line(ax, xs, agg, policy, **kw):
    ax.plot(xs, [agg.get((policy, x), np.nan) for x in xs], marker=MARKERS.get(policy, "o"), ms=3.5,
            color=COLORS.get(policy), label=policy, lw=1.6 if policy == "XLIS" else 1, **kw)


def main_results(records, out, policies=MAIN):
    plt = _plt()
    rates = sorted({r["rate"] for r in records})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for k, trace in enumerate(["conv", "code"]):
        a = _agg(records, "rate", trace=trace)
        for p in policies:
            _line(axs[k], rates, a, p)
        axs[k].set(xlabel="arrival rate (req/s)", ylabel="SLO attainment (%)", title=f"({'ab'[k]}) Azure {trace} trace")
    a = _agg(records, "rate", "p99", trace="conv")
    for p in policies:
        _line(axs[2], rates, {k: v * 1000 for k, v in a.items()}, p)
    axs[2].set(yscale="log", xlabel="arrival rate (req/s)", ylabel="P99 latency of served (ms)", title="(c) tail latency, conv")
    h, lb = axs[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", ncol=len(policies), fontsize=6.3, bbox_to_anchor=(0.5, -0.01), frameon=False)
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(out, bbox_inches="tight")
    plt.close()


def request_traces(requests_dir, out, policies=("HEFT-Solo", "Compute-IA", "AdaptiveGate-XL", "CrossLayer-EFT", "XLIS"),
                   rate=80, seed=0, horizon=180):
    plt = _plt()
    d = Path(requests_dir)
    load = lambda trace, p: json.load(open(d / f"main_{trace}_{rate}_{seed}_{p}.json"))  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for p in policies:
        lat = np.sort(np.array(load("conv", p)["latency"]) * 1000)
        axs[0].plot(lat, np.arange(1, len(lat) + 1) / len(lat), color=COLORS[p], label=p)
    axs[0].set(xscale="log", xlabel="end-to-end latency (ms)", ylabel="CDF of served requests",
               title=f"(a) latency CDF, conv, {rate} req/s")
    axs[0].legend(fontsize=6)
    bins = np.arange(0, horizon + 1, 10)
    for p in policies:
        ot = load("code", p)["ontime"]
        ar, ok = np.array([x[0] for x in ot]), np.array([x[1] for x in ot], float)
        idx = np.digitize(ar, bins) - 1
        y = [ok[idx == b].mean() * 100 if (idx == b).any() else np.nan for b in range(len(bins) - 1)]
        axs[1].plot(bins[:-1] + 5, y, color=COLORS[p], marker=MARKERS[p], ms=3, label=p)
    ax2 = axs[1].twinx()
    ax2.bar(bins[:-1] + 5, np.histogram(ar, bins=bins)[0] / 10, width=9, alpha=0.15, color="k")
    ax2.set_ylabel("arrivals/s (bars)")
    ax2.grid(False)
    axs[1].set(xlabel="time (s)", ylabel="SLO attainment per 10 s (%)", title=f"(b) bursty code trace, {rate} req/s")
    axs[1].legend(fontsize=6, loc="lower left")
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()


def ablation(records, out, rates=(80, 120)):
    plt = _plt()
    order = list(dict.fromkeys(r["policy"] for r in records))
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x, w = np.arange(len(order)), 0.38
    lo = 100
    for k, rate in enumerate(rates):
        vals = [[r["slo"] for r in records if r["policy"] == p and r["rate"] == rate] for p in order]
        y, e = [np.mean(v) for v in vals], [np.std(v) for v in vals]
        lo = min(lo, min(y))
        ax.bar(x + (k - 0.5) * w, y, w, yerr=e, capsize=2, label=f"{rate} req/s", color=["#ef9a9a", "#c62828"][k % 2])
    labels = ["w/o externality (CrossLayer-EFT)" if o == "w/o externality" else o for o in order]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=6.8)
    ax.set(ylabel="SLO attainment (%)", ylim=(max(0, lo - 8), 100))
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()


def sensitivity(records, out):
    plt = _plt()
    panels = [("slo_scale", "SLO scale kappa", False), ("mean_mbps", "mean uplink (Mbps)", True),
              ("max_colocation", "co-location degree K", False), ("externality", "externality weight", False),
              ("rho", "profiled pair fraction", False)]
    fig, axs = plt.subplots(1, len(panels), figsize=(7.4, 2.2))
    for k, (key, label, logx) in enumerate(panels):
        rr = [r for r in records if r["study"] == key]
        xs = sorted({r[key] for r in rr})
        a = _agg(rr, key)
        for p in dict.fromkeys(r["policy"] for r in rr):
            _line(axs[k], xs, a, p)
        if logx:
            axs[k].set_xscale("log")
            axs[k].set_xticks(xs)
            axs[k].set_xticklabels([str(int(v)) for v in xs], fontsize=6)
            axs[k].minorticks_off()
        if key == "externality":
            axs[k].set_xscale("symlog", linthresh=0.25)
        axs[k].set(xlabel=label, title=f"({'abcde'[k]})")
    axs[0].set_ylabel("SLO attainment (%)")
    axs[0].legend(fontsize=5.5)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()


def robustness(records, out):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    rr = [r for r in records if r["study"] == "noise"]
    xs = sorted({r["noise"] for r in rr})
    a = _agg(rr, "noise")
    for p in dict.fromkeys(r["policy"] for r in rr):
        _line(axs[0], xs, a, p)
    axs[0].set(xlabel="predictor noise sigma (log-space)", ylabel="SLO attainment (%)", title="(a) prediction error")
    axs[0].legend(fontsize=6)
    rr = [r for r in records if r["study"] == "network"]
    pols = list(dict.fromkeys(r["policy"] for r in rr))
    nets = list(dict.fromkeys(r["network"] for r in rr))
    w = 0.8 / len(pols)
    for k, p in enumerate(pols):
        y = [np.mean([r["slo"] for r in rr if r["policy"] == p and r["network"] == n]) for n in nets]
        axs[1].bar(np.arange(len(nets)) + (k - (len(pols) - 1) / 2) * w, y, w, color=COLORS[p], label=p)
    axs[1].set_xticks(range(len(nets)))
    axs[1].set_xticklabels(nets)
    axs[1].set(title="(b) network regime", ylim=(60, 108))
    axs[1].legend(fontsize=5.5, ncol=2, loc="upper center")
    rr = [r for r in records if r["study"] == "mix"]
    pols = list(dict.fromkeys(r["policy"] for r in rr))
    axs[2].bar(range(len(pols)), [np.mean([r["slo"] for r in rr if r["policy"] == p]) for p in pols],
               color=[COLORS[p] for p in pols])
    axs[2].set_xticks(range(len(pols)))
    axs[2].set_xticklabels(pols, rotation=20, fontsize=6.5)
    axs[2].set(title="(c) Zipf model popularity", ylim=(60, 100))
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()


def prediction(random_res, device_res, conformal_res, out, accelerator_types=("k80", "p100", "v100")):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    fracs = sorted({float(k.split("|")[0]) for k in random_res})
    for m in PREDICTORS:
        axs[0].plot(fracs, [np.mean([x["mape"] for x in random_res[f"{r}|{m}"]]) for r in fracs], marker="o", ms=3,
                    color=PRED_COLORS[m], label=m)
    axs[0].set(xlabel="fraction of profiled pairs", ylabel="MAPE of slowdown (%)", title="(a) random profiling budget")
    axs[0].legend(fontsize=6)
    x, w = np.arange(len(accelerator_types)), 0.2
    for k, m in enumerate(PREDICTORS):
        y = [np.mean([v["mape"] for v in device_res[f"{g}|0.1|{m}"]]) for g in accelerator_types]
        axs[1].bar(x + (k - 1.5) * w, y, w, color=PRED_COLORS[m])
    axs[1].set_xticks(x)
    axs[1].set_xticklabels([g.upper() for g in accelerator_types])
    axs[1].set(ylabel="MAPE (%)", title="(b) new accelerator, 10% profiled")
    fr = sorted({float(k.split("|")[0]) for k in conformal_res})
    al = sorted({float(k.split("|")[1]) for k in conformal_res})
    for r, mk in zip(fr, "os^D"):
        axs[2].plot([1 - a for a in al], [np.mean([v["cov"] for v in conformal_res[f"{r}|{a}"]]) for a in al], marker=mk,
                    label=f"profiled {int(r * 100)}%")
    axs[2].plot([0.75, 0.97], [0.75, 0.97], "k--", lw=0.8, label="ideal")
    axs[2].set(xlabel="target coverage 1-alpha", ylabel="empirical coverage", title="(c) conformal envelope")
    axs[2].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()


def training_curve(log, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    ax.plot([r["episode"] for r in log], [r["train_slo"] for r in log], ".", color="#ff9800", ms=4,
            label="training episode (with exploration)")
    v = [r for r in log if "val_slo" in r]
    ax.plot([r["episode"] for r in v], [r["val_slo"] for r in v], "-o", color="k", ms=3, label="held-out validation")
    ax.set(xlabel="episode", ylabel="SLO attainment (%)")
    ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()


def measurements(data, out):
    """Slowdown heatmaps of the served models, distribution of all measured slowdowns, solo-latency
    heterogeneity, and uplink capacity samples."""
    plt = _plt()
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    short = [m.name.replace("ResNet-", "R").replace(" (batch size ", "-b").replace("Transformer", "TF")
             .replace("Recommendation", "Rec").rstrip(")") for m in data.catalog.models]
    S, types = data.slowdown, data.catalog.accelerator_types
    for g in range(len(types)):
        ax = fig.add_subplot(gs[0, g])
        ax.imshow(np.where(np.isfinite(S[g]), S[g], np.nan), cmap="OrRd", vmin=1, vmax=3.5)
        ax.grid(False)
        ax.set_xticks(range(len(short)))
        ax.set_xticklabels(short, rotation=90, fontsize=6)
        ax.set_yticks(range(len(short)))
        ax.set_yticklabels(short if g == 0 else [], fontsize=6)
        ax.set_title(f"{types[g].upper()}: slowdown of row | col")
        for i in range(len(short)):
            for j in range(len(short)):
                ax.text(j, i, "OOM" if not np.isfinite(S[g, i, j]) else f"{S[g, i, j]:.1f}", ha="center", va="center", fontsize=4.5)
    N = data.gavel.throughput
    ax = fig.add_subplot(gs[1, 0])
    for g in range(len(types)):
        xs = np.sort(1 / N[g][N[g] > 0])
        ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), label=types[g].upper())
    ax.set(xlabel="pairwise slowdown", ylabel="CDF", title="(d) all measured pairs")
    ax.legend()
    ax = fig.add_subplot(gs[1, 1])
    ratio = data.catalog.solo / data.catalog.solo.min(1, keepdims=True)
    x, w = np.arange(len(short)), 0.27
    for g in range(len(types)):
        ax.bar(x + (g - 1) * w, ratio[:, g], w, label=types[g].upper())
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=90, fontsize=6)
    ax.set(yscale="log", ylabel="solo time / best", title="(e) heterogeneity of solo latency")
    ax.legend(fontsize=6)
    ax = fig.add_subplot(gs[1, 2])
    for t in ("Verizon-LTE-driving.up", "TMobile-LTE-driving.up", "ATT-LTE-driving.up"):
        ax.plot(data.capacity[t][:300], lw=0.7, label=t.replace(".up", "").replace("-driving", ""))
    ax.set(xlabel="time (s)", ylabel="uplink Mbps", title="(f) LTE uplink capacity")
    ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close()
