# XLIS: Cross-Layer Interference-Aware Scheduling for Cloud–Edge Inference

XLIS is a Python framework for studying how inference requests should be placed on heterogeneous
cloud–edge accelerators when latency is shaped by interference at two layers at once: models that share
an accelerator slow each other down, and requests offloaded from the same edge site share a fluctuating
uplink. It contains

* an event-driven fluid **simulator** that integrates co-location slowdowns and uplink processor sharing
  exactly between events, driven by real measurements and traces;
* the **XLIS scheduler** (cross-layer latency projection, externality-priced dispatch, slack-gated
  co-location, deadline ordering and early rejection) together with heuristic, planning and
  reinforcement-learning baselines behind one small scheduler interface;
* **SPF-X**, a predictor of pairwise co-location slowdowns from sparse profiles that transfers across
  accelerator generations, with **conformal envelopes** (device-level, Mondrian and shrunk group-conditional);
* loaders for the public datasets, YAML-driven experiment sweeps, a CLI, plotting, and the reference
  results and trained agent used in the accompanying paper.

Everything that defines a deployment (accelerator types, models, slowdown tables, topology, uplink
traces, arrival processes) is plain Python data, so the framework applies to other hardware and
workloads without changes to the core.

## Installation

```bash
git clone <repository-url> xlis && cd xlis
pip install -e .            # core
pip install -e ".[rl]"      # + PyTorch for the AdaptiveGate-XL baseline
pip install -e ".[dev]"     # + pytest
```

Python 3.9 or newer is required.

## Quick start

The example below needs no downloads (`examples/quickstart.py`):

```python
import numpy as np
from xlis import Catalog, ModelSpec, Network, Scenario, Simulator, Topology
from xlis.sched import XLIS, compute_ia
from xlis.traces import markov_capacity, poisson_arrivals

catalog = Catalog(
    models=[ModelSpec("detector", payload_bytes=600_000, solo_time={"edge-gpu": 0.045, "dc-gpu": 0.015}),
            ModelSpec("classifier", payload_bytes=150_000, solo_time={"edge-gpu": 0.020, "dc-gpu": 0.008}),
            ModelSpec("ranker", payload_bytes=40_000, solo_time={"edge-gpu": 0.012, "dc-gpu": 0.010})],
    accelerator_types=["edge-gpu", "dc-gpu"])

# slowdown[g, i, j]: factor by which model i slows down next to model j on accelerator type g (np.inf = cannot share)
slowdown = np.array([[[1.9, 1.6, 1.3], [1.7, 1.5, 1.2], [1.4, 1.2, 1.1]],
                     [[1.5, 1.3, 1.2], [1.3, 1.2, 1.1], [1.2, 1.1, 1.05]]])

scenario = Scenario(catalog, slowdown,
                    Topology(edge=["edge-gpu"] * 3, cloud=["dc-gpu"] * 2, max_colocation=2, propagation_delay=0.01),
                    Network(traces=[markov_capacity([0.3, 1.0, 1.7], seed=1), markov_capacity([0.5, 1.5], seed=2)],
                            mean_mbps=200),
                    slo_scale=5.0)   # SLO of a model = 5 x its fastest solo latency

arrivals = poisson_arrivals(rate=140, duration=120, seed=0)
for scheduler in [compute_ia(slowdown), XLIS(slowdown)]:
    m = Simulator(scenario, scheduler, arrivals, seed=0).run()
    print(scheduler.name, f"SLO attainment {m['slo']:.1f}%, late {m['late']:.1f}%, P99 {1000 * m['p99']:.0f} ms")
```

`python examples/quickstart.py` compares six schedulers on this deployment:

```
scheduler     SLO %  late % dropped % offload %  P99 ms
Edge-Only      43.1    36.2      20.7       0.0     153
Cloud-Only     45.5     5.8      48.7     100.0      93
JSQ            81.9    11.0       7.1      40.6      93
HEFT-Solo      74.0    21.1       4.8      21.3     101
Compute-IA     89.3     4.1       6.6      23.7      86
XLIS           89.8     1.5       8.7      19.1      85
```

## Concepts

| Object | Purpose |
|---|---|
| `ModelSpec`, `Catalog` | models with their upload payload and solo execution time on every accelerator type |
| `Scenario` | catalog, ground-truth slowdown table `[G, M, M]`, `Topology` (edge accelerator per site, cloud pool, co-location degree, propagation delay), `Network` (per-second uplink capacity traces), SLO scale |
| `Simulator` | runs one scheduler on a scenario and an arrival sequence; returns SLO attainment, goodput, latency percentiles, late/dropped shares, offload share, per-model attainment and decision time |
| `xlis.sched` | `Scheduler` interface, heuristics, `EFTPlanner` with switchable components, `XLIS`, projection helpers, and `xlis.sched.rl.AdaptiveGateXL` |
| `xlis.predict` | `DeviceMean`, `AdditiveSP`, `PerDeviceMF`, `FeatureGBT`, `SPFX`, conformal margins and evaluation metrics |
| `xlis.datasets` | download and parse the Gavel co-location measurements, Azure LLM inference traces and Mahimahi LTE traces |
| `xlis.paper` | the configuration evaluated in the paper and a disk cache of the interference estimates schedulers see |
| `xlis.experiments` | YAML sweeps, named policies, prediction protocols, pivot tables |

Requests are assigned to models and edge sites at random (optionally with a popularity distribution);
the SLO of a model is `slo_scale` times its solo latency on its fastest accelerator type. With more than
two co-runners, pairwise slowdowns compose additively.

### Writing a scheduler

A scheduler answers three questions; only `dispatch` is mandatory.

```python
from xlis.sched import LOCAL, OFFLOAD, REJECT, Scheduler

class MyScheduler(Scheduler):
    name = "mine"
    discipline = "edf"                 # default select(): deadline order, memory-compatible co-runners only

    def dispatch(self, sim, req):      # request arrives at edge site req.site
        ...                            # return LOCAL, OFFLOAD or REJECT

    def bind(self, sim, req):          # offloaded request arrives in the cloud
        ...                            # return one of sim.cloud, or None to reject

    def select(self, sim, acc):        # accelerator acc has a free co-location slot
        ...                            # return a request from acc.queue, or None to wait
```

Schedulers can read the full simulator state: `sim.now`, `sim.local[site]`, `sim.cloud`,
`sim.uplinks[site].flows`, `sim.capacity_estimate[site]` (an online EWMA, not the future capacity),
`sim.solo`, `sim.payload`, `sim.compat`, and each accelerator's `running` and `queue` lists. The
projection helpers `project_accelerator`, `ps_completion_times` and `colocation_gate` are available for
model-based policies; `examples/custom_scheduler.py` shows a complete example.

### Predicting interference from sparse profiles

```python
from xlis.paper import load_data
from xlis.predict import SPFX, pair_mask, prediction_metrics
import numpy as np

data = load_data()                                           # 26 DNN workloads on K80, P100 and V100
observed = data.valid & pair_mask(np.random.default_rng(0), data.Y.shape, 0.3)   # profile 30% of the pairs
model = SPFX(seed=0).fit(data.Y, observed, data.features)
print(prediction_metrics(data.Y, model.predict(), data.valid & ~observed))      # MAPE about 10%
upper = model.upper()                                         # log-space envelope with 90% coverage
```

Predictors operate on any `[G, n, n]` tensor of log-slowdowns with a mask of profiled entries, so they
can be fitted to other measurement campaigns; `pair_features` builds the transferable features from
solo profiles, model families and batch sizes.

## Data

```bash
xlis download                     # about 15 MB into ./data (or $XLIS_DATA)
xlis download --training-trace    # also the 2024 Azure trace window used to train AdaptiveGate-XL (downloads 1.1 GB once)
```

| Dataset | Content | Source |
|---|---|---|
| Gavel co-location throughputs | solo and pairwise co-located throughput of 26 DNN workloads on K80, P100 and V100 GPUs | [stanford-futuredata/gavel](https://github.com/stanford-futuredata/gavel) |
| Azure LLM inference traces (2023) | conversation and coding request arrivals, used for evaluation | [Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset) |
| Azure LLM inference traces (2024) | week-long conversation trace; a two-hour window is used only for RL training | [Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset) |
| Mahimahi cellular traces | Verizon, T-Mobile and AT&T LTE uplink delivery opportunities | [ravinet/mahimahi](https://github.com/ravinet/mahimahi) |

Each dataset is distributed under the terms of its original repository.

## Reproducing the paper

`scripts/reproduce_paper.sh` runs the whole pipeline. The individual steps are:

```bash
xlis download
xlis estimates --rho 0.1 0.2 0.3 0.5 0.7          # SPF-X estimates seen by the schedulers (cached in ./cache)
xlis predict                                       # Tables 4, 5, A2 and Fig. 3
xlis run configs/paper/main.yaml --workers 4       # Fig. 4, Fig. 5, Table 6, Table A1
xlis run configs/paper/ablation.yaml configs/paper/sensitivity.yaml configs/paper/robustness.yaml \
         configs/paper/overhead.yaml --workers 4   # Figs. 6-8, Table 7
xlis figures --data-figure                         # all figures into ./figures
```

Sweeps append to `results/<name>.jsonl` and resume where they stopped. The AdaptiveGate-XL baseline uses
the trained policy in `checkpoints/adaptivegate_xl.pt`; to retrain it, run
`xlis download --training-trace` and `xlis train-agent` (about 20 minutes on one CPU core).

`reference_results/` contains the results reported in the paper in the same format, so tables and
figures can be regenerated without rerunning anything:

```bash
xlis figures --results reference_results --out figures
xlis report reference_results/main.jsonl --where trace=code --cols rate
```

The simulator, the predictors and the training loop are deterministic given their seeds, and
`tests/test_paper_regression.py` checks that the reported numbers are reproduced exactly. Main results
(SLO attainment in %, mean of three seeds):

| Policy | conv 80 req/s | conv 120 req/s | code 80 req/s | code 120 req/s |
|---|---|---|---|---|
| HEFT-Solo | 74.9 | 48.9 | 26.3 | 16.3 |
| Compute-IA | 84.7 | 56.8 | 27.6 | 16.5 |
| Net-Aware | 74.8 | 45.8 | 25.8 | 15.7 |
| AdaptiveGate-XL | 86.4 | 69.2 | 38.9 | 27.2 |
| CrossLayer-EFT | 89.0 | 73.0 | 54.5 | 43.7 |
| **XLIS** | **90.9** | **76.5** | **56.4** | **45.1** |
| XLIS-Oracle | 92.3 | 79.0 | 57.1 | 46.0 |

The complete pipeline takes a few hours on a single CPU core; `--workers` parallelizes the sweeps across
cores, and every sweep can be interrupted and resumed.

## Repository layout

```
configs/paper/         experiment configurations of the paper
checkpoints/           trained AdaptiveGate-XL policy
reference_results/     results reported in the paper
examples/              quickstart, custom scheduler, interference prediction
scripts/               end-to-end reproduction script
src/xlis/
  catalog.py, scenario.py, interference.py, traces.py
  sim/                 simulator, request/accelerator/uplink state, metrics
  sched/               scheduler interface, heuristics, projections, planners and XLIS
  sched/rl/            TD3, AdaptiveGate-XL and its training loop
  predict/             interference predictors, SPF-X, conformal envelopes
  datasets/            downloader and parsers
  paper/               paper configuration and estimate cache
  experiments/         sweeps, named policies, prediction protocols, reports
  plotting.py, cli.py
tests/                 unit tests on synthetic scenarios and regression tests on the paper data
```

## Tests

```bash
pytest -m "not slow"     # unit tests, synthetic data, a few seconds
pytest                   # also the regression tests on the paper data (requires xlis download)
```

## License

MIT, see [LICENSE](LICENSE).
