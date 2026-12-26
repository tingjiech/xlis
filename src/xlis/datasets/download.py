"""Downloads the public datasets into a local data directory."""
from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path

GAVEL_URL = "https://raw.githubusercontent.com/stanford-futuredata/gavel/master/scheduler/simulation_throughputs.json"
AZURE_URL = "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_{}.csv"
AZURE_2024_URL = ("https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/"
                  "AzureLLMInferenceTrace_conv_1week.csv")
MAHIMAHI_URL = "https://raw.githubusercontent.com/ravinet/mahimahi/master/traces/{}"
LTE_TRACES = ("Verizon-LTE-driving.up", "TMobile-LTE-driving.up", "Verizon-LTE-short.up", "TMobile-LTE-short.up",
              "ATT-LTE-driving.up", "ATT-LTE-driving-2016.up")

# window of the 2024 conversation trace used to train learning-based schedulers
TRAINING_WINDOW = ("2024-05-13 12:00:00+00:00", "2024-05-13 14:00:00+00:00")


def data_dir(path=None) -> Path:
    """Explicit path, else ``$XLIS_DATA``, else ``./data``."""
    return Path(path or os.environ.get("XLIS_DATA", "data"))


def _fetch(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and not force:
        print(f"  exists  {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)
    print(f"  fetched {dest}")


def download(path=None, training_trace: bool = False, keep_raw: bool = False, force: bool = False) -> Path:
    """Fetches the co-location measurements, the 2023 Azure traces and the LTE uplink traces.

    With ``training_trace``, the week-long 2024 Azure conversation trace (about 1.1 GB) is also fetched,
    the two-hour training window is extracted to ``azure/train_2024_conv.npy`` and, unless ``keep_raw``,
    the raw file is removed.
    """
    root = data_dir(path)
    _fetch(GAVEL_URL, root / "gavel" / "simulation_throughputs.json", force)
    for kind in ("conv", "code"):
        _fetch(AZURE_URL.format(kind), root / "azure" / f"AzureLLMInferenceTrace_{kind}.csv", force)
    for name in LTE_TRACES:
        _fetch(MAHIMAHI_URL.format(name), root / "mahimahi" / name, force)
    if training_trace:
        import numpy as np

        from .azure import extract_window
        out = root / "azure" / "train_2024_conv.npy"
        if not out.exists() or force:
            raw = root / "azure" / "AzureLLMInferenceTrace_conv_1week.csv"
            _fetch(AZURE_2024_URL, raw, force)
            np.save(out, extract_window(raw, *TRAINING_WINDOW))
            if not keep_raw:
                raw.unlink()
        print(f"  ready   {out}")
    return root
