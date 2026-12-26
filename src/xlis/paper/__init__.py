"""Configuration of the experiments in the paper: eight models from the Gavel measurements, K80/P100
edge sites with LTE uplinks, a V100/P100 cloud pool, and Azure LLM inference arrivals."""
from .setup import (CLOUD, EDGE, MODELS, NETWORKS, EstimateStore, PaperData, arrival_trace, arrival_window, build_scenario,
                    load_data)

__all__ = ["MODELS", "EDGE", "CLOUD", "NETWORKS", "PaperData", "load_data", "build_scenario", "arrival_trace", "arrival_window",
           "EstimateStore"]
