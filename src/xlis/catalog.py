"""Model catalog: the inference services that requests ask for."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    """One servable model.

    Attributes:
        name: Identifier of the model.
        payload_bytes: Bytes that must be uploaded when a request for this model is offloaded.
        solo_time: Execution time in seconds of one request when the model runs alone,
            keyed by accelerator type.
        family: Optional model family, used as a grouping key by predictors and calibrators.
        batch_size: Optional batch size of one request, used as a predictor feature.
    """

    name: str
    payload_bytes: float
    solo_time: Mapping[str, float]
    family: str | None = None
    batch_size: int = 1


@dataclass
class Catalog:
    """Ordered collection of models served on a set of accelerator types."""

    models: Sequence[ModelSpec]
    accelerator_types: Sequence[str]
    solo: np.ndarray = field(init=False)
    payload: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.models = list(self.models)
        self.accelerator_types = list(self.accelerator_types)
        missing = [(m.name, g) for m in self.models for g in self.accelerator_types if g not in m.solo_time]
        if missing:
            raise ValueError(f"solo times missing for {missing}")
        self.solo = np.array([[m.solo_time[g] for g in self.accelerator_types] for m in self.models], dtype=float)
        self.payload = np.array([m.payload_bytes for m in self.models], dtype=float)

    def __len__(self) -> int:
        return len(self.models)

    @property
    def names(self) -> list[str]:
        return [m.name for m in self.models]

    def type_index(self, accelerator_type: str) -> int:
        return self.accelerator_types.index(accelerator_type)

    def slo(self, scale: float) -> np.ndarray:
        """Per-model latency objective: ``scale`` times the solo latency on the fastest accelerator."""
        return scale * self.solo.min(axis=1)
