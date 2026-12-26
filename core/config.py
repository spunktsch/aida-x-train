#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment configuration: schema, loading, validation and resolution.

An experiment is fully described by one json file, so that a run can be
reproduced or resumed from it alone. Command line flags override individual
fields; the *resolved* config is written into the experiment directory and is
what later phases read.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

CONFIG_VERSION = 1

DEFAULT_SAMPLERATE = 48000
MAX_PARAM_COUNT = 2


class ConfigError(ValueError):
    """Raised when a config is missing required fields or is self-inconsistent."""


@dataclass
class TrainingConfig:
    """Hyper-parameters of a training run.

    These live in the config rather than only on the command line so that an
    experiment can be resumed, and so that the artefact records exactly how it
    was produced.
    """

    epochs: int = 100
    learning_rate: float = 5.0e-3
    batch_size: int = 16
    # Length in samples of one training segment.
    segment_length: int = 24000
    # Optional duration in milliseconds of one training segment (e.g. 500 ms).
    # When present, segment_length is derived as round(segment_ms * samplerate / 1000).
    segment_ms: Optional[float] = None
    # Samples processed before the loss starts being accumulated, to let the
    # recurrent state settle. Ignored by models without state.
    warmup_length: int = 1000
    # When true every training window is preceded by real audio from the same
    # take, and the loss ignores that prefix: `receptive_field` samples for
    # feed-forward models (so they never train on the transient their left zero
    # padding creates), `warmup_length` samples for recurrent ones (which
    # settle their hidden state on genuine preceding audio instead of discarding
    # the first `warmup_length` samples of each window). `segment_length` then
    # counts only the samples that are scored, so no training audio is wasted.
    # Windows never cross a piece join, and a piece too short for prefix plus
    # segment is dropped.
    context_windows: bool = False
    # Truncated backpropagation through time: update every N samples.
    tbptt_interval: int = 2048
    seed: int = 42
    # What the validation pass reports, and so what picks the best checkpoint
    # and drives early stopping and the plateau schedule. "loss" is the
    # configured training loss (pre-emphasis included); "esr" is the plain
    # error-to-signal ratio of the raw signals evaluated without pre-emphasis.
    validation_metric: str = "loss"
    # Learning-rate schedule. The rate is halved once the validation loss has
    # stopped improving for `scheduler_patience` epochs, but never taken below
    # `min_learning_rate`: without a floor a noisy validation signal halves the
    # rate until training silently stops making progress.
    scheduler_patience: int = 20
    scheduler_factor: float = 0.5
    min_learning_rate: float = 1.0e-6
    # "plateau" (default) reduces the rate when validation stalls, as above.
    # "exponential" multiplies it by `scheduler_gamma` after every epoch
    # regardless of the validation loss. It ignores the plateau settings and
    # has no floor.
    scheduler: str = "plateau"
    scheduler_gamma: float = 0.994
    # L2 penalty handed to Adam. 0 disables it. Typically 1e-6 or less.
    weight_decay: float = 0.0
    # Gradient-norm clipping. Recurrent models on audio produce occasional very
    # large gradients; clipping keeps one bad batch from undoing an epoch.
    # 0 disables it.
    grad_clip: float = 1.0
    # Save a resumable checkpoint every N epochs.
    checkpoint_every: int = 1
    # Stop when the validation loss has not improved for N epochs. 0 disables.
    early_stopping_patience: int = 0
    # Mixed precision. "off", "fp16" or "bf16".
    precision: str = "off"
    # Allow TF32 matmuls on Ampere and later. Free speed, slight precision cost.
    allow_tf32: bool = True
    # Makes runs bit-reproducible at a performance cost.
    deterministic: bool = False

    def validate(self) -> None:
        if self.epochs < 1:
            raise ConfigError("training.epochs must be >= 1")
        if self.learning_rate <= 0:
            raise ConfigError("training.learning_rate must be > 0")
        if self.segment_length <= self.warmup_length:
            raise ConfigError(
                "training.segment_length must be greater than training.warmup_length"
            )
        if self.precision not in ("off", "fp16", "bf16"):
            raise ConfigError("training.precision must be one of: off, fp16, bf16")
        if self.min_learning_rate > self.learning_rate:
            raise ConfigError(
                "training.min_learning_rate must not exceed training.learning_rate"
            )
        if not 0.0 < self.scheduler_factor < 1.0:
            raise ConfigError("training.scheduler_factor must be in (0, 1)")
        if self.validation_metric not in ("loss", "esr"):
            raise ConfigError("training.validation_metric must be one of: loss, esr")
        if self.scheduler not in ("plateau", "exponential"):
            raise ConfigError("training.scheduler must be one of: plateau, exponential")
        if not 0.0 < self.scheduler_gamma <= 1.0:
            raise ConfigError("training.scheduler_gamma must be in (0, 1]")
        if self.weight_decay < 0:
            raise ConfigError("training.weight_decay must be >= 0")


@dataclass
class DatasetEntry:
    """One (input, target) recording pair, with the parameter values it was captured at.

    Parameters are named rather than positional so that the file is
    self-documenting and insensitive to ordering.
    """

    input: str
    target: str
    params: Dict[str, float] = field(default_factory=dict)


@dataclass
class ParamsConfig:
    n: int = 0
    datasets: List[DatasetEntry] = field(default_factory=list)
    # Region markers defining the train/validation/test split, in Reaper's
    # exported csv format.
    csv: Optional[str] = None
    # When True, dataset is delivered pre-split (e.g. from Edge Impulse);
    # params.datasets is intentionally empty and validation is skipped.
    ei_mode: bool = False
    # Optional explicit conditioning parameter order (0..=2 names). When set,
    # channel order follows this list rather than alphabetical sorting.
    explicit_param_names: Optional[List[str]] = None

    def validate(self) -> None:
        if self.explicit_param_names is not None:
            if not isinstance(self.explicit_param_names, list):
                raise ConfigError("params.param_names must be a list of strings")
            for idx, name in enumerate(self.explicit_param_names):
                if not isinstance(name, str) or not name.strip():
                    raise ConfigError(
                        f"params.param_names[{idx}] must be a non-empty string, got {name!r}"
                    )
            if len(set(self.explicit_param_names)) != len(self.explicit_param_names):
                raise ConfigError("params.param_names must not contain duplicate names")
            if len(self.explicit_param_names) > MAX_PARAM_COUNT:
                raise ConfigError(
                    f"params.param_names supports at most {MAX_PARAM_COUNT} parameters, "
                    f"got {len(self.explicit_param_names)}"
                )
            if len(self.explicit_param_names) != self.n:
                raise ConfigError(
                    f"params.param_names has {len(self.explicit_param_names)} name(s) "
                    f"but params.n is {self.n}"
                )

        # In EI mode the dataset is delivered pre-split as numpy arrays;
        # params.datasets is intentionally empty and validation is skipped.
        if getattr(self, "ei_mode", False):
            return
        if not self.datasets:
            raise ConfigError("params.datasets must contain at least one entry")

        for i, entry in enumerate(self.datasets):
            if len(entry.params) != self.n:
                raise ConfigError(
                    f"params.datasets[{i}] has {len(entry.params)} parameter(s) "
                    f"but params.n is {self.n}"
                )

        # Every entry must use the same parameter names, otherwise the
        # conditioning vector is not well defined.
        names = [tuple(sorted(e.params)) for e in self.datasets]
        if len(set(names)) > 1:
            raise ConfigError(
                "every entry in params.datasets must use the same parameter names, got: "
                + ", ".join(sorted({str(n) for n in names}))
            )

        if self.explicit_param_names is not None:
            declared = set(self.explicit_param_names)
            actual = set(self.datasets[0].params)
            if declared != actual:
                raise ConfigError(
                    "params.param_names must match dataset parameter keys: "
                    f"declared {sorted(declared)}, got {sorted(actual)}"
                )

    @property
    def param_names(self) -> List[str]:
        if self.explicit_param_names is not None:
            return list(self.explicit_param_names)
        if not self.datasets:
            return []
        return sorted(self.datasets[0].params)


@dataclass
class ExperimentConfig:
    model: Dict[str, Any]
    params: ParamsConfig
    training: TrainingConfig = field(default_factory=TrainingConfig)
    metadata: Dict[str, Any] = field(default_factory=dict)
    version: int = CONFIG_VERSION

    @property
    def name(self) -> str:
        return self.metadata.get("name", "experiment")

    @property
    def samplerate(self) -> int:
        return int(self.model.get("samplerate", DEFAULT_SAMPLERATE))

    def validate(self) -> None:
        if "model" not in self.model and "architecture" not in self.model:
            raise ConfigError(
                "model config must declare either 'model' (e.g. SimpleRNN) or 'architecture'"
            )
        self.params.validate()
        self.training.validate()

    def to_dict(self) -> Dict[str, Any]:
        params_dict: Dict[str, Any] = {
            "n": self.params.n,
            "datasets": [asdict(e) for e in self.params.datasets],
            "csv": self.params.csv,
        }
        if self.params.explicit_param_names is not None:
            params_dict["param_names"] = list(self.params.explicit_param_names)
        return {
            "version": self.version,
            "model_config": copy.deepcopy(self.model),
            "params": params_dict,
            "training": asdict(self.training),
            "metadata": copy.deepcopy(self.metadata),
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


def _parse_dataset_entry(raw: Dict[str, Any], index: int) -> DatasetEntry:
    if "input" not in raw or "target" not in raw:
        raise ConfigError(f"params.datasets[{index}] needs both 'input' and 'target'")

    # Named parameters may be given in a nested "params" object, or inline
    # alongside input/target as the earlier format did.
    if "params" in raw:
        params = dict(raw["params"])
    else:
        params = {k: v for k, v in raw.items() if k not in ("input", "target")}

    for key, value in params.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ConfigError(
                f"params.datasets[{index}].{key} must be a finite number, got {value!r}"
            )

    return DatasetEntry(input=raw["input"], target=raw["target"], params=params)


def load(path: Path, overrides: Optional[Dict[str, Any]] = None) -> ExperimentConfig:
    """Loads a config file and applies command line overrides.

    Overrides are flat `training.epochs`-style keys so that the CLI does not
    need to know the shape of the config.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")

    with open(path) as f:
        raw = json.load(f)

    if "model_config" not in raw:
        raise ConfigError("config must contain a 'model_config' object")

    raw_params = raw.get("params", {})
    params = ParamsConfig(
        n=int(raw_params.get("n", 0)),
        datasets=[
            _parse_dataset_entry(entry, i)
            for i, entry in enumerate(raw_params.get("datasets", []))
        ],
        csv=raw_params.get("csv"),
        ei_mode=bool(raw_params.get("ei_mode", False)),
        explicit_param_names=raw_params.get("param_names"),
    )

    known = {f for f in TrainingConfig.__dataclass_fields__}
    raw_training = raw.get("training", {})
    unknown = set(raw_training) - known
    if unknown:
        raise ConfigError(
            "unknown field(s) in training config: " + ", ".join(sorted(unknown))
        )
    training = TrainingConfig(**raw_training)

    config = ExperimentConfig(
        model=raw["model_config"],
        params=params,
        training=training,
        metadata=raw.get("metadata", {}),
        version=int(raw.get("version", 1)),
    )

    for key, value in (overrides or {}).items():
        if value is None:
            continue
        _apply_override(config, key, value)

    config.validate()
    return config


def _apply_override(config: ExperimentConfig, key: str, value: Any) -> None:
    section, _, field_name = key.partition(".")

    if section == "training":
        if field_name not in TrainingConfig.__dataclass_fields__:
            raise ConfigError(f"unknown training option: {field_name}")
        setattr(config.training, field_name, value)
    elif section == "model":
        config.model[field_name] = value
    elif section == "metadata":
        config.metadata[field_name] = value
    else:
        raise ConfigError(f"cannot override '{key}'")
