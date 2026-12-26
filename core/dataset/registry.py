#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Import a capture registry into experiment configs.

The released models are described by a Python module holding one dict per
capture: a network type, a ``types_list`` of ``UNIT-HIDDEN-LAYERS`` strings,
metadata, and a ``params`` block listing the recording pairs and the knob
settings they were captured at. This module turns those entries into the
configs this trainer consumes, so an existing catalogue can be retrained
without transcribing it by hand.

The positional ``params`` lists of the registry become named parameters here.
Names come from ``param_names`` in the entry's metadata when present, otherwise
they are generated as ``param_0``, ``param_1``, ... .

Note that the registry is a Python module and is *executed* in order to be
read. Only import registries you trust.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

LOGGER = logging.getLogger("core")

# "LSTM-16-1" -> unit type, hidden size, number of layers. A few entries omit
# the layer count, which historically meant one layer.
TYPE_PATTERN = re.compile(r"^(?P<unit>[A-Za-z]+)-(?P<hidden>\d+)(?:-(?P<layers>\d+))?$")

DEFAULT_LOSSES = {"esr": 0.75, "dc": 0.25}

# The registry spells pre-emphasis filters out in full; the filter bank keys
# them by short name. The original pipeline translated between the two just
# before training. Skipping this mapping does not raise anything, it silently
# builds an empty filter chain, so the model trains with no pre-emphasis at
# all despite the config asking for it.
PRE_FILT_ALIASES = {
    "high_pass": "hp",
    "folded_differentiator": "fd",
    "A-weighting": "aw",
    "A-weighting-lp": "awlp",
}

KNOWN_PRE_FILTS = {"hp", "fd", "aw", "awlp", "none"}


def normalise_pre_filt(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    resolved = PRE_FILT_ALIASES.get(value, value)
    if resolved not in KNOWN_PRE_FILTS:
        raise RegistryError(
            f"unknown pre-emphasis filter {value!r}; expected one of "
            + ", ".join(sorted(KNOWN_PRE_FILTS | set(PRE_FILT_ALIASES)))
        )
    return resolved


class RegistryError(ValueError):
    pass


def load_registry(path: Path, root: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Executes the registry module and returns its capture entries.

    ``root`` is substituted for the environment variable the registry uses to
    locate recordings, so the same file works wherever the audio happens to live.
    """
    if root is not None:
        os.environ["GDRIVE_DIR"] = root if root.endswith("/") else root + "/"
    os.environ.setdefault("GDRIVE_DIR", "")

    spec = importlib.util.spec_from_file_location("capture_registry", path)
    if spec is None or spec.loader is None:
        raise RegistryError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    entries = {
        name: value
        for name, value in vars(module).items()
        if isinstance(value, dict) and "networktype" in value and "params" in value
    }
    if not entries:
        raise RegistryError(f"{path} contains no capture entries")
    return entries


def parse_type(spec: str) -> Dict[str, Any]:
    match = TYPE_PATTERN.match(spec.strip())
    if not match:
        raise RegistryError(f"cannot parse model type {spec!r}")
    return {
        "unit_type": match.group("unit").upper(),
        "hidden_size": int(match.group("hidden")),
        "num_layers": int(match.group("layers") or 1),
    }


def _named_params(values: List[float], names: List[str]) -> Dict[str, float]:
    return {names[i]: float(v) for i, v in enumerate(values)}


def entry_to_config(
    entry: Dict[str, Any],
    type_spec: Optional[str] = None,
    architecture: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Converts one registry entry into an experiment config.

    With ``architecture`` given, the recurrent description is replaced by that
    model definition while the dataset, split and metadata are kept. That is
    what makes it possible to retrain a released capture as a different
    architecture without touching the data description.
    """
    raw_params = entry["params"]
    count = int(raw_params.get("n", 0))
    names = entry.get("metadata", {}).get("param_names") or [
        f"param_{i}" for i in range(count)
    ]
    if len(names) != count:
        raise RegistryError(
            f"{len(names)} parameter name(s) for n={count}"
        )

    datasets = []
    for item in raw_params["datasets"]:
        values = item.get("params", [])
        if len(values) != count:
            raise RegistryError(
                f"dataset entry has {len(values)} parameter(s) but n is {count}"
            )
        datasets.append(
            {
                "input": item["input"],
                "target": item["target"],
                "params": _named_params(values, names),
            }
        )

    metadata = dict(entry.get("metadata", {}))

    # Part of the registry spells this key 'sample_rate'. Accept both: ignoring
    # the variant would silently train those captures at the wrong rate, since
    # the metadata copy of the value is stale and often disagrees.
    rate = entry.get("samplerate", entry.get("sample_rate"))
    if rate is None:
        rate = metadata.get("samplerate")
        if rate is not None:
            LOGGER.warning(
                "no samplerate on the entry, falling back to the metadata value %s",
                rate,
            )
    samplerate = int(rate or 48000)
    # The training rate is authoritative; the metadata copy is a duplicate that
    # the original pipeline overwrote at run time.
    metadata["samplerate"] = samplerate

    if architecture is not None:
        model: Dict[str, Any] = dict(architecture)
    else:
        spec = type_spec or (entry.get("types_list") or ["LSTM-16-1"])[0]
        model = {"model": entry["networktype"], **parse_type(spec)}
        if any(entry.get("skip") or [0]):
            raise ValueError(
                "input skip connections are no longer supported (entry has skip != 0)"
            )

    # Half the registry omits these; the original pipeline simply refused to
    # run those entries. Defaulting is friendlier and matches what the
    # remainder of the registry asks for.
    if "pre_filt" in entry:
        model["pre_filt"] = normalise_pre_filt(entry["pre_filt"])
    if "normalization" in entry:
        model["normalization"] = entry["normalization"]

    model.setdefault("loss_functions", DEFAULT_LOSSES)
    model.setdefault("pre_filt", "awlp")
    model.setdefault("normalization", False)
    model["samplerate"] = samplerate

    params_out: Dict[str, Any] = {
        "n": count,
        "datasets": datasets,
        "csv": raw_params.get("csv"),
    }
    if count > 0:
        params_out["param_names"] = list(names)

    return {
        "version": 1,
        "model_config": model,
        "params": params_out,
        "metadata": metadata,
    }


def missing_files(config: Dict[str, Any]) -> List[str]:
    paths = []
    for entry in config["params"]["datasets"]:
        paths += [entry["input"], entry["target"]]
    if config["params"].get("csv"):
        paths.append(config["params"]["csv"])
    return [p for p in paths if not Path(p).is_file()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path, help="the registry .py module")
    parser.add_argument("--root", help="replaces the registry's recordings root")
    parser.add_argument("--out", type=Path, default=Path("configs/imported"))
    parser.add_argument("--select", nargs="*", help="entry names; default is all")
    parser.add_argument(
        "--architecture",
        type=Path,
        help="json model definition to substitute for the recurrent one",
    )
    parser.add_argument(
        "--suffix", default="", help="appended to each generated file name"
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="omit entries whose recordings are not present",
    )
    parser.add_argument("--list", action="store_true", help="only list the entries")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_arg_parser().parse_args(argv)

    entries = load_registry(args.registry, args.root)
    selected = args.select or sorted(entries)

    architecture = None
    if args.architecture:
        with open(args.architecture) as handle:
            loaded = json.load(handle)
        # Accept either a bare model definition or a whole config.
        architecture = loaded.get("model_config", loaded)

    if args.list:
        for name in selected:
            entry = entries[name]
            LOGGER.info(
                "%-45s n=%d  %s",
                name,
                entry["params"].get("n", 0),
                ",".join(entry.get("types_list", [])),
            )
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    written, skipped, failed = 0, 0, []

    for name in selected:
        if name not in entries:
            raise SystemExit(f"no entry named {name!r} in {args.registry}")

        # One malformed entry should not stop a batch of fifty.
        try:
            config = entry_to_config(entries[name], architecture=architecture)
        except RegistryError as error:
            LOGGER.warning("skipping %s: %s", name, error)
            failed.append(name)
            continue

        absent = missing_files(config)
        if absent:
            if args.skip_missing:
                LOGGER.info("skipping %s (%d file(s) missing)", name, len(absent))
                skipped += 1
                continue
            LOGGER.warning("%s refers to %d missing file(s)", name, len(absent))

        path = args.out / f"{name}{args.suffix}.json"
        with open(path, "w") as handle:
            json.dump(config, handle, indent=2)
        written += 1

    LOGGER.info(
        "Wrote %d config(s) to %s, skipped %d, malformed %d",
        written,
        args.out,
        skipped,
        len(failed),
    )
    if failed:
        LOGGER.warning("malformed entries: %s", ", ".join(failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
