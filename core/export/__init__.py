#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase: export - write an RTNeural-compatible .aidax model file.

Supported architectures
-----------------------
SimpleRNN (LSTM / GRU)
  Weight layout documented in:
    RTNeural-Workspace/neural/Automated-GuitarAmpModelling/modelToRTNeural.py

  LSTM state_dict keys (per layer n):
    rec.weight_ih_l{n}  (4H, I)   gate order i,f,g,o
    rec.weight_hh_l{n}  (4H, H)
    rec.bias_ih_l{n}    (4H,)
    rec.bias_hh_l{n}    (4H,)
  RTNeural expects: [W^T, U^T, bias_ih + bias_hh]

  GRU state_dict keys (per layer n):
    rec.weight_ih_l{n}  (3H, I)   gate order r,z,n
    rec.weight_hh_l{n}  (3H, H)
    rec.bias_ih_l{n}    (3H,)
    rec.bias_hh_l{n}    (3H,)
  RTNeural expects gate order z,r,n → permute [H:2H, 0:H, 2H:] rows/biases.

  Dense head:
    lin.weight  (out, H)
    lin.bias    (out,)
  RTNeural expects [weight.reshape(H, out), bias]

WaveNet (feed-forward conditional)
  Weight layout documented in:
    RTNeural-Workspace/RTNeural/python/wavenet.py  (NumPy reference)

  State dict key order per layer array a, layer l:
    arrays.{a}.rechannel.weight        (C, I, 1)
    arrays.{a}.layers.{l}.conv.weight  (C, C, K)
    arrays.{a}.layers.{l}.conv.bias    (C,)
    arrays.{a}.layers.{l}.mixin.weight (C, cond, 1)
    arrays.{a}.layers.{l}.one_by_one.weight (C, C, 1)
    arrays.{a}.layers.{l}.one_by_one.bias   (C,)
    arrays.{a}.head.weight             (head, C, Kh)
    arrays.{a}.head.bias               (head,)   if head_bias
  head_scale  scalar

  RTNeural flat weight list = concatenation of flattened tensors in that
  order, with head_scale appended last. The architecture description comes
  from WaveNet.describe().

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ..experiment import Experiment
from ..models import build as build_model, deployability

LOGGER = logging.getLogger("core")


class ExportError(RuntimeError):
    pass


def _to_list(obj: Any) -> Any:
    """Recursively convert numpy arrays / tensors to plain Python lists."""
    if isinstance(obj, (np.ndarray, torch.Tensor)):
        return obj.tolist()
    if isinstance(obj, list):
        return [_to_list(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_list(v) for k, v in obj.items()}
    return obj


def _finite_float(value: Any) -> Optional[float]:
    """Return a finite Python float, rejecting bools, non-numbers, and NaN/Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


# ---------------------------------------------------------------------------
# SimpleRNN export

def _lstm_layer(state: Dict[str, torch.Tensor], n: int, hidden_size: int) -> Dict:
    W   = state[f"rec.weight_ih_l{n}"].cpu().numpy()   # (4H, I)
    U   = state[f"rec.weight_hh_l{n}"].cpu().numpy()   # (4H, H)
    bih = state[f"rec.bias_ih_l{n}"].cpu().numpy()     # (4H,)
    bhh = state[f"rec.bias_hh_l{n}"].cpu().numpy()     # (4H,)
    return {
        "type": "lstm",
        "activation": "",
        "shape": [None, None, hidden_size],
        "weights": [W.T, U.T, bih + bhh],
    }


def _gru_layer(state: Dict[str, torch.Tensor], n: int, hidden_size: int) -> Dict:
    W   = state[f"rec.weight_ih_l{n}"].cpu().numpy().T  # (I, 3H)
    U   = state[f"rec.weight_hh_l{n}"].cpu().numpy().T  # (H, 3H)
    bih = state[f"rec.bias_ih_l{n}"].cpu().numpy()      # (3H,)
    bhh = state[f"rec.bias_hh_l{n}"].cpu().numpy()      # (3H,)
    H   = hidden_size

    def _perm_rows(m: np.ndarray) -> np.ndarray:
        # PyTorch r,z,n → RTNeural z,r,n
        return np.concatenate([m[:, H:2*H], m[:, :H], m[:, 2*H:]], axis=1)

    def _perm_bias(b: np.ndarray) -> np.ndarray:
        return np.concatenate([b[H:2*H], b[:H], b[2*H:]])

    return {
        "type": "gru",
        "activation": "",
        "shape": [None, None, hidden_size],
        "weights": [_perm_rows(W), _perm_rows(U),
                    np.stack([_perm_bias(bih), _perm_bias(bhh)])],
    }


def _export_simple_rnn(
    state: Dict[str, torch.Tensor],
    mc: Dict[str, Any],
    model: Any,
    settle_samples: int,
    input_size: int,
) -> Dict[str, Any]:
    unit_type  = str(mc.get("unit_type", "LSTM")).upper()
    hidden_size = int(mc.get("hidden_size", 12))
    num_layers  = int(mc.get("num_layers", 1))

    layers: List[Dict] = []
    for n in range(num_layers):
        if unit_type == "LSTM":
            layers.append(_lstm_layer(state, n, hidden_size))
        elif unit_type == "GRU":
            layers.append(_gru_layer(state, n, hidden_size))
        else:
            raise ExportError(f"unsupported unit_type: {unit_type!r}")

    lin_w = state["lin.weight"].cpu().numpy()   # (out, H)
    lin_b = (state["lin.bias"].cpu().numpy()
             if "lin.bias" in state else np.zeros(lin_w.shape[0]))
    out_size = lin_w.shape[0]
    layers.append({
        "type": "dense",
        "activation": "",
        "shape": [None, None, out_size],
        "weights": [lin_w.reshape(hidden_size, out_size), lin_b],
    })

    model_dict: Dict[str, Any] = {"in_shape": [None, None, input_size], "layers": layers}

    # Append settled hidden state to each recurrent layer.
    # RTNeural stores state after the bias: weights[3]=h, weights[4]=c (LSTM)
    # or weights[3]=h (GRU). Old readers ignore the extra entries.
    # State is computed by running the trained model on silence (not taken from
    # the end of training, which would be arbitrary).
    if settle_samples > 0:
        # Load weights into the live model so settled_state() uses trained values.
        model.load_state_dict(state)
        model.eval()
        settled = model.settled_state(settle_samples)  # (h,) or (h, c)
        rec_layers = [l for l in layers if l["type"] in ("lstm", "gru")]
        for i, layer in enumerate(rec_layers):
            h = settled[0][i].cpu().numpy().flatten()  # shape (hidden,)
            layer["weights"].append(h)
            if unit_type == "LSTM":
                c = settled[1][i].cpu().numpy().flatten()
                layer["weights"].append(c)
        sr = int(mc.get("samplerate", 48000))
        LOGGER.info(
            "Settled state computed over %d samples of silence (%.1f s @ %d Hz)",
            settle_samples, settle_samples / sr, sr
        )

    return model_dict


# ---------------------------------------------------------------------------
# WaveNet export

def _wavenet_layer_array_weights(
    state: Dict[str, torch.Tensor], a: int, num_layers: int, head_bias: bool
) -> np.ndarray:
    """Flatten all weights for layer array `a` in RTNeural order."""
    parts: List[np.ndarray] = []

    # rechannel: (C, I, 1) → flatten
    parts.append(state[f"arrays.{a}.rechannel.weight"].cpu().numpy().flatten())

    for l in range(num_layers):
        prefix = f"arrays.{a}.layers.{l}"
        # conv.weight (C, C, K), conv.bias (C,)
        parts.append(state[f"{prefix}.conv.weight"].cpu().numpy().flatten())
        parts.append(state[f"{prefix}.conv.bias"].cpu().numpy().flatten())
        # mixin.weight (C, cond, 1) — no bias
        parts.append(state[f"{prefix}.mixin.weight"].cpu().numpy().flatten())
        # one_by_one.weight (C, C, 1), one_by_one.bias (C,)
        parts.append(state[f"{prefix}.one_by_one.weight"].cpu().numpy().flatten())
        parts.append(state[f"{prefix}.one_by_one.bias"].cpu().numpy().flatten())

    # head conv: (head_size, C, Kh)
    parts.append(state[f"arrays.{a}.head.weight"].cpu().numpy().flatten())
    if head_bias:
        parts.append(state[f"arrays.{a}.head.bias"].cpu().numpy().flatten())

    return np.concatenate(parts)


def _export_wavenet(
    state: Dict[str, torch.Tensor], model: Any
) -> Dict[str, Any]:
    """Build the RTNeural WaveNet JSON from a trained WaveNet model.

    The architecture description comes from WaveNet.describe(); the flat
    weight list is extracted from the state dict in the order defined by
    RTNeural/python/wavenet.py.
    """
    desc = model.describe()  # architecture dict without weights

    all_weights: List[np.ndarray] = []
    for a, array in enumerate(model.arrays):
        num_layers = len(array.layers)
        head_bias  = array.head.bias is not None
        all_weights.append(
            _wavenet_layer_array_weights(state, a, num_layers, head_bias)
        )

    # head_scale is a learnable scalar, appended last
    head_scale = float(state["head_scale"].cpu())
    all_weights.append(np.array([head_scale]))
    # describe() read the freshly built model; report the trained value.
    desc["head_scale"] = head_scale

    desc["weights"] = np.concatenate(all_weights).tolist()
    return desc


# ---------------------------------------------------------------------------
# Target level compensation

def _undo_linear_gain(
    state: Dict[str, torch.Tensor], arch: str, linear_gain: float
) -> Dict[str, torch.Tensor]:
    """Divides the training target gain out of the model's final linear stage.

    The network was trained to reproduce the recording multiplied by
    `linear_gain`. Its last operation is linear (the WaveNet head scale, the
    dense layer of a recurrent model), so dividing that stage by `linear_gain`
    makes the exported model reproduce the recording at its true level, with
    nothing added to the runtime.
    """
    state = dict(state)
    inverse = 1.0 / linear_gain

    if arch == "wavenet":
        state["head_scale"] = state["head_scale"] * inverse
    elif arch == "simplernn":
        state["lin.weight"] = state["lin.weight"] * inverse
        if "lin.bias" in state:
            state["lin.bias"] = state["lin.bias"] * inverse
    else:
        raise ExportError(f"no level compensation for architecture {arch!r}")

    LOGGER.info("Output stage divided by %.4f to undo the training target gain", linear_gain)
    return state


# ---------------------------------------------------------------------------
# Entry point

def run(
    experiment: Experiment,
    allow_undeployable: bool = False,
    settle_samples: int = -1,
) -> Dict[str, Any]:
    config = experiment.config
    mc = config.model

    # Default: 1 second of silence at the model's own samplerate
    if settle_samples < 0:
        settle_samples = config.samplerate

    # Read input_channels from manifest if available (e.g. for conditioned/parametric models)
    manifest_path = experiment.dataset_dir / "manifest.json"
    manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            with open(manifest_path) as mf:
                manifest = json.load(mf)
        except Exception:
            manifest = {}
    input_size = int(manifest.get("input_channels", mc.get("input_size", 1)))

    # Build model to run deployability check and to call describe() for WaveNet
    model = build_model(mc, input_size=input_size)
    deployable, reasons = deployability(model)
    if not deployable:
        msg = "model is not deployable: " + "; ".join(reasons)
        if allow_undeployable:
            LOGGER.warning("%s (--allow-undeployable set, continuing)", msg)
        else:
            raise ExportError(msg)

    ckpt_path = experiment.best_checkpoint
    if not ckpt_path.is_file():
        raise ExportError(f"no best checkpoint found at {ckpt_path}")

    LOGGER.info("Loading checkpoint: %s", ckpt_path)
    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"]

    arch = str(mc.get("model") or mc.get("architecture") or "").lower()

    linear_gain = float(manifest.get("linear_gain", 1.0))
    if linear_gain != 1.0:
        state = _undo_linear_gain(state, arch, linear_gain)

    if arch == "simplernn":
        model_dict = _export_simple_rnn(state, mc, model, settle_samples, input_size)
    elif arch == "wavenet":
        model_dict = _export_wavenet(state, model)
    else:
        raise ExportError(f"no export path for architecture {arch!r}")

    # Authoritative numeric samplerate at both top-level and metadata (never stringified).
    samplerate = int(manifest.get("samplerate", config.samplerate))
    model_dict["samplerate"] = samplerate

    # Propagate experiment metadata to top-level model dictionary.
    # Model license is distinct from training source code license (MIT).
    # Default model license to Non-Commercial (CC BY-NC 4.0) unless overridden.
    meta = dict(config.metadata) if config.metadata else {}
    raw_license = meta.get("license")
    if not isinstance(raw_license, str) or not raw_license.strip():
        meta["license"] = "CC BY-NC 4.0"
    meta["samplerate"] = samplerate

    # Ordered conditioning parameter names matching manifest tensor channel order.
    manifest_param_names = manifest.get("param_names")
    if isinstance(manifest_param_names, list) and all(
        isinstance(name, str) for name in manifest_param_names
    ):
        param_names = list(manifest_param_names)
    else:
        param_names = list(config.params.param_names)
    meta["param_names"] = param_names

    # Calibration levels (dBu): keep only finite numeric values.
    for cal_key in ("input_level_dbu", "output_level_dbu"):
        if cal_key in meta:
            val = _finite_float(meta[cal_key])
            if val is not None:
                meta[cal_key] = val
            else:
                meta.pop(cal_key, None)

    # Evaluation quality metrics (esr, snr_db) from experiment state, finite only.
    eval_state: Dict[str, Any] = {}
    try:
        state_doc = experiment.state()
        phases = state_doc.get("phases") if isinstance(state_doc, dict) else None
        if isinstance(phases, dict) and isinstance(phases.get("evaluate"), dict):
            eval_state = phases["evaluate"]
    except Exception:
        eval_state = {}

    for metric_key in ("esr", "snr_db"):
        raw_val = (
            eval_state[metric_key]
            if metric_key in eval_state
            else meta.get(metric_key)
        )
        val = _finite_float(raw_val)
        if val is not None:
            meta[metric_key] = val
        else:
            meta.pop(metric_key, None)

    # Playback trims, in dB, read by AIDA-X and aidadsp-lv2 from the top level
    # of the file. They exist to balance the loudness of models within a
    # library; they are not the amplifier's gain, which the network reproduces
    # by itself. Set them in the config's metadata block.
    for key in ("in_gain", "out_gain"):
        if key in meta:
            val = _finite_float(meta[key])
            if val is not None:
                meta[key] = val
                model_dict[key] = val
            else:
                meta.pop(key, None)

    model_dict["metadata"] = meta

    model_dict = _to_list(model_dict)

    artifact_dir = experiment.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifact_dir / "model.aidax"
    with open(out_path, "w") as f:
        json.dump(model_dict, f, indent=4, allow_nan=False)
    LOGGER.info("Exported model to %s", out_path)

    return {"artifact": str(out_path)}
