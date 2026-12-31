#!/usr/bin/env python3
"""AIDA-X Edge Impulse CLI.

Drives a full model-training pipeline against the EI Studio API from a v2
experiment config, without touching the Studio UI.

Usage:
    export EI_STUDIO_API_KEY=<project api key>

    # Full pipeline from a config
    python3 -m ei.cli run --config configs/snapshot_lstm16_1.json --experiment runs/my_experiment

    # Or step by step
    python3 -m ei.cli configure-impulse --config configs/snapshot_lstm16_1.json
    python3 -m ei.cli prepare           --config configs/snapshot_lstm16_1.json --experiment runs/my_experiment
    python3 -m ei.cli upload            --experiment runs/my_experiment
    python3 -m ei.cli generate-features
    python3 -m ei.cli train             --config configs/snapshot_lstm16_1.json
    python3 -m ei.cli status            --job-id <id> --poll
    python3 -m ei.cli download          --experiment runs/my_experiment

Environment variables:
    EI_STUDIO_API_KEY   project API key (required). The project is derived from it.
    EI_HMAC_KEY         optional. When set, uploads are signed with it so Studio shows
                        them as verified; otherwise they are uploaded unsigned.
    EI_PROJECT_ID       optional sanity check. When set it must match the key's project.
    EI_DSP_BLOCK_ID     Raw Data DSP block ID (default: auto-detected)
    EI_LEARN_BLOCK_ID   custom learn block ID (default: auto-detected)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# OpenAPI schema resolver
#
# Paths and base URL are read from ei/openapi/studio.json (converted from the
# official YAML at fetch time). Call _url(operationId, key=value, ...) to
# build a fully-expanded URL without hard-coding path strings in the rest of
# the code. If the schema is updated the paths automatically follow.

# Fixed EI sensor layout. Must match ei/train.py and utils/dataset.py.
# All EI projects use these four axes; unused param channels are zero-filled.
MAX_EI_PARAMS = 2
EI_AXES = ["input_audio"] + [f"param_{i}" for i in range(MAX_EI_PARAMS)] + ["target_audio"]

_SCHEMA_PATH = Path(__file__).parent / "openapi" / "studio.json"


def _load_schema() -> tuple[str, dict[str, tuple[str, str]]]:
    """Returns (base_url, {operationId: (METHOD, path_template)})."""
    with open(_SCHEMA_PATH) as f:
        schema = json.load(f)
    base = schema.get("servers", [{}])[0].get("url", "https://studio.edgeimpulse.com/v1")
    ops: dict[str, tuple[str, str]] = {}
    for path, methods in schema.get("paths", {}).items():
        for method, spec in methods.items():
            if isinstance(spec, dict) and "operationId" in spec:
                ops[spec["operationId"]] = (method.upper(), path)
    return base, ops


try:
    _BASE_URL, _OPS = _load_schema()
except FileNotFoundError:
    raise SystemExit(f"OpenAPI schema not found at {_SCHEMA_PATH}. "
                     "Ensure ei/openapi/studio.json is present.")


def _url(operation_id: str, **params) -> str:
    """Returns the full URL for the given operationId with path params substituted.

    EI path parameters use {camelCase} (e.g. {projectId}); keyword arguments
    use snake_case (e.g. project_id=...). Both forms are accepted.
    """
    if operation_id not in _OPS:
        raise SystemExit(
            f"operationId {operation_id!r} not found in schema "
            f"({_SCHEMA_PATH}). Schema may need updating."
        )
    _, path = _OPS[operation_id]
    # substitute {camelCaseKey} from snake_case kwargs
    import re
    def _sub(m):
        key = m.group(1)                        # e.g. "projectId"
        snake = re.sub(r'([A-Z])', r'_\1', key).lower().lstrip('_')  # "project_id"
        val = params.get(snake) or params.get(key)
        if val is None:
            raise SystemExit(f"Missing parameter {key!r} for {operation_id!r}")
        return str(val)
    return _BASE_URL + re.sub(r'\{(\w+)\}', _sub, path)


# ---------------------------------------------------------------------------
# HTTP helpers

def _api_key() -> str:
    key = os.environ.get("EI_STUDIO_API_KEY", "")
    if not key:
        raise SystemExit("EI_STUDIO_API_KEY not set")
    return key


def _hmac_key() -> Optional[str]:
    """Returns the HMAC key for signing uploads, or None to upload unsigned.

    Signing is optional: the ingestion API stores unsigned samples (alg "none") and they
    train like any other. A signature only lets Studio mark the sample as verified.
    """
    return os.environ.get("EI_HMAC_KEY") or None


def _sign_payload(payload: Dict, hmac_key: Optional[str]) -> Dict:
    """Signs an EI Data Acquisition payload with HMAC-SHA256, or marks it unsigned."""
    import hmac as _hmac
    import hashlib
    import time
    payload["protected"]["iat"] = int(time.time())
    if not hmac_key:
        payload["protected"]["alg"] = "none"
        payload["signature"] = "00"
        return payload
    payload["protected"]["alg"] = "HS256"
    payload["signature"] = "0" * 64
    sig = _hmac.new(hmac_key.encode(), json.dumps(payload).encode(),
                    hashlib.sha256).hexdigest()
    payload["signature"] = sig
    return payload


_PROJECT_CACHE: Dict[str, str] = {}


def _project_id() -> str:
    """The project this API key belongs to, asked from Edge Impulse.

    A project API key is bound to one project, so there is nothing for the user to
    enter. EI_PROJECT_ID, when set, is only checked against it: a mismatch means the key
    belongs to another project than the one the user thinks they are working on.
    """
    key = _api_key()
    if key not in _PROJECT_CACHE:
        try:
            info = _get(_url("getCurrentApiKeyInfo"))
        except urllib.error.HTTPError as e:
            raise SystemExit(f"Edge Impulse rejected EI_STUDIO_API_KEY (HTTP {e.code}). "
                             f"Check that it is a project API key and has not been revoked.")
        if not info.get("success") or "projectId" not in info:
            raise SystemExit(f"Could not read the project of this API key: {info.get('error', info)}")
        _PROJECT_CACHE[key] = str(info["projectId"])
    pid = _PROJECT_CACHE[key]
    expected = os.environ.get("EI_PROJECT_ID", "")
    if expected and expected != pid:
        raise SystemExit(f"EI_PROJECT_ID={expected} but EI_STUDIO_API_KEY belongs to project "
                         f"{pid}. Unset EI_PROJECT_ID or use the key of project {expected}.")
    return pid


def _get(path_or_url: str, params: Optional[Dict] = None) -> Any:
    url = path_or_url if path_or_url.startswith("http") else _BASE_URL + path_or_url
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"x-api-key": _api_key()})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def _post(path_or_url: str, body: Any) -> Any:
    url = path_or_url if path_or_url.startswith("http") else _BASE_URL + path_or_url
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"x-api-key": _api_key(), "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def _patch(path_or_url: str, body: Any) -> Any:
    url = path_or_url if path_or_url.startswith("http") else _BASE_URL + path_or_url
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, method="PATCH",
        headers={"x-api-key": _api_key(), "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())




# ---------------------------------------------------------------------------
# Block discovery

def _get_impulse(pid: str) -> Dict:
    return _get(_url("getImpulse", project_id=pid))


def _find_dsp_block(pid: str) -> int:
    """Returns the first Raw Data DSP block ID."""
    override = os.environ.get("EI_DSP_BLOCK_ID")
    if override:
        return int(override)
    impulse = _get_impulse(pid)
    for block in impulse.get("impulse", {}).get("dspBlocks", []):
        if "raw" in block.get("type", "").lower() or block.get("type") == "raw-data":
            return int(block["id"])
    # Fallback: take the first DSP block
    blocks = impulse.get("impulse", {}).get("dspBlocks", [])
    if not blocks:
        raise SystemExit("No DSP blocks found in impulse. Configure the impulse in Studio first.")
    return int(blocks[0]["id"])


def _find_learn_block(pid: str) -> int:
    """Returns the custom learn block ID (the AIDA-X block)."""
    override = os.environ.get("EI_LEARN_BLOCK_ID")
    if override:
        return int(override)
    impulse = _get_impulse(pid)
    for block in impulse.get("impulse", {}).get("learnBlocks", []):
        # Custom blocks have a docker image or a custom flag
        if block.get("type") in ("custom", "keras-custom") or block.get("customBlockId"):
            return int(block["id"])
    blocks = impulse.get("impulse", {}).get("learnBlocks", [])
    if not blocks:
        raise SystemExit("No learn blocks found in impulse. Configure the impulse in Studio first.")
    return int(blocks[0]["id"])


# ---------------------------------------------------------------------------
# Config helpers

def _load_config(path: str) -> Dict:
    with open(path) as f:
        cfg = json.load(f)
    if "model_config" not in cfg:
        raise SystemExit(f"{path} is not a v2 config (missing model_config)")
    return cfg


def _config_samplerate(cfg: Dict) -> int:
    """The config's sample rate. A config without one is an error: no rate is ever assumed."""
    rate = cfg.get("model_config", {}).get("samplerate")
    if not rate:
        raise SystemExit("model_config.samplerate is missing from the config. Set it (for example "
                         "48000); the trainer never assumes a rate.")
    return int(rate)


def _config_to_custom_params(cfg: Dict) -> Dict[str, str]:
    """Converts an ExperimentConfig to EI customParameters (all strings)."""
    mc = cfg["model_config"]
    tr = cfg.get("training", {})
    pa = cfg.get("params", {})
    return {
        "model-type":      str(mc.get("unit_type", "LSTM")),
        "hidden-size":     str(mc.get("hidden_size", 16)),
        "n-layers":        str(mc.get("num_layers", 1)),
        "esr-weight":      str(mc.get("loss_functions", {}).get("esr", 0 if mc.get("loss_functions") else 0.75)),
        "dc-weight":       str(mc.get("loss_functions", {}).get("dc", 0 if mc.get("loss_functions") else 0.25)),
        "mse-weight":      str(mc.get("loss_functions", {}).get("mse", 0)),
        "mrstft-weight":   str(mc.get("loss_functions", {}).get("mrstft", 0)),
        "pre-filt":        str(mc.get("pre_filt", "awlp")),
        "pre-filt-lpf-hz": str(mc.get("pre_filt_lpf_hz") or 0),
        "samplerate":      str(_config_samplerate(cfg)),
        "normalization":           "1" if mc.get("normalization") else "0",
        "epochs":                  str(tr.get("epochs", 400)),
        "learning-rate":           str(tr.get("learning_rate", 5e-3)),
        "min-learning-rate":       str(tr.get("min_learning_rate", 1e-6)),
        "early-stopping-patience": str(tr.get("early_stopping_patience", 20)),
        "batch-size":              str(tr.get("batch_size", 16)),
        "segment-length":  str(tr.get("segment_length", 24000)),
        "warmup-length":   str(tr.get("warmup_length", 1000)),
        "tbptt-interval":  str(tr.get("tbptt_interval", 2048)),
        "n-params":        str(pa.get("n", 0)),
        "schema-version":  _shipped_schema_version(),
    }


def _axes_from_config(cfg: Dict):
    """Always returns the fixed EI axis list regardless of n_params.
    Unused param channels are zero-filled at upload time.
    """
    return EI_AXES


# ---------------------------------------------------------------------------
# Commands

_PARAMETERS_JSON = Path(__file__).parent / "parameters.json"


def _shipped_parameters() -> Dict:
    """The block definition shipped with this release (ei/parameters.json)."""
    with open(_PARAMETERS_JSON) as f:
        return json.load(f)


def _shipped_schema_version() -> str:
    """Release the shipped parameter list belongs to (the value of its schema-version item)."""
    for item in _shipped_parameters()["parameters"]:
        if item["param"] == "schema-version":
            return str(item["value"])
    return ""


def _declared_block(pid: str, learn_id: int) -> Optional[Dict]:
    """The custom block the project's learn block uses, as the PROJECT sees it.

    The project API key cannot read the block object itself (that needs a login), but
    `GET training/keras/{id}` lists, for the block the learn block selected, the
    parameters it declares. Edge Impulse passes a block only the parameters it declares.
    """
    keras = _get(_url("getKeras", project_id=pid, learn_id=learn_id))
    selected = [layer.get("organizationModelId") for layer in keras.get("visualLayers", [])
                if layer.get("type") == "transfer_organization"]
    for model in keras.get("transferLearningModels", []):
        if model.get("organizationModelId") in selected:
            return model
    return None


def _compare_block(block: Optional[Dict]):
    """Compares a project's declared block with ei/parameters.json.

    Returns (errors, warnings). Errors make training run with defaults or fail, warnings do
    not. Only what the API exposes can be compared: names, types and labels. The option
    lists of select parameters and the block's own default values are not readable.
    """
    shipped = _shipped_parameters()
    want = {p["param"]: p for p in shipped["parameters"]}
    if block is None:
        return ["the project's learn block has no custom AIDA-X block selected; open the impulse "
                "in Studio, pick the AIDA-X custom block and save"], []
    have = {p["param"]: p for p in block.get("customParameters", [])}
    errors, warnings = [], []
    missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
    if missing:
        errors.append("the block does not declare: " + ", ".join(missing) +
                      " (Edge Impulse would not pass them to the training job)")
    if extra:
        errors.append("the block declares parameters this release does not know: " + ", ".join(extra))
    for name in sorted(set(want) & set(have)):
        if want[name]["type"] != have[name].get("type"):
            errors.append(f"{name}: type is {have[name].get('type')!r}, expected {want[name]['type']!r}")
        elif want[name]["name"] != have[name].get("name"):
            warnings.append(f"{name}: label is {have[name].get('name')!r}, expected {want[name]['name']!r}")
    if bool(block.get("indRequiresGpu")) != bool(shipped["info"].get("indRequiresGpu")):
        warnings.append(f"block 'requires GPU' is {block.get('indRequiresGpu')}, "
                        f"expected {shipped['info'].get('indRequiresGpu')}")
    return errors, warnings


_FIX_BLOCK = (
    "Fix: the block's parameter list lives in the custom block (Studio > your profile > Custom blocks), "
    "not in the project. Either the block owner pastes the `parameters` array of ei/parameters.json "
    "there, or you re-clone the maintained project. A project API key cannot change the block."
)


def _check_project(cfg: Optional[Dict]) -> bool:
    """Prints a report for the key's project and returns True when training is safe."""
    pid = _project_id()
    print(f"Project {pid}")
    ok = True

    impulse = _get(_url("getImpulse", project_id=pid)).get("impulse", {})
    learn = impulse.get("learnBlocks", [])
    if not learn:
        print("  [FAIL] the impulse has no learn block. Clone the AIDA-X reference project: https://studio.edgeimpulse.com/public/836188/live")
        return False
    learn_id = int(os.environ.get("EI_LEARN_BLOCK_ID") or learn[0]["id"])
    block = _declared_block(pid, learn_id)
    errors, warnings = _compare_block(block)
    name = (block or {}).get("name", "(none)")
    print(f"  learn block {learn_id}: custom block {name!r}, repo {(block or {}).get('repositoryUrl')}")
    for line in errors:
        print(f"  [FAIL] {line}")
        ok = False
    for line in warnings:
        print(f"  [warn] {line}")
    if errors:
        print("  " + _FIX_BLOCK)
    else:
        print(f"  [ ok ] block declares the {len(block.get('customParameters', []))} parameters of "
              f"release {_shipped_schema_version()}")

    for learn_block in learn:
        processor = learn_block.get("trainingProcessor")
        if processor and processor != "gpu":
            print(f"  [warn] learn block {learn_block['id']}: training processor is {processor!r}. "
                  f"Fix: python3 -m ei.cli set-processor gpu (Studio has no field for it).")

    dsp_id = int(os.environ.get("EI_DSP_BLOCK_ID") or (impulse.get("dspBlocks") or [{}])[0].get("id") or 0)
    if dsp_id:
        dsp = _get(_url("getDspConfig", project_id=pid, dsp_id=dsp_id)).get("dsp", {})
        if dsp.get("normalizeData") not in (None, "none"):
            ok = False
            print(f"  [FAIL] DSP block {dsp_id}: normalizeData is {dsp['normalizeData']!r}. Studio would rescale "
                  f"the audio and param axes before training. Fix: python3 -m ei.cli generate-features")
        else:
            print(f"  [ ok ] DSP block {dsp_id}: features are not normalized")

    keras_info = _get(_url("getKeras", project_id=pid, learn_id=learn_id))
    tts = keras_info.get("trainTestSplit")
    if tts is not None and float(tts) != 0.0:
        ok = False
        print(f"  [FAIL] learn block {learn_id}: trainTestSplit is {tts} (Studio would steal "
              f"{100 * float(tts):.0f}% of training data as a random validation split). "
              f"Fix: run configure-impulse or train (sets it to 0).")
    elif tts is not None:
        print(f"  [ ok ] learn block {learn_id}: trainTestSplit is 0 (no Studio split)")

    if cfg is not None:
        stored = keras_info.get("customParameters") or {}
        wanted = _config_to_custom_params(cfg)
        for name in ("samplerate", "segment-length"):
            if name in stored and str(stored[name]) != wanted[name]:
                ok = False
                print(f"  [FAIL] stored {name} is {stored[name]} but the config says {wanted[name]}. "
                      f"`ei.cli train` sends the config's value, but a Save in Studio would train with "
                      f"the stored one. Fix: set it in the learn block's parameters in Studio.")
        _, changes = _plan_impulse(impulse, cfg)
        if changes:
            ok = False
            print("  [FAIL] the impulse does not match this config:")
            for line in changes:
                print("         - " + line)
            print("  Fix: python3 -m ei.cli configure-impulse --config <config>")
        else:
            print("  [ ok ] impulse matches the config (axes, window, frequency)")
    else:
        print("  [skip] impulse not checked (pass --config to check it against a config)")
    print("  RESULT: " + ("ok" if ok else "NOT ready, see the [FAIL] lines above"))
    return ok


def cmd_check(args):
    """Read-only report: is this project ready to train with this release of the CLI?"""
    cfg = _load_config(args.config) if getattr(args, "config", None) else None
    if not _check_project(cfg):
        raise SystemExit(1)


def cmd_prepare(args):
    """Generates EI Data Acquisition JSON/CBOR files from real recordings."""
    exp_dir = Path(args.experiment)
    ei_dir  = exp_dir / "ei_dataset"
    exp_dir.mkdir(parents=True, exist_ok=True)

    from ei.dataset import generate_edge_impulse_dataset

    dev_name = getattr(args, "device_name", None)
    out = generate_edge_impulse_dataset(
        args.config,
        out_dir=str(ei_dir),
        device_name=dev_name,
    )
    print(f"EI dataset written to {out}")


def _clear_samples(pid: str) -> None:
    """Deletes every sample in the project, after saying how many."""
    counts = {c: _get(_url("countSamples", project_id=pid), {"category": c}).get("count", 0)
              for c in ("training", "testing")}
    total = sum(counts.values())
    if not total:
        print("Project has no samples to replace.")
        return
    print(f"Replacing existing data: deleting {counts['training']} training and "
          f"{counts['testing']} testing samples.")
    result = _post(_url("deleteAllSamples", project_id=pid), {})
    if not result.get("success"):
        raise SystemExit(f"Could not delete the existing samples: {result.get('error', result)}")
    try:
        imp = _get(_url("getImpulse", project_id=pid)).get("impulse") or {}
        for b in imp.get("dspBlocks") or []:
            _post(_url("clearDspBlock", project_id=pid, dsp_id=b["id"]), {})
        _post(_url("clearDataExplorer", project_id=pid), {})
    except Exception:
        pass


_UPLOAD_MARKER = "uploaded.json"


def _dataset_tasks(ei_dir: Path) -> List[tuple]:
    """(category, path, x-label) for every prepared file: train 0 and val 1 in training, test 2."""
    tasks = []
    for category in ("training", "testing"):
        files = sorted(list((ei_dir / category).glob("*.cbor")) + list((ei_dir / category).glob("*.json")))
        for fpath in files:
            if category == "testing":
                label = "2"
            elif "_val_" in fpath.name:
                label = "1"
            else:
                label = "0"
            tasks.append((category, fpath, label))
    return tasks


def _dataset_fingerprint(tasks: List[tuple]) -> str:
    """Hash of the names, labels and bytes of the prepared files."""
    h = hashlib.sha256()
    for category, fpath, label in tasks:
        h.update(f"{category}/{fpath.name}:{label}:".encode())
        with open(fpath, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def _already_uploaded(pid: str, ei_dir: Path, tasks: List[tuple], fingerprint: str) -> bool:
    """True when our last upload to this project was this exact dataset and the project still
    holds that many samples. The marker is written only after an upload with no failures."""
    try:
        marker = json.loads((ei_dir / _UPLOAD_MARKER).read_text())
    except (OSError, ValueError):
        return False
    if str(marker.get("project_id")) != str(pid) or marker.get("fingerprint") != fingerprint:
        return False
    for category in ("training", "testing"):
        expected = sum(1 for t in tasks if t[0] == category)
        found = _get(_url("countSamples", project_id=pid), {"category": category}).get("count", -1)
        if found != expected:
            return False
    return True


def cmd_upload(args):
    """Replaces the project's data with the prepared dataset.

    The project holds one experiment's data at a time, so existing samples are deleted
    first (pass --keep-existing to add to them instead). Signing with EI_HMAC_KEY is optional.
    """
    exp_dir  = Path(args.experiment)
    ei_dir   = exp_dir / "ei_dataset"
    if not ei_dir.exists():
        raise SystemExit(f"No EI dataset at {ei_dir}. Run prepare first.")

    pid      = _project_id()
    tasks = _dataset_tasks(ei_dir)
    keep_existing = getattr(args, "keep_existing", False)
    fingerprint = _dataset_fingerprint(tasks)
    if not keep_existing and not getattr(args, "force_upload", False) \
            and _already_uploaded(pid, ei_dir, tasks, fingerprint):
        n_test = sum(1 for t in tasks if t[0] == "testing")
        print(f"Project {pid} already holds this dataset ({len(tasks) - n_test} training + {n_test} "
              f"testing samples, same content): upload skipped. Pass --force-upload to send it again.")
        return "skipped"

    hmac_key = _hmac_key()
    mode = "signed with EI_HMAC_KEY" if hmac_key else "unsigned (EI_HMAC_KEY not set)"
    print(f"Uploading to project {pid}, {mode}")
    (ei_dir / _UPLOAD_MARKER).unlink(missing_ok=True)
    if keep_existing:
        print("--keep-existing: existing samples stay.")
    else:
        _clear_samples(pid)

    import hmac as _hmac
    import time
    try:
        import cbor2 as _cbor2
    except ImportError:
        _cbor2 = None

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _upload_one(task):
        category, fpath, label = task
        is_cbor = fpath.suffix == ".cbor"
        url = f"https://ingestion.edgeimpulse.com/api/{category}/data"

        if is_cbor:
            if _cbor2 is None:
                raise SystemExit("cbor2 package required for uploading .cbor files")
            with open(fpath, "rb") as f:
                payload = _cbor2.load(f)
            payload["protected"]["iat"] = int(time.time())
            if hmac_key:
                payload["protected"]["alg"] = "HS256"
                payload["signature"] = "0" * 64
                raw_cbor = _cbor2.dumps(payload)
                payload["signature"] = _hmac.new(hmac_key.encode(), raw_cbor,
                                                 hashlib.sha256).hexdigest()
            else:
                payload["protected"]["alg"] = "none"
                payload["signature"] = "00"
            data = _cbor2.dumps(payload)
            content_type = "application/cbor"
        else:
            with open(fpath) as f:
                payload = json.load(f)
            payload = _sign_payload(payload, hmac_key)
            data = json.dumps(payload).encode()
            content_type = "application/json"

        req = urllib.request.Request(
            url, data=data, method="POST",
            headers={
                "x-api-key": _api_key(),
                "x-file-name": fpath.name,
                "x-label": label,
                "Content-Type": content_type,
            },
        )
        last_err = ""
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return (True, fpath.name, "")
            except urllib.error.HTTPError as e:
                last_err = str(e)
                if e.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = str(e)
            if attempt < 3:
                time.sleep(2 ** attempt)
        return (False, fpath.name, last_err)

    print(f"Uploading {len(tasks)} files in parallel (10 workers)...")
    ok = err = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futures = [ex.submit(_upload_one, t) for t in tasks]
        for f in as_completed(futures):
            success, fname, msg = f.result()
            if success:
                ok += 1
                if ok % 25 == 0 or ok == len(tasks):
                    print(f"  Uploaded {ok}/{len(tasks)}...")
            else:
                err += 1
                print(f"  ERR {fname}: {msg}")

    print(f"Upload done: {ok} OK, {err} failed")
    if err:
        raise SystemExit("Some uploads failed.")
    if not keep_existing:
        (ei_dir / _UPLOAD_MARKER).write_text(json.dumps(
            {"project_id": str(pid), "fingerprint": fingerprint, "files": len(tasks)}, indent=2))
    return "uploaded"


# Studio keeps these two options per DSP block and a new impulse gets different defaults on different plans
# (free: importance off, enterprise: importance on and standard-scaler normalization).
# "none" is required: any normalization rescales the audio and param_N axes before train.py reads them.
# Feature importance is not used by training and costs compute, so it is off, like the reference project.
_DSP_FEATURE_OPTIONS = {"calculateFeatureImportance": False, "normalizeData": "none"}


def cmd_generate_features(args):
    """Triggers EI DSP feature generation job and waits for all DSP worker jobs to finish."""
    pid    = _project_id()
    dsp_id = _find_dsp_block(pid)
    print(f"Generating features for DSP block {dsp_id}")
    result = _post(
        _url("generateFeaturesJob", project_id=pid),
        {"dspId": dsp_id, **_DSP_FEATURE_OPTIONS},
    )
    if not result.get("success"):
        raise SystemExit(f"Failed to start feature generation: {result}")
    job_id = result.get("id")
    print(f"Feature trigger job started: {job_id}")

    # Wait for trigger job and spawned dsp-features worker jobs to complete
    while True:
        jobs = _get(f"/api/{pid}/jobs").get("jobs", [])
        active = [
            j for j in jobs
            if not j.get("finished") and (
                "dsp" in j.get("categoryKey", "").lower() or
                "dsp" in j.get("key", "").lower() or
                j.get("id") == job_id
            )
        ]
        if not active:
            break
        active_ids = [j.get("id") for j in active]
        print(f"Feature generation running ({len(active)} active job(s): {active_ids})...")
        time.sleep(10)

    print("Features ready.")


def _ensure_train_test_split_zero(pid: str, learn_id: int) -> None:
    """Enforces trainTestSplit=0 on the learn block so Studio passes all training data untouched."""
    keras = _get(_url("getKeras", project_id=pid, learn_id=learn_id))
    tts = keras.get("trainTestSplit")
    if tts is not None and float(tts) == 0.0:
        return
    result = _post(_url("setKeras", project_id=pid, learn_id=learn_id), {"trainTestSplit": 0})
    if not result.get("success"):
        raise SystemExit(f"Could not set trainTestSplit=0: {result.get('error', result)}")
    print(f"Learn block {learn_id}: trainTestSplit {tts} -> 0")


def cmd_train(args):
    """Starts a training job via the EI API and prints the job ID."""
    cfg = _load_config(args.config)
    pid = _project_id()
    learn_id = _find_learn_block(pid)
    if getattr(args, "force", False):
        print("--force: skipping the block check.")
    else:
        errors, _ = _compare_block(_declared_block(pid, learn_id))
        if errors:
            print("Refusing to train: this project's custom block does not match this release.")
            for line in errors:
                print(f"  - {line}")
            raise SystemExit(_FIX_BLOCK + "\nRun `python3 -m ei.cli check` for the full report, "
                             "or pass --force to train anyway (missing parameters then use the "
                             "defaults inside the image).")
    _ensure_train_test_split_zero(pid, learn_id)
    custom_params = _config_to_custom_params(cfg)

    print(f"Starting training job on learn block {learn_id}")
    print(f"Parameters: {json.dumps(custom_params, indent=2)}")

    result = _post(
        _url("trainKerasJob", project_id=pid, learn_id=learn_id),
        {"customParameters": custom_params},
    )
    if not result.get("success"):
        raise SystemExit(f"Failed to start training job: {result}")

    job_id = result.get("id")
    print(f"Job started: id={job_id}")
    print(f"Monitor: python3 -m ei.cli status --job-id {job_id}")
    return job_id


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class _JobLog:
    """Prints a job's EI log lines once each, oldest first.

    The endpoint returns the last 1000 lines, newest first. Lines are identified by their
    timestamp plus their position among the lines with that same timestamp. A line equal to the
    one printed just before it is not printed again: EI repeats spinner lines such as "Pulling
    container image..." every few seconds, and Studio shows them once.
    """

    def __init__(self, pid: str, job_id) -> None:
        self.url = _url("getJobsLogs", project_id=pid, job_id=job_id)
        self.seen: set = set()
        self.last_text: Optional[str] = None

    def print_new(self) -> None:
        try:
            items = _get(self.url, {"limit": 1000}).get("stdout") or []
        except Exception:
            return                      # a log hiccup must not stop the poll
        per_ts: Dict[str, int] = {}
        for item in reversed(items):
            ts = item.get("created", "")
            n = per_ts.get(ts, 0)
            per_ts[ts] = n + 1
            key = (ts, n)
            if key in self.seen:
                continue
            self.seen.add(key)
            text = _ANSI.sub("", item.get("data", "")).rstrip("\n")
            text = re.sub(r"^\[spinner(-done)?\] ", "", text)
            if text.strip() and text != self.last_text:
                print(f"  | {text}")
                self.last_text = text


def cmd_status(args):
    """Prints a job's status; with --poll, waits for it and streams its EI log."""
    pid = _project_id()
    job_id = args.job_id
    poll = getattr(args, "poll", False)
    log = _JobLog(pid, job_id) if poll else None
    last_state = None

    while True:
        result = _get(_url("getJobStatus", project_id=pid, job_id=job_id))
        job     = result.get("job", {})
        finished = job.get("finished") or job.get("finishedAt")
        success  = job.get("finishedSuccessful") if finished else None
        state    = "finished" if finished else ("running" if job.get("started") else "queued")
        if log is not None:
            log.print_new()
        if state != last_state or not poll:
            print(f"Job {job_id}: {state}" + (f" success={success}" if state == "finished" else ""))
            last_state = state
        if state == "finished" or not poll:
            break
        time.sleep(10)

    return 0 if success else 1


_PREVIEW_ARTIFACTS = ("preview_target.wav", "preview_pred.wav", "spectral_snr.png", "metrics.json")


def _read_custom_data_file(pid: str, learn_id: int, rel_path: str) -> bytes:
    url = (_url("readLearnBlockCustomDataFile", project_id=pid, learn_id=learn_id)
           + "?" + urllib.parse.urlencode({"path": rel_path}))
    req = urllib.request.Request(url, headers={"x-api-key": _api_key()})
    with urllib.request.urlopen(req) as r:
        return r.read()


def _download_aidax(pid: str, learn_id: int, listing: Optional[dict] = None) -> bytes:
    """Fetches model.aidax from the learn block's custom_data folder.

    ei/train.py writes the model there. Jobs trained by older images served it
    through the tflite-float download instead, so that is the fallback. Whatever
    is returned must parse as a model file, otherwise we may have fetched the
    static TFLite stub and must not save it under the model's name.
    """
    if listing is None:
        listing = _get(_url("listLearnBlockCustomDataFiles", project_id=pid, learn_id=learn_id))
    paths = [f["path"] for f in listing.get("files", [])]
    match = [p for p in paths if p == "model.aidax" or p.endswith("/model.aidax")]
    if match:
        source = f"custom_data/{match[0]}"
        print(f"Downloading model.aidax from {source}")
        data = _read_custom_data_file(pid, learn_id, match[0])
    else:
        url = f"{_BASE_URL}/api/{pid}/learn-data/{learn_id}/model/tflite-float"
        source = "tflite-float (legacy)"
        print(f"Downloading model.aidax from {source}")
        req = urllib.request.Request(url, headers={"x-api-key": _api_key()})
        with urllib.request.urlopen(req) as r:
            data = r.read()
    try:
        model = json.loads(data)
    except ValueError:
        raise SystemExit(f"Downloaded {len(data)} bytes from {source} that are not a "
                         f".aidax model (JSON). Was the job trained by an image older than "
                         f"v0.1.1-beta, or is the file the static TFLite stub?")
    if "layers" not in model:
        raise SystemExit(f"Downloaded JSON from {source} has no 'layers': not a .aidax model.")
    return data


def cmd_download(args):
    """Downloads model.aidax and evaluation artifacts from the last finished EI training job."""
    pid = _project_id()
    learn_id = _find_learn_block(pid)
    exp_dir = Path(args.experiment)
    out_dir = exp_dir / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    listing = _get(_url("listLearnBlockCustomDataFiles", project_id=pid, learn_id=learn_id))
    dest = out_dir / "model.aidax"
    data = _download_aidax(pid, learn_id, listing=listing)
    dest.write_bytes(data)
    print(f"Saved {dest} ({len(data)} bytes)")

    paths = [f["path"] for f in listing.get("files", [])]
    for name in _PREVIEW_ARTIFACTS:
        match = [p for p in paths if p == name or p.endswith("/" + name)]
        if match:
            blob = _read_custom_data_file(pid, learn_id, match[0])
            (out_dir / name).write_bytes(blob)
            print(f"Saved {out_dir / name} ({len(blob)} bytes)")


def cmd_cancel(args):
    """Cancels active jobs in the Edge Impulse project."""
    pid = _project_id()
    job_id = getattr(args, "job_id", None)
    auto_yes = getattr(args, "yes", False)

    if job_id:
        target_ids = [int(job_id)]
    else:
        jobs = _get(f"/api/{pid}/jobs").get("jobs", [])
        active = [j for j in jobs if not j.get("finished")]
        if not active:
            print("No active jobs running in project.")
            return 0
        target_ids = [int(j["id"]) for j in active]

    print(f"Target jobs to cancel: {target_ids}")
    if not auto_yes:
        try:
            confirm = input(f"Are you sure you want to cancel job(s) {target_ids}? [y/N]: ").strip().lower()
            if confirm not in ("y", "yes"):
                print("Cancelled by user.")
                return 0
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled.")
            return 0

    for jid in target_ids:
        url = f"{_BASE_URL}/api/{pid}/jobs/{jid}/cancel"
        req = urllib.request.Request(
            url, data=b"{}", method="POST",
            headers={"x-api-key": _api_key(), "Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req) as r:
                res = json.loads(r.read())
                print(f"  Job {jid} cancel: {res.get('success', res)}")
        except Exception as e:
            print(f"  Job {jid} cancel error: {e}")
    return 0


def cmd_evaluate(args):
    """Evaluates an exported model.aidax on a dataset split and prints ESR, SNR, MAE."""
    import math
    import numpy as np

    exp_dir = Path(args.experiment)
    model_path = getattr(args, "model", None)
    if not model_path:
        model_path = exp_dir / "artifacts" / "model.aidax"
    else:
        model_path = Path(model_path)

    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")

    data_dir = getattr(args, "data_dir", None)
    if not data_dir:
        data_dir = exp_dir / "dataset"
    else:
        data_dir = Path(data_dir)

    split = getattr(args, "split", "test")
    x_file = data_dir / f"x_{split}.npy"
    y_file = data_dir / f"y_{split}.npy"

    if not x_file.exists() or not y_file.exists():
        raise SystemExit(f"Dataset split not found under {data_dir} (need x_{split}.npy, y_{split}.npy)")

    x_test = np.load(x_file)
    y_test = np.load(y_file)
    if x_test.ndim == 1:
        x_test = x_test[:, None]
    if y_test.ndim == 1:
        y_test = y_test[:, None]

    with open(model_path) as f:
        d = json.load(f)

    lstm_layers = [l for l in d["layers"] if l["type"] == "lstm"]
    dense_layers = [l for l in d["layers"] if l["type"] == "dense"]
    if not lstm_layers or not dense_layers:
        raise SystemExit("Unsupported model architecture in .aidax (requires LSTM + Dense)")

    num_layers = len(lstm_layers)
    w0 = np.array(lstm_layers[0]["weights"][0])
    in_dim = w0.shape[0]
    hidden_size = w0.shape[1] // 4

    try:
        import torch
        from core.models.recurrent import SimpleRNN

        model = SimpleRNN(
            hidden_size=hidden_size,
            num_layers=num_layers,
            unit_type="LSTM",
            input_size=in_dim,
        )
        state_dict = {}
        for l_idx, l in enumerate(lstm_layers):
            w_ih = torch.from_numpy(np.array(l["weights"][0], dtype=np.float32).T)
            w_hh = torch.from_numpy(np.array(l["weights"][1], dtype=np.float32).T)
            b_ih = torch.from_numpy(np.array(l["weights"][2], dtype=np.float32))
            state_dict[f"rec.weight_ih_l{l_idx}"] = w_ih
            state_dict[f"rec.weight_hh_l{l_idx}"] = w_hh
            state_dict[f"rec.bias_ih_l{l_idx}"]   = b_ih
            state_dict[f"rec.bias_hh_l{l_idx}"]   = torch.zeros_like(b_ih)
        dl = dense_layers[0]
        state_dict["lin.weight"] = torch.from_numpy(np.array(dl["weights"][0], dtype=np.float32).T)

        model.load_state_dict(state_dict)
        model.eval()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        x_in = x_test[:, :in_dim]
        x_tensor = torch.from_numpy(x_in.astype(np.float32)).unsqueeze(1).to(device)
        with torch.no_grad():
            pred = model(x_tensor).squeeze(1).cpu().numpy().flatten()
    except Exception:
        # Fallback to pure numpy sample-by-sample for lightweight CPU environments
        def sigmoid(v):
            return 1.0 / (1.0 + np.exp(-np.clip(v, -30.0, 30.0)))

        h_states = [np.array(l["weights"][3], copy=True) if len(l["weights"]) > 3 else np.zeros(hidden_size) for l in lstm_layers]
        c_states = [np.array(l["weights"][4], copy=True) if len(l["weights"]) > 4 else np.zeros(hidden_size) for l in lstm_layers]
        w_ihs = [np.array(l["weights"][0]) for l in lstm_layers]
        w_hhs = [np.array(l["weights"][1]) for l in lstm_layers]
        biases = [np.array(l["weights"][2]) for l in lstm_layers]
        d_w = np.array(dense_layers[0]["weights"][0])
        d_b = np.array(dense_layers[0]["weights"][1])

        out_samples = []
        for i in range(len(x_test)):
            cur_in = x_test[i, :in_dim]
            for l_idx in range(num_layers):
                gates = np.dot(cur_in, w_ihs[l_idx]) + np.dot(h_states[l_idx], w_hhs[l_idx]) + biases[l_idx]
                H = hidden_size
                i_gate = sigmoid(gates[0*H : 1*H])
                f_gate = sigmoid(gates[1*H : 2*H])
                g_gate = np.tanh(gates[2*H : 3*H])
                o_gate = sigmoid(gates[3*H : 4*H])
                c_states[l_idx] = f_gate * c_states[l_idx] + i_gate * g_gate
                h_states[l_idx] = o_gate * np.tanh(c_states[l_idx])
                cur_in = h_states[l_idx]
            y_sample = np.dot(h_states[-1], d_w) + d_b
            out_samples.append(y_sample[0])
        pred = np.array(out_samples).flatten()

    target = y_test[:, 0].flatten()
    err = target - pred
    esr = float(np.sum(err**2) / np.sum(target**2))
    snr = -10.0 * math.log10(esr) if esr > 0 else math.inf
    mae = float(np.mean(np.abs(err)))

    print(f"=== Evaluation of {model_path.name} on {split} split ({len(target)} samples) ===")
    print(f"  ESR : {esr:.6f}")
    print(f"  SNR : {snr:.2f} dB")
    print(f"  MAE : {mae:.6f}")
    print("==========================================================")
    return 0


def cmd_create_project(args):
    """Creates a new EI project and configures its impulse for this config.

    Prints the new project's API key, which is what the rest of the CLI needs
    (the project is derived from it).
    """
    cfg  = _load_config(args.config)
    name = args.name or cfg.get("metadata", {}).get("name", "aida-x-model")
    result = _post("/api/projects/create",
                   {"projectName": name, "createApiKey": True})
    if not result.get("success"):
        raise SystemExit(f"Failed to create project: {result}")
    pid  = str(result["id"])
    key  = result.get("apiKey", {}).get("key", "")
    print(f"Project created: id={pid}  name={name}")
    if key:
        print(f"API key: {key}")
    if key:
        print(f"  export EI_STUDIO_API_KEY={key}")
    # configure impulse immediately
    _configure_impulse(pid, cfg)
    return pid


def _window_ms(cfg: Dict) -> int:
    """Window length in ms: the config's segment_length at its sample rate (else segment_ms)."""
    sr = _config_samplerate(cfg)
    training = cfg.get("training", {})
    if "segment_length" in training:
        return int(round(1000.0 * float(training["segment_length"]) / sr))
    return int(round(float(training.get("segment_ms", 500.0))))


def _plan_impulse(existing: Dict, cfg: Dict):
    """Works out what the impulse must look like for this config.

    Returns (body, changes). `body` is the createImpulse request with every existing block
    kept (ids, learn block, post-processing) and only the fields we own overwritten.
    `changes` lists, in words, what differs; empty means the impulse already matches.
    The fields we own are the input block's axes, window length and frequency, and the
    DSP block's axes. Anything else, such as the learn block, is left alone.
    """
    sr = _config_samplerate(cfg)
    win_ms = _window_ms(cfg)
    axes = list(_axes_from_config(cfg))

    inputs = [dict(b) for b in existing.get("inputBlocks", [])]
    dsps = [dict(b) for b in existing.get("dspBlocks", [])]
    if not inputs:
        raise SystemExit("The project has no input block. Clone the AIDA-X reference project (https://studio.edgeimpulse.com/public/836188/live) "
                         "first (see ei/README.md); this CLI does not build an impulse from nothing.")
    if not dsps:
        raise SystemExit("The project has no DSP block. Clone the AIDA-X reference project first: https://studio.edgeimpulse.com/public/836188/live")

    changes = []
    inp = inputs[0]
    wanted = {"axes": axes, "windowSizeMs": win_ms, "windowIncreaseMs": win_ms,
              "frequencyHz": sr, "padZeros": False}
    for key, value in wanted.items():
        if inp.get(key) != value:
            changes.append(f"input block {inp.get('id')}: {key} {inp.get(key)!r} -> {value!r}")
            inp[key] = value
    for dsp in dsps:
        if dsp.get("axes") != axes:
            changes.append(f"DSP block {dsp.get('id')}: axes {dsp.get('axes')!r} -> {axes!r}")
            dsp["axes"] = axes

    body = {
        "inputBlocks":          inputs,
        "dspBlocks":            dsps,
        "learnBlocks":          existing.get("learnBlocks", []),
        "postProcessingBlocks": existing.get("postProcessingBlocks", []),
    }
    return body, changes


def _configure_impulse(pid: str, cfg: Dict, dry_run: bool = False) -> bool:
    """Makes the project's impulse match this config. Returns True if it changed anything.

    Does nothing when the impulse already matches, because updating an impulse makes
    Edge Impulse discard the generated features.
    """
    existing = _get(_url("getImpulse", project_id=pid)).get("impulse", {})
    body, changes = _plan_impulse(existing, cfg)
    if not changes:
        print("Impulse already matches this config (nothing changed).")
        if not dry_run:
            for lb in existing.get("learnBlocks", []):
                _ensure_train_test_split_zero(pid, int(lb["id"]))
        return False
    print("Impulse needs updating:" if not dry_run else "Impulse would be updated (dry run):")
    for line in changes:
        print("  - " + line)
    if dry_run:
        return True
    result = _post(_url("createImpulse", project_id=pid), body)
    if not result.get("success"):
        raise SystemExit(f"Updating the impulse failed: {result.get('error', result)}")
    print("Impulse updated. Generated features are discarded; run generate-features after uploading.")
    for lb in existing.get("learnBlocks", []):
        _ensure_train_test_split_zero(pid, int(lb["id"]))
    return True


def cmd_configure_impulse(args):
    """Makes the project's impulse axes, window and frequency match the config.

    The project is the one the API key belongs to. Run it once per project, or whenever the
    config's sample rate or segment length changes. It leaves the learn block untouched
    (model type, size and training settings are sent with every `train`, so they need no
    setup) and does nothing when the impulse already matches.
    """
    cfg = _load_config(args.config)
    pid = _project_id()
    _configure_impulse(pid, cfg, dry_run=getattr(args, "dry_run", False))


def cmd_set_processor(args):
    """Sets the training processor (cpu or gpu) of the project's learn block.

    Studio shows this per-impulse value only in the impulse list and has no field to change it
    (the project-level "Use GPU for training" box is a different setting that training does
    not read; see AGENTS.md). Everything else in the learn block is left as it is.
    """
    pid = _project_id()
    learn_id = _find_learn_block(pid)
    current = {b["id"]: b.get("trainingProcessor") for b in _get_impulse(pid)["impulse"]["learnBlocks"]}.get(learn_id)
    if current == args.processor:
        print(f"Learn block {learn_id} already uses {args.processor}.")
        return
    result = _post(_url("setKeras", project_id=pid, learn_id=learn_id), {"trainingProcessor": args.processor})
    if not result.get("success"):
        raise SystemExit(f"Could not set the training processor: {result.get('error', result)}")
    print(f"Learn block {learn_id}: training processor {current} -> {args.processor}")


def cmd_run(args):
    """Full pipeline: configure-impulse -> prepare -> upload -> generate-features -> train -> poll -> download."""
    print("=== configure-impulse ===")
    cmd_configure_impulse(args)

    print("\n=== prepare ===")
    cmd_prepare(args)

    print("\n=== upload ===")
    cmd_upload(args)

    print("\n=== generate-features ===")
    cmd_generate_features(args)

    print("\n=== train ===")
    job_id = cmd_train(args)

    print("\n=== poll ===")
    poll_args = argparse.Namespace(job_id=job_id, poll=True)
    rc = cmd_status(poll_args)
    if rc != 0:
        raise SystemExit("Training job failed.")

    print("\n=== download ===")
    cmd_download(args)

    print("\nDone. Model saved to", Path(args.experiment) / "artifacts")


# ---------------------------------------------------------------------------
# Entry point

def build_parser():
    p = argparse.ArgumentParser(
        prog="python3 -m ei.cli",
        description="AIDA-X Edge Impulse pipeline CLI",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    def with_config(sp):
        sp.add_argument("--config", required=True, help="v2 experiment config JSON")
        return sp

    def with_experiment(sp):
        sp.add_argument("--experiment", required=True, help="local experiment directory")
        return sp

    cp = sub.add_parser("create-project", help="create a new EI project and configure its impulse")
    with_config(cp)
    cp.add_argument("--name", default=None, help="project name (default: config metadata.name)")
    prep = with_config(with_experiment(sub.add_parser("prepare",       help="generate EI JSON dataset from recordings")))
    prep.add_argument("--device-name", default=None, help="uploader host/device name in EI (default: EI_DEVICE_NAME or hostname)")
    run_sp = with_config(with_experiment(sub.add_parser("run",             help="full pipeline")))
    run_sp.add_argument("--device-name", default=None, help="uploader host/device name in EI (default: EI_DEVICE_NAME or hostname)")
    run_sp.add_argument("--force-upload", action="store_true", help="upload even if the project already holds this dataset")
    ci = with_config(sub.add_parser("configure-impulse", help="make the project's impulse match the config"))
    ci.add_argument("--dry-run", action="store_true", help="show what would change, change nothing")
    up = with_experiment(sub.add_parser("upload", help="replace the project's data with the prepared dataset"))
    up.add_argument("--keep-existing", action="store_true", help="add to the existing samples instead of replacing them")
    up.add_argument("--force-upload", action="store_true", help="upload even if the project already holds this dataset")
    ck = sub.add_parser("check", help="read-only: is this project ready to train with this release?")
    ck.add_argument("--config", default=None, help="also check the impulse against this config")
    sub.add_parser("generate-features",              help="trigger DSP feature generation job")
    sp = sub.add_parser("set-processor", help="set the learn block's training processor")
    sp.add_argument("processor", choices=["cpu", "gpu"])
    tr_p = with_config(sub.add_parser("train",       help="start EI training job"))
    tr_p.add_argument("--force", action="store_true", help="train even if the block check fails")

    st = sub.add_parser("status", help="poll job status")
    st.add_argument("--job-id", required=True)
    st.add_argument("--poll", action="store_true", help="keep polling until done")

    with_experiment(sub.add_parser("download",  help="download model.aidax from EI"))

    cancel_p = sub.add_parser("cancel", help="cancel active jobs in Edge Impulse project")
    cancel_p.add_argument("--job-id", default=None, help="specific job ID to cancel (default: all active jobs)")
    cancel_p.add_argument("-y", "--yes", action="store_true", help="do not prompt for confirmation")

    eval_p = with_experiment(sub.add_parser("evaluate", help="evaluate exported model.aidax on a dataset split"))
    eval_p.add_argument("--model", default=None, help="path to model.aidax (default: <experiment>/artifacts/model.aidax)")
    eval_p.add_argument("--data-dir", default=None, help="path to dataset directory (default: <experiment>/dataset)")
    eval_p.add_argument("--split", default="test", choices=["train", "val", "test"], help="dataset split to evaluate (default: test)")

    return p


def main():
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
    )
    dispatch = {
        "create-project":    cmd_create_project,
        "run":               cmd_run,
        "configure-impulse": cmd_configure_impulse,
        "check":             cmd_check,
        "set-processor":     cmd_set_processor,
        "prepare":           cmd_prepare,
        "upload":            cmd_upload,
        "generate-features": cmd_generate_features,
        "train":             cmd_train,
        "status":            cmd_status,
        "download":          cmd_download,
        "cancel":            cmd_cancel,
        "evaluate":          cmd_evaluate,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
