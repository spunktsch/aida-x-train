#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sort, validate, and copy exported .aidax models into a structured ready/ library.

Destination layout:
    ready/<samplerate>/<quality>/<modeltype>/<company>_<model>_<channel>_<quality>_<modeltype>_<geartype>_<author>.aidax

Designed for the new aida-x-train workflow (runs/*/artifacts/model.aidax,
v1.2 metadata, SimpleRNN LSTM/GRU and WaveNet A1/A2 architectures) while
remaining backwards-compatible with legacy Results/**/*.aidax exports.

Features:
- Detects architecture and quality tier directly from the .aidax JSON layers
  (not just from filenames), covering LSTM, GRU, multi-layer RNNs, and WaveNet.
- Distinguishes snapshot vs parametric models via param_names / in_shape.
- Rejects corrupted JSON or models containing NaN / Infinity weights.
- ESR-based overwrite protection: keeps the better (lower ESR) model unless
  --force is passed.
- Supports --dry-run, custom --source / --ready directories, and --author.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


QUALITY_TIERS = (
    "light",
    "standard",
    "high",
    "desktop",
    "ultra",
    "wavenet_nano",
    "wavenet_a2",
    "wavenet_a1",
    "wavenet",
)

def default_ready_dir() -> Path:
    """Use AIDA_READY_DIR env var when configured, otherwise local ready/."""
    env_dir = os.environ.get("AIDA_READY_DIR", "").strip()
    if env_dir:
        candidate = Path(env_dir)
        try:
            if candidate.parent.exists():
                return candidate
        except OSError:
            pass
    return Path("ready")


DEFAULT_READY_DIR = default_ready_dir()

# Trailing architecture annotations sometimes present in metadata.name, e.g. "(LSTM48)" or "(WAVENET_A1)"
_ARCH_SUFFIX_RE = re.compile(
    r"\s*\(\s*(?:(?:lstm|gru)[-_ ]?\d+(?:[-_x]\d+)?|wavenet(?:[-_ ]?a\d+(?:[-_ ]?(?:nano|standard))?)?)\s*\)\s*$",
    re.IGNORECASE,
)


@dataclass
class ModelInfo:
    source_file: Path
    samplerate: str
    arch_tag: str
    quality: str
    modeltype: str
    company: str
    model: str
    channel: str
    geartype: str
    author: str
    esr: Optional[float]
    snr_db: Optional[float]

    def filename(self) -> str:
        return (
            f"{self.company}_{self.model}_{self.channel}_"
            f"{self.quality}_{self.modeltype}_{self.geartype}_{self.author}.aidax"
        )

    def destination(self, ready_dir: Path) -> Path:
        return ready_dir / self.samplerate / self.quality / self.modeltype / self.filename()


def safe_slug(value: str, *, space_replacement: str = "", lowercase: bool = True) -> str:
    """Normalize a metadata field into a filesystem-safe token."""
    text = str(value or "").strip()
    if lowercase:
        text = text.lower()
    text = re.sub(r"[\s/\\]+", space_replacement, text)
    text = "".join(c for c in text if c.isalnum() or c in "._-")
    text = re.sub(r"[-_]{2,}", lambda m: m.group(0)[0], text)
    return text.strip("._-") or "unknown"


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant encountered: {token}")


def _check_finite_numbers(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, float):
                if not math.isfinite(item):
                    raise ValueError(f"Non-finite float at {path}[{idx}]: {item}")
            elif isinstance(item, (list, dict)):
                _check_finite_numbers(item, f"{path}[{idx}]")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(val, (float, list, dict)):
                _check_finite_numbers(val, f"{path}.{key}")


def _finite_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def load_and_validate_aidax(path: Path) -> Dict[str, Any]:
    """Load an .aidax JSON file and verify it contains valid, finite model data."""
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_non_finite)
    if not isinstance(data, dict):
        raise ValueError("Top-level .aidax JSON must be an object")

    has_layers = isinstance(data.get("layers"), list) and len(data["layers"]) > 0
    has_weights = isinstance(data.get("weights"), list) and len(data["weights"]) > 0
    if not (has_layers or has_weights):
        raise ValueError("Missing model layers/weights in .aidax file")

    _check_finite_numbers(data)
    return data


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_recurrent_quality(hidden_size: int, num_layers: int) -> str:
    if num_layers <= 1:
        if hidden_size <= 12:
            return "light"
        if hidden_size <= 16:
            return "standard"
        if hidden_size <= 24:
            return "high"
        if hidden_size <= 56:
            return "desktop"
        return "ultra"

    # Multi-layer recurrent topologies (e.g. LSTM12x2, LSTM8x3)
    effective = hidden_size * math.sqrt(num_layers)
    if effective <= 14:
        return "light"
    if effective <= 20:
        return "standard"
    if effective <= 32:
        return "high"
    if effective <= 64:
        return "desktop"
    return "ultra"


def detect_architecture_and_quality(data: Dict[str, Any], source_file: Path) -> Tuple[str, str]:
    """Inspect .aidax JSON structure to determine (arch_tag, quality_tier)."""
    arch = str(data.get("architecture") or "").strip().lower()
    layers = data.get("layers") if isinstance(data.get("layers"), list) else []

    # 1. WaveNet architecture (aida-x-train v1.2)
    wavenet_arrays = [
        layer for layer in layers
        if isinstance(layer, dict) and str(layer.get("type", "")).lower() == "wavenet-layer-array"
    ]
    if arch == "wavenet" or wavenet_arrays:
        n_arrays = len(wavenet_arrays)
        if n_arrays >= 2:
            return "WAVENET_A1", "wavenet_a1"
        if n_arrays == 1:
            channels = int(wavenet_arrays[0].get("channels") or 0)
            if 0 < channels <= 4:
                return "WAVENET_A2_NANO", "wavenet_nano"
            return "WAVENET_A2", "wavenet_a2"
        return "WAVENET", "wavenet"

    # 2. SimpleRNN (LSTM / GRU)
    rec_layers = [
        layer for layer in layers
        if isinstance(layer, dict) and str(layer.get("type", "")).lower() in ("lstm", "gru")
    ]
    if rec_layers:
        unit = str(rec_layers[0].get("type", "lstm")).upper()
        shape = rec_layers[0].get("shape")
        hidden_size = 0
        if isinstance(shape, list) and shape and isinstance(shape[-1], int):
            hidden_size = int(shape[-1])
        num_layers = len(rec_layers)
        if hidden_size > 0:
            suffix = f"x{num_layers}" if num_layers > 1 else ""
            arch_tag = f"{unit}{hidden_size}{suffix}"
            quality = _detect_recurrent_quality(hidden_size, num_layers)
            return arch_tag, quality

    # 3. Last-resort fallback: filename / parent folder regex (legacy exports)
    probe = f"{source_file.parent.name}_{source_file.name}"
    match = re.search(r"(LSTM|GRU)[-_]?(\d+)", probe, re.IGNORECASE)
    if match:
        unit = match.group(1).upper()
        hidden_size = int(match.group(2))
        return f"{unit}{hidden_size}", _detect_recurrent_quality(hidden_size, 1)

    if "wavenet" in probe.lower():
        if "a1" in probe.lower():
            return "WAVENET_A1", "wavenet_a1"
        if "nano" in probe.lower():
            return "WAVENET_A2_NANO", "wavenet_nano"
        if "a2" in probe.lower():
            return "WAVENET_A2", "wavenet_a2"
        return "WAVENET", "wavenet"

    return "UNKNOWN", "unknown"


def _load_sibling_experiment_info(source_file: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """For runs/<exp>/artifacts/model.aidax, optionally read state.json and config.json."""
    exp_dir = source_file.parent.parent if source_file.parent.name == "artifacts" else source_file.parent
    state_doc: Dict[str, Any] = {}
    config_doc: Dict[str, Any] = {}

    state_path = exp_dir / "state.json"
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state_doc = loaded
        except Exception:
            pass

    config_path = exp_dir / "config.json"
    if config_path.is_file():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                config_doc = loaded
        except Exception:
            pass

    return state_doc, config_doc


def _extract_samplerate(data: Dict[str, Any], md: Dict[str, Any], source_file: Path) -> str:
    for candidate in (data.get("samplerate"), md.get("samplerate")):
        val = _finite_float(candidate)
        if val is not None and val > 0:
            return str(int(round(val)))
        if isinstance(candidate, str) and candidate.strip().isdigit():
            return candidate.strip()

    probe = str(source_file)
    for sr in ("44100", "48000", "88200", "96000"):
        if sr in probe:
            return sr
    return "48000"


def _extract_modeltype(
    data: Dict[str, Any],
    md: Dict[str, Any],
    *,
    param_label: str = "parametric",
) -> str:
    explicit = md.get("modeltype") or md.get("model_type")
    if isinstance(explicit, str) and explicit.strip():
        return safe_slug(explicit)

    param_names = md.get("param_names")
    if isinstance(param_names, list) and len(param_names) > 0:
        return safe_slug(param_label)

    in_shape = data.get("in_shape")
    if isinstance(in_shape, list) and in_shape and isinstance(in_shape[-1], int):
        if in_shape[-1] > 1:
            return safe_slug(param_label)

    return "snapshot"


def _extract_geartype(md: Dict[str, Any], source_file: Path) -> str:
    explicit = md.get("geartype") or md.get("gear_type")
    if isinstance(explicit, str) and explicit.strip():
        return safe_slug(explicit, space_replacement="_")

    probe = " ".join(
        str(x or "")
        for x in (md.get("name"), md.get("gear_model"), md.get("tone_type"), source_file.parent.parent.name, source_file.parent.name)
    ).lower()

    if any(tok in probe for tok in ("full rig", "full_rig", "fullrig", "_cab", " cab", "combo")):
        return "full_rig"
    if any(tok in probe for tok in ("pedal", "overdrive", "distortion", "fuzz", "boost", "stomp")):
        return "pedal"
    if "preamp" in probe:
        return "preamp"
    return "amp_head"


def _parse_company_model_channel(
    md: Dict[str, Any],
    source_file: Path,
) -> Tuple[str, str, str]:
    # 1. Explicit fields (legacy + new v1.2)
    raw_company = md.get("amppedalcompany") or md.get("gear_make") or md.get("brand") or ""
    raw_model = md.get("modelname") or ""
    raw_channel = md.get("channel") or ""

    gear_model = str(md.get("gear_model") or "").strip()
    gear_model_paren = ""
    if gear_model:
        paren_match = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", gear_model)
        if paren_match:
            gear_model_base = paren_match.group(1).strip()
            gear_model_paren = paren_match.group(2).strip()
        else:
            gear_model_base = gear_model
        if not raw_model:
            raw_model = gear_model_base

    # 2. Extract channel / model hints from metadata.name, e.g. "Egnater Tweaker 40 - Brit Hot (LSTM48)"
    raw_name = str(md.get("name") or "").strip()
    clean_name = _ARCH_SUFFIX_RE.sub("", raw_name).strip() if raw_name else ""
    if clean_name and " - " in clean_name:
        left, right = clean_name.split(" - ", 1)
        if not raw_channel and right.strip():
            raw_channel = right.strip()
        if not raw_model and left.strip():
            left_clean = left.strip()
            if raw_company and left_clean.lower().startswith(str(raw_company).strip().lower()):
                left_clean = left_clean[len(str(raw_company).strip()):].strip(" -_")
            if left_clean:
                raw_model = left_clean

    if not raw_channel and gear_model_paren:
        raw_channel = gear_model_paren

    # 3. Folder-name fallback (supports both runs/<exp>/artifacts/model.aidax and Results/<exp>/*.aidax)
    exp_name = (
        source_file.parent.parent.name
        if source_file.parent.name == "artifacts"
        else source_file.parent.name
    )
    parts = [p for p in exp_name.split("_") if p]
    if not raw_company and len(parts) >= 1:
        raw_company = parts[0]
    if not raw_model:
        if len(parts) >= 2:
            raw_model = parts[1]
        elif clean_name:
            raw_model = clean_name
    if not raw_channel:
        if len(parts) >= 3:
            raw_channel = parts[2]
        else:
            raw_channel = "default"

    company = safe_slug(str(raw_company), space_replacement="")
    model = safe_slug(str(raw_model), space_replacement="")
    channel = safe_slug(str(raw_channel), space_replacement="-")
    return company, model, channel


def extract_model_info(
    data: Dict[str, Any],
    source_file: Path,
    *,
    default_author: str = "AIDADSP",
    param_label: str = "parametric",
) -> ModelInfo:
    state_doc, config_doc = _load_sibling_experiment_info(source_file)

    # Merge config metadata as lowest-priority fallback under embedded .aidax metadata
    md: Dict[str, Any] = {}
    if isinstance(config_doc.get("metadata"), dict):
        md.update(config_doc["metadata"])
    if isinstance(data.get("metadata"), dict):
        md.update(data["metadata"])

    arch_tag, quality = detect_architecture_and_quality(data, source_file)
    samplerate = _extract_samplerate(data, md, source_file)
    modeltype = _extract_modeltype(data, md, param_label=param_label)
    company, model, channel = _parse_company_model_channel(md, source_file)
    geartype = _extract_geartype(md, source_file)

    raw_author = md.get("author") or md.get("creator") or default_author
    author = safe_slug(str(raw_author), space_replacement="", lowercase=False).upper()

    esr = _finite_float(md.get("esr"))
    snr_db = _finite_float(md.get("snr_db"))
    if esr is None or snr_db is None:
        eval_phase = (
            state_doc.get("phases", {}).get("evaluate", {})
            if isinstance(state_doc.get("phases"), dict)
            else {}
        )
        if isinstance(eval_phase, dict):
            if esr is None:
                esr = _finite_float(eval_phase.get("esr"))
            if snr_db is None:
                snr_db = _finite_float(eval_phase.get("snr_db"))

    return ModelInfo(
        source_file=source_file,
        samplerate=samplerate,
        arch_tag=arch_tag,
        quality=quality,
        modeltype=modeltype,
        company=company,
        model=model,
        channel=channel,
        geartype=geartype,
        author=author,
        esr=esr,
        snr_db=snr_db,
    )


def _read_existing_esr(path: Path) -> Optional[float]:
    try:
        data = load_and_validate_aidax(path)
        md = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        return _finite_float(md.get("esr"))
    except Exception:
        return None


def discover_aidax_files(sources: List[Path]) -> List[Path]:
    found: List[Path] = []
    seen = set()
    for src in sources:
        if src.is_file() and src.suffix.lower() == ".aidax":
            resolved = src.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(src)
        elif src.is_dir():
            for p in sorted(src.rglob("*.aidax")):
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(p)
    return found


def process_file(
    source_file: Path,
    ready_dir: Path,
    *,
    default_author: str = "AIDADSP",
    param_label: str = "parametric",
    dry_run: bool = False,
    force: bool = False,
) -> Tuple[str, str]:
    """
    Validate and copy a single .aidax file into ready_dir.

    Returns (status, message) where status is one of:
    'copied', 'updated', 'unchanged', 'kept_better', 'failed'.
    """
    try:
        data = load_and_validate_aidax(source_file)
    except Exception as exc:
        return "failed", f"INVALID {source_file}: {exc}"

    info = extract_model_info(
        data,
        source_file,
        default_author=default_author,
        param_label=param_label,
    )
    dest_path = info.destination(ready_dir)
    esr_str = f"{info.esr * 100:.3f}%" if info.esr is not None else "n/a"
    snr_str = f"{info.snr_db:.2f} dB" if info.snr_db is not None else "n/a"

    action = "copied"
    detail = ""

    if dest_path.exists():
        if _sha256(source_file) == _sha256(dest_path):
            return (
                "unchanged",
                f"UNCHANGED [{info.arch_tag} -> {info.quality}/{info.modeltype}] "
                f"{dest_path} (ESR={esr_str}, SNR={snr_str})",
            )

        existing_esr = _read_existing_esr(dest_path)
        if not force and info.esr is not None and existing_esr is not None:
            if info.esr >= existing_esr:
                return (
                    "kept_better",
                    f"SKIPPED (existing better/equal: {existing_esr * 100:.3f}% <= {esr_str}) "
                    f"for {dest_path} from {source_file}",
                )
            action = "updated"
            detail = f" (improved ESR: {existing_esr * 100:.3f}% -> {esr_str})"
        else:
            action = "updated"
            if force:
                detail = " (--force)"

    # Check for stale files with the same filename in a different quality folder
    stale_paths: List[Path] = []
    fname = info.filename()
    for q in QUALITY_TIERS:
        if q != info.quality:
            candidate = ready_dir / info.samplerate / q / info.modeltype / fname
            if candidate.exists():
                stale_paths.append(candidate)

    if not dry_run:
        for stale in stale_paths:
            try:
                stale.unlink()
            except Exception as exc:
                print(f"  WARNING: could not remove stale file {stale}: {exc}")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, dest_path)

    prefix = "[DRY-RUN] " if dry_run else ""
    stale_note = f" (removed {len(stale_paths)} stale)" if stale_paths else ""
    return (
        action,
        f"{prefix}{action.upper()} [{info.arch_tag} -> {info.quality}/{info.modeltype}] "
        f"{source_file} -> {dest_path} (ESR={esr_str}, SNR={snr_str}){detail}{stale_note}",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sort, validate, and copy exported .aidax models into ready/."
    )
    parser.add_argument(
        "--source",
        type=Path,
        nargs="+",
        default=None,
        help="Source directory or .aidax file(s). Defaults to runs/ (or Results/ if runs/ does not exist).",
    )
    parser.add_argument(
        "--ready",
        type=Path,
        default=DEFAULT_READY_DIR,
        help=f"Destination root directory (default: {DEFAULT_READY_DIR}).",
    )
    parser.add_argument(
        "--author",
        default="AIDADSP",
        help="Fallback author tag when metadata.author is missing (default: AIDADSP).",
    )
    parser.add_argument(
        "--param-label",
        default="parametric",
        choices=("parametric", "conditional"),
        help="Modeltype label for conditioned/parametric models when metadata.modeltype is unset (default: parametric).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show planned actions without writing or deleting files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing ready models even if their ESR is lower/equal.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.source is not None:
        sources = args.source
    elif Path("runs").exists():
        sources = [Path("runs")]
    elif Path("Results").exists():
        sources = [Path("Results")]
    else:
        print("No default source directory found (checked runs/ and Results/). Pass --source.")
        return 1

    missing = [s for s in sources if not s.exists()]
    if missing:
        for m in missing:
            print(f"Source path not found: {m}")
        return 1

    aidax_files = discover_aidax_files(sources)
    print(f"Found {len(aidax_files)} .aidax file(s) in {', '.join(str(s) for s in sources)}.")
    if not aidax_files:
        return 0

    counts = {"copied": 0, "updated": 0, "unchanged": 0, "kept_better": 0, "failed": 0}
    for source_file in aidax_files:
        status, message = process_file(
            source_file,
            args.ready,
            default_author=args.author,
            param_label=args.param_label,
            dry_run=args.dry_run,
            force=args.force,
        )
        counts[status] += 1
        print(message)

    print(
        "\nSummary: "
        f"copied={counts['copied']}, updated={counts['updated']}, "
        f"unchanged={counts['unchanged']}, kept_better={counts['kept_better']}, "
        f"failed={counts['failed']}"
    )
    return 1 if counts["failed"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
