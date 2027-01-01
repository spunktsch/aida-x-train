#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase: prepare - turn recordings into a dataset ready for training.

Steps, in order:

  1. load each (input, target) pair and resample to the model's rate
  2. align them in time, using the blip at the start of the recording
  3. optionally normalise
  4. split into train / validation / test
  5. build the conditioning channels for parametric models
  6. save tensors plus a manifest describing what was done

The split comes from region markers in a csv file when one is given, so that
it is explicit and reproducible, rather than a ratio applied to whatever order
the recordings happen to be in.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

LOGGER = logging.getLogger("core")

SPLITS = ("train", "val", "test")

# Fractions used when the config does not provide region markers.
DEFAULT_SPLIT = {"train": 0.8, "val": 0.1, "test": 0.1}


class PrepareError(RuntimeError):
    pass


def _load_audio(path: Path, samplerate: int) -> Tuple[np.ndarray, int]:
    """Loads a recording at the requested rate, also reporting its native rate.

    The native rate is needed to interpret region bounds, which are sample
    indices measured before any resampling.
    """
    import soundfile as sf

    data, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]

    if rate != samplerate:
        from math import gcd
        from scipy.signal import resample_poly
        LOGGER.info("  resampling %s from %d to %d Hz", path.name, rate, samplerate)
        g = gcd(rate, samplerate)
        data = resample_poly(data, samplerate // g, rate // g).astype(np.float32)

    return data.astype(np.float32), int(rate)


def find_blip(
    signal: np.ndarray,
    samplerate: int = 48000,
    blip_region: Optional[Tuple[int, int]] = None,
    noise_region: Optional[Tuple[int, int]] = None,
) -> int:
    """Finds the alignment transient in a recording.

    When CSV region bounds are supplied, the noise floor and blip scan windows
    are derived from those regions (e.g. NAM v3 places blips at 10.0-12.0 s
    with noise calibration inside the blip region). Otherwise falls back to
    the legacy 0.08-0.20 s noise and 0.20-1.00 s scan windows.
    """
    if blip_region is not None:
        blip_start, blip_end = int(blip_region[0]), int(blip_region[1])
        if noise_region is not None:
            noise_window = slice(max(0, int(noise_region[0])), max(0, int(noise_region[1])))
        elif blip_start >= int(0.12 * samplerate):
            noise_window = slice(
                blip_start - int(0.12 * samplerate),
                blip_start - int(0.02 * samplerate),
            )
        elif blip_start > 0:
            noise_window = slice(0, blip_start)
        else:
            noise_window = slice(int(0.08 * samplerate), int(0.2 * samplerate))

        if (
            noise_region is not None
            and blip_start <= noise_window.start < noise_window.stop < blip_end
        ):
            # NAM v3 places the noise calibration slice inside the blips region
            # before the first blip; scanning from noise_window.stop skips any
            # preceding amp decay tail while capturing the first blip.
            scan_start = noise_window.stop
        else:
            # Other published CSVs place blip 1 right on blip_start; allow a
            # small pre-blip lookback (clamped against noise_window.stop) for
            # resampling pre-ringing or 1-sample rounding.
            floor_bound = noise_window.stop if noise_window.stop <= blip_start else 0
            lookback = min(int(0.05 * samplerate), max(0, blip_start - floor_bound))
            scan_start = max(0, blip_start - lookback)
        scan_window = slice(scan_start, blip_end)
    else:
        noise_window = (
            slice(max(0, int(noise_region[0])), max(0, int(noise_region[1])))
            if noise_region is not None
            else slice(int(0.08 * samplerate), int(0.2 * samplerate))
        )
        scan_window = slice(int(0.2 * samplerate), int(1.0 * samplerate))

    if scan_window.stop <= scan_window.start or len(signal) <= scan_window.stop:
        raise PrepareError(
            "recording is too short to contain an alignment blip "
            f"({len(signal)} samples, need more than {scan_window.stop})"
        )
    if noise_window.stop <= noise_window.start or len(signal) < noise_window.stop:
        raise PrepareError(
            "recording is too short to calibrate noise floor "
            f"({len(signal)} samples, need at least {noise_window.stop})"
        )

    background = np.max(np.abs(signal[noise_window]))
    threshold = max(background + 0.01, 1.01 * background)

    found = np.where(np.abs(signal[scan_window]) > threshold)[0]
    if found.size == 0:
        raise PrepareError(
            "no alignment blip found; pass align=false in the config if the "
            "recordings are already aligned"
        )
    return int(found[0]) + scan_window.start


# Number of samples added to every refined delay before the causality check.
# The blip-based coarse estimate is accurate to a few samples; this margin
# ensures the target always lags the input even if the estimate is slightly
# optimistic.
CAUSAL_MARGIN = 2


def _detect_polarity(
    input_signal: np.ndarray,
    target_signal: np.ndarray,
    samplerate: int,
    blip_x: Optional[int] = None,
    blip_y: Optional[int] = None,
) -> int:
    """Returns +1 if the amp preserves polarity, -1 if it inverts it.

    For logging only — alignment does not depend on this value because
    _refine_delay uses a polarity-blind proximity heuristic.

    Reads the sign of the dominant peak within the first energy lobe of each
    blip.  The first lobe ends at the first zero-crossing after the dominant
    sample, isolating it from the rebound half-cycle.
    """
    def _first_lobe_sign(sig: np.ndarray, blip: int) -> int:
        window = sig[blip : blip + 30]
        dom    = int(np.argmax(np.abs(window)))
        zc     = np.where(np.diff(np.sign(window[dom:])))[0]
        end    = dom + zc[0] + 2 if len(zc) > 0 else 30
        lobe   = window[:end]
        return int(np.sign(lobe[np.argmax(np.abs(lobe))]))

    if blip_x is None:
        blip_x = find_blip(input_signal, samplerate)
    if blip_y is None:
        blip_y = find_blip(target_signal, samplerate)
    return _first_lobe_sign(input_signal, blip_x) * _first_lobe_sign(target_signal, blip_y)


def _refine_delay(
    input_signal: np.ndarray,
    target_signal: np.ndarray,
    coarse: int,
    samplerate: int,
    radius_seconds: float = 0.02,
    blip_x: Optional[int] = None,
) -> int:
    """Refines a coarse blip-based delay by cross-correlating programme content.

    Threshold crossing on the blip alone is biased by tens of samples because
    the device under test changes the attack shape.  Correlating a long window
    of programme material measures the delay that matters for training.

    The cross-correlation oscillates at the guitar signal's fundamental frequency.
    For a phase-inverting amplifier the true alignment peak is negative, but its
    positive rebound may be larger in amplitude — so neither argmax, argmin, nor
    argmax(abs) reliably picks the correct peak on its own.

    Proximity anchor: the coarse blip estimate is accurate to within a few samples
    (the blip onset is causal and deterministic).  The positive and negative xcorr
    peaks are separated by roughly one half-period of the guitar fundamental
    (~88–264 samples at 44.1 kHz).  The correct peak must therefore be the one
    whose signed delta from coarse is smallest in absolute value.
    """
    from scipy.signal import correlate

    if blip_x is None:
        blip_x = find_blip(input_signal, samplerate)
    window = min(int(10.0 * samplerate), len(input_signal) // 4)
    start  = max(blip_x + samplerate, len(input_signal) // 8)
    radius = max(64, int(radius_seconds * samplerate))

    low  = start + coarse - radius
    high = start + coarse + window + radius
    if window <= 0 or low < 0 or high > len(target_signal):
        LOGGER.warning("  not enough signal to refine delay; using coarse %d", coarse)
        return coarse

    correlation = correlate(
        target_signal[low:high],
        input_signal[start : start + window],
        mode="valid",
        method="fft",
    )

    # Delta of the strongest positive and negative peaks relative to coarse.
    delta_pos = int(correlation.argmax())     - radius
    delta_neg = int((-correlation).argmax())  - radius

    # Pick whichever candidate is closer to the coarse blip estimate.
    delta = delta_pos if abs(delta_pos) <= abs(delta_neg) else delta_neg

    # Reject false correlation latch onto a musical fundamental period if it
    # drifts >4 samples away or would cause an acausal target delay (upstream
    # AidaDSP/aida-x-train af80959).
    max_drift = 4
    if abs(delta) > max_drift or (coarse + delta) < CAUSAL_MARGIN:
        LOGGER.info(
            "  xcorr delta %d exceeds max blip drift (+/-%d); keeping deterministic coarse blip %d",
            delta,
            max_drift,
            coarse,
        )
        return coarse

    return coarse + delta


def align(
    input_signal: np.ndarray,
    target_signal: np.ndarray,
    samplerate: int = 48000,
    offset: int = 0,
    blip_region: Optional[Tuple[int, int]] = None,
    noise_region: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Shifts the target so that it lines up with the input.

    Latency through the device under test means the target lags the input by
    an unknown amount; left uncorrected the model would have to learn a pure
    delay, which it cannot do beyond its receptive field.
    """
    blip_x = find_blip(
        input_signal, samplerate, blip_region=blip_region, noise_region=noise_region
    )
    blip_y = find_blip(
        target_signal, samplerate, blip_region=blip_region, noise_region=noise_region
    )
    coarse = blip_y - blip_x
    polarity = _detect_polarity(
        input_signal, target_signal, samplerate, blip_x=blip_x, blip_y=blip_y
    )
    polarity_str = "non-inverting" if polarity >= 0 else "inverting"
    refined = _refine_delay(
        input_signal, target_signal, coarse, samplerate, blip_x=blip_x
    )

    if refined != coarse:
        LOGGER.info(
            "  delay %d samples (%.2f ms), refined from blip coarse %d [%s]",
            refined,
            1000.0 * refined / samplerate,
            coarse,
            polarity_str,
        )
    else:
        LOGGER.info(
            "  delay %d samples (%.2f ms) [%s]",
            refined,
            1000.0 * refined / samplerate,
            polarity_str,
        )

    if refined < 0:
        if coarse >= 0:
            LOGGER.warning(
                "  refined delay %d is negative; falling back to coarse blip estimate %d",
                refined,
                coarse,
            )
            refined = coarse
        else:
            # The target cannot genuinely precede the input: a real device is
            # causal. A negative value here means the recording pair is mismatched
            # or the blip is absent; the model cannot be trained on acausal data.
            raise PrepareError(
                f"estimated delay is negative ({refined} samples), which would make "
                "the target precede the input; check that the recordings are a matching "
                "pair and both contain the alignment blip"
            )

    # Subtract CAUSAL_MARGIN from the left-shift so that the aligned target
    # still lags the input by at least CAUSAL_MARGIN samples (strict causality).
    # Positive `offset` also reduces the left-shift, leaving more lag.
    delay = refined - CAUSAL_MARGIN - offset

    if delay == 0:
        return target_signal[: len(input_signal)]

    if delay < 0:
        pad = -delay
        kept = target_signal[: max(0, len(input_signal) - pad)]
        return np.concatenate(
            [
                np.zeros(min(pad, len(input_signal)), np.float32),
                kept,
                np.zeros(max(0, len(input_signal) - pad - len(kept)), np.float32),
            ]
        )

    shifted = target_signal[delay : delay + len(input_signal)]
    return np.concatenate(
        [shifted, np.zeros(len(input_signal) - len(shifted), np.float32)]
    )


# Region colours used by the published datasets, for files whose region names
# are descriptive ('solo', 'volramp', ...) rather than split names.
_SPLIT_COLOURS = {"FF0000": "train", "0000FF": "val", "00FF00": "test"}


def _split_from_name(name: str) -> Optional[str]:
    """Maps a region name onto a split, or None if it is not a split marker.

    The conventions in the published region files are:

    - a trailing underscore disables a region (e.g. 'train_', 'test+val_').
      These are spares, kept in the file but excluded from training.
    - a name mentioning both validation and test (e.g. 'val+test' or
      'test+val', in either order) marks one region to be used for both.
    - otherwise the name is matched on 'train', 'val' or 'test'.
    - everything else ('samplerate', 'noise', 'blips', 'end', bare numbers)
      is annotation and belongs to no split.
    """
    name = name.strip().lower()
    if not name or name.endswith("_"):
        return None
    if "val" in name and "test" in name:
        return "val+test"
    for split in ("train", "val", "test"):
        if split in name:
            return split
    return None


def _read_csv_rows(
    path: Path, samplerate: int, original_samplerate: int
) -> Tuple[List[List[str]], float]:
    """Reads numeric region rows and computes the samplerate rescaling factor."""
    import csv

    rows: List[List[str]] = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        next(reader, None)  # header
        for row in reader:
            if len(row) >= 4 and row[2].strip().isdigit():
                rows.append(row)

    reference = None
    for row in rows:
        if row[1].strip().lower() == "samplerate":
            reference = int(row[3])
            break
    if reference is None:
        reference = original_samplerate
        LOGGER.warning(
            "  %s declares no reference samplerate; assuming the recording's %d Hz",
            path.name,
            reference,
        )

    scale = float(samplerate) / float(reference)
    if abs(scale - 1.0) > 1e-9:
        LOGGER.info(
            "  rescaling region bounds from %d to %d Hz", reference, samplerate
        )
    return rows, scale


def _alignment_regions_from_csv(
    path: Path, samplerate: int, original_samplerate: int
) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """Extracts scaled (blips, noise) regions from a Reaper region CSV.

    Disabled regions ending with '_' (such as nam_v2's trailing 'blips_') are
    ignored. Returns (blip_region, noise_region), each Optional[(start, end)].
    """
    rows, scale = _read_csv_rows(path, samplerate, original_samplerate)
    blip_region: Optional[Tuple[int, int]] = None
    noise_region: Optional[Tuple[int, int]] = None

    for row in rows:
        name = row[1].strip().lower()
        if not name or name.endswith("_"):
            continue
        if blip_region is None and name in ("blips", "blip"):
            blip_region = (int(int(row[2]) * scale), int(int(row[3]) * scale))
        elif noise_region is None and name == "noise":
            noise_region = (int(int(row[2]) * scale), int(int(row[3]) * scale))

    return blip_region, noise_region


def _regions_from_csv(
    path: Path, samplerate: int, original_samplerate: int
) -> Dict[str, List[Tuple[int, int]]]:
    """Reads region markers in Reaper's exported csv format.

    Bounds are sample indices, so they only mean something together with the
    rate they were measured at. A region named 'samplerate' carries that rate
    as its end offset; without one we assume the recording's own rate. Bounds
    are then rescaled to the rate being trained at, which is what lets a 48 kHz
    capture be trained at 44.1 kHz.

    Two naming conventions are supported. Region names are tried first; files
    that instead carry descriptive names fall back to the region colour, where
    red is training, blue validation and green test.
    """
    rows, scale = _read_csv_rows(path, samplerate, original_samplerate)

    regions: Dict[str, List[Tuple[int, int]]] = {name: [] for name in SPLITS}

    def add(split: str, start: int, end: int) -> None:
        start, end = int(start * scale), int(end * scale)
        if split == "val+test":
            regions["val"].append((start, end))
            regions["test"].append((start, end))
        else:
            regions[split].append((start, end))

    for row in rows:
        split = _split_from_name(row[1])
        if split:
            add(split, int(row[2]), int(row[3]))

    source = "region names"
    if not any(regions.values()):
        for row in rows:
            colour = row[5].strip().upper() if len(row) > 5 else ""
            if colour in _SPLIT_COLOURS:
                add(_SPLIT_COLOURS[colour], int(row[2]), int(row[3]))
        source = "region colours"

    if not any(regions.values()):
        raise PrepareError(
            f"{path} has no regions named train/val/test and none coloured "
            "red/blue/green, so it does not define a split"
        )

    LOGGER.info(
        "  split taken from %s: %s",
        source,
        ", ".join(f"{k} {len(v)} region(s)" for k, v in regions.items() if v),
    )
    return regions


# RMS level, in dBFS, the training targets are brought to unless the model config
# sets `target_rms_dbfs` to something else (or to null to leave them alone).
DEFAULT_TARGET_RMS_DBFS = -18.0


def target_level_dbfs(model_config: Dict[str, Any]) -> Optional[float]:
    """The RMS level to train at, or None when levelling is switched off."""
    value = model_config.get("target_rms_dbfs", DEFAULT_TARGET_RMS_DBFS)
    return None if value is None else float(value)


def compute_linear_gain(train_targets: List[np.ndarray], level_dbfs: float) -> float:
    """Gain that brings the training targets to `level_dbfs` RMS."""
    count = sum(t.size for t in train_targets)
    energy = 0.0
    chunk_size = 1_000_000
    for t in train_targets:
        flat = t.ravel()
        for offset in range(0, flat.size, chunk_size):
            chunk = flat[offset : offset + chunk_size].astype(np.float64)
            energy += float(np.dot(chunk, chunk))
    if count == 0 or energy == 0.0:
        raise PrepareError("the training target is silent; cannot set its level")
    rms = float(np.sqrt(energy / count))
    return float(10.0 ** (level_dbfs / 20.0) / rms)


def _slice_regions(
    signal: np.ndarray, regions: List[Tuple[int, int]]
) -> np.ndarray:
    if not regions:
        return np.zeros(0, np.float32)
    return np.concatenate([signal[start:end] for start, end in regions])


def _split_by_fraction(length: int) -> Dict[str, List[Tuple[int, int]]]:
    train_end = int(length * DEFAULT_SPLIT["train"])
    val_end = train_end + int(length * DEFAULT_SPLIT["val"])
    return {
        "train": [(0, train_end)],
        "val": [(train_end, val_end)],
        "test": [(val_end, length)],
    }


def run(experiment, force: bool = False) -> Dict[str, Any]:
    config = experiment.config
    samplerate = config.samplerate
    normalize = bool(config.model.get("normalization", False))
    do_align = bool(config.model.get("align", True))
    # Nudges the estimated delay, for checking alignment sensitivity. Positive
    # values shift the target less, leaving it lagging the input further.
    align_offset = int(config.model.get("align_offset", 0))

    manifest_path = experiment.dataset_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        LOGGER.info("Dataset already prepared; use --force to rebuild")
        with open(manifest_path) as handle:
            return json.load(handle)

    param_names = config.params.param_names
    columns: Dict[str, List[np.ndarray]] = {name: [] for name in SPLITS}
    targets: Dict[str, List[np.ndarray]] = {name: [] for name in SPLITS}
    # Length of each contiguous piece of audio, in the order they are
    # concatenated. Training uses this so that no segment straddles a join
    # between two regions: across such a join the target depends on input the
    # model never saw, which under high gain can be a whole decaying note.
    pieces: Dict[str, List[int]] = {name: [] for name in SPLITS}

    cached_input_path: Optional[Path] = None
    cached_input_signal: Optional[np.ndarray] = None
    cached_input_rate: int = samplerate

    for index, entry in enumerate(config.params.datasets):
        input_path, target_path = Path(entry.input), Path(entry.target)
        for path in (input_path, target_path):
            if not path.is_file():
                raise PrepareError(f"params.datasets[{index}]: {path} not found")

        LOGGER.info("[%d/%d] %s", index + 1, len(config.params.datasets), target_path.name)
        resolved_input = input_path.resolve()
        if cached_input_path == resolved_input and cached_input_signal is not None:
            input_signal = cached_input_signal
            original_rate = cached_input_rate
        else:
            cached_input_signal = None
            input_signal, original_rate = _load_audio(input_path, samplerate)
            cached_input_path = resolved_input
            cached_input_signal = input_signal
            cached_input_rate = original_rate

        target_signal, _ = _load_audio(target_path, samplerate)

        blip_region: Optional[Tuple[int, int]] = None
        noise_region: Optional[Tuple[int, int]] = None
        if do_align:
            if config.params.csv:
                blip_region, noise_region = _alignment_regions_from_csv(
                    Path(config.params.csv), samplerate, original_rate
                )
            target_signal = align(
                input_signal,
                target_signal,
                samplerate,
                offset=align_offset,
                blip_region=blip_region,
                noise_region=noise_region,
            )

        length = min(len(input_signal), len(target_signal))
        inp_view, tgt_view = input_signal[:length], target_signal[:length]

        if normalize:
            peak = float(np.max(np.abs(inp_view))) or 1.0
            inp_view = inp_view / peak
            tgt_view = tgt_view / peak

        if config.params.csv:
            regions = _regions_from_csv(
                Path(config.params.csv), samplerate, original_rate
            )
        else:
            regions = _split_by_fraction(length)

        for split in SPLITS:
            for start, end in regions[split]:
                x = inp_view[start:end]
                y = tgt_view[start:end]
                if x.size == 0:
                    continue

                # Conditioning channels: the parameter values the recording
                # was captured at, held constant for its whole duration.
                channels = [x]
                for name in param_names:
                    channels.append(np.full_like(x, float(entry.params[name])))

                columns[split].append(np.stack(channels, axis=-1))
                # Copy the target slice so the full target_signal buffer can be
                # reclaimed immediately after this iteration instead of staying
                # pinned in memory by a NumPy view.
                targets[split].append(np.array(y[:, None], dtype=np.float32, copy=True))
                pieces[split].append(int(x.size))

        del target_signal, inp_view, tgt_view
        gc.collect()

    cached_input_signal = None
    gc.collect()

    # Training targets are levelled to a fixed RMS (-18 dBFS).
    # Spectral and squared-error losses are not scale invariant, so without this
    # the balance between loss terms and the size of the gradients depend on how
    # hot each capture happened to be recorded. The data on disk stay untouched:
    # training multiplies the targets by `linear_gain` in memory and export
    # divides it back out of the model's final linear stage, so the exported
    # model keeps the amplifier's real gain.
    linear_gain = 1.0
    level = target_level_dbfs(config.model)
    if level is not None:
        linear_gain = compute_linear_gain(targets["train"], level)
        LOGGER.info(
            "  training targets levelled to %.1f dBFS RMS: linear_gain %.4f (%+.2f dB)",
            level,
            linear_gain,
            20.0 * np.log10(linear_gain),
        )

    summary: Dict[str, Any] = {
        "samplerate": samplerate,
        "linear_gain": linear_gain,
        "input_channels": 1 + len(param_names),
        "param_names": param_names,
        "aligned": do_align,
        "normalized": normalize,
        "split_source": "csv" if config.params.csv else "fraction",
        "splits": {},
        "pieces": {},
    }

    for split in SPLITS:
        if not columns[split]:
            LOGGER.warning("split '%s' is empty", split)
            summary["splits"][split] = 0
            continue

        x = np.concatenate(columns[split], axis=0)
        columns[split].clear()
        np.save(experiment.dataset_dir / f"x_{split}.npy", x)
        num_samples = len(x)
        del x
        gc.collect()

        y = np.concatenate(targets[split], axis=0)
        targets[split].clear()
        np.save(experiment.dataset_dir / f"y_{split}.npy", y)
        del y
        gc.collect()

        seconds = num_samples / samplerate
        summary["splits"][split] = num_samples
        summary["pieces"][split] = pieces[split]
        shortest = min(pieces[split]) / samplerate
        LOGGER.info(
            "  %-5s %9d samples (%6.1f s) in %d piece(s), shortest %.2f s",
            split,
            num_samples,
            seconds,
            len(pieces[split]),
            shortest,
        )

    if summary["splits"].get("train", 0) == 0:
        raise PrepareError("the train split is empty; check the csv regions")

    with open(manifest_path, "w") as handle:
        json.dump(summary, handle, indent=2)

    return summary
