#!/usr/bin/env python3
"""Edge Impulse custom learning block entry point for AIDA-X.

EI calls this as:
    python3 train.py --data-directory /home --epochs N --learning-rate LR
                     --out-directory /home/out [--samplerate 48000] ...

EI mounts the pre-split dataset in --data-directory:
    X_split_train.npy  (n_windows, window_samples * n_sensors)  float32
    Y_split_train.npy  (n_windows,)  EI regression labels (ignored)
    X_split_test.npy
    Y_split_test.npy

All hyperparameters come from the CLI arguments declared in parameters.json and
set via customParameters in the EI training API. No external config file is
needed. The block builds a v2 ExperimentConfig at runtime from those arguments
and calls core.cli train/export directly, keeping EI and aida-x-train on one
code path.
"""

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# After every training job EI's profiler reads /home/model.tflite and, if the file has any bytes,
# runs it on EI's validation split. Our model is not TFLite (it runs in RTNeural), and with
# trainTestSplit 0 that split is empty, so any real TFLite file ends in a traceback
# ("too many indices for array"). An empty file makes the profiler skip that step.

# Fixed sensor layout shared with utils/dataset.py and ei/cli.py.
# All EI projects use this fixed axis list; unused param channels are zero-filled.
# n_params (from --n-params) tells train.py how many leading param columns are real.
MAX_PARAMS  = 2
N_SENSORS   = 1 + MAX_PARAMS + 1   # input_audio, param0, param1, target_audio

EXP_DIR = "/tmp/ei_experiment"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-directory",  required=True)
    p.add_argument("--out-directory",   required=True)
    # Model architecture
    p.add_argument("--model-type",      default="LSTM")
    p.add_argument("--hidden-size",     type=int,   default=16)
    p.add_argument("--n-layers",        type=int,   default=1)
    # Removed feature. Still parsed so a block that still sends it does not fail,
    # but 1 is refused in main().
    p.add_argument("--skip-connection", type=int,   default=0)
    p.add_argument("--esr-weight",      type=float, default=0.75)
    p.add_argument("--dc-weight",       type=float, default=0.25)
    p.add_argument("--mse-weight",      type=float, default=0.0)
    p.add_argument("--mrstft-weight",   type=float, default=0.0)
    p.add_argument("--pre-filt",        default="awlp")
    p.add_argument("--pre-filt-lpf-hz", type=float, default=0.0,
                   help="low-pass cutoff in Hz for awlp/cwlp; 0 means the default")
    p.add_argument("--schema-version",  default="")
    # Training
    p.add_argument("--epochs",                  type=int,   default=400)
    p.add_argument("--learning-rate",           type=float, default=5e-3)
    p.add_argument("--min-learning-rate",       type=float, default=1e-6)
    p.add_argument("--early-stopping-patience", type=int,   default=20)
    p.add_argument("--samplerate",              type=int,   default=48000)
    p.add_argument("--segment-length",  type=int,   default=24000)
    p.add_argument("--batch-size",      type=int,   default=16)
    p.add_argument("--warmup-length",   type=int,   default=1000)
    p.add_argument("--tbptt-interval",  type=int,   default=2048)
    p.add_argument("--normalization",   type=int,   default=0)
    p.add_argument("--n-params",        type=int,   default=0)
    return p.parse_known_args()[0]


def _split_train_val_by_labels(X_train: np.ndarray, Y_train: Optional[np.ndarray], X_test: np.ndarray):
    """Splits X_train into (train_windows, val_windows) using Y_split_train labels.

    `ei.cli upload` tags CSV train windows with x-label "0" and CSV val windows with
    x-label "1" (both in EI's training category, with trainTestSplit=0). Edge Impulse
    maps sorted distinct labels to ascending integer indices in column 0 of
    Y_split_train.npy (or a 1-D vector). When two label indices are present, the lower
    index is train and the higher index is val. When X_test is non-empty (legacy
    trainTestSplit > 0), it is used as val if Y_train does not carry two splits.
    """
    if Y_train is not None and len(Y_train) == len(X_train):
        labels = Y_train[:, 0] if Y_train.ndim == 2 else Y_train
        uniq = np.unique(labels)
        print(f"Y_split_train: shape={Y_train.shape} dtype={Y_train.dtype} unique_col0={uniq[:10].tolist()} (count={len(uniq)})")
        if len(uniq) == 2:
            train_mask = labels == uniq[0]
            val_mask = labels == uniq[1]
            return X_train[train_mask], X_train[val_mask]
    return X_train, X_test


def load_ei_features(data_dir: str):
    """Loads EI pre-split .npy arrays. Reshapes to (-1, window_samples, N_SENSORS)."""
    X_train_flat = np.load(os.path.join(data_dir, "X_split_train.npy"), mmap_mode="r")
    X_test_flat  = np.load(os.path.join(data_dir, "X_split_test.npy"),  mmap_mode="r")
    print(f"Raw train: {X_train_flat.shape}  test: {X_test_flat.shape}")

    n_features = X_train_flat.shape[1]
    if n_features % N_SENSORS != 0:
        raise ValueError(
            f"Feature vector size {n_features} is not divisible by {N_SENSORS} sensors. "
            f"EI project must use fixed axes: input_audio, param_0, param_1, target_audio."
        )

    window_samples = n_features // N_SENSORS
    print(f"Features: {n_features} floats per window = {window_samples} samples x {N_SENSORS} sensors")

    X_train = X_train_flat.reshape(-1, window_samples, N_SENSORS).astype(np.float32)
    X_test  = X_test_flat.reshape( -1, window_samples, N_SENSORS).astype(np.float32)
    y_train_path = os.path.join(data_dir, "Y_split_train.npy")
    Y_train = np.load(y_train_path, mmap_mode="r") if os.path.isfile(y_train_path) else None
    return _split_train_val_by_labels(X_train, Y_train, X_test)


def check_knob_columns(windows: np.ndarray, n_params: int) -> Optional[str]:
    """Checks the MAX_PARAMS knob columns against n_params; returns an error message or None.

    Every EI project carries MAX_PARAMS knob columns, so a snapshot (n_params 0) uploads them as
    zeros and train.py drops them. A knob column past n_params that is not zero means the data has
    a knob the block parameters do not know about: dropping it would train one model over all knob
    settings mixed together, so this is an error. A kept column that never changes is only a
    warning: the model gets the input, but cannot learn what the knob does.
    """
    for k in range(MAX_PARAMS):
        col = windows[:, :, 1 + k]
        lo, hi = float(col.min()), float(col.max())
        if k >= n_params and (lo != 0.0 or hi != 0.0):
            return (f"the data has knob values on param_{k} (from {lo:g} to {hi:g}) but n-params is "
                    f"{n_params}. The block parameter n-params must match the config's params.n "
                    f"(`ei.cli train` sends it from the config).")
        if k < n_params and lo == hi:
            print(f"WARNING: knob param_{k} has the same value ({lo:g}) in every window; "
                  f"the model cannot learn what it does.")
    return None


def write_dataset(X_train, X_val, n_params: int, exp_dir: str, samplerate: int = 48000):
    dataset_dir = Path(exp_dir) / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Layout: [input_audio, param0, param1, target_audio] (N_SENSORS=4, fixed).
    # n_params tells us how many leading param columns carry real data;
    # trailing param columns are zeros and are dropped before training.
    # target_audio is always the last column.
    n_in = 1 + n_params          # input_audio + real param columns
    window_samples = X_train.shape[1]
    X_tr = X_train[:, :, :n_in].reshape(-1, n_in)
    y_tr = X_train[:, :, -1:].reshape(-1, 1)    # last column = target_audio

    np.save(dataset_dir / "x_train.npy", X_tr)
    np.save(dataset_dir / "y_train.npy", y_tr)

    pieces = {"train": [int(window_samples)] * int(X_train.shape[0])}
    if X_val is not None and len(X_val) > 0:
        X_va = X_val[:, :, :n_in].reshape(-1, n_in)
        y_va = X_val[:, :, -1:].reshape(-1, 1)
        np.save(dataset_dir / "x_val.npy",  X_va)
        np.save(dataset_dir / "y_val.npy",  y_va)
        np.save(dataset_dir / "x_test.npy", X_va)
        np.save(dataset_dir / "y_test.npy", y_va)
        pieces["val"] = [int(window_samples)] * int(X_val.shape[0])
    else:
        X_va = np.zeros((0, n_in), np.float32)
        y_va = np.zeros((0, 1), np.float32)

    # Same target levelling as the local pipeline: training multiplies the
    # targets by linear_gain, export divides it out of the output stage.
    from core.dataset.prepare import compute_linear_gain, target_level_dbfs

    level = target_level_dbfs({})
    linear_gain = compute_linear_gain([y_tr], level) if level is not None else 1.0
    print(f"Training targets levelled to {level} dBFS RMS: linear_gain {linear_gain:.4f}")

    manifest = {
        "input_channels": n_in,
        "samplerate": samplerate,
        "pieces": pieces,
        "linear_gain": linear_gain,
    }
    with open(dataset_dir / "manifest.json", "w") as f:
        json.dump(manifest, f)

    print(f"X_train: {X_tr.shape}  y_train: {y_tr.shape}")
    print(f"X_val:   {X_va.shape}  y_val:   {y_va.shape}")


def build_config(args, n_params: int, exp_dir: str) -> str:
    cfg = {
        "version": 1,
        "model_config": {
            "model": "SimpleRNN",
            "unit_type": args.model_type,
            "hidden_size": args.hidden_size,
            "num_layers": args.n_layers,
            "samplerate": args.samplerate,
            "normalization": args.normalization == 1,
            "loss_functions": {
                k: v for k, v in (
                    ("esr", args.esr_weight),
                    ("dc", args.dc_weight),
                    ("mse", getattr(args, "mse_weight", 0.0)),
                    ("mrstft", getattr(args, "mrstft_weight", 0.0)),
                ) if v > 0
            } or {"esr": 0.75, "dc": 0.25},
            "pre_filt": args.pre_filt,
            **({"pre_filt_lpf_hz": args.pre_filt_lpf_hz} if args.pre_filt_lpf_hz > 0 else {}),
        },
        "training": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "min_learning_rate": args.min_learning_rate,
            "early_stopping_patience": args.early_stopping_patience,
            "batch_size": args.batch_size,
            "segment_length": args.segment_length,
            "warmup_length": args.warmup_length,
            "tbptt_interval": args.tbptt_interval,
            "seed": 42,
        },
        "params": {"n": n_params, "datasets": [], "ei_mode": True},
        "metadata": {"name": "ei_aida_x"},
    }
    cfg_path = Path(exp_dir) / "config.json"
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    return str(cfg_path)


def main():
    args = parse_args()
    n_params = args.n_params
    if not 0 <= n_params <= MAX_PARAMS:
        # The EI files carry MAX_PARAMS knob columns and the target after them. A larger n would
        # silently read the target column as a knob.
        print(f"ERROR: n-params must be between 0 and {MAX_PARAMS}, got {n_params}. "
              f"Edge Impulse uses fixed axes; train locally for more knobs.")
        return 2
    if args.skip_connection:
        print("ERROR: skip connections are no longer supported; set 'Skip connections' to 0")
        return 2

    if args.schema_version:
        print(f"AIDA-X EI block schema {args.schema_version}")
    print(f"AIDA-X EI block: model={args.model_type}-{args.hidden_size}-{args.n_layers} "
          f"epochs={args.epochs} lr={args.learning_rate} sr={args.samplerate} "
          f"seg={args.segment_length} n_params={n_params}/{MAX_PARAMS}")

    sys.path.insert(0, "/app")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    X_train, X_test = load_ei_features(args.data_directory)
    for windows in (X_train, X_test):
        if len(windows):
            error = check_knob_columns(windows, n_params)
            if error:
                print(f"ERROR: {error}")
                return 2

    # The windows are joined end to end into one recording, and training cuts it into segments of
    # segment_length. A segment that is not a whole fraction of a window would run across the join
    # between two windows, which belong to different parts of the recordings. Edge Impulse passes
    # the project's stored value, which can be out of date.
    window_samples = X_train.shape[1]
    if window_samples % args.segment_length != 0:
        print(f"ERROR: segment-length {args.segment_length} does not divide the Edge Impulse window "
              f"of {window_samples} samples, so training segments would cross window joins. "
              f"Set segment-length to {window_samples} (or a divisor of it).")
        return 2

    for subdir in ("dataset", "checkpoints", "logs", "artifacts"):
        os.makedirs(os.path.join(EXP_DIR, subdir), exist_ok=True)

    write_dataset(X_train, X_test, n_params, EXP_DIR, args.samplerate)
    build_config(args, n_params, EXP_DIR)

    # Mark prepare complete so cli.py train skips the prepare phase
    with open(os.path.join(EXP_DIR, "state.json"), "w") as f:
        json.dump({"phases": {"prepare": {"completed_at": "ei"}}}, f)

    import core.cli as cli

    print("=== train ===")
    rc = cli.main(["train", "--experiment", EXP_DIR])
    if rc != 0:
        return rc

    if (os.path.exists(os.path.join(EXP_DIR, "dataset", "x_test.npy"))
            or os.path.exists(os.path.join(EXP_DIR, "dataset", "x_val.npy"))):
        print("=== evaluate ===")
        rc = cli.main(["evaluate", "--experiment", EXP_DIR])
        if rc != 0:
            return rc

    print("=== export ===")
    rc = cli.main(["export", "--experiment", EXP_DIR])
    if rc != 0:
        return rc

    os.makedirs(args.out_directory, exist_ok=True)
    custom_dir = os.path.join(args.out_directory, "custom_data")
    os.makedirs(custom_dir, exist_ok=True)
    for f in glob.glob(os.path.join(EXP_DIR, "artifacts", "*")):
        shutil.copy(f, args.out_directory)
        shutil.copy(f, custom_dir)
        print(f"  {os.path.basename(f)} -> {args.out_directory} (+ custom_data/)")
    best = os.path.join(EXP_DIR, "checkpoints", "best.pt")
    if os.path.exists(best):
        shutil.copy(best, args.out_directory)

    # model.tflite is an empty placeholder for EI's profiler (see the top of this file).
    # model.aidax stays model.aidax and is also written to custom_data/, which EI exposes
    # through the learn-data custom-data endpoints (this is how `ei.cli download` gets it).
    open(os.path.join(args.out_directory, "model.tflite"), "wb").close()
    print(f"  model.tflite (empty placeholder for EI's profiler) -> {args.out_directory}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
