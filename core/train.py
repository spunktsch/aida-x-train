#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase: train.

Plain PyTorch, with the pieces a framework would otherwise provide written
explicitly:

  - the dataset is held on the GPU. Audio datasets are small (half an hour of
    mono 48 kHz float32 is about 350 MB) and keeping them resident removes
    host-to-device copies from the inner loop entirely, which matters more for
    these models than anything else on this list.
  - TF32 and optional mixed precision.
  - truncated backpropagation through time for recurrent models, with an
    explicit warm-up during which the loss is not accumulated, so the model is
    not penalised for its initial transient.
  - checkpoint and resume, saved every epoch, because training is often run on
    preemptible machines.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from . import losses, models

LOGGER = logging.getLogger("core")


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Costs speed; only worth it when bit-identical runs are needed.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def _load_split(dataset_dir: Path, split: str, device: torch.device):
    x_path = dataset_dir / f"x_{split}.npy"
    y_path = dataset_dir / f"y_{split}.npy"
    if not x_path.is_file():
        return None, None

    x = torch.from_numpy(np.load(x_path)).to(device)
    y = torch.from_numpy(np.load(y_path)).to(device)
    return x, y


def _segment(
    x: torch.Tensor, y: torch.Tensor, length: int, pieces=None, context: int = 0
):
    """Chops a recording into equal segments: (seq_len, batch, channels).

    With `context` > 0 each segment is `context` samples longer: the extra
    samples come first and are real audio from the same piece, so a
    feed-forward model sees genuine history for the first sample that counts.
    Consecutive segments still advance by `length`, so the context overlaps the
    end of the previous one. The first `context` samples of a piece can only
    ever serve as context. The caller masks the prefix out of the loss.

    `pieces` gives the lengths of the contiguous stretches of audio that were
    concatenated to build the split. Segments are cut inside a piece and never
    across a join: at a join the target is still decaying from audio that is no
    longer present in the input, so a segment spanning one asks the model to
    reproduce something it cannot see. With a distorting amplifier at high gain
    that decay can last a long time.

    Captures should use regions of about half a second to a second for the same
    reason - long enough to be useful, short enough that bleed between adjacent
    regions stays small.
    """
    if not pieces:
        pieces = [x.shape[0]]

    xs, ys, dropped = [], [], 0
    offset = 0
    window = length + context
    for size in pieces:
        count = (size - context) // length if size >= window else 0
        if count == 0:
            dropped += size
        else:
            starts = offset + torch.arange(count, device=x.device) * length
            index = starts[:, None] + torch.arange(window, device=x.device)[None, :]
            xs.append(x[index])
            ys.append(y[index])
        offset += size

    if not xs:
        raise ValueError(
            f"no piece of the split is as long as one segment ({length} samples"
            + (f" plus {context} of context" if context else "")
            + "); reduce training.segment_length"
        )
    if dropped:
        LOGGER.warning(
            "  %d sample(s) dropped: pieces shorter than one segment of %d",
            dropped,
            length,
        )

    x = torch.cat(xs, dim=0).permute(1, 0, 2).contiguous()
    y = torch.cat(ys, dim=0).permute(1, 0, 2).contiguous()
    return x, y


def _autocast(precision: str, device: torch.device):
    if precision == "off" or device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _is_recurrent(model: torch.nn.Module) -> bool:
    return hasattr(model, "detach_hidden")


def _forward(model: torch.nn.Module, x: torch.Tensor, recurrent: bool) -> torch.Tensor:
    """Runs the model, hiding the layout difference between the families.

    Recurrent models work in (seq_len, batch, channels); convolutional ones in
    (batch, channels, seq_len).
    """
    if recurrent:
        return model(x)
    return model(x.permute(1, 2, 0)).permute(2, 0, 1)


def _build_scheduler(optimizer: torch.optim.Optimizer, training):
    """Learning-rate schedule selected by `training.scheduler`."""
    if training.scheduler == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=training.scheduler_gamma
        )
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=training.scheduler_factor,
        patience=training.scheduler_patience,
        min_lr=training.min_learning_rate,
    )


def _parameters_finite(model: torch.nn.Module) -> bool:
    return all(
        bool(torch.isfinite(p).all())
        for p in model.state_dict().values()
        if torch.is_tensor(p) and p.is_floating_point()
    )


def _gradients_finite(model: torch.nn.Module) -> bool:
    return all(
        bool(torch.isfinite(p.grad).all())
        for p in model.parameters()
        if p.grad is not None
    )


def _atomic_replace(tmp: Path, path: Path) -> None:
    try:
        tmp.replace(path)  # atomic on local FS
    except OSError:
        # Google Drive FUSE on Colab occasionally rejects atomic replace over synced files.
        import shutil

        shutil.move(str(tmp), str(path))


def _save_checkpoint(path: Path, **state: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    _atomic_replace(tmp, path)


def _save_history(path: Path, history: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as handle:
        json.dump(history, handle, indent=2)
    _atomic_replace(tmp, path)


def run(experiment, resume: bool = True) -> Dict[str, Any]:
    config = experiment.config
    training = config.training

    seed_everything(training.seed, training.deterministic)
    torch.backends.cuda.matmul.allow_tf32 = training.allow_tf32
    torch.backends.cudnn.allow_tf32 = training.allow_tf32
    if training.allow_tf32:
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info(
        "Training on %s%s",
        device,
        f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "",
    )

    with open(experiment.dataset_dir / "manifest.json") as handle:
        manifest = json.load(handle)
    input_channels = manifest["input_channels"]

    model = models.build(config.model, input_size=input_channels).to(device)
    recurrent = _is_recurrent(model)
    parameters = sum(p.numel() for p in model.parameters())
    LOGGER.info(
        "Model '%s': %s parameters, %s",
        config.model.get("model") or config.model.get("architecture"),
        f"{parameters:,}",
        "recurrent" if recurrent else "convolutional",
    )

    criterion = losses.build(config.model, samplerate=config.samplerate).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )
    scheduler = _build_scheduler(optimizer, training)
    # torch.amp.GradScaler was introduced in 2.1; use cuda.amp path for 2.0.x
    _GradScaler = getattr(torch.amp, "GradScaler", None) or torch.cuda.amp.GradScaler
    scaler = _GradScaler(
        "cuda", enabled=(training.precision == "fp16" and device.type == "cuda")
    ) if getattr(torch.amp, "GradScaler", None) else torch.cuda.amp.GradScaler(
        enabled=(training.precision == "fp16" and device.type == "cuda")
    )

    x_train, y_train = _load_split(experiment.dataset_dir, "train", device)
    x_val, y_val = _load_split(experiment.dataset_dir, "val", device)
    if x_train is None:
        raise RuntimeError("no training data; run the prepare phase first")

    # Samples at the front of every window that are real preceding audio used
    # only to prime the model and never scored: the receptive field for
    # feed-forward models, the settling period for recurrent ones.
    context = 0
    if training.context_windows:
        context = training.warmup_length if recurrent else int(model.receptive_field)

    # Targets are trained at a levelled amplitude (see prepare, model_config.
    # target_rms_dbfs); export divides the same gain out of the output stage.
    linear_gain = float(manifest.get("linear_gain", 1.0))
    if linear_gain != 1.0:
        y_train = y_train * linear_gain
        if y_val is not None:
            y_val = y_val * linear_gain
        LOGGER.info("Training targets scaled by %.4f", linear_gain)

    pieces = manifest.get("pieces", {})
    x_train, y_train = _segment(
        x_train, y_train, training.segment_length, pieces.get("train"), context
    )
    if x_val is not None:
        x_val, y_val = _segment(
            x_val, y_val, training.segment_length, pieces.get("val"), context
        )
    if context:
        LOGGER.info(
            "Context windows: %d real samples ahead of each %d-sample segment",
            context,
            training.segment_length,
        )

    LOGGER.info(
        "Data resident on %s: %d train segment(s) of %d samples",
        device,
        x_train.shape[1],
        training.segment_length,
    )

    start_epoch = 0
    best_loss = math.inf
    if resume and experiment.last_checkpoint.is_file():
        state = torch.load(
            experiment.last_checkpoint, map_location=device, weights_only=False
        )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"].cpu().to(torch.uint8))
        start_epoch = state["epoch"] + 1
        best_loss = state["best_loss"]
        LOGGER.info("Resuming from epoch %d (best %.6f)", start_epoch, best_loss)

        if start_epoch >= training.epochs:
            LOGGER.info("Already trained for %d epochs; nothing to do", training.epochs)
            return {"epochs": start_epoch, "best_loss": best_loss, "resumed": True}

    if recurrent and "mrstft" in {
        str(k).lower() for k in (config.model.get("loss_functions") or {})
    } and training.tbptt_interval < 8192:
        LOGGER.warning(
            "the mrstft loss is computed on each %d-sample truncated-BPTT chunk, which "
            "is shorter than its largest FFT window; set training.tbptt_interval to "
            "segment_length for a meaningful spectral loss",
            training.tbptt_interval,
        )

    # Leading samples of each window that are run but not scored: the settling
    # period for recurrent models, the context prefix for feed-forward ones.
    warmup = training.warmup_length if recurrent else context
    interval = training.tbptt_interval if recurrent else x_train.shape[0]

    # Error-to-signal ratio divides by the target's energy, so a chunk of near
    # silence produces an enormous value that swamps the average and the
    # gradient. Recordings legitimately contain silence (before the alignment
    # blip, between takes), so skip chunks with no signal in them rather than
    # distorting the metric with a large epsilon.
    silence_threshold = float(config.model.get("silence_threshold", 1.0e-6))
    # Optional per-segment input-energy gate: on high-gain captures the amp's
    # tube noise/hum during input silence easily exceeds `silence_threshold` on
    # the target, so masking segments where input audio (channel 0) is silent
    # stops ESR/DC from fitting random noise.
    input_silence_threshold = float(
        config.model.get("input_silence_threshold", 0.0)
    )

    history = []
    hist_path = experiment.log_dir / "history.json"
    if resume and start_epoch > 0 and hist_path.is_file():
        try:
            with open(hist_path) as handle:
                prev = json.load(handle)
            if isinstance(prev, list):
                history = [h for h in prev if int(h.get("epoch", -1)) < start_epoch]
        except Exception:
            history = []
    consecutive_nan_epochs = 0
    started = time.time()

    for epoch in range(start_epoch, training.epochs):
        model.train()
        order = torch.randperm(x_train.shape[1], device=device)
        epoch_loss, batches = 0.0, 0

        for start in range(0, len(order), training.batch_size):
            index = order[start : start + training.batch_size]
            xb, yb = x_train[:, index], y_train[:, index]

            if recurrent:
                model.reset_hidden()
                if warmup:
                    # Let the state settle without training on the transient.
                    with torch.no_grad():
                        _forward(model, xb[:warmup], recurrent)
                    model.detach_hidden()

            optimizer.zero_grad(set_to_none=True)
            segment_loss, steps = 0.0, 0

            # Recurrent models skip their settling period; feed-forward models
            # run the whole window, context included, and mask it out of the loss.
            first = warmup if recurrent else 0
            scored = 0 if recurrent else context

            for offset in range(first, xb.shape[0], interval):
                chunk_x = xb[offset : offset + interval]
                chunk_y = yb[offset : offset + interval]
                if chunk_x.shape[0] == 0:
                    break

                if float(torch.mean(chunk_y[scored:] ** 2)) < silence_threshold:
                    if recurrent:
                        # The state must still advance across skipped audio.
                        with torch.no_grad():
                            _forward(model, chunk_x, recurrent)
                        model.detach_hidden()
                    continue

                active = None
                if input_silence_threshold > 0.0:
                    in_energy = torch.mean(chunk_x[scored:, :, 0] ** 2, dim=0)
                    active = in_energy >= input_silence_threshold
                    if not bool(active.any()):
                        if recurrent:
                            with torch.no_grad():
                                _forward(model, chunk_x, recurrent)
                            model.detach_hidden()
                        continue

                with _autocast(training.precision, device):
                    prediction = _forward(model, chunk_x, recurrent)
                    pred_scored = prediction[scored:]
                    tgt_scored = chunk_y[scored:]
                    if active is not None and not bool(active.all()):
                        pred_scored = pred_scored[:, active]
                        tgt_scored = tgt_scored[:, active]
                    loss, _ = criterion.compute(
                        pred_scored.float(), tgt_scored.float()
                    )

                if not torch.isfinite(loss):
                    LOGGER.warning(
                        "non-finite loss (%.4g) at epoch %d; skipping chunk",
                        float(loss.detach()),
                        epoch + 1,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    if recurrent:
                        model.detach_hidden()
                    continue

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if training.grad_clip:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), training.grad_clip
                    )
                    grads_ok = bool(torch.isfinite(grad_norm))
                else:
                    grads_ok = _gradients_finite(model)

                if not grads_ok:
                    LOGGER.warning(
                        "non-finite gradient at epoch %d; skipping step",
                        epoch + 1,
                    )
                    if scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if recurrent:
                        model.detach_hidden()
                    continue

                scaler.step(optimizer)
                scaler.update()

                if recurrent:
                    # Cut the graph so the next chunk does not backpropagate
                    # through the whole segment.
                    model.detach_hidden()

                segment_loss += float(loss.detach())
                steps += 1

            if steps > 0:
                epoch_loss += segment_loss / steps
                batches += 1

        train_loss = epoch_loss / batches if batches > 0 else math.nan

        if not _parameters_finite(model):
            LOGGER.error(
                "model parameters became non-finite at epoch %d; aborting to preserve checkpoints",
                epoch + 1,
            )
            break

        val_loss = _validate(
            model, criterion, x_val, y_val, training, recurrent, device,
            silence_threshold, context,
        )
        tracked = val_loss if x_val is not None else train_loss
        if training.scheduler == "plateau":
            if math.isfinite(tracked):
                scheduler.step(tracked)
        else:
            scheduler.step()

        learning_rate = optimizer.param_groups[0]["lr"]
        improved = (
            math.isfinite(tracked)
            and tracked < best_loss
            and _parameters_finite(model)
        )
        if improved:
            best_loss = tracked
            _save_checkpoint(
                experiment.best_checkpoint,
                model=model.state_dict(),
                epoch=epoch,
                loss=best_loss,
                config=config.to_dict(),
            )

        if (
            ((epoch + 1) % training.checkpoint_every == 0 or improved)
            and _parameters_finite(model)
        ):
            _save_checkpoint(
                experiment.last_checkpoint,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                rng=torch.get_rng_state().cpu(),
                epoch=epoch,
                best_loss=best_loss,
                config=config.to_dict(),
            )

        history.append(
            {
                "epoch": epoch,
                "train": train_loss,
                "val": val_loss,
                "lr": learning_rate,
            }
        )
        _save_history(hist_path, history)
        LOGGER.info(
            "epoch %4d/%d  train %.6f  val %.6f  lr %.2e%s",
            epoch + 1,
            training.epochs,
            train_loss,
            val_loss,
            learning_rate,
            "  *" if improved else "",
        )

        if math.isnan(train_loss):
            consecutive_nan_epochs += 1
            if consecutive_nan_epochs >= 5:
                LOGGER.error(
                    "stopping early after %d consecutive epochs with no finite gradient steps",
                    consecutive_nan_epochs,
                )
                break
        else:
            consecutive_nan_epochs = 0

        if training.early_stopping_patience and math.isfinite(best_loss):
            recent = [
                h["val"] if x_val is not None else h["train"]
                for h in history[-training.early_stopping_patience :]
            ]
            finite_recent = [v for v in recent if math.isfinite(v)]
            if len(recent) == training.early_stopping_patience and (
                not finite_recent or min(finite_recent) > best_loss
            ):
                LOGGER.info("Early stopping: no improvement in %d epochs", len(recent))
                break

    elapsed = time.time() - started
    _save_history(hist_path, history)

    epochs_done = (int(history[-1]["epoch"]) + 1) if history else start_epoch
    LOGGER.info("Done in %.1f s, best loss %.6f", elapsed, best_loss)
    return {
        "epochs": epochs_done,
        "best_loss": best_loss,
        "seconds": round(elapsed, 1),
    }


@torch.no_grad()
def _validate(
    model, criterion, x_val, y_val, training, recurrent, device,
    silence_threshold: float = 1.0e-6,
    context: int = 0,
) -> float:
    if x_val is None:
        return math.inf

    model.eval()
    total, batches = 0.0, 0
    warmup = training.warmup_length if recurrent else context

    for start in range(0, x_val.shape[1], training.batch_size):
        xb = x_val[:, start : start + training.batch_size]
        yb = y_val[:, start : start + training.batch_size]

        if recurrent:
            model.reset_hidden()

        prediction = _forward(model, xb, recurrent)
        predicted, expected = prediction[warmup:].float(), yb[warmup:].float()

        # Same reasoning as in the training loop: ESR is meaningless on silence.
        if float(torch.mean(expected**2)) < silence_threshold:
            continue

        if training.validation_metric == "esr":
            total += float(
                torch.sum((expected - predicted) ** 2) / torch.sum(expected**2)
            )
        else:
            total += float(criterion.compute(predicted, expected)[0])
        batches += 1

    model.train()
    return total / batches if batches else math.inf
