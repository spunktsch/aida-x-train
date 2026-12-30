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
    x: torch.Tensor,
    y: torch.Tensor,
    length: int,
    pieces=None,
    context: int = 0,
    jitter: bool = False,
):
    """Chops a recording into equal segments: (seq_len, batch, channels).

    With `context` > 0 each segment is `context` samples longer: the extra
    samples come first and are real audio from the same piece, so a
    feed-forward model sees genuine history for the first sample that counts.
    Consecutive segments still advance by `length`, so the context overlaps the
    end of the previous one. The first `context` samples of a piece can only
    ever serve as context. The caller masks the prefix out of the loss.

    With `jitter=True`, each piece starts at a random offset in
    `[0, min(length, max_slack)]` so every epoch samples fresh phase/transient
    alignments without ever crossing a piece join.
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
            shift = 0
            if jitter:
                slack = size - (count * length + context)
                if slack > 0:
                    shift = random.randint(0, slack)
                elif count > 1:
                    # Drop 1 segment to open up a full `length`-sample jitter window
                    count -= 1
                    shift = random.randint(0, length - 1)
            starts = offset + shift + torch.arange(count, device=x.device) * length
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
    if training.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, training.epochs),
            eta_min=training.min_learning_rate,
        )
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=training.scheduler_factor,
        patience=training.scheduler_patience,
        min_lr=training.min_learning_rate,
    )


class _ModelEMA:
    """Lightweight GPU-resident Exponential Moving Average of model parameters."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }
        self._backup: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v)

    def apply_to(self, model: torch.nn.Module) -> None:
        self._backup = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }
        model.load_state_dict(self.shadow, strict=True)

    def restore(self, model: torch.nn.Module) -> None:
        if self._backup is not None:
            model.load_state_dict(self._backup, strict=True)
            self._backup = None


def _save_checkpoint(path: Path, **state: Any) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    try:
        tmp.replace(path)  # atomic on local FS
    except OSError:
        # Google Drive FUSE on Colab occasionally rejects atomic replace over an open/synced file
        import shutil
        shutil.move(str(tmp), str(path))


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
    x_train_raw, y_train_raw = x_train, y_train
    x_train, y_train = _segment(
        x_train_raw, y_train_raw, training.segment_length, pieces.get("train"), context
    )
    if x_val is not None:
        x_val, y_val = _segment(
            x_val, y_val, training.segment_length, pieces.get("val"), context
        )
    ema = _ModelEMA(model, training.ema_decay) if training.ema_decay > 0.0 else None
    if ema is not None:
        LOGGER.info("EMA enabled (decay=%.4f)", training.ema_decay)
    if training.random_offset:
        LOGGER.info("Random per-epoch segment offset jitter enabled")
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
        if ema is not None and "ema" in state:
            ema.shadow = {k: v.to(device) for k, v in state["ema"].items()}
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

    history = []
    started = time.time()

    for epoch in range(start_epoch, training.epochs):
        ep_t0 = time.time()
        if training.random_offset:
            # Free previous epoch's segmented GPU copy before allocating the new jittered one
            del x_train, y_train
            x_train, y_train = _segment(
                x_train_raw,
                y_train_raw,
                training.segment_length,
                pieces.get("train"),
                context,
                jitter=True,
            )
        model.train()
        order = torch.randperm(x_train.shape[1], device=device)
        epoch_loss, batches, skipped_nan = 0.0, 0, 0
        total_batches = (len(order) + training.batch_size - 1) // training.batch_size
        report_step = max(1, total_batches // 4)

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

                with _autocast(training.precision, device):
                    prediction = _forward(model, chunk_x, recurrent)
                    loss, _ = criterion.compute(
                        prediction[scored:].float(), chunk_y[scored:].float()
                    )

                if not torch.isfinite(loss):
                    skipped_nan += 1
                    optimizer.zero_grad(set_to_none=True)
                    if recurrent:
                        model.detach_hidden()
                    continue

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                # Catch NaN/Inf gradients (e.g. from MRSTFT sqrt(0) bins) BEFORE
                # optimizer.step() so weights and EMA can never be poisoned.
                grads_finite = all(
                    torch.isfinite(p.grad).all()
                    for p in model.parameters()
                    if p.grad is not None
                )
                if not grads_finite:
                    skipped_nan += 1
                    optimizer.zero_grad(set_to_none=True)
                    scaler.update()
                    if recurrent:
                        model.detach_hidden()
                    continue
                if training.grad_clip:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), training.grad_clip
                    )
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update(model)

                if recurrent:
                    # Cut the graph so the next chunk does not backpropagate
                    # through the whole segment.
                    model.detach_hidden()

                segment_loss += float(loss.detach())
                steps += 1

            if steps > 0:
                epoch_loss += segment_loss / steps
                batches += 1

            batch_idx = (start // training.batch_size) + 1
            if batch_idx % report_step == 0 and batch_idx < total_batches:
                running = epoch_loss / max(batches, 1)
                LOGGER.info(
                    "  [ep %d/%d] batch %d/%d  loss %.5f",
                    epoch + 1,
                    training.epochs,
                    batch_idx,
                    total_batches,
                    running,
                )

        train_loss = epoch_loss / batches if batches > 0 else math.inf
        if ema is not None:
            ema.apply_to(model)
        val_loss = _validate(
            model, criterion, x_val, y_val, training, recurrent, device,
            silence_threshold, context,
        )
        if training.scheduler == "plateau":
            scheduler.step(val_loss if math.isfinite(val_loss) else train_loss)
        else:
            scheduler.step()

        learning_rate = optimizer.param_groups[0]["lr"]
        tracked = val_loss if math.isfinite(val_loss) else train_loss
        weights_finite = all(
            torch.isfinite(v).all() for v in model.state_dict().values()
        )
        improved = math.isfinite(tracked) and weights_finite and tracked < best_loss
        if improved:
            best_loss = tracked
            _save_checkpoint(
                experiment.best_checkpoint,
                model=model.state_dict(),
                epoch=epoch,
                loss=best_loss,
                config=config.to_dict(),
            )
        if ema is not None:
            ema.restore(model)

        if (epoch + 1) % training.checkpoint_every == 0 or improved:
            ckpt_extra = {"ema": ema.shadow} if ema is not None else {}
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
                **ckpt_extra,
            )

        ep_secs = time.time() - ep_t0
        done_eps = len(history) + 1
        avg_ep_secs = (time.time() - started) / done_eps
        rem_eps = max(0, training.epochs - (epoch + 1))
        eta_min = (rem_eps * avg_ep_secs) / 60.0

        history.append(
            {
                "epoch": epoch + 1,
                "train": train_loss if math.isfinite(train_loss) else None,
                "val": val_loss if math.isfinite(val_loss) else None,
                "best": best_loss if math.isfinite(best_loss) else None,
                "lr": learning_rate,
                "seconds": round(ep_secs, 2),
                "skipped_nan": skipped_nan,
            }
        )
        # Persist history every epoch so live Colab / UI charts can plot in real time.
        hist_path = experiment.log_dir / "history.json"
        hist_tmp = hist_path.with_suffix(".tmp")
        with open(hist_tmp, "w") as handle:
            json.dump(history, handle)
        try:
            hist_tmp.replace(hist_path)
        except OSError:
            import shutil
            shutil.move(str(hist_tmp), str(hist_path))

        nan_note = f"  [skip_nan:{skipped_nan}]" if skipped_nan else ""
        LOGGER.info(
            "epoch %4d/%d  train %.6f  val %.6f  best %.6f  lr %.2e  %.1fs/ep  ETA %.0fm%s%s",
            epoch + 1,
            training.epochs,
            train_loss,
            val_loss,
            best_loss,
            learning_rate,
            ep_secs,
            eta_min,
            nan_note,
            "  *" if improved else "",
        )

        if training.early_stopping_patience:
            recent = [h["val"] for h in history[-training.early_stopping_patience :]]
            if (
                len(recent) == training.early_stopping_patience
                and min(recent) > best_loss
            ):
                LOGGER.info("Early stopping: no improvement in %d epochs", len(recent))
                break

    elapsed = time.time() - started
    with open(experiment.log_dir / "history.json", "w") as handle:
        json.dump(history, handle, indent=2)

    LOGGER.info("Done in %.1f s, best loss %.6f", elapsed, best_loss)
    return {
        "epochs": len(history) + start_epoch,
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
