#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Loss function registry.

Losses are selected and weighted from the config, so a run can combine any
number of them. The pre-emphasis filter follows Wright & Vaelimaeki 2019,
"Perceptual Loss Function for Neural Modelling of Audio Systems".

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

_REGISTRY: Dict[str, Callable[..., nn.Module]] = {}


class LossError(ValueError):
    pass


def register(name: str) -> Callable:
    def decorator(factory: Callable[..., nn.Module]) -> Callable[..., nn.Module]:
        _REGISTRY[name.lower()] = factory
        return factory

    return decorator


def available() -> List[str]:
    return sorted(_REGISTRY)


class ESR(nn.Module):
    """Error-to-signal ratio. Tensors are (seq_len, batch, channels)."""

    def __init__(self, epsilon: float = 1.0e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        error = torch.sum((target - output) ** 2)
        energy = torch.sum(target**2) + self.epsilon
        return error / energy


class DC(nn.Module):
    """Penalises a constant offset between output and target."""

    def __init__(self, epsilon: float = 1.0e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        offset = torch.mean(target - output, dim=0) ** 2
        energy = torch.mean(target**2, dim=0) + self.epsilon
        return torch.mean(offset / energy)


class MSE(nn.Module):
    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return nn.functional.mse_loss(output, target)


class MSEFFT(nn.Module):
    """Mean squared error between magnitude spectra."""

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        spec_out = torch.fft.rfft(output, dim=0)
        spec_target = torch.fft.rfft(target, dim=0)
        return nn.functional.mse_loss(
            torch.abs(spec_out), torch.abs(spec_target)
        )


class MultiResolutionSTFT(nn.Module):
    """Multi-resolution STFT loss, via auraloss."""

    def __init__(self, **kwargs):
        super().__init__()
        try:
            from auraloss.freq import MultiResolutionSTFTLoss
        except ImportError as error:  # pragma: no cover
            raise LossError(
                "the 'mrstft' loss needs the auraloss package"
            ) from error
        self.loss = MultiResolutionSTFTLoss(**kwargs)

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # auraloss expects (batch, channels, samples).
        return self.loss(output.permute(1, 2, 0), target.permute(1, 2, 0))


register("esr")(lambda **kw: ESR(**kw))
register("dc")(lambda **kw: DC(**kw))
register("mse")(lambda **kw: MSE())
register("mse_fft")(lambda **kw: MSEFFT())
register("mrstft")(lambda **kw: MultiResolutionSTFT(**kw))


class PreEmphasis(nn.Module):
    """Pre-emphasis filter applied to both signals before a loss.

    'awlp' is an A-weighting FIR in cascade with a low pass, which follows
    Wright & Välimäki 2019 and is the default for amplifier modelling.

    Input/output tensors are (seq_len, batch, channels) — the layout used
    throughout the training loop. auraloss.perceptual.FIRFilter expects
    (batch, channels, seq_len), so we permute in and out.
    """

    def __init__(self, filter_type: str = "awlp", samplerate: int = 48000):
        super().__init__()
        from auraloss.perceptual import FIRFilter

        # nn.ModuleList so .to(device) propagates to filter weights.
        self.filters = nn.ModuleList()
        fs = samplerate
        if filter_type == "hp":
            a1 = (5.9659e3 * 2 * 3.1416) / fs
            self.filters.append(FIRFilter(filter_type="hp", coef=a1, fs=fs, ntaps=3))
        elif filter_type == "fd":
            a1 = (5.9659e3 * 2 * 3.1416) / fs
            self.filters.append(FIRFilter(filter_type="fd", coef=a1, fs=fs, ntaps=3))
        elif filter_type == "aw":
            self.filters.append(FIRFilter(filter_type="aw", coef=None, fs=fs, ntaps=101))
        elif filter_type == "awlp":
            # [Wright & Välimäki, 2019] A-weighting + low-pass
            self.filters.append(FIRFilter(filter_type="aw", coef=None, fs=fs, ntaps=101))
            a1 = (5.9659e3 * 2 * 3.1416) / fs
            self.filters.append(FIRFilter(filter_type="hp", coef=-a1, fs=fs, ntaps=3))
        else:
            raise ValueError(f"unknown pre-emphasis filter type: {filter_type!r}")

    def forward(self, output: torch.Tensor, target: torch.Tensor):
        # (seq, batch, ch) -> (batch, ch, seq) for auraloss, then back.
        # Make tensors contiguous before F.conv1d (auraloss.FIRFilter) to avoid
        # CUDA illegal memory access issues on newer PyTorch/CUDA builds.
        o = output.permute(1, 2, 0).contiguous()
        t = target.permute(1, 2, 0).contiguous()
        for f in self.filters:
            o, t = f(o, t)
        return o.permute(2, 0, 1).contiguous(), t.permute(2, 0, 1).contiguous()


class CompositeLoss(nn.Module):
    """A weighted sum of named losses, with optional shared pre-emphasis.

    Individual terms are kept so that they can be reported separately, which
    matters when troubleshooting a model: a good total can hide a bad term.
    """

    def __init__(
        self,
        terms: Dict[str, float],
        pre_filt: Optional[str] = None,
        samplerate: int = 48000,
        kwargs: Optional[Dict[str, Dict]] = None,
    ):
        super().__init__()

        if not terms:
            raise LossError("at least one loss function must be configured")

        kwargs = kwargs or {}
        unknown = [name for name in terms if name.lower() not in _REGISTRY]
        if unknown:
            raise LossError(
                f"unknown loss function(s): {', '.join(unknown)}. "
                f"Available: {', '.join(available())}"
            )

        self.names = list(terms)
        self.weights = [float(terms[name]) for name in self.names]
        self.terms = nn.ModuleList(
            _REGISTRY[name.lower()](**kwargs.get(name, {})) for name in self.names
        )
        self.pre_emphasis = (
            PreEmphasis(pre_filt, samplerate) if pre_filt and pre_filt != "none" else None
        )

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.compute(output, target)[0]

    def compute(self, output: torch.Tensor, target: torch.Tensor):
        """Returns (total, {name: value}) so each term can be logged."""
        # DC offset must always be measured on the unfiltered signals; A-weighting
        # or high-pass pre-emphasis has ~0 gain at 0 Hz and would otherwise blind
        # the DC loss term completely.
        raw_output, raw_target = output, target
        if self.pre_emphasis is not None:
            filt_output, filt_target = self.pre_emphasis(output, target)
        else:
            filt_output, filt_target = output, target

        total = torch.zeros((), device=output.device, dtype=output.dtype)
        parts = {}
        for name, weight, term in zip(self.names, self.weights, self.terms):
            if name.lower() == "dc":
                value = term(raw_output, raw_target)
            else:
                value = term(filt_output, filt_target)
            parts[name] = float(value.detach())
            total = total + weight * value

        return total, parts


def build(config: Dict, samplerate: int = 48000) -> CompositeLoss:
    """Builds the loss from a `model_config` block."""
    terms = config.get("loss_functions") or {"esr": 1.0}
    return CompositeLoss(
        terms=terms,
        pre_filt=config.get("pre_filt"),
        samplerate=samplerate,
        kwargs=config.get("loss_kwargs"),
    )
