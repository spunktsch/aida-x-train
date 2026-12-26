#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for `core.losses`.

Covers ESR, DC, MSE, MSEFFT, PreEmphasis (including non-contiguous tensors),
CompositeLoss, registry lookup, gradient flow, and error handling.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.losses import (  # noqa: E402
    CompositeLoss,
    DC,
    ESR,
    LossError,
    MSE,
    MSEFFT,
    PreEmphasis,
    available,
    build,
)


def test_available_losses_registered():
    names = available()
    for expected in ("dc", "esr", "mse", "mse_fft", "mrstft"):
        assert expected in names


def test_esr_dc_mse_msefft_shapes_and_properties():
    torch.manual_seed(0)
    seq_len, batch, channels = 512, 3, 1
    target = torch.randn(seq_len, batch, channels)
    output = target + 0.1 * torch.randn_like(target)

    esr = ESR()
    dc = DC()
    mse = MSE()
    mse_fft = MSEFFT()

    # Identical signals yield ~0 loss.
    assert esr(target, target).item() == pytest.approx(0.0, abs=1e-7)
    assert dc(target, target).item() == pytest.approx(0.0, abs=1e-7)
    assert mse(target, target).item() == pytest.approx(0.0, abs=1e-7)
    assert mse_fft(target, target).item() == pytest.approx(0.0, abs=1e-6)

    # Non-zero error is strictly positive and finite.
    for fn in (esr, dc, mse, mse_fft):
        val = fn(output, target)
        assert val.ndim == 0
        assert torch.isfinite(val)
        assert val.item() > 0.0

    # Larger amplitude scaling increases ESR monotonically.
    assert esr(target * 2.0, target).item() > esr(target * 1.2, target).item()

    # DC loss reacts strongly to constant offset.
    assert dc(target + 0.5, target).item() > dc(target + 0.05, target).item()


@pytest.mark.parametrize("filter_type", ["hp", "fd", "aw", "awlp"])
def test_preemphasis_filters_and_non_contiguous_inputs(filter_type):
    pytest.importorskip("auraloss")
    torch.manual_seed(1)
    # Create deliberately non-contiguous (seq, batch, ch) views.
    base_o = torch.randn(2, 1, 512)
    base_t = torch.randn(2, 1, 512)
    output = base_o.permute(2, 0, 1)
    target = base_t.permute(2, 0, 1)
    assert not output.is_contiguous()
    assert not target.is_contiguous()

    pe = PreEmphasis(filter_type=filter_type, samplerate=48000)
    fo, ft = pe(output, target)
    assert fo.shape == output.shape
    assert ft.shape == target.shape
    assert fo.is_contiguous()
    assert ft.is_contiguous()
    assert torch.isfinite(fo).all()
    assert torch.isfinite(ft).all()


def test_preemphasis_unknown_filter_raises():
    pytest.importorskip("auraloss")
    with pytest.raises(ValueError, match="unknown pre-emphasis"):
        PreEmphasis(filter_type="bogus", samplerate=48000)


def test_composite_loss_and_build_and_gradients():
    pytest.importorskip("auraloss")
    torch.manual_seed(2)
    seq_len, batch, channels = 256, 2, 1
    inp = torch.randn(seq_len, batch, channels)
    target = torch.randn(seq_len, batch, channels)

    layer = nn.Linear(channels, channels)
    criterion = build(
        {"loss_functions": {"esr": 0.75, "dc": 0.25}, "pre_filt": "awlp"},
        samplerate=48000,
    )
    assert isinstance(criterion, CompositeLoss)
    assert criterion.pre_emphasis is not None

    pred = layer(inp)
    total, parts = criterion.compute(pred, target)
    assert set(parts.keys()) == {"esr", "dc"}
    assert total.item() == pytest.approx(0.75 * parts["esr"] + 0.25 * parts["dc"], rel=1e-5)

    total.backward()
    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()

    # pre_filt='none' disables pre-emphasis cleanly.
    no_pe = build({"loss_functions": {"esr": 1.0}, "pre_filt": "none"}, samplerate=48000)
    assert no_pe.pre_emphasis is None
    assert torch.isfinite(no_pe(pred.detach(), target))


def test_composite_loss_errors():
    with pytest.raises(LossError, match="at least one loss"):
        CompositeLoss(terms={})
    with pytest.raises(LossError, match="unknown loss"):
        CompositeLoss(terms={"nonexistent_loss": 1.0})
