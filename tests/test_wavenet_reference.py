#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Checks the PyTorch WaveNet against RTNeural's NumPy reference implementation.

The NumPy implementation in RTNeural/python/wavenet.py is the specification of
the architecture and of the weight ordering used by the model file format, and
is already validated against the C++ engine. Matching it here means a model
trained with this code will run identically once exported.

Run with RTNeural's python directory importable, e.g.

    PYTHONPATH=/work/RTNeural/python python3 tests/test_wavenet_reference.py

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.models.wavenet import WaveNet  # noqa: E402


def build_matching_pair(seed=0x5EED):
    """Builds a NumPy reference model and a torch model with the same weights."""
    import wavenet as reference  # RTNeural/python/wavenet.py

    rng = np.random.default_rng(seed)

    arrays = [
        reference.LayerArray(
            rng,
            input_size=1,
            condition_size=1,
            head_size=4,
            channels=6,
            kernel_sizes=[3, 3, 2],
            dilations=[1, 2, 5],
            head_kernel_size=1,
            head_dilation=1,
            head_bias=False,
            activation="tanh",
        ),
        reference.LayerArray(
            rng,
            # the residual stream of the first array is this array's input,
            # and its channel count must match the first array's head size
            input_size=6,
            condition_size=1,
            head_size=1,
            channels=4,
            kernel_sizes=[2, 4],
            dilations=[1, 7],
            head_kernel_size=3,
            head_dilation=2,
            head_bias=True,
            activation="leaky_relu",
            activation_alpha=0.01,
        ),
    ]
    ref_model = reference.Model(rng, condition_size=1, layer_arrays=arrays)

    spec = [
        {
            "input_size": a.input_size,
            "head_size": a.head_size,
            "channels": a.channels,
            "kernel_sizes": a.kernel_sizes,
            "dilations": a.dilations,
            "head_kernel_size": a.head_kernel_size,
            "head_dilation": a.head_dilation,
            "head_bias": a.head_bias,
            "activation": a.activation,
            "activation_alpha": a.activation_alpha,
        }
        for a in arrays
    ]
    torch_model = WaveNet(
        layer_arrays=spec, condition_size=1, head_scale=ref_model.head_scale
    ).double()

    # Copy the reference weights across. The torch conv kernels use the same
    # (out, in, k) layout, so only the 1x1 convolutions need a trailing axis.
    with torch.no_grad():
        # head_scale is created in the default dtype, so it has already been
        # rounded to float32 by the time the model is widened to double
        torch_model.head_scale.fill_(ref_model.head_scale)
        for ref_array, array in zip(arrays, torch_model.arrays):
            array.rechannel.weight.copy_(
                torch.as_tensor(ref_array.rechannel_w)[:, :, None]
            )
            for ref_layer, layer in zip(ref_array.layers, array.layers):
                layer.conv.weight.copy_(torch.as_tensor(ref_layer.conv_w))
                layer.conv.bias.copy_(torch.as_tensor(ref_layer.conv_b))
                layer.mixin.weight.copy_(
                    torch.as_tensor(ref_layer.mixin_w)[:, :, None]
                )
                layer.one_by_one.weight.copy_(
                    torch.as_tensor(ref_layer.one_by_one_w)[:, :, None]
                )
                layer.one_by_one.bias.copy_(torch.as_tensor(ref_layer.one_by_one_b))
            array.head.weight.copy_(torch.as_tensor(ref_array.head_w))
            if ref_array.head_bias:
                array.head.bias.copy_(torch.as_tensor(ref_array.head_b))

    return ref_model, torch_model


def test_matches_reference_implementation():
    """The PyTorch output must equal the reference implementation's."""
    import pytest

    pytest.importorskip("wavenet", reason="RTNeural/python not on PYTHONPATH")
    ref_model, torch_model = build_matching_pair()

    rng = np.random.default_rng(1234)
    signal = rng.uniform(-1.0, 1.0, (1, 2000))

    expected = ref_model.forward(signal)

    torch_model.eval()
    with torch.no_grad():
        actual = torch_model(torch.as_tensor(signal)[None, :, :]).numpy()[0, 0]

    max_diff = np.abs(expected - actual).max()
    print(f"receptive field (torch):     {torch_model.receptive_field}")
    print(f"max abs difference vs NumPy: {max_diff:.3e}")

    assert max_diff < 1.0e-12, f"torch and NumPy disagree by {max_diff}"

    deployable, reasons = torch_model.deployability_report()
    assert deployable, reasons


def test_gated_topology_is_not_deployable():
    """Topologies the runtime engine cannot represent must be flagged."""
    gated = WaveNet(
        layer_arrays=[
            {
                "input_size": 1,
                "head_size": 1,
                "channels": 4,
                "kernel_sizes": [3],
                "dilations": [1],
                "gated": True,
            }
        ],
        condition_size=1,
    )
    deployable, reasons = gated.deployability_report()
    assert not deployable and reasons, "gated topology should be refused"
    print(f"gated topology refused -> {reasons[0]}")


def test_layer_array_chaining_is_validated():
    """Mis-linked layer arrays must be rejected rather than silently trained."""
    import pytest

    base = {
        "input_size": 1, "head_size": 4, "channels": 6,
        "kernel_sizes": [3], "dilations": [1],
    }
    # input_size must be the previous array's channels, not its head_size
    with pytest.raises(Exception, match="input_size"):
        WaveNet(layer_arrays=[base, {**base, "input_size": 4, "channels": 4}])
    # channels must be the previous array's head_size
    with pytest.raises(Exception, match="channels"):
        WaveNet(layer_arrays=[base, {**base, "input_size": 6, "channels": 5}])


if __name__ == "__main__":
    test_matches_reference_implementation()
    test_gated_topology_is_not_deployable()
    test_layer_array_chaining_is_validated()
    print("PASS")
