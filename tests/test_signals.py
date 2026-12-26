#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit test for measurement signal & CSV generation without writing to repo root.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

import numpy as np
import soundfile as sf

from core.dataset.signals import generate_measures_dataset, save_csv


def test_generate_measures_dataset(tmp_path):
    waveform, info = generate_measures_dataset(samplerate=48000)
    assert isinstance(waveform, np.ndarray)
    assert waveform.size > 0
    assert np.isfinite(waveform).all()
    assert isinstance(info, dict) and info

    wav_path = tmp_path / "input1.wav"
    csv_path = tmp_path / "input1.csv"
    sf.write(str(wav_path), waveform, 48000, subtype="PCM_24", format="WAV")
    save_csv(str(csv_path), info)

    assert wav_path.is_file() and wav_path.stat().st_size > 0
    assert csv_path.is_file() and csv_path.stat().st_size > 0
