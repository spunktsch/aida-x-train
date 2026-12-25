"""Tests for core.dataset.prepare — alignment and polarity handling.

Each synthetic signal is built from a minimal set of components:
  - a short noise floor (to let find_blip calibrate its threshold)
  - a rectangular blip at a known sample position
  - a burst of sinusoidal programme content after the blip

The target signal is constructed by:
  1. delaying the input by a known number of samples
  2. optionally inverting it (polarity = -1) to simulate a high-gain
     tube preamp whose odd number of cascading triode stages flips phase

After align() runs, the target should lag the input by at least
CAUSAL_MARGIN samples, regardless of polarity.
"""

import numpy as np
import pytest

from core.dataset.prepare import (
    CAUSAL_MARGIN,
    PrepareError,
    _detect_polarity,
    _refine_delay,
    align,
    find_blip,
)

SR = 44100  # sample rate used throughout


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_signal(delay_samples: int = 0, polarity: int = 1,
                 samplerate: int = SR) -> tuple:
    """Build a (input, target) pair with a known integer sample delay.

    Layout (all times in samples at *samplerate*):
      [0   … 0.08 s)   silence (noise floor ≈ 0)
      [0.08 … 0.20 s)  low-level noise  (amplitude 5e-4, for threshold calibration)
      [0.25 s]         alignment blip   (amplitude 1.0, single-sample impulse)
      [0.40 … end)     sinusoidal programme content
    """
    length = int(2.5 * samplerate)
    x = np.zeros(length, dtype=np.float32)

    # Noise floor in the calibration window
    noise_start = int(0.08 * samplerate)
    noise_end   = int(0.20 * samplerate)
    rng = np.random.default_rng(42)
    x[noise_start:noise_end] = rng.uniform(-5e-4, 5e-4, noise_end - noise_start)

    # Blip
    blip_pos = int(0.25 * samplerate)
    x[blip_pos] = 1.0

    # Programme content (multi-tone so the xcorr has clear structure)
    t = np.arange(length) / samplerate
    programme_start = int(0.40 * samplerate)
    x[programme_start:] += 0.5 * np.sin(2 * np.pi * 82.0   * t[programme_start:])
    x[programme_start:] += 0.3 * np.sin(2 * np.pi * 440.0  * t[programme_start:])
    x[programme_start:] += 0.2 * np.sin(2 * np.pi * 1200.0 * t[programme_start:])

    # Build target: delay then optionally invert
    y = np.zeros(length, dtype=np.float32)
    if delay_samples < length:
        y[delay_samples:] = (polarity * x)[: length - delay_samples]

    return x, y


# ---------------------------------------------------------------------------
# _detect_polarity
# ---------------------------------------------------------------------------

class TestDetectPolarity:
    def test_non_inverting(self):
        x, y = _make_signal(delay_samples=100, polarity=+1)
        assert _detect_polarity(x, y, SR) == +1

    def test_inverting(self):
        x, y = _make_signal(delay_samples=100, polarity=-1)
        assert _detect_polarity(x, y, SR) == -1


# ---------------------------------------------------------------------------
# _refine_delay
# ---------------------------------------------------------------------------

class TestRefineDelay:
    @pytest.mark.parametrize("true_delay", [50, 100, 200, 500])
    def test_non_inverting_amp(self, true_delay):
        """Raw xcorr argmax finds the correct delay on a non-inverting amp."""
        x, y = _make_signal(delay_samples=true_delay, polarity=+1)
        coarse = find_blip(y, SR) - find_blip(x, SR)
        refined = _refine_delay(x, y, coarse, SR)
        assert abs(refined - true_delay) <= 2  # within 2 samples

    @pytest.mark.parametrize("true_delay", [50, 100, 200, 500])
    def test_phase_inverted_amp(self, true_delay):
        """Phase-inverted target: proximity anchor selects the correct alignment peak.

        On an inverting device, raw xcorr argmax lands on the positive rebound
        half-cycle rather than the true structural onset. The proximity-anchored
        refinement must select the negative peak and recover the true delay.
        """
        x, y = _make_signal(delay_samples=true_delay, polarity=-1)
        coarse = find_blip(y, SR) - find_blip(x, SR)
        refined = _refine_delay(x, y, coarse, SR)
        assert abs(refined - true_delay) <= 2

    def test_inverting_argmax_is_wrong(self):
        """Confirm that naive argmax gives the wrong answer on an inverting signal.

        Regression check: on a phase-inverting signal, argmax chooses the
        positive rebound half-cycle, resulting in an error of roughly half
        the excitation fundamental period.
        """
        from scipy.signal import correlate

        true_delay = 200
        x, y = _make_signal(delay_samples=true_delay, polarity=-1)
        coarse = find_blip(y, SR) - find_blip(x, SR)

        window = min(int(10.0 * SR), len(x) // 4)
        start  = max(find_blip(x, SR) + SR, len(x) // 8)
        radius = max(64, int(0.02 * SR))
        low    = start + coarse - radius
        high   = start + coarse + window + radius

        corr = correlate(y[low:high], x[start:start+window], mode='valid', method='fft')
        naive_delay = coarse + int(corr.argmax()) - radius  # polarity-unaware

        # The naive argmax must be wrong for an inverting amp
        assert abs(naive_delay - true_delay) > 5, (
            "argmax gave the correct answer for an inverting amp — "
            "the test signal may not exercise the polarity ambiguity"
        )


# ---------------------------------------------------------------------------
# align
# ---------------------------------------------------------------------------

class TestAlign:
    def test_aligned_signal_has_correct_length(self):
        x, y = _make_signal(delay_samples=200, polarity=+1)
        assert len(align(x, y, SR)) == len(x)

    def test_alignment_removes_known_delay(self):
        """After alignment the programme burst should be synchronised with input."""
        true_delay = 300
        x, y = _make_signal(delay_samples=true_delay, polarity=+1)
        y_aligned = align(x, y, SR)

        programme_start = int(0.40 * SR)
        corr = float(np.dot(
            x[programme_start : programme_start + 100],
            y_aligned[programme_start : programme_start + 100],
        ))
        assert corr > 0, "aligned target does not correlate with input at programme start"

    @pytest.mark.parametrize("polarity", [+1, -1])
    def test_causal_margin_applied(self, polarity):
        """The first sample of the aligned target must be silence.

        delay = refined + CAUSAL_MARGIN.  Since the programme burst in y
        starts at 0.40 s and the delay is much smaller, y_aligned[0] must
        come from the pre-burst silence in y.
        """
        true_delay = 200
        x, y = _make_signal(delay_samples=true_delay, polarity=polarity)
        y_aligned = align(x, y, SR)
        assert y_aligned[0] == pytest.approx(0.0, abs=1e-5)

    def test_phase_inverted_amp_does_not_raise(self):
        """An inverting amp must not trigger the causality guard."""
        x, y = _make_signal(delay_samples=150, polarity=-1)
        y_aligned = align(x, y, SR)
        assert len(y_aligned) == len(x)

    def test_offset_shifts_delay(self):
        """A positive align_offset reduces the effective delay."""
        x, y = _make_signal(delay_samples=300, polarity=+1)
        y_no_offset   = align(x, y, SR, offset=0)
        y_with_offset = align(x, y, SR, offset=10)
        p = int(0.40 * SR)
        assert not np.allclose(y_no_offset[p:p+20], y_with_offset[p:p+20])

    def test_mismatched_signals_raise(self):
        """Reversed input/target (target precedes input) must raise PrepareError."""
        x, y = _make_signal(delay_samples=200, polarity=+1)
        with pytest.raises(PrepareError, match="negative"):
            align(y, x, SR)


# ---------------------------------------------------------------------------
# CSV-guided alignment (NAM v3 10.0-12.0 s blips, aidax/nam_v1/nam_v2, resampling)
# ---------------------------------------------------------------------------

from pathlib import Path  # noqa: E402
from core.dataset.prepare import _alignment_regions_from_csv  # noqa: E402

CSV_DIR = Path(__file__).resolve().parents[1] / "dataset" / "csv"


def _make_nam_v3_signal(
    delay_samples: int = 150,
    polarity: int = 1,
    samplerate: int = 48000,
    total_seconds: float = 22.0,
) -> tuple:
    """Build a synthetic NAM v3 capture matching dataset/csv/nam_v3_0_0.csv:
      - [0.0 .. 9.0 s)     loud nam_val+test guitar audio (breaks legacy 0.2-1.0 s scan!)
      - [9.0 .. 10.0 s)    silence
      - [10.25 .. 10.375s) low-level noise floor inside blips (10.0..12.0 s)
      - [10.5 s, 11.5 s]   alignment blips
      - [16.0 .. end)      nam_train multi-tone programme audio
    """
    length = int(total_seconds * samplerate)
    x = np.zeros(length, dtype=np.float32)
    t = np.arange(length) / samplerate
    rng = np.random.default_rng(7)

    # Loud audio at 0..9 s (would falsely trigger legacy 0.08..1.0 s window)
    val_end = int(9.0 * samplerate)
    x[:val_end] = 0.6 * np.sin(2 * np.pi * 110.0 * t[:val_end]) + 0.25 * np.sin(
        2 * np.pi * 330.0 * t[:val_end]
    )

    # Low-level noise floor inside blips region (10.25..10.375 s)
    n0, n1 = int(10.25 * samplerate), int(10.375 * samplerate)
    x[n0:n1] = rng.uniform(-5e-4, 5e-4, n1 - n0)

    # Blips at 10.5 s and 11.5 s
    x[int(10.5 * samplerate)] = 1.0
    x[int(11.5 * samplerate)] = 1.0

    # Programme material starting at 12.2 s (covers refinement window and train split)
    p0 = int(12.2 * samplerate)
    x[p0:] += 0.5 * np.sin(2 * np.pi * 82.0 * t[p0:])
    x[p0:] += 0.3 * np.sin(2 * np.pi * 440.0 * t[p0:])
    x[p0:] += 0.2 * np.sin(2 * np.pi * 1200.0 * t[p0:])

    y = np.zeros(length, dtype=np.float32)
    if delay_samples < length:
        y[delay_samples:] = (polarity * x)[: length - delay_samples]
    return x, y


class TestCsvGuidedAlignment:
    def test_alignment_regions_from_all_published_csvs(self):
        # aidax_reference & nam_v1_1_1
        for name in ("aidax_reference.csv", "nam_v1_1_1.csv"):
            blips, noise = _alignment_regions_from_csv(CSV_DIR / name, 48000, 48000)
            assert blips == (12000, 36000)
            assert noise == (0, 6000)

        # nam_v2 must ignore trailing disabled 'blips_' (9096000..9144000)
        blips, noise = _alignment_regions_from_csv(CSV_DIR / "nam_v2_0_0.csv", 48000, 48000)
        assert blips == (24000, 72000)
        assert noise == (12000, 18000)

        # nam_v3 has blips at 10.0-12.0 s and noise inside blips
        blips, noise = _alignment_regions_from_csv(CSV_DIR / "nam_v3_0_0.csv", 48000, 48000)
        assert blips == (480000, 576000)
        assert noise == (492000, 498000)

    def test_alignment_regions_rescaled_to_44100(self):
        blips, noise = _alignment_regions_from_csv(CSV_DIR / "nam_v3_0_0.csv", 44100, 48000)
        assert blips == (441000, 529200)
        assert noise == (452025, 457537)

    @pytest.mark.parametrize("polarity", [+1, -1])
    @pytest.mark.parametrize("true_delay", [100, 250])
    def test_nam_v3_blips_alignment_and_causal_margin(self, polarity, true_delay):
        x, y = _make_nam_v3_signal(delay_samples=true_delay, polarity=polarity, samplerate=48000)
        blips, noise = _alignment_regions_from_csv(CSV_DIR / "nam_v3_0_0.csv", 48000, 48000)

        bx = find_blip(x, 48000, blip_region=blips, noise_region=noise)
        by = find_blip(y, 48000, blip_region=blips, noise_region=noise)
        assert bx == 504000
        assert by == 504000 + true_delay
        assert _detect_polarity(x, y, 48000, blip_x=bx, blip_y=by) == polarity

        y_aligned = align(x, y, 48000, blip_region=blips, noise_region=noise)
        assert len(y_aligned) == len(x)
        # Verify CAUSAL_MARGIN == 2 is preserved: aligned blip lags input blip by CAUSAL_MARGIN
        #Wait: target was shifted left by delay = true_delay + CAUSAL_MARGIN, so blip in y_aligned
        # sits at bx - CAUSAL_MARGIN (i.e. target at t responds to input at t - CAUSAL_MARGIN).
        # Let's check exact sample index of peak near bx:
        peak_idx = int(np.argmax(np.abs(y_aligned[bx - 10 : bx + 10]))) + (bx - 10)
        assert bx - peak_idx == CAUSAL_MARGIN
        assert CAUSAL_MARGIN >= 2

    def test_nam_v3_acausal_pair_rejected(self):
        x, y = _make_nam_v3_signal(delay_samples=150, polarity=+1, samplerate=48000)
        blips, noise = _alignment_regions_from_csv(CSV_DIR / "nam_v3_0_0.csv", 48000, 48000)
        with pytest.raises(PrepareError, match="negative"):
            align(y, x, 48000, blip_region=blips, noise_region=noise)

    def test_nam_v3_resampled_44100_alignment(self):
        x, y = _make_nam_v3_signal(delay_samples=120, polarity=+1, samplerate=44100)
        blips, noise = _alignment_regions_from_csv(CSV_DIR / "nam_v3_0_0.csv", 44100, 48000)
        y_aligned = align(x, y, 44100, blip_region=blips, noise_region=noise)
        bx = int(10.5 * 44100)
        peak_idx = int(np.argmax(np.abs(y_aligned[bx - 10 : bx + 10]))) + (bx - 10)
        assert abs((bx - peak_idx) - CAUSAL_MARGIN) <= 1

    def test_custom_csv_with_blips_but_no_noise_region(self, tmp_path: Path):
        sr = 48000
        csv_file = tmp_path / "custom.csv"
        csv_file.write_text(
            "#,Name,Start,End,Length,Color\n"
            "R1,samplerate,0,48000,48000,FFFFFF\n"
            "R2,blips,144000,192000,48000,FFFF00\n"
            "R3,train,240000,384000,144000,FF0000\n"
        )
        blips, noise = _alignment_regions_from_csv(csv_file, sr, sr)
        assert blips == (144000, 192000)
        assert noise is None

        length = int(9.0 * sr)
        x = np.zeros(length, dtype=np.float32)
        t = np.arange(length) / sr
        # Loud audio at 0..2 s so legacy 0.08..1.0 s would fail
        x[: int(2.0 * sr)] = 0.5 * np.sin(2 * np.pi * 150.0 * t[: int(2.0 * sr)])
        # Blip at 3.2 s (inside blips 3.0..4.0 s), silence right before 3.0 s
        blip_pos = int(3.2 * sr)
        x[blip_pos] = 1.0
        p0 = int(4.5 * sr)
        x[p0:] = 0.4 * np.sin(2 * np.pi * 220.0 * t[p0:])
        delay = 80
        y = np.zeros_like(x)
        y[delay:] = x[:-delay]

        assert find_blip(x, sr, blip_region=blips, noise_region=noise) == blip_pos
        y_aligned = align(x, y, sr, blip_region=blips, noise_region=noise)
        peak_idx = int(np.argmax(np.abs(y_aligned[blip_pos - 10 : blip_pos + 10]))) + (blip_pos - 10)
        assert blip_pos - peak_idx == CAUSAL_MARGIN

    def test_prepare_run_preserves_join_boundaries_and_explicit_param_order(self, tmp_path: Path):
        """End-to-end prepare.run() with CSV blips + 2 non-alphabetical params + 2 train pieces."""
        import json
        import soundfile as sf
        from core.config import load as load_config
        from core.dataset import prepare
        from core.experiment import Experiment

        sr = 8000
        length = int(6.0 * sr)
        t = np.arange(length) / sr
        x = np.zeros(length, dtype=np.float32)
        # Blip at 2.2 s (inside custom blips region 2.0..2.5 s)
        x[int(2.2 * sr)] = 1.0
        x[int(2.6 * sr) :] = 0.4 * np.sin(2 * np.pi * 220.0 * t[int(2.6 * sr) :])
        y = np.zeros_like(x)
        y[20:] = 0.8 * x[:-20]

        in_wav = tmp_path / "in.wav"
        tg0_wav = tmp_path / "tg0.wav"
        tg1_wav = tmp_path / "tg1.wav"
        sf.write(str(in_wav), x, sr)
        sf.write(str(tg0_wav), y, sr)
        sf.write(str(tg1_wav), y, sr)

        csv_path = tmp_path / "regions.csv"
        csv_path.write_text(
            "#,Name,Start,End,Length,Color\n"
            f"R1,samplerate,0,{sr},{sr},FFFFFF\n"
            f"R2,noise,{int(1.8 * sr)},{int(1.95 * sr)},{int(0.15 * sr)},CCCCCC\n"
            f"R3,blips,{int(2.0 * sr)},{int(2.5 * sr)},{int(0.5 * sr)},FFFF00\n"
            f"R4,train_a,{int(2.6 * sr)},{int(3.6 * sr)},{sr},FF0000\n"
            f"R5,train_b,{int(3.8 * sr)},{int(4.8 * sr)},{sr},FF0000\n"
            f"R6,val+test,{int(4.9 * sr)},{int(5.5 * sr)},{int(0.6 * sr)},0000FF\n"
        )

        cfg_path = tmp_path / "cfg.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "model_config": {"model": "SimpleRNN", "unit_type": "LSTM", "hidden_size": 8, "samplerate": sr},
                    "params": {
                        "n": 2,
                        "param_names": ["Tone", "Gain"],
                        "csv": str(csv_path),
                        "datasets": [
                            {"input": str(in_wav), "target": str(tg0_wav), "params": {"Tone": 0.2, "Gain": 0.8}},
                            {"input": str(in_wav), "target": str(tg1_wav), "params": {"Tone": 0.9, "Gain": 0.3}},
                        ],
                    },
                }
            )
        )

        exp = Experiment.create(tmp_path / "exp", cfg_path)
        manifest = prepare.run(exp, force=True)

        assert manifest["param_names"] == ["Tone", "Gain"]
        assert manifest["input_channels"] == 3
        # 2 datasets × 2 train regions = 4 separate pieces (join boundaries preserved!)
        assert manifest["pieces"]["train"] == [sr, sr, sr, sr]
        assert manifest["pieces"]["val"] == [int(0.6 * sr), int(0.6 * sr)]

        x_train = np.load(exp.dataset_dir / "x_train.npy")
        assert x_train.shape == (4 * sr, 3)
        # Channel 1 is Tone, Channel 2 is Gain (NOT alphabetized!)
        assert np.allclose(x_train[: 2 * sr, 1], 0.2)
        assert np.allclose(x_train[: 2 * sr, 2], 0.8)
        assert np.allclose(x_train[2 * sr :, 1], 0.9)
        assert np.allclose(x_train[2 * sr :, 2], 0.3)

