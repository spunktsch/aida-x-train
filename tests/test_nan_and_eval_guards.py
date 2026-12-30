"""Regression tests for NaN guards, bounded alignment drift, and split piece evaluation."""

import json
import math
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

torch = pytest.importorskip("torch")

from helpers import TINY_LSTM, make_experiment  # noqa: E402


def test_nan_gradients_are_skipped_without_poisoning_weights(tmp_path, monkeypatch):
    """A non-finite gradient during training must not corrupt weights or best.pt."""
    from core import models, train

    exp = make_experiment(
        tmp_path,
        TINY_LSTM,
        {
            "epochs": 3,
            "grad_clip": 1.0,
            "precision": "off",
            "scheduler": "plateau",
        },
    )

    real_build = models.build
    call_count = {"n": 0}

    def hooked_build(*args, **kwargs):
        model = real_build(*args, **kwargs)
        first_param = next(iter(model.parameters()))

        def poison_every_third_grad(grad):
            call_count["n"] += 1
            if call_count["n"] % 3 == 0:
                return torch.full_like(grad, float("nan"))
            return grad

        first_param.register_hook(poison_every_third_grad)
        return model

    monkeypatch.setattr(models, "build", hooked_build)

    summary = train.run(exp, resume=False)
    assert call_count["n"] >= 3
    assert math.isfinite(summary["best_loss"]) and summary["best_loss"] > 0.0

    best = torch.load(exp.best_checkpoint, map_location="cpu", weights_only=False)
    last = torch.load(exp.last_checkpoint, map_location="cpu", weights_only=False)
    assert all(torch.isfinite(v).all() for v in best["model"].values())
    assert all(torch.isfinite(v).all() for v in last["model"].values())


def test_all_skipped_epoch_does_not_overwrite_best_checkpoint(tmp_path, monkeypatch):
    """An epoch whose chunks all yield NaN loss must log NaN (not 0.0) and preserve best.pt."""
    from core import losses, train

    exp = make_experiment(
        tmp_path,
        TINY_LSTM,
        {"epochs": 1, "precision": "off"},
    )
    first_summary = train.run(exp, resume=False)
    assert math.isfinite(first_summary["best_loss"])
    saved_best = torch.load(exp.best_checkpoint, map_location="cpu", weights_only=False)

    class NaNLoss(torch.nn.Module):
        def compute(self, output, target):
            val = output.sum() * float("nan")
            return val, {"esr": float("nan")}

    monkeypatch.setattr(losses, "build", lambda *a, **kw: NaNLoss())
    exp.config.training.epochs = 2
    second_summary = train.run(exp, resume=True)

    assert second_summary["best_loss"] == pytest.approx(first_summary["best_loss"])
    after_best = torch.load(exp.best_checkpoint, map_location="cpu", weights_only=False)
    assert after_best["epoch"] == saved_best["epoch"]
    assert after_best["loss"] == pytest.approx(saved_best["loss"])

    history = json.loads((exp.log_dir / "history.json").read_text())
    assert math.isnan(history[-1]["train"])


def test_refine_delay_rejects_large_xcorr_drift():
    """xcorr drifting >4 samples from the deterministic blip must fall back to coarse."""
    from core.dataset.prepare import _refine_delay

    sr = 48000
    n = int(3.0 * sr)
    rng = np.random.default_rng(0)
    x = np.zeros(n, dtype=np.float32)
    x[int(0.25 * sr)] = 1.0
    t = np.arange(n) / sr
    prog = int(0.4 * sr)
    x[prog:] = (0.5 * np.sin(2 * np.pi * 110.0 * t[prog:]) + rng.normal(0, 0.01, n - prog)).astype(np.float32)

    # Blip is at +6 samples, but programme audio is phase-shifted by +40 samples.
    y = np.zeros(n, dtype=np.float32)
    y[int(0.25 * sr) + 6] = 1.0
    y[prog + 40 :] = x[prog : n - 40]

    refined = _refine_delay(x, y, coarse=6, samplerate=sr, blip_x=int(0.25 * sr))
    assert refined == 6


def test_evaluate_split_slices_by_manifest_pieces_not_raw_csv_offsets(tmp_path):
    """Evaluating a prepared split must report per-piece ESR, not full-file CSV offsets."""
    from core import evaluate, train
    from core.config import DatasetEntry

    csv_path = tmp_path / "regions.csv"
    csv_path.write_text(
        "#,Name,Start,End,Length,Color\n"
        "R1,in-gtr-x-org,900,1500,600,00FFFF\n"
        "R2,valtest,100,600,500,FF0000\n"
        "R3,train,2000,5000,3000,FF0000\n"
    )

    exp = make_experiment(tmp_path, TINY_LSTM, {"epochs": 1}, input_channels=2)
    exp.config.params.n = 1
    exp.config.params.datasets = [
        DatasetEntry(input="in.wav", target="amp-gain-2.wav", params={"gain": 0.2}),
        DatasetEntry(input="in.wav", target="amp-gain-8.wav", params={"gain": 0.8}),
    ]
    exp.config.params.csv = str(csv_path)

    rng = np.random.default_rng(1)
    piece_len = 500
    x_test = np.concatenate(
        [
            np.column_stack([rng.standard_normal(piece_len).astype(np.float32) * 0.3, np.full(piece_len, 0.2, np.float32)]),
            np.column_stack([rng.standard_normal(piece_len).astype(np.float32) * 0.3, np.full(piece_len, 0.8, np.float32)]),
        ],
        axis=0,
    )
    y_test = (np.tanh(2.0 * x_test[:, :1]) * 0.4).astype(np.float32)
    np.save(exp.dataset_dir / "x_test.npy", x_test)
    np.save(exp.dataset_dir / "y_test.npy", y_test)

    manifest_path = exp.dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["pieces"]["test"] = [piece_len, piece_len]
    manifest_path.write_text(json.dumps(manifest))

    train.run(exp, resume=False)
    result = evaluate.run(exp, split="test")

    names = {ch["name"] for ch in result["chunks"]}
    assert names == {
        "amp-gain-2 [valtest] (gain=0.2)",
        "amp-gain-8 [valtest] (gain=0.8)",
    }
    assert all(math.isfinite(ch["esr"]) for ch in result["chunks"])


def test_input_silence_gate_masks_silent_input_high_gain_noise_chunks(tmp_path, monkeypatch):
    """Per-segment input_silence_threshold excludes silent-input chunks with noisy targets."""
    from core import losses, train

    cfg = dict(TINY_LSTM, input_silence_threshold=1e-4)
    exp = make_experiment(tmp_path, cfg, {"epochs": 1, "batch_size": 4})

    # Zero out the first half of x_train while leaving y_train noisy (above target silence_threshold).
    x_tr = np.load(exp.dataset_dir / "x_train.npy")
    y_tr = np.load(exp.dataset_dir / "y_train.npy")
    x_tr[:3000] = 0.0
    y_tr[:3000] = 0.05  # noise far above target silence_threshold (1e-6)
    np.save(exp.dataset_dir / "x_train.npy", x_tr)
    np.save(exp.dataset_dir / "y_train.npy", y_tr)

    seen_batches = []
    real_build = losses.build

    class SpyLoss(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def compute(self, pred, tgt):
            seen_batches.append(int(pred.shape[1]))
            return self.inner.compute(pred, tgt)

    monkeypatch.setattr(losses, "build", lambda *a, **kw: SpyLoss(real_build(*a, **kw)))
    summary = train.run(exp, resume=False)
    assert math.isfinite(summary["best_loss"])
    assert seen_batches and any(b < 4 for b in seen_batches)


@pytest.mark.parametrize(
    "cfg_name",
    [
        "tweaker40_ac_lstm48_hq.json",
        "tweaker40_brit_lstm48_hq.json",
        "tweaker40_usa_lstm48_hq.json",
        "tweaker40_ac_wavenet_a1_hq.json",
        "tweaker40_brit_wavenet_a1_hq.json",
        "tweaker40_usa_wavenet_a1_hq.json",
    ],
)
def test_tweaker40_configs_match_upstream_recipe(cfg_name):
    from core import config

    cfg = config.load(pathlib.Path("configs") / cfg_name)
    assert cfg.model["align"] is False
    assert cfg.model["input_silence_threshold"] == pytest.approx(1e-7)
    assert cfg.params.csv == "dataset/csv/tw40_hq.csv"
    assert cfg.training.scheduler == "plateau"
    assert cfg.training.validation_metric == "esr"
    if "wavenet" in cfg_name:
        assert cfg.model["loss_functions"] == {"mse": 1.0, "mrstft": 0.0005}
        assert cfg.model["pre_filt"] == "none"
    elif "brit" in cfg_name:
        assert cfg.model["loss_functions"] == {"esr": 0.95, "dc": 0.05}
        assert cfg.model["pre_filt"] == "awlp"
    else:
        assert cfg.model["loss_functions"] == {"esr": 0.75, "dc": 0.25}
        assert cfg.model["pre_filt"] == "awlp"


@pytest.mark.parametrize(
    "cfg_name",
    [
        "slx_deerink_lstm48_hq.json",
        "slx_deerink_wavenet_a1_hq.json",
    ],
)
def test_slx_deerink_configs_match_recipe(cfg_name):
    from core import config

    cfg = config.load(pathlib.Path("configs") / cfg_name)
    assert cfg.model["align"] is True
    assert cfg.model["input_silence_threshold"] == pytest.approx(1e-7)
    assert cfg.params.csv == "dataset/csv/slx_deerink_hq.csv"
    assert cfg.training.epochs == 250
    assert cfg.training.scheduler == "plateau"
    assert cfg.training.validation_metric == "esr"
