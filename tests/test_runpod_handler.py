#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the RunPod Serverless training handler (handler.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List
from unittest.mock import patch

import pytest

import handler as rp_handler


class TestPresetResolution:
    def test_default_config_preset_exists(self):
        path = rp_handler.resolve_config_preset(None)
        assert path.name == "snapshot_lstm16_1.json"
        assert path.is_file()

    def test_rejects_config_path_traversal(self):
        for bad in ("../README", "sub/config", "..\\secret", "nonexistent_preset"):
            with pytest.raises(rp_handler.UserInputError):
                rp_handler.resolve_config_preset(bad)

    def test_csv_presets_resolve(self):
        for key in ("aidax", "nam_v1", "nam_v2", "nam_v3"):
            path = rp_handler.resolve_csv_preset(key)
            assert path.is_file()

    def test_rejects_unknown_csv_preset(self):
        with pytest.raises(rp_handler.UserInputError):
            rp_handler.resolve_csv_preset("invalid_format")


class TestBuildConfig:
    def test_applies_overrides_and_preserves_default_license(self, tmp_path: Path):
        in_wav = tmp_path / "input.wav"
        tg_wav = tmp_path / "target.wav"
        csv_file = tmp_path / "regions.csv"

        cfg = rp_handler.build_config(
            {
                "config_preset": "snapshot_lstm16_1",
                "model_config": {"hidden_size": 12},
                "training": {"epochs": 10},
                "metadata": {"name": "test-amp"},
            },
            in_wav,
            tg_wav,
            csv_file,
        )

        assert cfg["version"] == 1
        assert cfg["model_config"]["hidden_size"] == 12
        assert cfg["training"]["epochs"] == 10
        assert cfg["metadata"]["name"] == "test-amp"
        assert cfg["metadata"]["license"] == "CC BY-NC 4.0"
        assert cfg["params"]["datasets"] == [{"input": str(in_wav), "target": str(tg_wav)}]
        assert cfg["params"]["csv"] == str(csv_file)

    def test_inline_config_allows_license_override(self, tmp_path: Path):
        cfg = rp_handler.build_config(
            {
                "config": {
                    "model_config": {"model": "SimpleRNN"},
                    "metadata": {"license": "CC BY 4.0"},
                }
            },
            tmp_path / "in.wav",
            tmp_path / "out.wav",
            tmp_path / "r.csv",
        )
        assert cfg["version"] == 1
        assert cfg["metadata"]["license"] == "CC BY 4.0"

    def test_rejects_non_dict_overrides(self, tmp_path: Path):
        with pytest.raises(rp_handler.UserInputError):
            rp_handler.build_config(
                {"training": "not-a-dict"},
                tmp_path / "in.wav",
                tmp_path / "out.wav",
                tmp_path / "r.csv",
            )


class TestHandlerExecution:
    def test_missing_required_urls_returns_user_error(self):
        resp = rp_handler.handler({"id": "rp-1", "input": {"input_url": "https://x.test/a.wav"}})
        assert resp["status"] == "failed"
        assert resp["error_type"] == "user_error"
        assert resp["job_id"] == "rp-1"

    def test_rejects_non_http_url(self):
        resp = rp_handler.handler(
            {
                "input": {
                    "job_id": "job-bad-url",
                    "input_url": "file:///etc/passwd",
                    "target_url": "https://x.test/target.wav",
                }
            }
        )
        assert resp["status"] == "failed"
        assert resp["error_type"] == "user_error"
        assert resp["job_id"] == "job-bad-url"

    def test_inline_model_return_flow(self):
        executed_phases: List[str] = []
        fake_model = {"model_data": {"model": "SimpleRNN"}, "metadata": {"license": "CC BY-NC 4.0"}}
        fake_metrics = {"esr": 0.0042, "snr_db": 23.77}

        def fake_download(url: str, dest: Path, timeout: int = 300) -> int:
            dest.write_bytes(b"RIFFfake")
            return 8

        def fake_run_phase(args: List[str]) -> str:
            executed_phases.append(args[0])
            exp_dir = Path(args[args.index("--experiment") + 1])
            if args[0] == "export":
                (exp_dir / "artifacts").mkdir(parents=True, exist_ok=True)
                (exp_dir / "artifacts" / "model.aidax").write_text(json.dumps(fake_model))
                (exp_dir / "state.json").write_text(json.dumps({"phases": {"evaluate": fake_metrics}}))
            return "ok"

        with (
            patch.object(rp_handler, "_download_file", side_effect=fake_download),
            patch.object(rp_handler, "_run_phase", side_effect=fake_run_phase),
        ):
            resp = rp_handler.handler(
                {
                    "input": {
                        "job_id": "job-123",
                        "input_url": "https://example.com/input.wav",
                        "target_url": "https://example.com/target.wav",
                        "training": {"epochs": 10},
                    }
                }
            )

        assert resp["status"] == "completed"
        assert resp["job_id"] == "job-123"
        assert resp["uploaded"] is False
        assert resp["model_aidax"] == fake_model
        assert resp["metrics"] == fake_metrics
        assert executed_phases == ["prepare", "validate", "train", "evaluate", "export"]
        assert set(resp["timings_sec"]) == {"download", "prepare", "validate", "train", "evaluate", "export"}

    def test_presigned_upload_flow(self):
        uploads: List[tuple[str, bytes, str]] = []
        fake_model = {"model_data": {"model": "SimpleRNN"}}

        def fake_download(url: str, dest: Path, timeout: int = 300) -> int:
            dest.write_bytes(b"RIFFfake")
            return 8

        def fake_upload(url: str, payload: bytes, content_type: str = "application/json", timeout: int = 120) -> None:
            uploads.append((url, payload, content_type))

        def fake_run_phase(args: List[str]) -> str:
            exp_dir = Path(args[args.index("--experiment") + 1])
            if args[0] == "export":
                (exp_dir / "artifacts").mkdir(parents=True, exist_ok=True)
                (exp_dir / "artifacts" / "model.aidax").write_text(json.dumps(fake_model))
                (exp_dir / "state.json").write_text(json.dumps({"phases": {"evaluate": {"esr": 0.01}}}))
            return "ok"

        with (
            patch.object(rp_handler, "_download_file", side_effect=fake_download),
            patch.object(rp_handler, "_upload_bytes", side_effect=fake_upload),
            patch.object(rp_handler, "_run_phase", side_effect=fake_run_phase),
        ):
            resp = rp_handler.handler(
                {
                    "input": {
                        "job_id": "job-456",
                        "input_url": "https://example.com/input.wav",
                        "target_url": "https://example.com/target.wav",
                        "upload_url": "https://storage.example.com/model.aidax?sig=abc",
                        "metrics_upload_url": "https://storage.example.com/metrics.json?sig=def",
                    }
                }
            )

        assert resp["status"] == "completed"
        assert resp["uploaded"] is True
        assert resp["metrics_uploaded"] is True
        assert "model_aidax" not in resp
        assert len(uploads) == 2
        assert uploads[0][0].startswith("https://storage.example.com/model.aidax")
        assert json.loads(uploads[0][1].decode("utf-8")) == fake_model
        assert uploads[1][0].startswith("https://storage.example.com/metrics.json")
        assert json.loads(uploads[1][1].decode("utf-8"))["metrics"] == {"esr": 0.01}

    def test_prepare_failure_classified_as_user_error(self):
        with (
            patch.object(rp_handler, "_download_file", return_value=8),
            patch.object(rp_handler, "_run_phase", side_effect=rp_handler.UserInputError("bad wav")),
        ):
            resp = rp_handler.handler(
                {
                    "input": {
                        "input_url": "https://example.com/input.wav",
                        "target_url": "https://example.com/target.wav",
                    }
                }
            )

        assert resp["status"] == "failed"
        assert resp["error_type"] == "user_error"
        assert "bad wav" in resp["error"]
