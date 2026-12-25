# PRD-01: Serverless GPU Training Pipeline (RunPod → `.aidax`)

- **Status:** Draft
- **Author:** spunktsch
- **Date:** 2026-12-20
- **Repository:** `spunktsch/aida-x-train`
- **Related:** [PRD-02: Upload Portal, Auth & Model Ecosystem](./PRD-02-upload-portal-ecosystem.md)

---

## 1. Overview

`aida-x-train` provides a clean, resumable Python CLI pipeline (`prepare` → `validate` → `train` → `evaluate` → `export`) that turns paired guitar re-amping recordings (`.wav` + region `.csv`) into RTNeural-compatible `.aidax` JSON model files.

Today, users can train models locally (with their own GPU), via the Gradio UI (`grui/`), or through Edge Impulse (`ei/`). However, there is **no lightweight, pay-per-second cloud API endpoint** that accepts audio captures and returns a finished `.aidax` model without maintaining an always-on GPU server or binding users to Edge Impulse Studio.

This PRD defines a **RunPod Serverless training pipeline** that wraps `core/` in a minimal GPU worker container, scales to zero when idle, and produces verified `.aidax` artifacts ready for **AIDA-X** plugins and the upcoming web ecosystem (see PRD-02).

---

## 2. Goals

1. **Zero-idle-cost GPU training endpoint:** Run on RunPod Serverless (`min_workers=0`), billed per second only while training jobs execute.
2. **Reuse `core/` unmodified:** Execute the existing CLI phases (`prepare`, `validate --require-deployable`, `train`, `evaluate`, `export`) so training behavior, target leveling, and RTNeural `.aidax` export stay identical to local runs.
3. **Flexible artifact delivery:**
   - Upload `artifacts/model.aidax` (and optional evaluation report) to an object storage **presigned PUT URL** (S3 / Cloudflare R2 / GCS).
   - Fallback to inline JSON return for small snapshot models during smoke tests and direct API usage.
4. **Future-proof for dedicated GPU servers:** Keep the container and worker interface clean enough to later run the same image on dedicated hardware (e.g. self-hosted **RTX 6000** servers) via a queue worker without changing job schemas.
5. **Predictable, low cost per model:** Target a few cents per snapshot LSTM/GRU capture on entry-level 16–24 GB VRAM GPUs.

---

## 3. Non-Goals

- Real-time low-latency guitar audio inference over HTTP (inference runs locally in RTNeural / AIDA-X plugins or WASM).
- Replacing the existing `ei/` Edge Impulse integration or `grui/` local Gradio UI.
- Full multi-tenant user management, billing, or public model browsing (covered in [PRD-02](./PRD-02-upload-portal-ecosystem.md)).
- Changing the `.aidax` JSON schema or RTNeural weight layout.

---

## 4. Architecture

```mermaid
flowchart LR
    Client["Client / Portal Backend (PRD-02)"]
    S3["Object Storage (S3 / R2 / GCS)"]
    RP["RunPod Serverless API (/run, /status)"]
    Worker["GPU Worker Container (handler.py + core/)"]

    Client -->|"1. Upload input/target WAV (+ CSV)"| S3
    Client -->|"2. POST /run (presigned GET/PUT URLs + config)"| RP
    RP --> Worker
    Worker -->|"3. Download audio"| S3
    Worker -->|"4. prepare → validate → train → evaluate → export"| Worker
    Worker -->|"5. PUT model.aidax + metrics.json"| S3
    Worker -->|"6. Return status + metrics"| RP
    RP -->|"7. Poll / Webhook completion"| Client
```

### 4.1 Container Stack (`Dockerfile.runpod`)
- **Base image:** `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` (modern CUDA 12.x support for RTX 4090, L4, A40, RTX 6000 Ada; Blackwell requires CUDA 12.8+ when migrating later).
- **Dependencies:** `numpy<2` (required by `librosa==0.10.0`), `librosa==0.10.0`, `auraloss==0.4.0`, `tensorboard==2.11.0`, `soundfile==0.12.1`, `safetensors==0.4.5`, `requests`, `runpod`.
- **Bundled assets:** `core/`, `configs/`, `dataset/csv/` (`aidax_reference.csv`, `nam_v1_1_1.csv`, `nam_v2_0_0.csv`, `nam_v3_0_0.csv`).
- **Entrypoint:** `python3 -u /app/handler.py`

### 4.2 Worker Flow (`handler.py`)
1. Validate required fields (`input_url`, `target_url`).
2. Create an isolated `tempfile.TemporaryDirectory()` per job to guarantee cleanup across warm worker invocations.
3. Download `input.wav`, `target.wav`, and optional `regions.csv` (or resolve `csv_preset`: `aidax`, `nam_v1`, `nam_v2`, `nam_v3`).
4. Build the experiment config from either an inline `config` object or `config_preset` (default: `snapshot_lstm16_1`), applying validated overrides for `model_config`, `training`, and `metadata`.
5. Run CLI phases sequentially:
   - `prepare --config <cfg> --experiment <dir>`
   - `validate --experiment <dir> --require-deployable`
   - `train --experiment <dir>`
   - `evaluate --experiment <dir>`
   - `export --experiment <dir>`
6. Read evaluation metrics from `<dir>/state.json` (ESR, SNR in dB, DC error, composite loss) and exported weights from `<dir>/artifacts/model.aidax`.
7. If `upload_url` is provided, HTTP `PUT` `model.aidax` directly to object storage; otherwise return `model_aidax` inline.
8. Return structured result JSON containing status, metrics, artifact byte size, and elapsed phase timings.

---

## 5. API Contract

### 5.1 Request (`POST https://api.runpod.ai/v2/<ENDPOINT_ID>/run`)

```json
{
  "input": {
    "job_id": "uuid-from-portal",
    "input_url": "https://storage.example.com/.../input.wav?sig=...",
    "target_url": "https://storage.example.com/.../target.wav?sig=...",
    "csv_url": null,
    "csv_preset": "aidax",
    "config_preset": "snapshot_lstm16_1",
    "model_config": {
      "unit_type": "LSTM",
      "hidden_size": 16,
      "num_layers": 1
    },
    "training": {
      "epochs": 100,
      "learning_rate": 0.005,
      "early_stopping_patience": 20
    },
    "metadata": {
      "name": "JCM800 Crunch",
      "license": "CC BY-NC 4.0"
    },
    "upload_url": "https://storage.example.com/.../model.aidax?sig=...",
    "metrics_upload_url": "https://storage.example.com/.../metrics.json?sig=..."
  },
  "webhook": "https://api.example.com/webhooks/runpod"
}
```

### 5.2 Response (Completed)

```json
{
  "status": "completed",
  "job_id": "uuid-from-portal",
  "size_bytes": 184320,
  "uploaded": true,
  "metrics": {
    "esr": 0.0042,
    "snr_db": 23.77
  },
  "timings_sec": {
    "download": 1.4,
    "prepare": 4.2,
    "train": 142.8,
    "evaluate": 3.1,
    "export": 1.9,
    "upload": 0.6
  }
}
```

---

## 6. Cost & GPU Sizing Estimates

Based on RunPod Serverless per-second billing (as of December 2026; rates vary by region and availability, no ingress/egress fees):

| Workload | Typical Duration | GPU Class (16 GB, ~$0.58/hr) | Est. Cost / `.aidax` |
|---|---|---|---|
| Small snapshot LSTM/GRU (`lstm8_3`, `lstm12_2`, `lstm16_1` w/ early stopping) | 1–3 min | 16 GB VRAM | ~$0.01 – $0.03 |
| Medium snapshot training | 5–10 min | 16 GB VRAM | ~$0.05 – $0.10 |
| Larger WaveNet / parametric model | 10–25 min | 24 GB VRAM | ~$0.10 – $0.25 |

> **Note:** Fixed idle cost is **$0/month** with `min_workers = 0` and no persistent network volume.

### Migration Path to Self-Hosted RTX 6000
When monthly volume justifies dedicated hardware:
- Deploy the same container image behind a lightweight queue worker (e.g. Redis + RQ or PostgreSQL job table), one worker per GPU (`CUDA_VISIBLE_DEVICES=N`).
- Route jobs from the PRD-02 backend via a pluggable `TrainingRunner` interface (`RunPodRunner` vs `SelfHostedQueueRunner`).
- For **RTX PRO 6000 (Blackwell)**, upgrade the base image to PyTorch with CUDA 12.8+.

---

## 7. Security, Reliability & Limits

- **No untrusted file paths:** `config_preset` and `csv_preset` must be validated against an allowlist (`configs/*.json`, `CSV_PRESETS`) to prevent path traversal.
- **Short-lived presigned URLs:** Download/upload URLs must expire (e.g. 1 hour) and be scoped to a single job prefix.
- **Upload size & format guards:** Verify WAV size, duration, and sample rate before launching GPU training (primary enforcement in PRD-02 backend; defense-in-depth inside `handler.py`).
- **Execution timeout:** Set RunPod endpoint execution timeout to `1800s` (30 min) for WaveNet/parametric jobs.
- **Idempotency & retries:** Pass `job_id` through to webhooks; handle duplicate webhook deliveries safely.
- **Structured errors:** Distinguish `user_error` (bad audio/alignment/config, do not auto-retry) from `infra_error` (transient network/CUDA failure, safe to retry once).
- **Licensing default:** Preserve `aida-x-train` default model license (`CC BY-NC 4.0`) unless explicitly overridden in `metadata.license`.

---

## 8. Milestones

- **M1 — Worker Prototype:** Implement `handler.py` and `Dockerfile.runpod`; verify end-to-end with a 10-epoch smoke test (`snapshot_lstm16_1`).
- **M2 — Object Storage & Webhooks:** Add presigned PUT upload support for `model.aidax` and `metrics.json` + RunPod webhook callback.
- **M3 — Benchmark Matrix:** Measure wall-clock time, ESR/SNR, and actual USD cost across `snapshot_lstm16_1`, `snapshot_gru12_1`, `snapshot_wavenet_a2_nano`, and a parametric model on 16 GB vs 24 GB GPUs.
- **M4 — Ecosystem Integration:** Connect to the upload portal backend defined in [PRD-02](./PRD-02-upload-portal-ecosystem.md).
- **M5 — Hybrid Runner (Optional):** Add self-hosted RTX 6000 queue worker implementing the same job contract.
