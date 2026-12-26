# RunPod Serverless Deployment Guide

This guide covers building and deploying the `aida-x-train` RunPod Serverless GPU worker defined in [PRD-01](https://github.com/spunktsch/aida-x-train/blob/feat/prds-runpod-ecosystem/docs/PRD-01-runpod-training-pipeline.md).

## 1. Container Image (GHCR — No Docker Hub Required)

The GitHub Actions workflow `.github/workflows/runpod-ghcr.yml` automatically builds `Dockerfile.runpod` and publishes it to GitHub Container Registry using `GITHUB_TOKEN` (no extra secrets required):

- `ghcr.io/spunktsch/aida-x-train-runpod:feat-runpod-training-pipeline` (feature branch)
- `ghcr.io/spunktsch/aida-x-train-runpod:latest` (after merging to `main`)

*(Optional: make the package public under **GitHub → Packages → aida-x-train-runpod → Package settings** so RunPod can pull it without registry credentials.)*

If you prefer building and pushing manually:

```bash
docker build -f Dockerfile.runpod -t <registry-user>/aida-x-train-runpod:v1 .
docker push <registry-user>/aida-x-train-runpod:v1
```

## 2. Create Serverless Endpoint in RunPod

1. Open **RunPod Console → Serverless → New Endpoint**.
2. Set **Container Image** to `ghcr.io/spunktsch/aida-x-train-runpod:latest` (or the branch tag).
3. Choose GPU class:
   - **16 GB VRAM** (lowest cost for snapshot LSTM/GRU models)
   - **24 GB VRAM** (recommended for WaveNet / parametric models)
4. Configure scaling:
   - **Min Workers:** `0` (scale-to-zero, $0 idle cost)
   - **Max Workers:** `1` (increase for concurrent jobs)
5. Set **Execution Timeout** to `1800` seconds (30 minutes).

## 3. Smoke Test (10 Epochs, Inline `.aidax`)

```bash
curl -X POST "https://api.runpod.ai/v2/<ENDPOINT_ID>/run" \
  -H "Authorization: Bearer <RUNPOD_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "job_id": "smoke-test-001",
      "input_url": "https://example.com/input.wav",
      "target_url": "https://example.com/target.wav",
      "csv_preset": "aidax",
      "config_preset": "snapshot_lstm16_1",
      "training": { "epochs": 10 },
      "metadata": { "name": "smoke-test" }
    }
  }'
```

Poll the result:

```bash
curl "https://api.runpod.ai/v2/<ENDPOINT_ID>/status/<JOB_ID>" \
  -H "Authorization: Bearer <RUNPOD_API_KEY>"
```

## 4. Production Mode (Presigned Object Storage URLs)

Pass `upload_url` (and optionally `metrics_upload_url`) as short-lived HTTP `PUT` presigned URLs for S3 / Cloudflare R2 / GCS so large `.aidax` files bypass RunPod response payload limits.
