# Edge Impulse Integration

This directory contains the Edge Impulse integration and custom learning block for `aida-x-train`.

## Project Setup

1. **Clone the Reference Project**:
   Open the official AIDA-X reference project on Edge Impulse Studio and click **Clone**:
   [https://studio.edgeimpulse.com/public/836188/live](https://studio.edgeimpulse.com/public/836188/live)

2. **Generate an Admin API Key**:
   In your cloned project, go to **Dashboard -> Keys** (`https://studio.edgeimpulse.com/studio/<your-prj-id>/keys`):
   - Click **Add new API key**, select the **Admin** role, and copy the key.

3. **Set Environment Variables**:
   ```bash
   export EI_STUDIO_API_KEY=<your-api-key>
   # Optional:
   # export EI_HMAC_KEY=<your-hmac-key>      # sign uploads with HS256 (unsigned if unset)
   # export EI_DEVICE_NAME=<workstation>     # uploader name shown in EI Devices (default: hostname)
   ```
   `ei.cli` derives the project ID automatically from `EI_STUDIO_API_KEY`.

---

## Running Training via CLI

`ei.cli` automates the cloud pipeline:
- Verifies your cloned project's block schema, `trainTestSplit=0`, and impulse (`check`).
- Configures the impulse input/DSP axes, window size, and sample rate (`configure-impulse`).
- Runs `core.dataset.prepare` and packages non-straddling 500 ms CBOR windows (`prepare`), mapping up to 2 knobs in config order onto the fixed axes `input_audio, param_0, param_1, target_audio`.
- Replaces project samples (`upload`), tagging CSV `train` (`0`) and `val` (`1`) in `training` and CSV `test` (`2`) in `testing`.
- Runs DSP feature generation (`generate-features`, with `normalizeData: "none"` and `calculateFeatureImportance: false`).
- Launches PyTorch training on Edge Impulse GPU nodes (`train`, enforcing `trainTestSplit=0`), then downloads `model.aidax` from `custom_data/` (`download`).

### Full Pipeline (One Command)

```bash
python3 -m ei.cli run \
    --config configs/snapshot_lstm16_1.json \
    --experiment runs/my_experiment
```

### Step by Step

```bash
# 1. Verify project block, impulse, and settings
python3 -m ei.cli check --config configs/snapshot_lstm16_1.json

# 2. Configure impulse window, sample rate, and axes (idempotent)
python3 -m ei.cli configure-impulse --config configs/snapshot_lstm16_1.json

# 3. Prepare CBOR windows (via core.dataset.prepare)
python3 -m ei.cli prepare \
    --config     configs/snapshot_lstm16_1.json \
    --experiment runs/my_experiment

# 4. Upload CBOR files to EI (replaces existing samples; pass --keep-existing to append)
python3 -m ei.cli upload --experiment runs/my_experiment

# 5. Trigger DSP feature generation and wait
python3 -m ei.cli generate-features

# 6. Start training job (all hyperparameters from config)
python3 -m ei.cli train --config configs/snapshot_lstm16_1.json

# 7. Poll until done
python3 -m ei.cli status --job-id <id> --poll

# 8. Download model.aidax (and optionally evaluate locally)
python3 -m ei.cli download --experiment runs/my_experiment
python3 -m ei.cli evaluate --model runs/my_experiment/artifacts/model.aidax --config configs/snapshot_lstm16_1.json
```

*(If your cloned project's learn block shows `cpu` instead of `gpu`, run `python3 -m ei.cli set-processor gpu`.)*

---

## Hyperparameters

All 21 parameters in `parameters.json` are passed via `customParameters` in the
training API call and read from `sys.argv` by `train.py`. They are derived
from the experiment config by `ei/cli.py:_config_to_custom_params`:

| parameter | source in config |
|---|---|
| `epochs` | `training.epochs` |
| `learning-rate` | `training.learning_rate` |
| `min-learning-rate` | `training.min_learning_rate` |
| `early-stopping-patience` | `training.early_stopping_patience` |
| `model-type` | `model_config.unit_type` |
| `hidden-size` | `model_config.hidden_size` |
| `n-layers` | `model_config.num_layers` |
| `esr-weight` | `model_config.loss_functions.esr` |
| `dc-weight` | `model_config.loss_functions.dc` |
| `mse-weight` | `model_config.loss_functions.mse` |
| `mrstft-weight` | `model_config.loss_functions.mrstft` |
| `pre-filt` | `model_config.pre_filt` |
| `pre-filt-lpf-hz` | `model_config.pre_filt_lpf_hz` |
| `samplerate` | `model_config.samplerate` |
| `normalization` | `model_config.normalization` |
| `batch-size` | `training.batch_size` |
| `segment-length` | `training.segment_length` |
| `warmup-length` | `training.warmup_length` |
| `tbptt-interval` | `training.tbptt_interval` |
| `n-params` | `params.n` |
| `schema-version` | shipped release schema (`0.1.1-beta`, read-only) |

Target levelling: the block automatically levels training targets to -18 dBFS RMS
(`linear_gain` in the dataset manifest) and compensates that gain in the
exported model's output stage, identical to the local pipeline.

---

## Data Flow & Ingestion Format

```
real recordings (WAV + CSV)
      ↓  ei/cli.py prepare   (ei/dataset.py -> core.dataset.prepare)
EI Data Acquisition CBOR files   ← one piece-bounded segment per file
      ↓  ei/cli.py upload    (EI ingestion API; train=0, val=1 -> training; test=2 -> testing)
EI Studio raw data store
      ↓  ei/cli.py generate-features  (EI DSP block, POST /jobs/generate-features)
X_split_train.npy, Y_split_train.npy   ← (n_windows, segment_length * 4) float32
      ↓  ei/train.py splits train (0) / val (1) via Y_split_train.npy
custom_data/model.aidax (+ empty model.tflite for EI's profiler)
      ↓  ei/cli.py download
local artifacts/model.aidax
```

Fixed 4-sensor layout: `[input_audio, param_0, param_1, target_audio]`. Unused parameter columns are zero-filled and dropped by `ei/train.py` according to `--n-params`.

---

## Files

| file | purpose |
|------|---------|
| `train.py` | Container entrypoint — EI calls this when a training job starts |
| `cli.py` | Local CLI — drives the full EI pipeline from an experiment config via API |
| `dataset.py` | Packages `core.dataset.prepare` output into pre-windowed CBOR files |
| `parameters.json` | EI block parameter schema (all 21 params exposed in Studio UI) |

---

### Docker Image Reference

- Image: `aidadsp/aida-x-train-ei:latest`
- Built from: `Dockerfile.ei`
- Entrypoint: `ei/train.py`
- Reference project: [https://studio.edgeimpulse.com/public/836188/live](https://studio.edgeimpulse.com/public/836188/live)
