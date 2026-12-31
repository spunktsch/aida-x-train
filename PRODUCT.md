# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Next.js (App Router) + Tailwind CSS (separate frontend on Google Cloud Run) paired with a FastAPI Python backend + Google Cloud Run Jobs + Google Cloud Storage (V4 Signed URLs) + Firestore (Native Mode) + Edge Impulse Cloud (BYOK Tesla T4 GPU).

## Users

- **Primary:** Guitarists and bassists in home or project studios who record hardware amps, preamps, or stompbox pedals via a re-amp box (`input.wav` + `target.wav`, or 2–5 gain-stage WAVs) and want a ready-to-play RTNeural `.aidax` model without installing Python, CUDA, Docker, or notebooks.
- **Secondary:** Capture creators and power users training parametric models (up to 2 continuous knobs via Edge Impulse) who optionally bring Reaper region `.csv` files and inspect per-band SNR diagnostics.
- **Language & Access:** English UI for the international AIDA-X community; no login wall and no Edge Impulse account needed for test users (backend runs on the operator's shared Edge Impulse GPU key via a job queue; optional BYOK for public scale in a later phase).

## Product Purpose

AIDA-X Cloud Studio turns raw hardware amp and pedal captures into verified, playable `.aidax` neural models in a calm 4-step flow (zero tech jargon on the surface; simple green checkmarks with collapsible technical details):
1. Drop capture WAVs (and optional Reaper `.csv`) — instant checkmark validation with collapsible file details.
2. Pick quality (`Light` / `Standard` / `High` / `Ultra`), instrument (`Guitar` / `7-String & Bass`), and amp/pedal name (advanced details collapsed).
3. Monitor cloud training on a shareable URL that survives closing the tab (clean progress bar + collapsible epoch/ESR chart).
4. Audition Real Amp vs. Neural Model (plus Difference) in a sample-synchronous browser A/B player and download the verified `.aidax` file (full ESR/SNR spectral report collapsible).

Success means a first-time musician goes from raw WAVs to a verified, playable `.aidax` model in under 3 minutes of active setup, can immediately hear whether the capture matched the real amp, and incurs near-zero hosting cost (\$1–\$4/month) for the operator.

## Positioning

Unlike generic ML training dashboards or paid GPU rental portals, AIDA-X Cloud Studio delivers zero-GPU-cost cloud training by orchestrating the user's own free Edge Impulse Tesla T4 GPU behind a dedicated audio-capture workflow: automatic snapshot/parametric detection, strict causal alignment (`CAUSAL_MARGIN >= 2`), RTNeural deployability and NaN-free verification, and sample-synchronous Real-Amp vs. Neural-Model (plus phase-inverted difference) A/B auditioning in the browser.

## Operating Context

- Musicians upload captures on desktop/laptop machines next to their DAW (Reaper, Logic, Ableton, Cubase) where 44.1/48 kHz 24-bit/32-bit float WAV files (100–500 MB) live.
- Musicians frequently check training progress and audition finished models from a phone or second screen while away from the desk.
- Finished `.aidax` models are loaded directly into the AIDA-X plugin (VST3/AU/CLAP/LV2) or hardware units (e.g. MOD Dwarf, where CPU tier matters: Light LSTM-12 vs. High LSTM-20 vs. Desktop LSTM-40).

## Capabilities and Constraints

- **Capture modes:** Snapshot (`n=0`, single target WAV) and Parametric (`n=1..2`, up to `MAX_EI_PARAMS = 2` knobs auto-detected from filenames like `g3.wav`, `*-12.wav`, `*_GAIN_5.wav`).
- **Model families (MVP):** `SimpleRNN` (`LSTM-12` Light, `LSTM-16` Standard, `LSTM-20` High, `LSTM-40` Desktop); WaveNet A1/A2 is out of scope for MVP v1.0.
- **Audio & DSP invariants:** Config schema `"version": 1`; strict causality (`CAUSAL_MARGIN >= 2`); training segments never cross CSV region join boundaries; `awlp` pre-emphasis for 6-string guitar and `cwlp` for 7-string/bass; target levelling to `-18.0 dBFS` RMS undone on export; every `.aidax` passes RTNeural deployability and strict finite-float (0 NaN/Inf) validation.
- **Licensing:** Exported `.aidax` metadata defaults to `CC BY-NC 4.0` unless explicitly changed by the user; canonical naming follows `rename_and_copy_aidax.py`.
- **Upload & storage:** Direct browser-to-GCS V4 Signed URL uploads (up to 500 MB/file, bypassing Cloud Run's 32 MB limit); raw WAVs auto-delete after 24 hours, artifacts after 14 days.
- **Security:** User `EI_STUDIO_API_KEY` is never persisted in Firestore, GCS, logs, or URLs; kept only in browser session (optional opt-in local persistence) and passed ephemerally to the Cloud Run Job execution.
- **Concurrency constraint:** One Edge Impulse project holds one dataset and one active training job at a time; the UI must clearly reflect active-job state and allow cancellation (`ei.cli cancel`).

## Brand Commitments

- **Product Name:** AIDA-X Cloud Studio
- **Voice:** Direct, precise, studio-fluent English — plain audio engineering terminology (ESR, SNR dB, sample rate, clipping, headroom, latency/alignment) without ML jargon or marketing hype.
- **Uninventable Claims:** Never fabricate testimonials, pricing tiers, user counts, or fake model benchmarks. Synthetic demonstration data in prototypes must be clearly grounded in real repo runs or explicitly marked synthetic.

## Evidence on Hand

- Real local and Edge Impulse benchmark runs in this repository:
  - `runs/ei_vox_ac30_normal_lstm20/artifacts/` — Vox AC30 Normal (Full Rig, LSTM-20, 48 kHz): **1.48% Test ESR (18.31 dB SNR)**, passband 18.09 dB SNR, with real `preview_target.wav`, `preview_pred.wav`, `metrics.json`, and `spectral_snr.png`.
  - `runs/slx_deerink_lstm48_hq/` — Marshall JCM900 SL-X (5-gain Parametric, LSTM-48, 48 kHz): **1.36% Test ESR (18.67 dB SNR)** with 13 real rendered A/B demo WAVs in `runs/slx_deerink_lstm48_hq/demos/`.
- Reference Edge Impulse project: `https://studio.edgeimpulse.com/public/836188/live`.
- Product requirements specification: `docs/PRD-03-edge-impulse-gcp-web-ui.md`.
- Absence: No public user testimonials, no hosted community model catalog, and no live WASM amp processor exist yet — do not fabricate them.

## Product Principles

1. **Three decisions, not twenty-one knobs:** Default to safe, audio-verified presets (instrument, CPU tier, gear metadata) while keeping expert controls cleanly tucked behind progressive disclosure.
2. **Prove it with ears and numbers:** Pair objective fidelity (ESR %, SNR dB, per-band breakdown, RTNeural checks) with an immediate, sample-synchronous Real-vs-Model A/B audition.
3. **Resilient long-running confidence:** A 30-minute cloud training run must feel calm, transparent, resumable via URL, and safe to leave running in the background.
4. **Honest errors with one-click fixes:** Catch bad WAVs, clipping, wrong sample rates, missing keys, or CPU-configured EI blocks before wasting upload or GPU time.

## Accessibility & Inclusion

- Full keyboard operability for core workflows, especially the A/B audition player (`Space` play/pause, `A`/`B` or `Tab` source toggle) and dropzone file picker fallback.
- High-contrast text and status indicators that never rely on color alone (always pair color status with explicit labels/icons).
- Tabular numeric alignment for live-updating telemetry (`tabular-nums`) and reduced-motion respect (`prefers-reduced-motion`).
