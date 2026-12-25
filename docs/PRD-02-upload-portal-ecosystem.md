# PRD-02: Upload Portal, Authentication & AIDA-X Model Ecosystem

- **Status:** Draft
- **Author:** spunktsch
- **Date:** 2026-12-20
- **Repository:** `spunktsch/aida-x-train`
- **Related:** [PRD-01: Serverless GPU Training Pipeline (RunPod → `.aidax`)](./PRD-01-runpod-training-pipeline.md)

---

## 1. Overview & Vision

The RunPod training pipeline ([PRD-01](./PRD-01-runpod-training-pipeline.md)) solves the compute side: turn paired audio captures into verified `.aidax` models for a few cents per run.

To turn this capability into a usable **product and community ecosystem**, users need a web platform where they can:
1. **Sign in securely** and manage their own captures and trained models.
2. **Upload re-amping recordings** (`input.wav`, `target.wav`, optional region `.csv`), choose a model preset, and trigger cloud training without touching Python, Docker, or Colab.
3. **Track training progress** and inspect objective quality metrics (**ESR**, **SNR in dB**) once finished.
4. **Download, organize, and share** finished `.aidax` models with explicit licensing (`CC BY-NC 4.0` by default) and rich amp/pedal metadata.

Longer term, the same platform becomes the central **model hub** for the AIDA-X plugin ecosystem (desktop VST3/AU/CLAP/LV2, mobile iOS/Android, and Web/WASM preview).

---

## 2. Goals

1. **Frictionless capture-to-model flow:** A logged-in musician can upload `input.wav` + `target.wav`, pick a preset (`Quick Snapshot`, `Balanced`, `High Quality / WaveNet`), and receive a ready-to-play `.aidax` file.
2. **Authenticated multi-user workspace:** Every user sees their own jobs, drafts, private models, and quotas.
3. **Safe public/private model ecosystem:** Users keep models **Private** by default and can explicitly publish them to a searchable **Community Library** with tags, amp/gear metadata, signal chain notes, and license selection.
4. **Cost protection & quotas:** Prevent runaway GPU bills via per-user free/paid job quotas, upload validation before GPU dispatch, and rate limiting.
5. **Direct AIDA-X ecosystem interoperability:** Clean JSON download endpoint, versioned metadata schema, and future API compatibility for in-plugin model browsing.

---

## 3. Non-Goals (MVP)

- Custom password auth (use OAuth / managed Auth provider such as Google/GitHub Sign-In or Clerk/Auth0/Firebase Auth).
- In-browser DAW or live low-latency guitar processing inside the MVP (planned for Phase 3 via WASM + RTNeural).
- Commercial marketplace / paid model revenue sharing in MVP (keep license field extensible for future support).
- Training parametric multi-knob captures with complex automated re-amp rigs in MVP (focus on snapshot models first; support parametric upload once dataset UX is validated).

---

## 4. Target Users

| Persona | Need |
|---|---|
| **Guitarist / Studio Engineer** | Wants to capture their own amp/pedal cleanly in the browser without installing CUDA/PyTorch. |
| **Plugin User / Tone Seeker** | Wants to browse, filter, preview, and download reliable `.aidax` models with verified ESR/SNR scores. |
| **Maintainer / Hardware Host** | Wants predictable GPU costs, clean abuse protection, and the option to plug in self-hosted RTX 6000 GPUs later. |

---

## 5. User Flows

### 5.1 Onboarding & Login
1. Landing page introduces the portal and showcases public community models (browsing public models requires **no login**).
2. Clicking **Upload Capture** or **My Models** opens sign-in (OAuth: **Google** / **GitHub** / magic-link email).
3. On first login, a user profile is created with a starter training quota (e.g. `N` free snapshot jobs/month).

### 5.2 Upload & Train Flow
1. **Step 1 — Audio Upload (direct-to-storage):**
   - Portal requests short-lived presigned PUT URLs from backend.
   - Browser uploads `input.wav` (or selects a standard reference signal like `AIDA-X Reference` / `NAM v3`) and `target.wav` directly to S3/R2/GCS.
   - Optional: custom Reaper `.csv` region marker file (default preset auto-selected).
   - Client-side pre-checks: file format (`.wav`), duration (e.g. 1–10 min), sample rate (44.1 / 48 kHz), clipping warning, max file size (e.g. 150 MB per WAV).
2. **Step 2 — Model & Metadata:**
   - Choose training preset:
     - **Fast Snapshot:** `snapshot_lstm12_2` / `snapshot_lstm16_1` (lower cost, faster)
     - **Compact / Low CPU:** `snapshot_lstm8_3` / `snapshot_gru12_1`
     - **High Detail (WaveNet):** `snapshot_wavenet_a2_nano` (higher cost/duration)
   - Enter model metadata: Name, Category (`Amp`, `Amp + Cab`, `Overdrive/Pedal`, `Preamp`), Brand/Model tags, Signal Chain notes, Gain/Tone hints, License (`CC BY-NC 4.0` default, or `CC BY 4.0` / `CC0`), Visibility (`Private` default / `Unlisted` / `Public`).
3. **Step 3 — Dispatch & Job Tracking:**
   - Backend validates quota, creates a `training_jobs` record (`queued`), and dispatches to the `TrainingRunner` (RunPod Serverless per PRD-01).
   - UI shows live status: `Queued` → `Preparing` → `Training` → `Evaluating` → `Exporting` → `Ready` (or `Failed` with actionable error message).
   - Optional email/notification when complete.
4. **Step 4 — Result & Publish:**
   - Displays objective quality badge from `evaluate` metrics (**ESR**, **SNR dB**).
   - One-click **Download `.aidax`**.
   - Option to toggle visibility (`Private` → `Public`) or delete raw WAV files (keeping only the tiny `.aidax` model to save storage).

### 5.3 Ecosystem Discovery (Community Library)
- Public browse page with search and filters: Category, Architecture (`LSTM`, `GRU`, `WaveNet`), SNR/ESR quality threshold, License, Tags, Sort (`Newest`, `Most Downloaded`, `Best SNR`).
- Model detail page: metadata, author profile, ESR/SNR score, architecture info, license notice, download count, `.aidax` download button, and future **Audio A/B Preview**.

---

## 6. High-Level Architecture

```mermaid
flowchart TB
    Browser["Web Frontend (Next.js / React + Tailwind)"]
    Auth["Managed Auth (OAuth: Google / GitHub)"]
    API["Portal Backend API (REST / Server Actions)"]
    DB["Database (PostgreSQL / Firestore)"]
    Storage["Object Storage (S3 / Cloudflare R2 / GCS)"]
    Runner["TrainingRunner Interface"]
    RunPod["RunPod Serverless (PRD-01)"]
    SelfHost["Future: Self-Hosted RTX 6000 Worker"]

    Browser -->|"Sign in / JWT"| Auth
    Browser -->|"API requests + ID Token"| API
    Browser -->|"Direct WAV upload (presigned PUT)"| Storage
    API --> DB
    API -->|"Issue presigned URLs"| Storage
    API --> Runner
    Runner -->|"MVP"| RunPod
    Runner -.->|"Later"| SelfHost
    RunPod -->|"Webhook callback"| API
    RunPod -->|"Read WAVs / Write model.aidax"| Storage
```

### Key Architectural Decisions
- **Direct browser-to-object-storage uploads:** Keeps large `.wav` files (50–150 MB) off the API server and avoids serverless request size limits.
- **Pluggable `TrainingRunner` abstraction:** Decouples the web portal from RunPod so moving to self-hosted RTX 6000 GPUs (or hybrid routing: WaveNet → RTX 6000, quick snapshots → RunPod) is a backend config change.
- **Automatic raw-audio retention policy:** Raw WAV uploads consume the bulk of storage cost; expire/delete them automatically after e.g. 7–30 days (configurable per job/tier) while preserving `.aidax` models indefinitely.
- **Server-side authorization:** All mutations verify user ownership or admin role; RunPod webhooks verify a shared HMAC secret/token.

---

## 7. Data Model (Conceptual)

### `users`
- `id` (string / UUID, from Auth provider)
- `display_name`, `handle` (unique public slug), `avatar_url`
- `role` (`user` | `admin`)
- `plan` (`free` | `supporter` | `pro`)
- `monthly_job_quota`, `monthly_jobs_used`, `quota_reset_at`
- `created_at`

### `models`
- `id` (UUID)
- `owner_id` (FK → `users.id`)
- `slug`, `name`, `description`
- `category` (`amp` | `amp_cab` | `pedal` | `preamp` | `other`)
- `architecture` (`LSTM` | `GRU` | `WaveNet`)
- `hidden_size` / `num_layers` / `is_parametric`
- `tags` (string array)
- `license` (default `CC BY-NC 4.0`)
- `visibility` (`private` | `unlisted` | `public`)
- `aidax_storage_key`, `size_bytes`, `sha256`
- `esr`, `snr_db`, `dc_error`
- `download_count`
- `created_at`, `updated_at`

### `training_jobs`
- `id` (UUID)
- `user_id` (FK → `users.id`)
- `model_id` (nullable FK → `models.id`, populated on export)
- `runner` (`runpod` | `self_hosted`)
- `external_job_id` (RunPod job ID)
- `status` (`pending_upload` | `queued` | `running` | `completed` | `failed` | `canceled`)
- `config_preset`, `csv_preset`, `config_snapshot` (JSON)
- `input_storage_key`, `target_storage_key`, `csv_storage_key`
- `metrics` (JSON), `timings_sec` (JSON), `estimated_cost_usd`
- `error_type` (`user_error` | `infra_error` | null), `error_message`
- `raw_files_expire_at`
- `created_at`, `started_at`, `completed_at`

---

## 8. Security, Privacy & Abuse Prevention

- **Authentication:** OAuth 2.0 / OpenID Connect (Google, GitHub); no custom password storage.
- **Authorization:** Users can only view/edit/delete their own `training_jobs` and `private` models. Public listings only return `visibility = 'public'`.
- **Upload validation:** Enforce content-type, max bytes, and audio sanity checks (valid RIFF/WAV header, duration cap, non-silent signal) before consuming GPU time.
- **Rate limiting & quotas:** Per-user concurrent job limit (e.g. `1` active job on free tier) and monthly job cap.
- **Webhook verification:** Require secret token or HMAC signature on `/webhooks/runpod`.
- **License clarity:** Display model license prominently on upload, download, and model cards; include license field inside the exported `.aidax` metadata block.
- **Data deletion (GDPR):** Users can delete their account, models, and raw WAV captures completely.

---

## 9. Phased Roadmap

### Phase 1 — MVP (Private Upload → Train → Download)
- OAuth login (Google / GitHub) + user profiles + basic quotas
- Direct WAV upload (`input.wav`, `target.wav`, optional `.csv`) + preset selector
- RunPod Serverless dispatch ([PRD-01](./PRD-01-runpod-training-pipeline.md)) + webhook status updates
- Job dashboard with ESR/SNR metrics + `.aidax` download
- Auto-cleanup TTL for raw WAV uploads

### Phase 2 — Community Ecosystem
- Public **Model Library** with search, tags, category, architecture, and ESR/SNR filters
- Public creator profiles (`/u/<handle>`)
- Unlisted share links + public publish toggle
- Model Collections / Rig Packs + download counters
- Reference excitation WAV generator/download right inside the upload flow (leveraging `aida-x-train`'s standard datasets)

### Phase 3 — Deep AIDA-X Integration & Scale
- **In-browser audio preview** (A/B compare dry DI vs `.aidax` model via **RTNeural compiled to WASM** — zero backend GPU cost!)
- **Plugin Browser API** so desktop/mobile AIDA-X apps can browse and install models directly from the hub
- **Hybrid GPU routing** (self-hosted RTX 6000 worker pool + RunPod burst scaling)
- Parametric (multi-knob) capture upload workflow
- Optional paid tiers / credits once compute demand grows

---

## 10. Open Questions

1. **Auth & Hosting Stack:** Firebase Auth + Cloud Run, Supabase (Auth + Postgres + Storage), or Next.js + Clerk + R2 + Postgres?
2. **Initial Quota Model:** How many free snapshot trainings per user/month before requiring credits or BYO API key?
3. **Reference Audio Signals:** Should users always upload their own `input.wav`, or should the portal offer one-click selection of the standard `AIDA-X Reference` / `NAM v3` input signals hosted on R2/CDN so they only upload `target.wav`?
4. **Moderation:** Automated checks vs lightweight reporting mechanism for public community models?
5. **Rebranding / Integration with `AIDA-X`:** Should the portal live as a standalone web app repo or inside a monorepo alongside `spunktsch/AIDA-X`?
