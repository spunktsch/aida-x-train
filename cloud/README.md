# AIDA-X Cloud Studio — Docker & Google Cloud Run Deployment

Single-container **Next.js Static Studio UI + FastAPI Backend + Serial Edge Impulse GPU Worker**.
Uses your shared `EI_STUDIO_API_KEY` from GCP Secret Manager so test users need zero account or setup, while running Scale-to-Zero on Google Cloud Run (**\$0–\$4/month**).

---

## 1. Local Development (Two-Server Mode)

```powershell
# Terminal 1: FastAPI Backend (port 8000)
$env:EI_STUDIO_API_KEY = "ei_..."
.\venv\Scripts\python.exe -m uvicorn cloud.app:app --host 127.0.0.1 --port 8000

# Terminal 2: Next.js Frontend (port 3100)
cd web
npm run start
```

Open `http://localhost:3100`.

---

## 2. Local Production Container (Single URL via Docker)

```powershell
$env:EI_STUDIO_API_KEY = "ei_..."
docker compose -f cloud/docker-compose.yml up --build
```

Open `http://localhost:8080` (serves both the static UI and `/api/*` on one origin).

---

## 3. Deploy to Google Cloud Run (1 Command)

### Option A — Google Cloud Shell (Recommended, Zero Local Install)

1. Open [Google Cloud Shell](https://shell.cloud.google.com/) in your browser.
2. Clone your repo and run `cloud/deploy.sh`:

```bash
git clone https://github.com/spunktsch/aida-x-train.git
cd aida-x-train
export PROJECT_ID="your-gcp-project-id"
export REGION="europe-west3"
export EI_STUDIO_API_KEY="ei_..."
bash cloud/deploy.sh
```

### Option B — Windows PowerShell (with `gcloud` CLI installed)

```powershell
$env:EI_STUDIO_API_KEY = "ei_..."
.\cloud\deploy.ps1 -ProjectId "your-gcp-project-id" -Region "europe-west3"
```

### What the deploy script sets up automatically
- **Cloud Storage (`GCS_BUCKET`)** with [gcs-lifecycle.json](gcs-lifecycle.json) (raw WAVs deleted after **24 hours**, exported `.aidax` artifacts after **14 days**) and [gcs-cors.json](gcs-cors.json) for direct browser V4 Signed PUT uploads up to 500 MB (bypassing Cloud Run's 32 MB request limit).
- **Firestore (Native Mode)** (`FIRESTORE_COLLECTION=aidax_jobs`) so job history, live epochs, and completed downloads survive Cloud Run scale-to-zero restarts.
- **Least-privilege Service Account** (`aidax-studio-runner`) with `iam.serviceAccountTokenCreator` for keyless V4 Signed URLs on Cloud Run.
- **Secret Manager** storing `EI_STUDIO_API_KEY` securely outside the container image.
- **Cloud Run Service** (`--min-instances=0 --max-instances=1 --no-cpu-throttling --timeout=3600 --memory=2Gi --cpu=1`) serving both the Studio UI and API on a single HTTPS URL.

> **Recommended:** Set a **\$5 / \$10 Billing Budget Alert** in Google Cloud Console after deploying.
