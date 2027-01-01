#!/usr/bin/env bash
# Turnkey Google Cloud Run deployment for AIDA-X Cloud Studio (Scale-to-Zero, ~$0-$4/mo).
# Works directly inside Google Cloud Shell or any Linux/macOS terminal with gcloud authenticated.
#
# Usage:
#   export PROJECT_ID="your-gcp-project"
#   export EI_STUDIO_API_KEY="ei_..."
#   bash cloud/deploy.sh

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${REGION:-europe-west3}"
SERVICE_NAME="${SERVICE_NAME:-aida-x-studio}"
BUCKET="${BUCKET:-${PROJECT_ID}-aidax-captures}"
SA_NAME="${SA_NAME:-aidax-studio-runner}"
SECRET_NAME="${SECRET_NAME:-ei-studio-api-key}"
PASSWORD_SECRET_NAME="${PASSWORD_SECRET_NAME:-studio-access-password}"
FIRESTORE_COLLECTION="${FIRESTORE_COLLECTION:-aidax_jobs}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: Set PROJECT_ID (e.g. export PROJECT_ID=your-gcp-project) before running." >&2
  exit 1
fi

if [[ -z "${EI_STUDIO_API_KEY:-}" ]]; then
  echo "ERROR: Set EI_STUDIO_API_KEY (e.g. export EI_STUDIO_API_KEY=ei_...) before running." >&2
  exit 1
fi

SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${SERVICE_NAME}/${SERVICE_NAME}:latest"

echo "==> Project: ${PROJECT_ID} | Region: ${REGION} | Service: ${SERVICE_NAME}"
gcloud config set project "${PROJECT_ID}" >/dev/null

echo "==> 1/8 Enabling required Google Cloud APIs..."
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  storage.googleapis.com \
  firestore.googleapis.com \
  secretmanager.googleapis.com \
  iamcredentials.googleapis.com

echo "==> 2/8 Ensuring Artifact Registry Docker repository..."
if ! gcloud artifacts repositories describe "${SERVICE_NAME}" --location="${REGION}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${SERVICE_NAME}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="AIDA-X Cloud Studio container images"
fi

echo "==> 3/8 Creating GCS bucket (24h upload / 14d artifact lifecycle + CORS)..."
if ! gcloud storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET}" \
    --location="${REGION}" \
    --uniform-bucket-level-access
fi
gcloud storage buckets update "gs://${BUCKET}" \
  --lifecycle-file=cloud/gcs-lifecycle.json \
  --cors-file=cloud/gcs-cors.json

echo "==> 4/8 Ensuring Firestore (Native Mode) database exists..."
if ! gcloud firestore databases describe --database="(default)" >/dev/null 2>&1; then
  gcloud firestore databases create --location="${REGION}" --type=firestore-native
fi

echo "==> 5/8 Creating least-privilege Cloud Run service account..."
if ! gcloud iam service-accounts describe "${SA_EMAIL}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="AIDA-X Cloud Studio Runner"
  sleep 5
fi

for ROLE in \
  roles/storage.objectAdmin \
  roles/datastore.user \
  roles/secretmanager.secretAccessor \
  roles/iam.serviceAccountTokenCreator; do
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="${ROLE}" \
    --condition=None >/dev/null
done

echo "==> 6/8 Storing EI_STUDIO_API_KEY in Secret Manager..."
if ! gcloud secrets describe "${SECRET_NAME}" >/dev/null 2>&1; then
  printf '%s' "${EI_STUDIO_API_KEY}" | gcloud secrets create "${SECRET_NAME}" --data-file=-
else
  printf '%s' "${EI_STUDIO_API_KEY}" | gcloud secrets versions add "${SECRET_NAME}" --data-file=-
fi

SECRETS_ARG="EI_STUDIO_API_KEY=${SECRET_NAME}:latest"
if [[ -n "${STUDIO_ACCESS_PASSWORD:-}" ]]; then
  if ! gcloud secrets describe "${PASSWORD_SECRET_NAME}" >/dev/null 2>&1; then
    printf '%s' "${STUDIO_ACCESS_PASSWORD}" | gcloud secrets create "${PASSWORD_SECRET_NAME}" --data-file=-
  else
    printf '%s' "${STUDIO_ACCESS_PASSWORD}" | gcloud secrets versions add "${PASSWORD_SECRET_NAME}" --data-file=-
  fi
  SECRETS_ARG="${SECRETS_ARG},STUDIO_ACCESS_PASSWORD=${PASSWORD_SECRET_NAME}:latest"
elif gcloud secrets describe "${PASSWORD_SECRET_NAME}" >/dev/null 2>&1; then
  SECRETS_ARG="${SECRETS_ARG},STUDIO_ACCESS_PASSWORD=${PASSWORD_SECRET_NAME}:latest"
fi

echo "==> 7/8 Building unified container via Cloud Build..."
gcloud builds submit --config=cloud/cloudbuild.yaml --substitutions="_IMAGE=${IMAGE}" .

echo "==> 8/8 Deploying unified Cloud Run service (Scale-to-Zero, serial GPU queue)..."
gcloud run deploy "${SERVICE_NAME}" \
  --image="${IMAGE}" \
  --region="${REGION}" \
  --service-account="${SA_EMAIL}" \
  --memory=4Gi \
  --cpu=2 \
  --timeout=3600 \
  --min-instances=0 \
  --max-instances=1 \
  --no-cpu-throttling \
  --set-env-vars="GCS_BUCKET=${BUCKET},GCS_SIGNING_SA_EMAIL=${SA_EMAIL},FIRESTORE_COLLECTION=${FIRESTORE_COLLECTION}" \
  --set-secrets="${SECRETS_ARG}" \
  --allow-unauthenticated

URL="$(gcloud run services describe "${SERVICE_NAME}" --region="${REGION}" --format='value(status.url)')"
echo ""
echo "=========================================================="
echo " AIDA-X Cloud Studio is LIVE:"
echo "   URL:    ${URL}"
echo "   Health: ${URL}/api/health"
echo ""
echo " Recommended next step: set a \$5 / \$10 Billing Budget Alert:"
echo "   https://console.cloud.google.com/billing/budgets?project=${PROJECT_ID}"
echo "=========================================================="
