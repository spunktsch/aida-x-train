<#
.SYNOPSIS
  Turnkey Google Cloud Run deployment for AIDA-X Cloud Studio (Windows PowerShell).
.EXAMPLE
  $env:EI_STUDIO_API_KEY = "ei_..."
  .\cloud\deploy.ps1 -ProjectId "my-aidax-studio" -Region "europe-west3"
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectId,

    [string]$Region = "europe-west3",
    [string]$ServiceName = "aida-x-studio",
    [string]$Bucket = "",
    [string]$SaName = "aidax-studio-runner",
    [string]$SecretName = "ei-studio-api-key",
    [string]$FirestoreCollection = "aidax_jobs"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    throw "gcloud CLI not found. Install Google Cloud SDK or run 'bash cloud/deploy.sh' inside Google Cloud Shell."
}
if (-not $env:EI_STUDIO_API_KEY) {
    throw "Set `$env:EI_STUDIO_API_KEY = 'ei_...' before running this script."
}

if (-not $Bucket) { $Bucket = "$ProjectId-aidax-captures" }
$SaEmail = "$SaName@$ProjectId.iam.gserviceaccount.com"

Write-Host "==> Project: $ProjectId | Region: $Region | Service: $ServiceName"
gcloud config set project $ProjectId | Out-Null

Write-Host "==> 1/7 Enabling Google Cloud APIs..."
gcloud services enable `
    run.googleapis.com `
    cloudbuild.googleapis.com `
    artifactregistry.googleapis.com `
    storage.googleapis.com `
    firestore.googleapis.com `
    secretmanager.googleapis.com `
    iamcredentials.googleapis.com

Write-Host "==> 2/7 Creating GCS bucket with 24h/14d lifecycle + CORS..."
gcloud storage buckets describe "gs://$Bucket" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    gcloud storage buckets create "gs://$Bucket" --location=$Region --uniform-bucket-level-access
}
gcloud storage buckets update "gs://$Bucket" `
    --lifecycle-file=cloud/gcs-lifecycle.json `
    --cors-file=cloud/gcs-cors.json

Write-Host "==> 3/7 Ensuring Firestore (Native Mode) database..."
gcloud firestore databases describe --database="(default)" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    gcloud firestore databases create --location=$Region --type=firestore-native
}

Write-Host "==> 4/7 Creating least-privilege Cloud Run service account..."
gcloud iam service-accounts describe $SaEmail 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    gcloud iam service-accounts create $SaName --display-name="AIDA-X Cloud Studio Runner"
}

$roles = @(
    "roles/storage.objectAdmin",
    "roles/datastore.user",
    "roles/secretmanager.secretAccessor",
    "roles/iam.serviceAccountTokenCreator"
)
foreach ($role in $roles) {
    gcloud projects add-iam-policy-binding $ProjectId `
        --member="serviceAccount:$SaEmail" `
        --role=$role `
        --condition=None | Out-Null
}

Write-Host "==> 5/7 Storing EI_STUDIO_API_KEY in Secret Manager..."
$tmpSecret = New-TemporaryFile
try {
    [System.IO.File]::WriteAllText($tmpSecret.FullName, $env:EI_STUDIO_API_KEY)
    gcloud secrets describe $SecretName 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        gcloud secrets create $SecretName --data-file=$tmpSecret.FullName
    } else {
        gcloud secrets versions add $SecretName --data-file=$tmpSecret.FullName
    }
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $tmpSecret.FullName
}

Write-Host "==> 6/7 Building unified multi-stage image via Cloud Build..."
$Image = "gcr.io/$ProjectId/$ServiceName:latest"
gcloud builds submit --tag $Image --file cloud/Dockerfile .

Write-Host "==> 7/7 Deploying Cloud Run service..."
gcloud run deploy $ServiceName `
    --image=$Image `
    --region=$Region `
    --service-account=$SaEmail `
    --memory=2Gi `
    --cpu=1 `
    --timeout=3600 `
    --min-instances=0 `
    --max-instances=1 `
    --no-cpu-throttling `
    --set-env-vars="GCS_BUCKET=$Bucket,GCS_SIGNING_SA_EMAIL=$SaEmail,FIRESTORE_COLLECTION=$FirestoreCollection" `
    --set-secrets="EI_STUDIO_API_KEY=${SecretName}:latest" `
    --allow-unauthenticated

$Url = gcloud run services describe $ServiceName --region=$Region --format="value(status.url)"
Write-Host ""
Write-Host "=========================================================="
Write-Host " AIDA-X Cloud Studio is LIVE:"
Write-Host "   URL:    $Url"
Write-Host "   Health: $Url/api/health"
Write-Host "   Budget: https://console.cloud.google.com/billing/budgets?project=$ProjectId"
Write-Host "=========================================================="
