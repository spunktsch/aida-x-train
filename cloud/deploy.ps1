<#
.SYNOPSIS
  Turnkey Google Cloud Run deployment for AIDA-X Cloud Studio (Windows PowerShell).
.EXAMPLE
  $env:EI_STUDIO_API_KEY = "ei_..."
  .\cloud\deploy.ps1 -ProjectId "your-gcp-project" -Region "europe-west3"
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectId,

    [string]$Region = "europe-west3",
    [string]$ServiceName = "aida-x-studio",
    [string]$Bucket = "",
    [string]$SaName = "aidax-studio-runner",
    [string]$SecretName = "ei-studio-api-key",
    [string]$PasswordSecretName = "studio-access-password",
    [string]$FirestoreCollection = "aidax_jobs"
)

$ErrorActionPreference = "Stop"

# Ensure user-installed gcloud SDK is in PATH
$sdkBin = Join-Path $env:LOCALAPPDATA "Google\Cloud SDK\google-cloud-sdk\bin"
if ((Test-Path $sdkBin) -and ($env:PATH -notlike "*$sdkBin*")) {
    $env:PATH = "$sdkBin;$env:PATH"
}

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    throw "gcloud CLI not found. Install Google Cloud SDK or run 'bash cloud/deploy.sh' inside Google Cloud Shell."
}
if (-not $env:EI_STUDIO_API_KEY) {
    throw "Set `$env:EI_STUDIO_API_KEY = 'ei_...' before running this script."
}

function Invoke-GcloudCheck {
    param([string[]]$GcloudArgs)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & gcloud @GcloudArgs 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $prev
    }
}

if (-not $Bucket) { $Bucket = "$ProjectId-aidax-captures" }
$SaEmail = "$SaName@$ProjectId.iam.gserviceaccount.com"
$ArRepo = $ServiceName
$Image = "$Region-docker.pkg.dev/$ProjectId/$ArRepo/${ServiceName}:latest"

Write-Host "==> Project: $ProjectId | Region: $Region | Service: $ServiceName"
gcloud config set project $ProjectId | Out-Null

Write-Host "==> 1/8 Enabling Google Cloud APIs..."
gcloud services enable `
    run.googleapis.com `
    cloudbuild.googleapis.com `
    artifactregistry.googleapis.com `
    storage.googleapis.com `
    firestore.googleapis.com `
    secretmanager.googleapis.com `
    iamcredentials.googleapis.com

Write-Host "==> 2/8 Ensuring Artifact Registry Docker repository..."
if (-not (Invoke-GcloudCheck @("artifacts", "repositories", "describe", $ArRepo, "--location=$Region"))) {
    gcloud artifacts repositories create $ArRepo `
        --repository-format=docker `
        --location=$Region `
        --description="AIDA-X Cloud Studio container images"
}

Write-Host "==> 3/8 Creating GCS bucket with 24h/14d lifecycle + CORS..."
if (-not (Invoke-GcloudCheck @("storage", "buckets", "describe", "gs://$Bucket"))) {
    gcloud storage buckets create "gs://$Bucket" --location=$Region --uniform-bucket-level-access
}
gcloud storage buckets update "gs://$Bucket" `
    --lifecycle-file=cloud/gcs-lifecycle.json `
    --cors-file=cloud/gcs-cors.json

Write-Host "==> 4/8 Ensuring Firestore (Native Mode) database..."
if (-not (Invoke-GcloudCheck @("firestore", "databases", "describe", "--database=(default)"))) {
    gcloud firestore databases create --location=$Region --type=firestore-native
}

Write-Host "==> 5/8 Creating least-privilege Cloud Run service account..."
if (-not (Invoke-GcloudCheck @("iam", "service-accounts", "describe", $SaEmail))) {
    gcloud iam service-accounts create $SaName --display-name="AIDA-X Cloud Studio Runner"
    Start-Sleep -Seconds 5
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

Write-Host "==> 6/8 Storing EI_STUDIO_API_KEY in Secret Manager..."
$tmpSecret = New-TemporaryFile
try {
    $secretPath = $tmpSecret.FullName
    [System.IO.File]::WriteAllText($secretPath, $env:EI_STUDIO_API_KEY)
    if (-not (Invoke-GcloudCheck @("secrets", "describe", $SecretName))) {
        gcloud secrets create $SecretName --data-file=$secretPath
    } else {
        gcloud secrets versions add $SecretName --data-file=$secretPath
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to store secret $SecretName" }
    $secretsArg = "EI_STUDIO_API_KEY=${SecretName}:latest"
    if ($env:STUDIO_ACCESS_PASSWORD) {
        $tmpPw = New-TemporaryFile
        try {
            $pwPath = $tmpPw.FullName
            [System.IO.File]::WriteAllText($pwPath, $env:STUDIO_ACCESS_PASSWORD)
            if (-not (Invoke-GcloudCheck @("secrets", "describe", $PasswordSecretName))) {
                gcloud secrets create $PasswordSecretName --data-file=$pwPath
            } else {
                gcloud secrets versions add $PasswordSecretName --data-file=$pwPath
            }
            if ($LASTEXITCODE -ne 0) { throw "Failed to store secret $PasswordSecretName" }
        } finally {
            Remove-Item -Force -ErrorAction SilentlyContinue $tmpPw.FullName
        }
        $secretsArg = "$secretsArg,STUDIO_ACCESS_PASSWORD=${PasswordSecretName}:latest"
    } elseif (Invoke-GcloudCheck @("secrets", "describe", $PasswordSecretName)) {
        $secretsArg = "$secretsArg,STUDIO_ACCESS_PASSWORD=${PasswordSecretName}:latest"
    }
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $tmpSecret.FullName
}

Write-Host "==> 7/8 Building unified multi-stage image via Cloud Build..."
gcloud builds submit --config=cloud/cloudbuild.yaml --substitutions="_IMAGE=$Image" .
if ($LASTEXITCODE -ne 0) { throw "Cloud Build failed" }

Write-Host "==> 8/8 Deploying Cloud Run service..."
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
    --set-secrets=$secretsArg `
    --allow-unauthenticated
if ($LASTEXITCODE -ne 0) { throw "Cloud Run deploy failed" }

$Url = gcloud run services describe $ServiceName --region=$Region --format="value(status.url)"
Write-Host ""
Write-Host "=========================================================="
Write-Host " AIDA-X Cloud Studio is LIVE:"
Write-Host "   URL:    $Url"
Write-Host "   Health: $Url/api/health"
Write-Host "   Budget: https://console.cloud.google.com/billing/budgets?project=$ProjectId"
Write-Host "=========================================================="
