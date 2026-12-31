export interface ApiHealth {
  status: string;
  auth_required?: boolean;
  authenticated?: boolean;
  gpu_ready: boolean;
  shared_gpu_mode: boolean;
  dry_run: boolean;
  storage_mode: "local" | "gcs";
  store_mode?: "sqlite" | "firestore";
  queue: { running: number; queued: number };
}

export interface ApiUploadTarget {
  method: string;
  url: string;
  filename: string;
  content_type: string;
}

export interface ApiJobBand {
  name: string;
  range: string;
  targetPct: number;
  errorPct: number;
  snrDb: number;
}

export interface ApiJobResult {
  esr: number | null;
  snr_db: number | null;
  passband_snr_db: number | null;
  dc: number | null;
  arch: string;
  quality: string;
  modeltype: string;
  license: string;
  canonical_filename: string;
  bands: ApiJobBand[];
  urls: Record<string, string>;
}

export interface ApiJob {
  job_id: string;
  title?: string;
  status: "draft" | "queued" | "running" | "completed" | "cancelled" | "failed";
  phase: string;
  created_at: string;
  updated_at: string;
  queue_position: number | null;
  files: string[];
  config: Record<string, unknown>;
  progress: {
    percent: number;
    upload_percent?: number | null;
    current_epoch: number;
    total_epochs: number;
    best_val_esr: number | null;
    best_val_snr_db: number | null;
    current_lr: number | null;
    ei_job_id: number | null;
    phase_durations: Record<string, string>;
  };
  history: Array<{ epoch: number; train: number | null; val: number | null; lr: number }>;
  logs: string[];
  result: ApiJobResult | null;
  error: string | null;
}

export function getApiBase(): string {
  const envBase = process.env.NEXT_PUBLIC_API_BASE?.trim();
  if (envBase) return envBase.replace(/\/$/, "");
  if (typeof window !== "undefined") {
    const { hostname, port } = window.location;
    if ((hostname === "localhost" || hostname === "127.0.0.1") && (port === "3000" || port === "3100")) {
      return `http://${hostname}:8000`;
    }
  }
  return "";
}

export function resolveApiUrl(pathOrUrl: string): string {
  if (/^https?:\/\//i.test(pathOrUrl)) return pathOrUrl;
  const base = getApiBase();
  return `${base}${pathOrUrl.startsWith("/") ? pathOrUrl : `/${pathOrUrl}`}`;
}

export async function fetchHealth(): Promise<ApiHealth | null> {
  try {
    const res = await fetch(resolveApiUrl("/api/health"), {
      cache: "no-store",
      credentials: "include",
    });
    if (!res.ok) return null;
    return (await res.json()) as ApiHealth;
  } catch {
    return null;
  }
}

export async function loginStudio(password: string): Promise<void> {
  const res = await fetch(resolveApiUrl("/api/auth/login"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "include",
    body: JSON.stringify({ password }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || "Incorrect access password.");
  }
}

export async function logoutStudio(): Promise<void> {
  await fetch(resolveApiUrl("/api/auth/logout"), {
    method: "POST",
    credentials: "include",
  }).catch(() => {});
}

export async function fetchJobs(): Promise<ApiJob[]> {
  try {
    const res = await fetch(resolveApiUrl("/api/jobs?limit=25"), {
      cache: "no-store",
      credentials: "include",
    });
    if (!res.ok) return [];
    const data = (await res.json()) as { jobs?: ApiJob[] };
    return data.jobs ?? [];
  } catch {
    return [];
  }
}

export async function createJob(files: File[]): Promise<{ job: ApiJob; uploads: ApiUploadTarget[] }> {
  const res = await fetch(resolveApiUrl("/api/jobs"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "include",
    body: JSON.stringify({
      files: files.map((f) => ({
        name: f.name,
        size_bytes: Math.max(1, f.size),
        content_type: f.name.toLowerCase().endsWith(".csv") ? "text/csv" : "audio/wav",
      })),
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `Failed to create job (${res.status})`);
  }
  return (await res.json()) as { job: ApiJob; uploads: ApiUploadTarget[] };
}

export function uploadFileWithProgress(
  target: ApiUploadTarget,
  file: File,
  onProgress: (pct: number) => void
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const isExternalSignedUrl = /^https?:\/\//i.test(target.url);
    xhr.open(target.method || "PUT", resolveApiUrl(target.url));
    // Never send session cookies to external GCS V4 Signed URLs (CORS wildcard forbids credentials).
    xhr.withCredentials = !isExternalSignedUrl;
    xhr.setRequestHeader("Content-Type", target.content_type || "application/octet-stream");
    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && evt.total > 0) {
        onProgress(Math.min(100, Math.round((evt.loaded / evt.total) * 100)));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(100);
        resolve();
      } else {
        reject(new Error(`Upload failed for ${file.name} (HTTP ${xhr.status})`));
      }
    };
    xhr.onerror = () => reject(new Error(`Network error uploading ${file.name}`));
    xhr.send(file);
  });
}

export async function startJob(
  jobId: string,
  config: {
    quality: string;
    instrument: string;
    gear_name: string;
    channel: string;
    gear_type: string;
    license: string;
    align: string;
    epochs: number;
    author: string;
  }
): Promise<ApiJob> {
  const res = await fetch(resolveApiUrl(`/api/jobs/${jobId}/start`), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "include",
    body: JSON.stringify(config),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `Failed to start job (${res.status})`);
  }
  return (await res.json()) as ApiJob;
}

export async function fetchJob(jobId: string): Promise<ApiJob | null> {
  try {
    const res = await fetch(resolveApiUrl(`/api/jobs/${jobId}`), {
      cache: "no-store",
      credentials: "include",
    });
    if (!res.ok) return null;
    return (await res.json()) as ApiJob;
  } catch {
    return null;
  }
}

export async function cancelJob(jobId: string): Promise<ApiJob | null> {
  const res = await fetch(resolveApiUrl(`/api/jobs/${jobId}/cancel`), {
    method: "POST",
    credentials: "include",
  });
  if (!res.ok) return null;
  return (await res.json()) as ApiJob;
}
