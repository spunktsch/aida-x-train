export type StepId = "capture" | "configure" | "monitor" | "review";

export type CpuTierId = "light" | "standard" | "high" | "desktop";
export type InstrumentId = "guitar" | "bass";
export type GearType = "Amp Head" | "Full Rig" | "Preamp" | "Stompbox Pedal";

export interface CpuTierPreset {
  id: CpuTierId;
  label: string;
  arch: string;
  hiddenSize: number;
  targetUse: string;
  etaMinutes: number;
  epochs: number;
  recommended?: boolean;
}

export interface CaptureFileRecord {
  id: string;
  name: string;
  role: "input" | "target" | "csv";
  sizeBytes: number;
  sampleRate: number | null;
  channels: number | null;
  bitDepth: number | null;
  durationSec: number | null;
  peakDbfs: number | null;
  paramValue?: number | null;
  status: "ok" | "warning" | "error";
  statusNote: string;
  uploadPct: number;
}

export interface SpectralBand {
  name: string;
  range: string;
  targetPct: number;
  errorPct: number;
  snrDb: number;
}

export interface EpochPoint {
  epoch: number;
  train: number;
  val: number;
  lr: number;
}

export interface PhaseReceipt {
  id: "prepare" | "upload" | "features" | "train" | "export";
  label: string;
  detail: string;
  status: "pending" | "active" | "done" | "void";
  durationLabel?: string;
}

export interface JobSummary {
  jobId: string;
  title: string;
  mode: "snapshot" | "parametric";
  arch: string;
  status: "completed" | "running" | "cancelled";
  createdAt: string;
  testEsr?: number;
  testSnrDb?: number;
  canonicalFilename?: string;
  isDemo?: boolean;
}

export const CPU_TIERS: CpuTierPreset[] = [
  {
    id: "light",
    label: "Light",
    arch: "LSTM-12",
    hiddenSize: 12,
    targetUse: "Hardware pedals",
    etaMinutes: 12,
    epochs: 200,
  },
  {
    id: "standard",
    label: "Standard",
    arch: "LSTM-16",
    hiddenSize: 16,
    targetUse: "Live & DAW",
    etaMinutes: 18,
    epochs: 250,
  },
  {
    id: "high",
    label: "High",
    arch: "LSTM-20",
    hiddenSize: 20,
    targetUse: "Studio quality",
    etaMinutes: 25,
    epochs: 250,
    recommended: true,
  },
  {
    id: "desktop",
    label: "Ultra",
    arch: "LSTM-40",
    hiddenSize: 40,
    targetUse: "Maximum detail",
    etaMinutes: 35,
    epochs: 350,
  },
];

// Grounded directly in runs/ei_vox_ac30_normal_lstm20/artifacts/metrics.json & unseen test eval
export const VOX_AC30_REAL_DEMO = {
  jobId: "demo-vox-ac30-normal-lstm20",
  title: "Vox AC30 · Normal (Full Rig)",
  gearMake: "Vox",
  gearModel: "AC30",
  channel: "Normal",
  gearType: "Full Rig" as GearType,
  arch: "LSTM-20",
  tier: "High",
  samplerate: 48000,
  testSeconds: 143.86,
  testEsr: 0.014766,
  testSnrDb: 18.31,
  testMae: 0.003697,
  passbandSnrDb: 18.09,
  dcError: 6.92e-12,
  bestEpoch: 225,
  totalEpochs: 250,
  license: "CC BY-NC 4.0",
  canonicalFilename: "vox_ac30_normal_high_snapshot_full_rig_AIDADSP.aidax",
  modelUrl: "/demo/vox_ac30_normal_high_snapshot_full_rig_AIDADSP.aidax",
  targetWavUrl: "/demo/vox_ac30_target.wav",
  modelWavUrl: "/demo/vox_ac30_model.wav",
  spectralPlotUrl: "/demo/vox_ac30_spectral_snr.png",
  bands: [
    { name: "Sub-bass", range: "< 80 Hz", targetPct: 0.3, errorPct: 9.9, snrDb: 2.13 },
    { name: "Bass fundamental", range: "80 – 250 Hz", targetPct: 7.2, errorPct: 6.7, snrDb: 17.74 },
    { name: "Body & Lower Mid", range: "250 Hz – 1 kHz", targetPct: 41.9, errorPct: 20.5, snrDb: 20.57 },
    { name: "Presence & Bite", range: "1 – 5 kHz", targetPct: 50.0, errorPct: 58.9, snrDb: 16.74 },
    { name: "Cabinet Rolloff", range: "> 5 kHz", targetPct: 0.6, errorPct: 4.0, snrDb: 8.92 },
  ] as SpectralBand[],
  phaseDurations: {
    prepare: "21 s",
    upload: "4m 56s",
    features: "2m 46s",
    train: "24m 31s",
    export: "12 s",
  },
};

// Real logged milestones from EI Job 58034581 (Vox AC30 Normal LSTM-20)
export const VOX_AC30_HISTORY: EpochPoint[] = [
  { epoch: 1, train: 2.115, val: 0.1723, lr: 0.0025 },
  { epoch: 3, train: 0.457, val: 0.0629, lr: 0.0025 },
  { epoch: 8, train: 0.429, val: 0.0268, lr: 0.0025 },
  { epoch: 22, train: 0.314, val: 0.0246, lr: 0.0025 },
  { epoch: 32, train: 0.183, val: 0.0232, lr: 0.0025 },
  { epoch: 49, train: 0.088, val: 0.0220, lr: 0.0025 },
  { epoch: 72, train: 0.056, val: 0.0196, lr: 0.00125 },
  { epoch: 98, train: 0.039, val: 0.0181, lr: 0.00125 },
  { epoch: 125, train: 0.029, val: 0.0169, lr: 0.00125 },
  { epoch: 155, train: 0.021, val: 0.0158, lr: 0.000625 },
  { epoch: 185, train: 0.018, val: 0.0151, lr: 0.000625 },
  { epoch: 210, train: 0.015, val: 0.0147, lr: 0.000625 },
  { epoch: 225, train: 0.016, val: 0.0144, lr: 0.000625 },
  { epoch: 246, train: 0.015, val: 0.0146, lr: 0.000313 },
  { epoch: 250, train: 0.0136, val: 0.0145, lr: 0.000313 },
];

export const INITIAL_JOB_HISTORY: JobSummary[] = [
  {
    jobId: VOX_AC30_REAL_DEMO.jobId,
    title: "Vox AC30 · Normal (Full Rig)",
    mode: "snapshot",
    arch: "LSTM-20",
    status: "completed",
    createdAt: "Demo capture (real EI run)",
    testEsr: VOX_AC30_REAL_DEMO.testEsr,
    testSnrDb: VOX_AC30_REAL_DEMO.testSnrDb,
    canonicalFilename: VOX_AC30_REAL_DEMO.canonicalFilename,
    isDemo: true,
  },
  {
    jobId: "ref-slx-deerink-lstm48",
    title: "Marshall JCM900 SL-X (5-Gain Parametric)",
    mode: "parametric",
    arch: "LSTM-48",
    status: "completed",
    createdAt: "Reference benchmark",
    testEsr: 0.013571,
    testSnrDb: 18.67,
    canonicalFilename: "marshall_jcm900sl-x_deer-ink-studios_desktop_parametric_amp_head_AIDADSP.aidax",
    isDemo: true,
  },
];

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatDuration(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "—";
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return `${mins}m ${secs.toString().padStart(2, "0")}s`;
}

export function detectRoleFromFilename(name: string): "input" | "target" | "csv" {
  const lower = name.toLowerCase();
  if (lower.endsWith(".csv")) return "csv";
  const stem = lower.replace(/\.[^.]+$/, "");
  if (
    stem === "input" ||
    stem.startsWith("input_") ||
    stem.startsWith("input-") ||
    stem.endsWith("_input") ||
    stem.endsWith("-input")
  ) {
    return "input";
  }
  return "target";
}

export function extractNumericGainHint(filename: string): number | null {
  const upper = filename.toUpperCase();
  const explicit = upper.match(/(?:^|[-_])GAIN[-_]?([-+]?[0-9]+(?:\.[0-9]+)?)(?:[-_.]|$)/);
  if (explicit) return parseFloat(explicit[1]);
  const stem = filename.toLowerCase().replace(/\.[^.]+$/, "");
  const gOnly = stem.match(/^g([-+]?[0-9]+(?:\.[0-9]+)?)$/);
  if (gOnly) return parseFloat(gOnly[1]);
  const suffix = stem.match(/[-_]([-+]?[0-9]+(?:\.[0-9]+)?)$/);
  if (suffix) return parseFloat(suffix[1]);
  return null;
}

/**
 * Inspects a dropped WAV file header and samples peak amplitude directly in the browser
 * so clipping, unsupported sample rates, or stereo tracks are flagged before GCS upload.
 */
export async function analyzeDroppedFile(file: File): Promise<CaptureFileRecord> {
  const role = detectRoleFromFilename(file.name);
  const id = `${file.name}-${file.size}-${file.lastModified}`;

  if (role === "csv") {
    const text = await file.slice(0, 8192).text();
    const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    const regionCount = Math.max(0, lines.length - 1);
    return {
      id,
      name: file.name,
      role: "csv",
      sizeBytes: file.size,
      sampleRate: null,
      channels: null,
      bitDepth: null,
      durationSec: null,
      peakDbfs: null,
      status: regionCount > 0 ? "ok" : "warning",
      statusNote: regionCount > 0 ? `${regionCount} regions parsed` : "Empty CSV — auto 80/10/10 fallback",
      uploadPct: 100,
    };
  }

  // Read up to 2 MB slice for RIFF/WAV header + fast peak sample scan
  const probeSize = Math.min(file.size, 2 * 1024 * 1024);
  const buf = await file.slice(0, probeSize).arrayBuffer();
  const view = new DataView(buf);

  if (buf.byteLength < 44) {
    return {
      id,
      name: file.name,
      role,
      sizeBytes: file.size,
      sampleRate: null,
      channels: null,
      bitDepth: null,
      durationSec: null,
      peakDbfs: null,
      status: "error",
      statusNote: "File too small to be a valid WAV recording",
      uploadPct: 0,
    };
  }

  const riff = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  const wave = String.fromCharCode(view.getUint8(8), view.getUint8(9), view.getUint8(10), view.getUint8(11));
  if (riff !== "RIFF" || wave !== "WAVE") {
    return {
      id,
      name: file.name,
      role,
      sizeBytes: file.size,
      sampleRate: null,
      channels: null,
      bitDepth: null,
      durationSec: null,
      peakDbfs: null,
      status: "error",
      statusNote: "Not an uncompressed RIFF/WAVE file",
      uploadPct: 0,
    };
  }

  let offset = 12;
  let audioFormat = 1;
  let channels = 1;
  let sampleRate = 48000;
  let bitDepth = 24;
  let dataOffset = 44;
  let dataBytes = file.size - 44;

  while (offset + 8 <= buf.byteLength) {
    const chunkId = String.fromCharCode(
      view.getUint8(offset),
      view.getUint8(offset + 1),
      view.getUint8(offset + 2),
      view.getUint8(offset + 3)
    );
    const chunkSize = view.getUint32(offset + 4, true);
    if (chunkId === "fmt " && offset + 24 <= buf.byteLength) {
      audioFormat = view.getUint16(offset + 8, true);
      channels = view.getUint16(offset + 10, true);
      sampleRate = view.getUint32(offset + 12, true);
      bitDepth = view.getUint16(offset + 22, true);
    } else if (chunkId === "data") {
      dataOffset = offset + 8;
      dataBytes = chunkSize;
      break;
    }
    offset += 8 + chunkSize + (chunkSize % 2);
  }

  const bytesPerSample = Math.max(1, bitDepth / 8);
  const totalFrames = dataBytes / (channels * bytesPerSample);
  const durationSec = sampleRate > 0 ? totalFrames / sampleRate : null;

  // Compute peak dBFS on probed audio bytes
  let peak = 0;
  const scanEnd = Math.min(buf.byteLength, dataOffset + 512 * 1024);
  if (audioFormat === 3 && bitDepth === 32) {
    for (let i = dataOffset; i + 4 <= scanEnd; i += 4) {
      const s = Math.abs(view.getFloat32(i, true));
      if (s > peak) peak = s;
    }
  } else if (audioFormat === 1 && bitDepth === 16) {
    for (let i = dataOffset; i + 2 <= scanEnd; i += 2) {
      const s = Math.abs(view.getInt16(i, true)) / 32768;
      if (s > peak) peak = s;
    }
  } else if (audioFormat === 1 && bitDepth === 24) {
    for (let i = dataOffset; i + 3 <= scanEnd; i += 3) {
      const b0 = view.getUint8(i);
      const b1 = view.getUint8(i + 1);
      const b2 = view.getInt8(i + 2);
      const val = (b2 << 16) | (b1 << 8) | b0;
      const s = Math.abs(val) / 8388608;
      if (s > peak) peak = s;
    }
  }

  const peakDbfs = peak > 1e-6 ? 20 * Math.log10(peak) : -96.0;
  let status: "ok" | "warning" | "error" = "ok";
  let statusNote = "Clean headroom · ready";

  if (file.size > 500 * 1024 * 1024) {
    status = "error";
    statusNote = "Exceeds 500 MB signed-upload limit";
  } else if (peakDbfs >= -0.1) {
    status = "warning";
    statusNote = "Clipping detected (≥ -0.1 dBFS) — verify recording";
  } else if (channels > 1) {
    status = "warning";
    statusNote = `${channels}ch audio — will mix/extract left channel`;
  } else if (sampleRate !== 48000 && sampleRate !== 44100) {
    status = "warning";
    statusNote = `${sampleRate} Hz — will resample to 48 kHz`;
  }

  return {
    id,
    name: file.name,
    role,
    sizeBytes: file.size,
    sampleRate,
    channels,
    bitDepth,
    durationSec,
    peakDbfs: Number(peakDbfs.toFixed(1)),
    paramValue: role === "target" ? extractNumericGainHint(file.name) : null,
    status,
    statusNote,
    uploadPct: 100,
  };
}

export function esrGrade(esr: number): { label: string; tone: "pass" | "warn" | "err" } {
  if (esr < 0.02) return { label: "Studio Grade", tone: "pass" };
  if (esr < 0.05) return { label: "Usable", tone: "warn" };
  return { label: "Check Alignment / Gain", tone: "err" };
}
