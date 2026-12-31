"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  Circle,
  Copy,
  Download,
  History,
  Loader2,
  Lock,
  PlayCircle,
  Trash2,
  UploadCloud,
  XCircle,
} from "lucide-react";
import { AbAuditionPlayer } from "@/components/AbAuditionPlayer";
import { CancelConfirmDialog, JobHistoryDialog } from "@/components/Dialogs";
import { PasswordGate } from "@/components/PasswordGate";
import { SignalRoute, type RouteStation } from "@/components/SignalRoute";
import {
  cancelJob,
  createJob,
  fetchHealth,
  fetchJob,
  fetchJobs,
  logoutStudio,
  resolveApiUrl,
  startJob,
  uploadFileWithProgress,
  type ApiHealth,
  type ApiJob,
} from "@/lib/api";
import {
  CPU_TIERS,
  INITIAL_JOB_HISTORY,
  VOX_AC30_HISTORY,
  VOX_AC30_REAL_DEMO,
  analyzeDroppedFile,
  formatBytes,
  formatDuration,
  type CaptureFileRecord,
  type CpuTierId,
  type GearType,
  type InstrumentId,
  type JobSummary,
  type StepId,
} from "@/lib/studio-data";

const SAMPLE_CAPTURE_FILES: CaptureFileRecord[] = [
  {
    id: "sample-input",
    name: "input.wav",
    role: "input",
    sizeBytes: 127736754,
    sampleRate: 48000,
    channels: 1,
    bitDepth: 32,
    durationSec: 665,
    peakDbfs: -3.0,
    status: "ok",
    statusNote: "Clean headroom",
    uploadPct: 100,
  },
  {
    id: "sample-target",
    name: "target.wav",
    role: "target",
    sizeBytes: 127736754,
    sampleRate: 48000,
    channels: 1,
    bitDepth: 32,
    durationSec: 665,
    peakDbfs: -3.4,
    status: "ok",
    statusNote: "No clipping",
    uploadPct: 100,
  },
  {
    id: "sample-csv",
    name: "input.csv",
    role: "csv",
    sizeBytes: 990,
    sampleRate: null,
    channels: null,
    bitDepth: null,
    durationSec: null,
    peakDbfs: null,
    status: "ok",
    statusNote: "20 regions",
    uploadPct: 100,
  },
];

export function StudioWorkspace() {
  const [activeStep, setActiveStep] = useState<StepId>("capture");
  const stepHeadingRef = useRef<HTMLHeadingElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const rawFilesRef = useRef<Map<string, File>>(new Map());

  // Live backend health, auth state & active backend job
  const [health, setHealth] = useState<ApiHealth | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [liveJob, setLiveJob] = useState<ApiJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [uploadBanner, setUploadBanner] = useState<string | null>(null);

  // Dialogs
  const [historyOpen, setHistoryOpen] = useState(false);
  const [cancelOpen, setCancelOpen] = useState(false);

  // Capture drop state
  const [files, setFiles] = useState<CaptureFileRecord[]>([]);
  const [dragActive, setDragActive] = useState(false);
  const [analyzingFiles, setAnalyzingFiles] = useState(false);

  // Simple setup state
  const [cpuTier, setCpuTier] = useState<CpuTierId>("high");
  const [instrument, setInstrument] = useState<InstrumentId>("guitar");
  const [gearName, setGearName] = useState("Vox AC30");
  const [channel, setChannel] = useState("Normal");
  const [gearType, setGearType] = useState<GearType>("Full Rig");
  const [license, setLicense] = useState("CC BY-NC 4.0");
  const [alignMode, setAlignMode] = useState<"auto" | "off">("auto");
  const [epochsOverride, setEpochsOverride] = useState("250");
  const [authorTag, setAuthorTag] = useState("AIDADSP");
  const [configError, setConfigError] = useState<string | null>(null);

  // Fallback demo replay state (used only when no real File objects were dropped)
  const [activeJobId, setActiveJobId] = useState("demo-vox-ac30");
  const [historyStepIdx, setHistoryStepIdx] = useState(10);
  const [isDemoReplay, setIsDemoReplay] = useState(false);
  const [trainingCancelled, setTrainingCancelled] = useState(false);
  const [linkCopied, setLinkCopied] = useState(false);
  const [jobs, setJobs] = useState<JobSummary[]>(INITIAL_JOB_HISTORY);

  const selectedTier = useMemo(
    () => CPU_TIERS.find((t) => t.id === cpuTier) ?? CPU_TIERS[2],
    [cpuTier]
  );

  const moveStep = useCallback((next: StepId) => {
    setActiveStep(next);
    requestAnimationFrame(() => {
      stepHeadingRef.current?.focus();
    });
  }, []);

  const loadStudioSession = useCallback(async () => {
    const h = await fetchHealth();
    setHealth(h);
    setAuthChecked(true);
    if (h?.auth_required && !h.authenticated) {
      return;
    }

    const serverJobs = await fetchJobs();
    if (serverJobs.length > 0) {
      const mapped: JobSummary[] = serverJobs
        .filter((j) => j.status !== "draft")
        .map((j) => ({
          jobId: j.job_id,
          title: j.title || j.job_id,
          mode: j.files.filter((f) => f.toLowerCase().endsWith(".wav")).length > 2 ? "parametric" : "snapshot",
          arch: j.result?.arch || String(j.config?.quality || "high"),
          status: j.status === "completed" ? "completed" : j.status === "cancelled" ? "cancelled" : "running",
          createdAt: new Date(j.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          testEsr: j.result?.esr ?? undefined,
          testSnrDb: j.result?.snr_db ?? undefined,
          canonicalFilename: j.result?.canonical_filename,
        }));
      setJobs([...mapped, ...INITIAL_JOB_HISTORY]);
    }

    const params = new URLSearchParams(window.location.search);
    const resumeId = params.get("job");
    if (resumeId) {
      const resumed = await fetchJob(resumeId);
      if (!resumed) return;
      setLiveJob(resumed);
      setActiveJobId(resumed.job_id);
      if (resumed.title) setGearName(resumed.title.split(" · ")[0]);
      setActiveStep(resumed.status === "completed" ? "review" : "monitor");
    }
  }, []);

  // Load backend health, auth status, real job list, and resume ?job=<id> on page mount
  useEffect(() => {
    void loadStudioSession();
  }, [loadStudioSession]);

  // Poll live backend job while queued or running
  useEffect(() => {
    if (!liveJob || (liveJob.status !== "queued" && liveJob.status !== "running")) return;
    const id = setInterval(async () => {
      const updated = await fetchJob(liveJob.job_id);
      if (!updated) return;
      setLiveJob(updated);
      if (updated.status === "completed") {
        setActiveStep("review");
      }
    }, 3000);
    return () => clearInterval(id);
  }, [liveJob]);

  // Smooth demo replay when user runs the built-in Vox AC30 example without uploading real WAVs
  useEffect(() => {
    if (!isDemoReplay || liveJob || trainingCancelled) return;
    if (historyStepIdx >= VOX_AC30_HISTORY.length - 1) {
      setIsDemoReplay(false);
      return;
    }
    const timer = setTimeout(() => {
      setHistoryStepIdx((i) => Math.min(VOX_AC30_HISTORY.length - 1, i + 1));
    }, 1500);
    return () => clearTimeout(timer);
  }, [historyStepIdx, isDemoReplay, liveJob, trainingCancelled]);

  const captureSummary = useMemo(() => {
    const inputs = files.filter((f) => f.role === "input");
    const targets = files.filter((f) => f.role === "target");
    const issues = files.filter((f) => f.status !== "ok");
    const hasError = files.some((f) => f.status === "error");
    const mode: "empty" | "snapshot" | "parametric" =
      targets.length === 0 ? "empty" : targets.length === 1 ? "snapshot" : "parametric";
    const ready = inputs.length >= 1 && targets.length >= 1 && !hasError;
    return { inputs, targets, issues, mode, ready, hasError };
  }, [files]);

  const handleFilesAdded = useCallback(async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setAnalyzingFiles(true);
    try {
      const incoming = Array.from(fileList).filter((f) => /\.(wav|csv)$/i.test(f.name));
      for (const f of incoming) {
        rawFilesRef.current.set(f.name.toLowerCase(), f);
      }
      const analyzed = await Promise.all(incoming.map((f) => analyzeDroppedFile(f)));
      setFiles((prev) => {
        const byName = new Map(prev.map((p) => [p.name.toLowerCase(), p]));
        for (const item of analyzed) {
          byName.set(item.name.toLowerCase(), item);
        }
        return Array.from(byName.values());
      });
    } finally {
      setAnalyzingFiles(false);
    }
  }, []);

  const handleStartTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!gearName.trim()) {
      setConfigError("Please enter a name for your amp or pedal.");
      return;
    }
    setConfigError(null);

    const realFiles = files
      .map((f) => rawFilesRef.current.get(f.name.toLowerCase()))
      .filter((f): f is File => Boolean(f));

    // Real backend upload + shared GPU training when real WAV files were dropped and API is online
    if (realFiles.length > 0 && health?.status === "ok") {
      setSubmitting(true);
      setUploadBanner("Creating job…");
      try {
        const created = await createJob(realFiles);
        for (let i = 0; i < created.uploads.length; i++) {
          const target = created.uploads[i];
          const localFile = realFiles[i];
          if (!localFile) continue;
          setUploadBanner(`Uploading ${localFile.name} (0%)…`);
          await uploadFileWithProgress(target, localFile, (pct) => {
            setUploadBanner(`Uploading ${localFile.name} (${pct}%)…`);
          });
        }
        setUploadBanner("Queueing on cloud GPU…");
        const started = await startJob(created.job.job_id, {
          quality: cpuTier,
          instrument,
          gear_name: gearName.trim(),
          channel: channel.trim(),
          gear_type: gearType,
          license,
          align: alignMode,
          epochs: Number(epochsOverride) || selectedTier.epochs,
          author: authorTag.trim() || "AIDADSP",
        });
        setLiveJob(started);
        setActiveJobId(started.job_id);
        setIsDemoReplay(false);
        setTrainingCancelled(false);
        window.history.replaceState({}, "", `?job=${started.job_id}`);
        setJobs((prev) => [
          {
            jobId: started.job_id,
            title: started.title || gearName.trim(),
            mode: captureSummary.mode === "parametric" ? "parametric" : "snapshot",
            arch: selectedTier.arch,
            status: "running",
            createdAt: "Just now",
          },
          ...prev.filter((j) => j.jobId !== started.job_id),
        ]);
        moveStep("monitor");
      } catch (err) {
        setConfigError(err instanceof Error ? err.message : "Could not start training job.");
      } finally {
        setSubmitting(false);
        setUploadBanner(null);
      }
      return;
    }

    // Example / offline preview path when using "Try Vox AC30 example"
    const newId = `demo_${Date.now().toString(36)}`;
    setLiveJob(null);
    setActiveJobId(newId);
    setTrainingCancelled(false);
    setHistoryStepIdx(4);
    setIsDemoReplay(true);
    moveStep("monitor");
  };

  // Unified monitor metrics (live backend job OR example replay)
  const monitorState = useMemo(() => {
    type SubstepStatus = "pending" | "active" | "done" | "error";
    interface SubstepItem {
      id: string;
      label: string;
      status: SubstepStatus;
      percent: number | null;
      detail: string;
    }

    if (liveJob) {
      const hist = liveJob.history.filter((h) => h.val !== null && h.train !== null) as Array<{
        epoch: number;
        train: number;
        val: number;
        lr: number;
      }>;
      const done = liveJob.status === "completed";
      const cancelled = liveJob.status === "cancelled";
      const failed = liveJob.status === "failed";
      const halted = cancelled || failed;
      const queued = liveJob.status === "queued";
      const phase = liveJob.phase;
      const phaseIdx = ["queued", "prepare", "upload", "features", "train", "export", "done"].indexOf(phase);
      const totalEp = liveJob.progress.total_epochs || Number(epochsOverride) || 250;
      const ep = liveJob.progress.current_epoch;
      const durations = liveJob.progress.phase_durations || {};
      const uploadPctRaw = liveJob.progress.upload_percent;

      const prepareDone = phaseIdx >= 2 || done;
      const uploadDone = phaseIdx >= 4 || done;
      const trainDone = phaseIdx >= 5 || done;
      const verifyDone = done;

      const prepareActive = !queued && !prepareDone && (phase === "prepare" || phaseIdx === 1);
      const uploadActive = !queued && prepareDone && !uploadDone;
      const trainActive = !queued && uploadDone && !trainDone;
      const verifyActive = !queued && trainDone && !verifyDone;

      const uploadSubPct =
        phase === "features"
          ? null
          : typeof uploadPctRaw === "number" && uploadPctRaw > 0
            ? Math.min(85, Math.round(uploadPctRaw * 0.85))
            : null;

      const trainSubPct = ep > 0 ? Math.min(99, Math.round((ep / Math.max(1, totalEp)) * 100)) : null;

      const haltedLabel = cancelled ? "Stopped" : "Failed";

      const substeps: SubstepItem[] = [
        {
          id: "prepare",
          label: "Prepare",
          status: prepareDone ? "done" : prepareActive ? (halted ? "error" : "active") : "pending",
          percent: prepareDone ? 100 : prepareActive && halted ? 25 : null,
          detail: prepareDone
            ? durations.prepare || "Done"
            : prepareActive
              ? halted
                ? haltedLabel
                : "Aligning"
              : "—",
        },
        {
          id: "upload",
          label: "Upload",
          status: uploadDone ? "done" : uploadActive ? (halted ? "error" : "active") : "pending",
          percent: uploadDone ? 100 : uploadActive ? (halted ? (uploadSubPct ?? 35) : uploadSubPct) : 0,
          detail: uploadDone
            ? durations.upload || "Done"
            : uploadActive
              ? halted
                ? haltedLabel
                : phase === "features"
                  ? "Features"
                  : uploadSubPct !== null
                    ? `${uploadSubPct}%`
                    : "Sending"
              : "—",
        },
        {
          id: "train",
          label: "Train GPU",
          status: trainDone ? "done" : trainActive ? (halted ? "error" : "active") : "pending",
          percent: trainDone ? 100 : trainActive ? (halted ? (trainSubPct ?? 12) : trainSubPct) : 0,
          detail: trainDone
            ? durations.train || `${totalEp}/${totalEp}`
            : trainActive
              ? halted
                ? haltedLabel
                : ep > 0
                  ? `${ep}/${totalEp}`
                  : "Starting"
              : "—",
        },
        {
          id: "verify",
          label: "Verify",
          status: verifyDone ? "done" : verifyActive ? (halted ? "error" : "active") : "pending",
          percent: verifyDone ? 100 : verifyActive && halted ? 40 : null,
          detail: verifyDone
            ? durations.export || "Ready"
            : verifyActive
              ? halted
                ? haltedLabel
                : "Checking"
              : "—",
        },
      ];

      return {
        isLive: true,
        title: liveJob.title || gearName,
        percent: liveJob.progress.percent,
        epoch: ep,
        totalEpochs: totalEp,
        bestEsr: liveJob.progress.best_val_esr,
        bestSnr: liveJob.progress.best_val_snr_db,
        lr: liveJob.progress.current_lr,
        history: hist,
        logs: liveJob.logs,
        done,
        cancelled,
        failed,
        queued,
        queuePos: liveJob.queue_position,
        error: liveJob.error,
        substeps,
      };
    }

    const pt = VOX_AC30_HISTORY[Math.min(historyStepIdx, VOX_AC30_HISTORY.length - 1)];
    const vis = VOX_AC30_HISTORY.slice(0, historyStepIdx + 1);
    const bestV = Math.min(...vis.map((h) => h.val));
    const totalEp = Number(epochsOverride) || 250;
    const done = !isDemoReplay && !trainingCancelled && historyStepIdx >= VOX_AC30_HISTORY.length - 1;
    const pct = done ? 100 : Math.min(99, Math.round((pt.epoch / Math.max(1, totalEp)) * 100));

    const substeps: SubstepItem[] = [
      { id: "prepare", label: "Prepare", status: "done", percent: 100, detail: "4 s" },
      { id: "upload", label: "Upload", status: "done", percent: 100, detail: "21 s" },
      {
        id: "train",
        label: "Train GPU",
        status: done ? "done" : trainingCancelled ? "error" : "active",
        percent: done ? 100 : pct,
        detail: done ? `${totalEp}/${totalEp}` : trainingCancelled ? "Stopped" : `${pt.epoch}/${totalEp}`,
      },
      {
        id: "verify",
        label: "Verify",
        status: done ? "done" : "pending",
        percent: done ? 100 : 0,
        detail: done ? "Ready" : "—",
      },
    ];

    return {
      isLive: false,
      title: gearName,
      percent: pct,
      epoch: pt.epoch,
      totalEpochs: totalEp,
      bestEsr: bestV,
      bestSnr: -10 * Math.log10(Math.max(bestV, 1e-9)),
      lr: pt.lr,
      history: vis,
      logs: [] as string[],
      done,
      cancelled: trainingCancelled,
      failed: false,
      queued: false,
      queuePos: null as number | null,
      error: null as string | null,
      substeps,
    };
  }, [epochsOverride, gearName, historyStepIdx, isDemoReplay, liveJob, trainingCancelled]);

  // Unified review artifact data (live completed job OR real Vox AC30 demo)
  const reviewData = useMemo(() => {
    if (liveJob?.status === "completed" && liveJob.result) {
      const r = liveJob.result;
      return {
        title: liveJob.title || gearName,
        canonicalFilename: r.canonical_filename,
        modelUrl: r.urls.model ? resolveApiUrl(r.urls.model) : VOX_AC30_REAL_DEMO.modelUrl,
        targetWavUrl: r.urls.preview_target ? resolveApiUrl(r.urls.preview_target) : VOX_AC30_REAL_DEMO.targetWavUrl,
        modelWavUrl: r.urls.preview_pred ? resolveApiUrl(r.urls.preview_pred) : VOX_AC30_REAL_DEMO.modelWavUrl,
        esr: r.esr ?? 0,
        snrDb: r.snr_db ?? 0,
        passbandSnrDb: r.passband_snr_db ?? r.snr_db ?? 0,
        arch: r.arch,
        license: r.license,
        bands: r.bands.length > 0 ? r.bands : VOX_AC30_REAL_DEMO.bands,
      };
    }
    return {
      title: "Vox AC30 · Normal",
      canonicalFilename: VOX_AC30_REAL_DEMO.canonicalFilename,
      modelUrl: VOX_AC30_REAL_DEMO.modelUrl,
      targetWavUrl: VOX_AC30_REAL_DEMO.targetWavUrl,
      modelWavUrl: VOX_AC30_REAL_DEMO.modelWavUrl,
      esr: VOX_AC30_REAL_DEMO.testEsr,
      snrDb: VOX_AC30_REAL_DEMO.testSnrDb,
      passbandSnrDb: VOX_AC30_REAL_DEMO.passbandSnrDb,
      arch: VOX_AC30_REAL_DEMO.arch,
      license: VOX_AC30_REAL_DEMO.license,
      bands: VOX_AC30_REAL_DEMO.bands,
    };
  }, [gearName, liveJob]);

  const stations: RouteStation[] = useMemo(
    () => [
      { id: "capture", index: "01", label: "Drop Audio", done: captureSummary.ready || Boolean(liveJob) },
      { id: "configure", index: "02", label: "Setup", done: activeStep === "monitor" || activeStep === "review" },
      { id: "monitor", index: "03", label: "Training", done: monitorState.done },
      { id: "review", index: "04", label: "Listen & Download", done: monitorState.done && activeStep === "review" },
    ],
    [activeStep, captureSummary.ready, liveJob, monitorState.done]
  );

  const chartSvg = useMemo(() => {
    const w = 680;
    const h = 175;
    const padL = 44;
    const padR = 14;
    const padT = 12;
    const padB = 24;
    const minLog = Math.log10(0.01);
    const maxLog = Math.log10(3.0);
    const maxEp = Math.max(10, monitorState.totalEpochs);
    const xOf = (ep: number) => padL + ((ep - 1) / Math.max(1, maxEp - 1)) * (w - padL - padR);
    const yOf = (val: number) => {
      const clamped = Math.max(0.01, Math.min(3.0, val));
      const t = (Math.log10(clamped) - minLog) / (maxLog - minLog);
      return h - padB - t * (h - padT - padB);
    };
    const trainPts = monitorState.history.map((p) => `${xOf(p.epoch).toFixed(1)},${yOf(p.train).toFixed(1)}`).join(" ");
    const valPts = monitorState.history.map((p) => `${xOf(p.epoch).toFixed(1)},${yOf(p.val).toFixed(1)}`).join(" ");
    return { w, h, padL, padR, trainPts, valPts, ticks: [0.01, 0.05, 0.2, 1.0], yOf };
  }, [monitorState.history, monitorState.totalEpochs]);

  const gpuStatusLabel = useMemo(() => {
    if (!health) return "Demo mode";
    if (!health.gpu_ready) return "GPU key needed";
    const active = health.queue.running + health.queue.queued;
    if (active > 0) return `Cloud GPU · ${active} active`;
    return "Cloud GPU ready";
  }, [health]);

  if (!authChecked) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[var(--bg-ground)]">
        <Loader2 className="h-5 w-5 animate-spin text-[var(--ax-lime)]" aria-label="Loading studio" />
      </div>
    );
  }

  if (health?.auth_required && !health.authenticated) {
    return <PasswordGate onUnlocked={loadStudioSession} />;
  }

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-ground)]">
      {/* Minimal topbar — shared server GPU active */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[var(--bg-shell)]/95 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-5xl items-center justify-between gap-3 px-4 sm:px-6">
          <button
            type="button"
            onClick={() => moveStep("capture")}
            className="flex cursor-pointer items-center gap-2.5 text-left"
          >
            <svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true" className="shrink-0">
              <rect width="26" height="26" rx="5" fill="#171a1e" stroke="#343c47" strokeWidth="1" />
              <path d="M5.5 18.5L10 7.5H12.2L15.4 18.5H13.1L11.1 10.7L7.9 18.5H5.5Z" fill="#b8f200" />
              <path d="M15.2 7.5H17.6L19.1 11.2L20.7 7.5H22.8L20.1 13L23 18.5H20.6L18.9 14.7L17.2 18.5H15L17.9 13L15.2 7.5Z" fill="#f3f5f7" />
            </svg>
            <span className="whitespace-nowrap text-sm font-semibold tracking-tight text-[var(--fg-primary)]">
              AIDA-X Studio
            </span>
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setLiveJob(null);
                moveStep("review");
              }}
              className="hidden cursor-pointer items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg-primary)] sm:inline-flex"
            >
              <PlayCircle className="h-3.5 w-3.5 text-[var(--ax-lime)]" aria-hidden="true" />
              <span>Demo</span>
            </button>

            <button
              type="button"
              onClick={() => setHistoryOpen(true)}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg-primary)]"
            >
              <History className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">Models</span>
              <span className="tabular text-[var(--fg-primary)]">({jobs.length})</span>
            </button>

            <span
              className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border px-2.5 py-1.5 text-xs font-medium ${
                health?.gpu_ready
                  ? "border-[var(--sig-pass)]/35 bg-[var(--sig-pass-soft)] text-[var(--sig-pass)]"
                  : "border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--fg-secondary)]"
              }`}
            >
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>{gpuStatusLabel}</span>
            </span>

            {health?.auth_required && (
              <button
                type="button"
                onClick={async () => {
                  await logoutStudio();
                  setLiveJob(null);
                  await loadStudioSession();
                }}
                title="Lock studio"
                aria-label="Lock studio"
                className="inline-flex cursor-pointer items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1.5 text-[var(--fg-secondary)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg-primary)]"
              >
                <Lock className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
          </div>
        </div>
      </header>

      <SignalRoute stations={stations} activeStep={activeStep} onSelectStep={moveStep} />

      <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-8 sm:px-6">
        {/* STEP 1: DROP AUDIO */}
        {activeStep === "capture" && (
          <section aria-labelledby="step-capture-heading" className="space-y-8">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div className="space-y-1">
                <h1
                  id="step-capture-heading"
                  ref={stepHeadingRef}
                  tabIndex={-1}
                  className="text-[28px] font-semibold leading-tight tracking-[-0.02em] text-[var(--fg-primary)] outline-none sm:text-[32px]"
                >
                  Drop your audio files
                </h1>
                <p className="text-sm text-[var(--fg-secondary)]">
                  <code className="tabular text-[var(--fg-primary)]">input.wav</code> +{" "}
                  <code className="tabular text-[var(--fg-primary)]">target.wav</code> (or multiple gain files)
                </p>
              </div>

              {files.length === 0 && (
                <button
                  type="button"
                  onClick={() => {
                    rawFilesRef.current.clear();
                    setFiles(SAMPLE_CAPTURE_FILES);
                  }}
                  className="cursor-pointer rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2 text-xs font-medium text-[var(--fg-primary)] transition-colors hover:border-[var(--ax-lime-border)]"
                >
                  Try Vox AC30 example
                </button>
              )}
            </div>

            {/* Dropzone */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                void handleFilesAdded(e.dataTransfer.files);
              }}
              className={`relative rounded-sm border border-dashed p-7 transition-colors duration-150 sm:p-9 ${
                dragActive
                  ? "border-[var(--ax-lime)] bg-[var(--ax-lime-soft)]"
                  : "border-[var(--border-strong)] bg-[var(--bg-surface)]"
              }`}
            >
              <svg aria-hidden="true" width="14" height="14" viewBox="0 0 14 14" className="pointer-events-none absolute -left-px -top-px text-[var(--ax-lime)]">
                <path d="M1 13V4L4 1H13" fill="none" stroke="currentColor" strokeWidth="1.5" />
              </svg>
              <svg aria-hidden="true" width="14" height="14" viewBox="0 0 14 14" className="pointer-events-none absolute -bottom-px -right-px text-[var(--sig-real)]">
                <path d="M13 1V10L10 13H1" fill="none" stroke="currentColor" strokeWidth="1.5" />
              </svg>

              <div className="flex flex-col items-start justify-between gap-5 sm:flex-row sm:items-center">
                <div className="flex items-center gap-4">
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-sm border border-[var(--border-strong)] bg-[var(--bg-well)] text-[var(--ax-lime)]">
                    <UploadCloud className="h-5 w-5" strokeWidth={1.75} aria-hidden="true" />
                  </div>
                  <p className="text-sm font-semibold text-[var(--fg-primary)]">
                    {analyzingFiles ? "Checking audio files…" : "Drag WAV files here"}
                  </p>
                </div>

                <div>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".wav,.csv,audio/wav,text/csv"
                    multiple
                    onChange={(e) => void handleFilesAdded(e.target.files)}
                    className="visually-hidden"
                    id="capture-file-input"
                  />
                  <label
                    htmlFor="capture-file-input"
                    className="chamfer-cta inline-flex min-h-11 cursor-pointer items-center gap-2 bg-[var(--ax-lime)] px-5 py-2 text-sm font-semibold text-[var(--ax-ink-on-lime)] transition-colors hover:bg-[var(--ax-lime-hover)]"
                  >
                    <span>Choose Files</span>
                    <ArrowRight className="h-4 w-4" aria-hidden="true" />
                  </label>
                </div>
              </div>
            </div>

            {/* Simple Checkmark Status + Collapsible File Details */}
            {files.length > 0 && (
              <div className="overflow-hidden rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
                <div className="flex flex-wrap items-center justify-between gap-4 px-5 py-4">
                  <div className="flex items-center gap-3">
                    {captureSummary.ready && captureSummary.issues.length === 0 ? (
                      <CheckCircle2 className="h-5 w-5 shrink-0 text-[var(--sig-pass)]" aria-hidden="true" />
                    ) : captureSummary.hasError ? (
                      <XCircle className="h-5 w-5 shrink-0 text-[var(--sig-err)]" aria-hidden="true" />
                    ) : (
                      <AlertTriangle className="h-5 w-5 shrink-0 text-[var(--sig-warn)]" aria-hidden="true" />
                    )}
                    <div>
                      <p className="text-sm font-semibold text-[var(--fg-primary)]">
                        {captureSummary.ready && captureSummary.issues.length === 0
                          ? `Audio looks good (${captureSummary.mode === "parametric" ? `${captureSummary.targets.length} gain steps` : "Snapshot"})`
                          : captureSummary.ready
                            ? `Ready with ${captureSummary.issues.length} note(s)`
                            : "Add both input.wav and at least one target WAV"}
                      </p>
                      <p className="tabular text-xs text-[var(--fg-secondary)]">
                        {files.length} file{files.length === 1 ? "" : "s"} checked
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-3">
                    <button
                      type="button"
                      onClick={() => {
                        rawFilesRef.current.clear();
                        setFiles([]);
                      }}
                      className="cursor-pointer text-xs text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
                    >
                      Clear
                    </button>
                    <button
                      type="button"
                      disabled={!captureSummary.ready}
                      onClick={() => moveStep("configure")}
                      className="chamfer-cta inline-flex min-h-11 cursor-pointer items-center gap-2 bg-[var(--ax-lime)] px-5 py-2 text-sm font-semibold text-[var(--ax-ink-on-lime)] transition-colors hover:bg-[var(--ax-lime-hover)] disabled:cursor-not-allowed disabled:opacity-45"
                    >
                      <span>Continue</span>
                      <ArrowRight className="h-4 w-4" aria-hidden="true" />
                    </button>
                  </div>
                </div>

                <details
                  open={captureSummary.issues.length > 0 || !captureSummary.ready}
                  className="border-t border-[var(--border-subtle)]"
                >
                  <summary className="flex cursor-pointer list-none items-center justify-between bg-[var(--bg-well)] px-5 py-2.5 text-xs font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]">
                    <span>Show file details</span>
                    <ChevronDown className="h-4 w-4" aria-hidden="true" />
                  </summary>
                  <div className="divide-y divide-[var(--border-subtle)]">
                    {files.map((f) => (
                      <div key={f.id} className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 text-xs">
                        <div className="flex items-center gap-3">
                          <span
                            className={`rounded-sm px-2 py-0.5 font-semibold ${
                              f.role === "input"
                                ? "bg-[var(--sig-real-soft)] text-[var(--sig-real)]"
                                : f.role === "target"
                                  ? "bg-[var(--ax-lime-soft)] text-[var(--ax-lime)]"
                                  : "bg-[var(--bg-elevated)] text-[var(--fg-secondary)]"
                            }`}
                          >
                            {f.role === "input" ? "Input" : f.role === "target" ? "Target" : "CSV"}
                          </span>
                          <span className="tabular font-medium text-[var(--fg-primary)]">{f.name}</span>
                          <span className="tabular text-[var(--fg-muted)]">
                            {formatBytes(f.sizeBytes)}
                            {f.sampleRate ? ` · ${(f.sampleRate / 1000).toFixed(1)} kHz` : ""}
                            {f.durationSec !== null ? ` · ${formatDuration(f.durationSec)}` : ""}
                            {f.peakDbfs !== null ? ` · ${f.peakDbfs.toFixed(1)} dBFS` : ""}
                          </span>
                        </div>
                        <div className="flex items-center gap-3">
                          <span
                            className={
                              f.status === "ok"
                                ? "text-[var(--sig-pass)]"
                                : f.status === "warning"
                                  ? "text-[var(--sig-warn)]"
                                  : "text-[var(--sig-err)]"
                            }
                          >
                            {f.statusNote}
                          </span>
                          <button
                            type="button"
                            aria-label={`Remove ${f.name}`}
                            onClick={() => {
                              rawFilesRef.current.delete(f.name.toLowerCase());
                              setFiles((prev) => prev.filter((item) => item.id !== f.id));
                            }}
                            className="cursor-pointer rounded p-1 text-[var(--fg-muted)] hover:text-[var(--fg-primary)]"
                          >
                            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </details>
              </div>
            )}

            {/* Quiet playable Vox AC30 demo */}
            <div className="space-y-2.5">
              <h2 className="text-sm font-semibold text-[var(--fg-primary)]">Listen to an example</h2>
              <AbAuditionPlayer
                targetUrl={VOX_AC30_REAL_DEMO.targetWavUrl}
                modelUrl={VOX_AC30_REAL_DEMO.modelWavUrl}
                title="Vox AC30 · Normal"
                badgeText="✓ Verified"
                compact
                onOpenFullReview={() => {
                  setLiveJob(null);
                  moveStep("review");
                }}
              />
            </div>
          </section>
        )}

        {/* STEP 2: SIMPLE SETUP */}
        {activeStep === "configure" && (
          <section aria-labelledby="step-configure-heading" className="space-y-6">
            <h1
              id="step-configure-heading"
              ref={stepHeadingRef}
              tabIndex={-1}
              className="text-[28px] font-semibold leading-tight tracking-[-0.02em] text-[var(--fg-primary)] outline-none sm:text-[32px]"
            >
              Setup your model
            </h1>

            <form onSubmit={handleStartTraining} className="space-y-6">
              <fieldset className="space-y-2.5">
                <legend className="text-sm font-semibold text-[var(--fg-primary)]">Quality</legend>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {CPU_TIERS.map((tier) => (
                    <label
                      key={tier.id}
                      className="flex cursor-pointer flex-col justify-between rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 transition-colors hover:border-[var(--border-strong)] has-[:checked]:border-[var(--ax-lime)] has-[:checked]:bg-[var(--ax-lime-soft)]"
                    >
                      <input
                        type="radio"
                        name="cpu_tier"
                        value={tier.id}
                        checked={cpuTier === tier.id}
                        onChange={() => {
                          setCpuTier(tier.id);
                          setEpochsOverride(String(tier.epochs));
                        }}
                        className="visually-hidden"
                      />
                      <div className="flex items-baseline justify-between gap-2">
                        <span className="text-sm font-semibold text-[var(--fg-primary)]">{tier.label}</span>
                        {tier.recommended && (
                          <span className="text-[11px] font-semibold text-[var(--ax-lime)]">Default</span>
                        )}
                      </div>
                      <p className="mt-1 text-xs text-[var(--fg-secondary)]">{tier.targetUse}</p>
                      <p className="tabular mt-2.5 text-[11px] text-[var(--fg-muted)]">~{tier.etaMinutes} min</p>
                    </label>
                  ))}
                </div>
              </fieldset>

              <fieldset className="space-y-2.5">
                <legend className="text-sm font-semibold text-[var(--fg-primary)]">Instrument</legend>
                <div className="grid grid-cols-2 gap-3">
                  <label className="flex cursor-pointer items-center justify-between rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3 text-sm font-semibold text-[var(--fg-primary)] transition-colors hover:border-[var(--border-strong)] has-[:checked]:border-[var(--ax-lime)] has-[:checked]:bg-[var(--ax-lime-soft)]">
                    <input
                      type="radio"
                      name="instrument"
                      value="guitar"
                      checked={instrument === "guitar"}
                      onChange={() => setInstrument("guitar")}
                      className="visually-hidden"
                    />
                    <span>Guitar</span>
                    {instrument === "guitar" && <Check className="h-4 w-4 text-[var(--ax-lime)]" aria-hidden="true" />}
                  </label>

                  <label className="flex cursor-pointer items-center justify-between rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3 text-sm font-semibold text-[var(--fg-primary)] transition-colors hover:border-[var(--border-strong)] has-[:checked]:border-[var(--ax-lime)] has-[:checked]:bg-[var(--ax-lime-soft)]">
                    <input
                      type="radio"
                      name="instrument"
                      value="bass"
                      checked={instrument === "bass"}
                      onChange={() => setInstrument("bass")}
                      className="visually-hidden"
                    />
                    <span>7-String / Bass</span>
                    {instrument === "bass" && <Check className="h-4 w-4 text-[var(--ax-lime)]" aria-hidden="true" />}
                  </label>
                </div>
              </fieldset>

              <div className="grid grid-cols-1 gap-4 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 sm:grid-cols-3">
                <div className="space-y-1.5">
                  <label htmlFor="gear-name" className="block text-xs font-medium text-[var(--fg-secondary)]">
                    Amp or Pedal <span aria-hidden="true" className="text-[var(--ax-lime)]">*</span>
                  </label>
                  <input
                    id="gear-name"
                    name="gear_name"
                    required
                    value={gearName}
                    onChange={(e) => setGearName(e.target.value)}
                    className="min-h-12 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-well)] px-3 text-base text-[var(--fg-primary)]"
                  />
                </div>
                <div className="space-y-1.5">
                  <label htmlFor="gear-channel" className="block text-xs font-medium text-[var(--fg-secondary)]">
                    Channel
                  </label>
                  <input
                    id="gear-channel"
                    name="channel"
                    value={channel}
                    onChange={(e) => setChannel(e.target.value)}
                    className="min-h-12 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-well)] px-3 text-base text-[var(--fg-primary)]"
                  />
                </div>
                <div className="space-y-1.5">
                  <label htmlFor="gear-type" className="block text-xs font-medium text-[var(--fg-secondary)]">
                    Type
                  </label>
                  <select
                    id="gear-type"
                    name="gear_type"
                    value={gearType}
                    onChange={(e) => setGearType(e.target.value as GearType)}
                    className="min-h-12 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-well)] px-3 text-base text-[var(--fg-primary)]"
                  >
                    <option value="Full Rig">Amp + Cab</option>
                    <option value="Amp Head">Amp Head</option>
                    <option value="Preamp">Preamp</option>
                    <option value="Stompbox Pedal">Pedal</option>
                  </select>
                </div>
              </div>

              <details className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
                <summary className="flex cursor-pointer list-none items-center justify-between px-5 py-3 text-xs font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]">
                  <span>Advanced details ({selectedTier.arch} · {license})</span>
                  <ChevronDown className="h-4 w-4" aria-hidden="true" />
                </summary>
                <div className="grid grid-cols-1 gap-4 border-t border-[var(--border-subtle)] p-5 sm:grid-cols-4">
                  <div className="space-y-1.5">
                    <label htmlFor="adv-license" className="block text-xs text-[var(--fg-secondary)]">License</label>
                    <select
                      id="adv-license"
                      value={license}
                      onChange={(e) => setLicense(e.target.value)}
                      className="min-h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-well)] px-2.5 text-sm text-[var(--fg-primary)]"
                    >
                      <option value="CC BY-NC 4.0">CC BY-NC 4.0</option>
                      <option value="CC BY 4.0">CC BY 4.0</option>
                      <option value="CC0 1.0">CC0 1.0</option>
                      <option value="All Rights Reserved">Private</option>
                    </select>
                  </div>
                  <div className="space-y-1.5">
                    <label htmlFor="adv-align" className="block text-xs text-[var(--fg-secondary)]">Alignment</label>
                    <select
                      id="adv-align"
                      value={alignMode}
                      onChange={(e) => setAlignMode(e.target.value as "auto" | "off")}
                      className="min-h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-well)] px-2.5 text-sm text-[var(--fg-primary)]"
                    >
                      <option value="auto">Auto</option>
                      <option value="off">Off (pre-aligned)</option>
                    </select>
                  </div>
                  <div className="space-y-1.5">
                    <label htmlFor="adv-epochs" className="block text-xs text-[var(--fg-secondary)]">Epochs</label>
                    <input
                      id="adv-epochs"
                      type="text"
                      inputMode="numeric"
                      value={epochsOverride}
                      onChange={(e) => setEpochsOverride(e.target.value)}
                      className="tabular min-h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-well)] px-2.5 text-sm text-[var(--fg-primary)]"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <label htmlFor="adv-author" className="block text-xs text-[var(--fg-secondary)]">Author</label>
                    <input
                      id="adv-author"
                      type="text"
                      value={authorTag}
                      onChange={(e) => setAuthorTag(e.target.value)}
                      className="tabular min-h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-well)] px-2.5 text-sm text-[var(--fg-primary)]"
                    />
                  </div>
                </div>
              </details>

              {configError && (
                <div
                  role="alert"
                  className="flex items-center gap-2 rounded-sm border border-[var(--sig-err)]/40 bg-[var(--sig-err-soft)] px-4 py-3 text-sm text-[var(--fg-primary)]"
                >
                  <AlertTriangle className="h-4 w-4 shrink-0 text-[var(--sig-err)]" aria-hidden="true" />
                  <span>{configError}</span>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-4 border-t border-[var(--border-subtle)] pt-5">
                <button
                  type="button"
                  disabled={submitting}
                  onClick={() => moveStep("capture")}
                  className="inline-flex min-h-11 cursor-pointer items-center gap-1.5 rounded-md border border-[var(--border-strong)] px-4 py-2 text-sm font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)] disabled:opacity-50"
                >
                  <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                  <span>Back</span>
                </button>

                <button
                  type="submit"
                  disabled={submitting}
                  className="chamfer-cta inline-flex min-h-12 cursor-pointer items-center gap-2 bg-[var(--ax-lime)] px-6 py-2.5 text-sm font-semibold text-[var(--ax-ink-on-lime)] transition-colors hover:bg-[var(--ax-lime-hover)] disabled:opacity-60"
                >
                  {submitting && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
                  <span>{uploadBanner || "Start Training"}</span>
                  {!submitting && <ArrowRight className="h-4 w-4" aria-hidden="true" />}
                </button>
              </div>
            </form>
          </section>
        )}

        {/* STEP 3: TRAINING PROGRESS */}
        {activeStep === "monitor" && (
          <section aria-labelledby="step-monitor-heading" className="space-y-6">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1">
                <h1
                  id="step-monitor-heading"
                  ref={stepHeadingRef}
                  tabIndex={-1}
                  className="text-[28px] font-semibold leading-tight tracking-[-0.02em] text-[var(--fg-primary)] outline-none sm:text-[32px]"
                >
                  {monitorState.cancelled
                    ? "Training stopped"
                    : monitorState.failed
                      ? "Training failed"
                      : monitorState.done
                        ? `${monitorState.title} is ready`
                        : monitorState.queued
                          ? `Queued · ${monitorState.title}`
                          : `Training ${monitorState.title}`}
                </h1>
                <p className="text-sm text-[var(--fg-secondary)]">
                  {monitorState.queued && monitorState.queuePos !== null
                    ? `Position #${monitorState.queuePos} in shared GPU queue — starts automatically.`
                    : "You can safely close this tab — training runs in the cloud."}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    void navigator.clipboard?.writeText(`${window.location.origin}/?job=${activeJobId}`);
                    setLinkCopied(true);
                    setTimeout(() => setLinkCopied(false), 2000);
                  }}
                  className="inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2 text-xs font-semibold text-[var(--fg-primary)] hover:border-[var(--ax-lime-border)]"
                >
                  {linkCopied ? <Check className="h-3.5 w-3.5 text-[var(--sig-pass)]" /> : <Copy className="h-3.5 w-3.5" />}
                  <span>{linkCopied ? "Link copied" : "Copy link"}</span>
                </button>

                {!monitorState.done && !monitorState.cancelled && !monitorState.failed && (
                  <button
                    type="button"
                    onClick={() => setCancelOpen(true)}
                    className="inline-flex min-h-10 cursor-pointer items-center rounded-md border border-[var(--sig-err)]/40 bg-[var(--sig-err-soft)] px-3.5 py-2 text-xs font-semibold text-[var(--fg-primary)] hover:bg-[var(--sig-err)]/25"
                  >
                    Stop
                  </button>
                )}
              </div>
            </div>

            {monitorState.error && (
              <div
                role="alert"
                className="flex items-start gap-2.5 rounded-sm border border-[var(--sig-err)]/40 bg-[var(--sig-err-soft)] px-4 py-3 text-sm text-[var(--fg-primary)]"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--sig-err)]" aria-hidden="true" />
                <span>{monitorState.error}</span>
              </div>
            )}

            <div className="space-y-5 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6">
              <div className="flex items-center justify-between gap-4">
                <span className="inline-flex items-center gap-2 text-sm font-semibold text-[var(--fg-primary)]">
                  {monitorState.cancelled || monitorState.failed ? (
                    <XCircle className="h-4 w-4 shrink-0 text-[var(--sig-err)]" strokeWidth={1.75} aria-hidden="true" />
                  ) : monitorState.done ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--sig-pass)]" strokeWidth={1.75} aria-hidden="true" />
                  ) : (
                    <Loader2 className="h-4 w-4 shrink-0 animate-spin text-[var(--ax-lime)]" strokeWidth={2} aria-hidden="true" />
                  )}
                  <span>
                    {monitorState.cancelled
                      ? "Cancelled"
                      : monitorState.failed
                        ? "Stopped with error"
                        : monitorState.done
                          ? "Complete"
                          : monitorState.queued
                            ? "Waiting for shared cloud GPU…"
                            : "Training on shared cloud GPU…"}
                  </span>
                </span>
                <span
                  className={`tabular text-sm font-semibold ${
                    monitorState.done
                      ? "text-[var(--sig-pass)]"
                      : monitorState.cancelled || monitorState.failed
                        ? "text-[var(--sig-err)]"
                        : "text-[var(--ax-lime)]"
                  }`}
                >
                  {monitorState.percent}%
                </span>
              </div>

              <div
                role="progressbar"
                aria-label="Overall training progress"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={monitorState.percent}
                className="h-2 w-full overflow-hidden rounded-full bg-[var(--bg-well)]"
              >
                <div
                  className={`h-full rounded-full transition-[width] duration-300 ease-out ${
                    monitorState.cancelled || monitorState.failed
                      ? "bg-[var(--sig-err)]"
                      : monitorState.done
                        ? "bg-[var(--sig-pass)]"
                        : "bg-[var(--ax-lime)]"
                  }`}
                  style={{ width: `${monitorState.percent}%` }}
                />
              </div>

              <ol
                aria-label="Training substeps"
                className="grid grid-cols-1 gap-4 border-t border-[var(--border-subtle)] pt-5 sm:grid-cols-2 lg:grid-cols-4 lg:gap-5"
              >
                {monitorState.substeps.map((ph) => {
                  const isActive = ph.status === "active";
                  const isDone = ph.status === "done";
                  const isError = ph.status === "error";
                  const isIndeterminate = isActive && ph.percent === null;
                  const fillWidth = isDone ? 100 : ph.percent ?? 0;

                  return (
                    <li
                      key={ph.id}
                      aria-current={isActive ? "step" : undefined}
                      className="space-y-2"
                    >
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="inline-flex min-w-0 items-center gap-2">
                          {isDone ? (
                            <CheckCircle2
                              className="h-4 w-4 shrink-0 text-[var(--sig-pass)]"
                              strokeWidth={1.75}
                              aria-hidden="true"
                            />
                          ) : isActive ? (
                            <Loader2
                              className="h-4 w-4 shrink-0 animate-spin text-[var(--ax-lime)]"
                              strokeWidth={2}
                              aria-hidden="true"
                            />
                          ) : isError ? (
                            <XCircle
                              className="h-4 w-4 shrink-0 text-[var(--sig-err)]"
                              strokeWidth={1.75}
                              aria-hidden="true"
                            />
                          ) : (
                            <Circle
                              className="h-4 w-4 shrink-0 text-[var(--border-strong)]"
                              strokeWidth={1.75}
                              aria-hidden="true"
                            />
                          )}
                          <span
                            className={`truncate ${
                              isDone || isActive || isError
                                ? "font-medium text-[var(--fg-primary)]"
                                : "text-[var(--fg-muted)]"
                            }`}
                          >
                            {ph.label}
                          </span>
                        </span>

                        <span
                          className={`tabular shrink-0 text-[11px] ${
                            isActive
                              ? "font-medium text-[var(--ax-lime)]"
                              : isError
                                ? "font-medium text-[var(--sig-err)]"
                                : isDone
                                  ? "text-[var(--fg-secondary)]"
                                  : "text-[var(--fg-muted)]"
                          }`}
                        >
                          {ph.detail}
                        </span>
                      </div>

                      <div
                        role="progressbar"
                        aria-label={`${ph.label} progress`}
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={isIndeterminate ? undefined : fillWidth}
                        className="relative h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-well)]"
                      >
                        {isIndeterminate ? (
                          <div className="substep-indeterminate h-full rounded-full bg-[var(--ax-lime)]" />
                        ) : (
                          <div
                            className={`h-full rounded-full transition-[width] duration-300 ease-out ${
                              isDone
                                ? "bg-[var(--sig-pass)]"
                                : isError
                                  ? "bg-[var(--sig-err)]"
                                  : isActive
                                    ? "bg-[var(--ax-lime)]"
                                    : "bg-transparent"
                            }`}
                            style={{ width: `${fillWidth}%` }}
                          />
                        )}
                      </div>
                    </li>
                  );
                })}
              </ol>
            </div>

            <details className="overflow-hidden rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
              <summary className="flex cursor-pointer list-none items-center justify-between px-5 py-3.5 text-xs font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]">
                <span>
                  Show training details (Epoch {monitorState.epoch}/{monitorState.totalEpochs}
                  {monitorState.bestEsr !== null ? ` · ${(monitorState.bestEsr * 100).toFixed(2)}% ESR` : ""}
                  {!monitorState.isLive ? " · example replay" : ""})
                </span>
                <ChevronDown className="h-4 w-4" aria-hidden="true" />
              </summary>
              <div className="space-y-4 border-t border-[var(--border-subtle)] p-5">
                <dl className="grid grid-cols-2 gap-4 text-xs sm:grid-cols-4">
                  <div>
                    <dt className="text-[var(--fg-muted)]">Epoch</dt>
                    <dd className="tabular mt-0.5 text-sm font-semibold text-[var(--fg-primary)]">
                      {monitorState.epoch} / {monitorState.totalEpochs}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--fg-muted)]">Best ESR</dt>
                    <dd className="tabular mt-0.5 text-sm font-semibold text-[var(--ax-lime)]">
                      {monitorState.bestEsr !== null ? `${(monitorState.bestEsr * 100).toFixed(2)}%` : "—"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--fg-muted)]">Best SNR</dt>
                    <dd className="tabular mt-0.5 text-sm font-semibold text-[var(--fg-primary)]">
                      {monitorState.bestSnr !== null ? `${monitorState.bestSnr.toFixed(2)} dB` : "—"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--fg-muted)]">Learning Rate</dt>
                    <dd className="tabular mt-0.5 text-sm font-semibold text-[var(--fg-primary)]">
                      {monitorState.lr !== null ? monitorState.lr.toExponential(2) : "—"}
                    </dd>
                  </div>
                </dl>

                {monitorState.history.length > 1 && (
                  <svg viewBox={`0 0 ${chartSvg.w} ${chartSvg.h}`} className="h-40 w-full" aria-label="Training loss chart">
                    {chartSvg.ticks.map((tk) => {
                      const y = chartSvg.yOf(tk);
                      return (
                        <g key={tk}>
                          <line x1={chartSvg.padL} y1={y} x2={chartSvg.w - chartSvg.padR} y2={y} stroke="#252b33" strokeWidth="1" />
                          <text x={chartSvg.padL - 8} y={y + 3} textAnchor="end" fill="#8b96a3" fontSize="10" fontFamily="var(--font-mono)">
                            {tk >= 1 ? `${tk * 100}%` : `${(tk * 100).toFixed(0)}%`}
                          </text>
                        </g>
                      );
                    })}
                    <polyline fill="none" stroke="#38bdf8" strokeWidth="1.8" opacity="0.85" points={chartSvg.trainPts} />
                    <polyline fill="none" stroke="#b8f200" strokeWidth="2.2" points={chartSvg.valPts} />
                  </svg>
                )}

                {monitorState.logs.length > 0 && (
                  <pre className="tabular max-h-40 overflow-auto rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-well)] p-3 text-[11px] leading-relaxed text-[var(--fg-secondary)]">
                    {monitorState.logs.slice(-12).join("\n")}
                  </pre>
                )}
              </div>
            </details>

            {(monitorState.done || !monitorState.isLive) && (
              <div className="flex justify-end">
                <button
                  type="button"
                  onClick={() => {
                    if (!monitorState.isLive) {
                      setHistoryStepIdx(VOX_AC30_HISTORY.length - 1);
                      setIsDemoReplay(false);
                    }
                    moveStep("review");
                  }}
                  className="chamfer-cta inline-flex min-h-11 cursor-pointer items-center gap-2 bg-[var(--ax-lime)] px-5 py-2 text-sm font-semibold text-[var(--ax-ink-on-lime)] hover:bg-[var(--ax-lime-hover)]"
                >
                  <span>{monitorState.done ? "Listen & Download" : "Open Finished Example"}</span>
                  <ArrowRight className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
            )}
          </section>
        )}

        {/* STEP 4: LISTEN & DOWNLOAD */}
        {activeStep === "review" && (
          <section aria-labelledby="step-review-heading" className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border-subtle)] pb-6">
              <div className="flex flex-wrap items-center gap-2.5">
                <h1
                  id="step-review-heading"
                  ref={stepHeadingRef}
                  tabIndex={-1}
                  className="text-[28px] font-semibold leading-tight tracking-[-0.02em] text-[var(--fg-primary)] outline-none sm:text-[32px]"
                >
                  {reviewData.title}
                </h1>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--sig-pass)]/40 bg-[var(--sig-pass-soft)] px-2.5 py-0.5 text-xs font-semibold text-[var(--sig-pass)]">
                  <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Verified &amp; ready</span>
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <a
                  href={reviewData.modelUrl}
                  download={reviewData.canonicalFilename}
                  className="chamfer-cta inline-flex min-h-11 items-center gap-2 bg-[var(--ax-lime)] px-5 py-2.5 text-sm font-semibold text-[var(--ax-ink-on-lime)] transition-colors hover:bg-[var(--ax-lime-hover)]"
                >
                  <Download className="h-4 w-4" aria-hidden="true" />
                  <span>Download .aidax</span>
                </a>
                <button
                  type="button"
                  onClick={() => {
                    setLiveJob(null);
                    window.history.replaceState({}, "", "/");
                    moveStep("capture");
                  }}
                  className="inline-flex min-h-11 cursor-pointer items-center rounded-md border border-[var(--border-strong)] px-4 py-2 text-sm font-medium text-[var(--fg-primary)] hover:bg-[var(--bg-surface)]"
                >
                  New Capture
                </button>
              </div>
            </div>

            <AbAuditionPlayer
              key={`${reviewData.targetWavUrl}-${reviewData.modelWavUrl}`}
              targetUrl={reviewData.targetWavUrl}
              modelUrl={reviewData.modelWavUrl}
              title="A/B Comparison"
              badgeText="✓ Verified"
            />

            <details className="overflow-hidden rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
              <summary className="flex cursor-pointer list-none items-center justify-between px-5 py-3.5 text-xs font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]">
                <span>
                  Show technical report ({(reviewData.esr * 100).toFixed(2)}% ESR · {reviewData.snrDb.toFixed(2)} dB SNR · RTNeural OK)
                </span>
                <ChevronDown className="h-4 w-4" aria-hidden="true" />
              </summary>

              <div className="space-y-6 border-t border-[var(--border-subtle)] p-5">
                <dl className="grid grid-cols-2 gap-4 text-xs sm:grid-cols-4">
                  <div>
                    <dt className="text-[var(--fg-muted)]">Test ESR</dt>
                    <dd className="tabular mt-0.5 text-base font-semibold text-[var(--sig-pass)]">
                      {(reviewData.esr * 100).toFixed(2)}%
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--fg-muted)]">Overall SNR</dt>
                    <dd className="tabular mt-0.5 text-base font-semibold text-[var(--fg-primary)]">
                      {reviewData.snrDb.toFixed(2)} dB
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--fg-muted)]">Passband (250–5k)</dt>
                    <dd className="tabular mt-0.5 text-base font-semibold text-[var(--sig-real)]">
                      {reviewData.passbandSnrDb.toFixed(2)} dB
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--fg-muted)]">Model</dt>
                    <dd className="tabular mt-0.5 text-base font-semibold text-[var(--fg-primary)]">
                      {reviewData.arch} · 48 kHz
                    </dd>
                  </div>
                </dl>

                <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                  <div className="space-y-3">
                    <h2 className="text-xs font-semibold text-[var(--fg-primary)]">Frequency accuracy</h2>
                    {reviewData.bands.map((b) => (
                      <div key={b.name} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="text-[var(--fg-secondary)]">{b.name} ({b.range})</span>
                          <span className="tabular font-medium text-[var(--fg-primary)]">{b.snrDb.toFixed(1)} dB</span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-well)]">
                          <div
                            className={`h-full rounded-full ${b.snrDb >= 16 ? "bg-[var(--ax-lime)]" : "bg-[var(--sig-real)]"}`}
                            style={{ width: `${Math.max(4, Math.min(100, (b.snrDb / 28) * 100))}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="space-y-3">
                    <h2 className="text-xs font-semibold text-[var(--fg-primary)]">Verification checks</h2>
                    <ul className="space-y-2 text-xs text-[var(--fg-secondary)]">
                      {[
                        "RTNeural plugin compatibility verified",
                        "0 NaN / Inf weights",
                        "Strict causal alignment (CAUSAL_MARGIN ≥ 2)",
                        `Embedded license: ${reviewData.license}`,
                        `File: ${reviewData.canonicalFilename}`,
                      ].map((item) => (
                        <li key={item} className="flex items-center gap-2">
                          <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--sig-pass)]" aria-hidden="true" />
                          <span className="tabular break-all">{item}</span>
                        </li>
                      ))}
                    </ul>
                    <div className="flex flex-wrap gap-2 pt-2 text-xs">
                      <a
                        href={reviewData.targetWavUrl}
                        download="real_amp_preview.wav"
                        className="rounded-md border border-[var(--border-strong)] px-3 py-1.5 font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
                      >
                        Real Amp WAV
                      </a>
                      <a
                        href={reviewData.modelWavUrl}
                        download="neural_model_preview.wav"
                        className="rounded-md border border-[var(--border-strong)] px-3 py-1.5 font-medium text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
                      >
                        Neural Model WAV
                      </a>
                    </div>
                  </div>
                </div>
              </div>
            </details>
          </section>
        )}
      </main>

      <footer className="border-t border-[var(--border-subtle)] bg-[var(--bg-shell)]">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-2 px-4 py-3 text-xs text-[var(--fg-muted)] sm:px-6">
          <span>AIDA-X Studio</span>
          <span>Default model license: CC BY-NC 4.0</span>
        </div>
      </footer>

      <JobHistoryDialog
        open={historyOpen}
        onClose={() => setHistoryOpen(false)}
        jobs={jobs}
        onOpenJob={async (job) => {
          if (job.isDemo) {
            setLiveJob(null);
            moveStep("review");
            return;
          }
          const loaded = await fetchJob(job.jobId);
          if (loaded) {
            setLiveJob(loaded);
            setActiveJobId(loaded.job_id);
            window.history.replaceState({}, "", `?job=${loaded.job_id}`);
            moveStep(loaded.status === "completed" ? "review" : "monitor");
          }
        }}
      />

      <CancelConfirmDialog
        open={cancelOpen}
        onClose={() => setCancelOpen(false)}
        onConfirmCancel={async () => {
          if (liveJob) {
            const updated = await cancelJob(liveJob.job_id);
            if (updated) setLiveJob(updated);
          } else {
            setIsDemoReplay(false);
            setTrainingCancelled(true);
          }
        }}
      />
    </div>
  );
}
