"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Pause, Play, Repeat, Volume2 } from "lucide-react";

export type AuditionMode = "real" | "model" | "diff";

interface AbAuditionPlayerProps {
  targetUrl: string;
  modelUrl: string;
  title: string;
  badgeText?: string;
  compact?: boolean;
  onOpenFullReview?: () => void;
}

const WAVE_BARS = 88;

// Pre-computed real 88-bar peak envelopes from web/public/demo/vox_ac30_{target,model}.wav
const INITIAL_REAL_WAVE: number[] = [
  0.085, 0.06, 0.138, 0.369, 0.129, 0.208, 0.287, 0.157, 0.06, 0.103, 0.071, 0.06, 0.11, 0.099, 0.06, 0.385,
  0.24, 0.086, 0.063, 0.06, 0.228, 0.06, 0.06, 0.06, 0.06, 0.525, 0.125, 0.06, 0.06, 0.767, 0.555, 0.338,
  0.218, 0.516, 0.192, 0.242, 0.152, 0.115, 1.0, 0.682, 0.346, 0.814, 0.503, 0.558, 0.229, 0.205, 0.793,
  0.715, 0.448, 0.56, 0.419, 0.325, 0.195, 0.122, 0.088, 0.289, 0.234, 0.17, 0.551, 0.482, 0.251, 0.364,
  0.166, 0.467, 0.559, 0.392, 0.267, 0.231, 0.187, 0.143, 0.144, 0.332, 0.408, 0.246, 0.062, 0.086, 0.308,
  0.299, 0.189, 0.142, 0.114, 0.081, 0.158, 0.301, 0.469, 0.2, 0.38, 0.306,
];

const INITIAL_MODEL_WAVE: number[] = [
  0.09, 0.06, 0.135, 0.353, 0.122, 0.222, 0.272, 0.15, 0.061, 0.111, 0.085, 0.06, 0.095, 0.097, 0.06, 0.369,
  0.231, 0.082, 0.062, 0.06, 0.229, 0.06, 0.06, 0.06, 0.06, 0.501, 0.115, 0.06, 0.06, 0.735, 0.55, 0.298,
  0.204, 0.487, 0.184, 0.223, 0.148, 0.111, 1.0, 0.614, 0.303, 0.78, 0.49, 0.534, 0.227, 0.191, 0.781,
  0.76, 0.408, 0.514, 0.396, 0.295, 0.177, 0.114, 0.083, 0.269, 0.223, 0.161, 0.523, 0.424, 0.235, 0.353,
  0.159, 0.43, 0.521, 0.38, 0.251, 0.208, 0.162, 0.122, 0.235, 0.305, 0.374, 0.22, 0.06, 0.095, 0.286,
  0.291, 0.176, 0.133, 0.1, 0.07, 0.151, 0.278, 0.442, 0.186, 0.366, 0.289,
];

function extractEnvelope(buffer: AudioBuffer, bars: number): number[] {
  const data = buffer.getChannelData(0);
  const blockSize = Math.max(1, Math.floor(data.length / bars));
  const peaks: number[] = [];
  let maxVal = 0.001;
  for (let i = 0; i < bars; i++) {
    const start = i * blockSize;
    const end = Math.min(data.length, start + blockSize);
    let peak = 0;
    const step = Math.max(1, Math.floor((end - start) / 128));
    for (let j = start; j < end; j += step) {
      const v = Math.abs(data[j]);
      if (v > peak) peak = v;
    }
    peaks.push(peak);
    if (peak > maxVal) maxVal = peak;
  }
  return peaks.map((p) => Math.max(0.06, p / maxVal));
}

function formatClock(sec: number): string {
  const clamped = Math.max(0, Math.floor(sec));
  const m = Math.floor(clamped / 60);
  const s = clamped % 60;
  return `${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
}

export function AbAuditionPlayer({
  targetUrl,
  modelUrl,
  title,
  badgeText,
  compact = false,
  onOpenFullReview,
}: AbAuditionPlayerProps) {
  const [mode, setMode] = useState<AuditionMode>("model");
  const [isPlaying, setIsPlaying] = useState(false);
  const [loop, setLoop] = useState(true);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [duration, setDuration] = useState(15);
  const [currentTime, setCurrentTime] = useState(0);
  const [realWave, setRealWave] = useState<number[]>(INITIAL_REAL_WAVE);
  const [modelWave, setModelWave] = useState<number[]>(INITIAL_MODEL_WAVE);

  const ctxRef = useRef<AudioContext | null>(null);
  const targetBufRef = useRef<AudioBuffer | null>(null);
  const modelBufRef = useRef<AudioBuffer | null>(null);
  const targetSrcRef = useRef<AudioBufferSourceNode | null>(null);
  const modelSrcRef = useRef<AudioBufferSourceNode | null>(null);
  const targetGainRef = useRef<GainNode | null>(null);
  const modelGainRef = useRef<GainNode | null>(null);
  const startedAtCtxRef = useRef(0);
  const offsetRef = useRef(0);
  const rafRef = useRef<number | null>(null);
  const modeRef = useRef<AuditionMode>(mode);
  const loopRef = useRef(loop);

  modeRef.current = mode;
  loopRef.current = loop;

  const applyGains = useCallback((nextMode: AuditionMode) => {
    const ctx = ctxRef.current;
    const tg = targetGainRef.current;
    const mg = modelGainRef.current;
    if (!ctx || !tg || !mg) return;

    const now = ctx.currentTime;
    const ramp = 0.012; // 12ms click-free crossfade
    tg.gain.cancelScheduledValues(now);
    mg.gain.cancelScheduledValues(now);
    tg.gain.setValueAtTime(tg.gain.value, now);
    mg.gain.setValueAtTime(mg.gain.value, now);

    if (nextMode === "real") {
      tg.gain.linearRampToValueAtTime(1.0, now + ramp);
      mg.gain.linearRampToValueAtTime(0.0, now + ramp);
    } else if (nextMode === "model") {
      tg.gain.linearRampToValueAtTime(0.0, now + ramp);
      mg.gain.linearRampToValueAtTime(1.0, now + ramp);
    } else {
      // Sample-synchronous phase-inverted difference: target - model
      tg.gain.linearRampToValueAtTime(1.0, now + ramp);
      mg.gain.linearRampToValueAtTime(-1.0, now + ramp);
    }
  }, []);

  const stopSources = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    try {
      targetSrcRef.current?.stop();
      modelSrcRef.current?.stop();
    } catch {
      // Already stopped
    }
    targetSrcRef.current?.disconnect();
    modelSrcRef.current?.disconnect();
    targetSrcRef.current = null;
    modelSrcRef.current = null;
  }, []);

  const ensureLoaded = useCallback(async (): Promise<boolean> => {
    if (targetBufRef.current && modelBufRef.current) return true;
    setLoading(true);
    setLoadError(null);
    try {
      if (!ctxRef.current) {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        ctxRef.current = new AudioCtx();
      }
      const ctx = ctxRef.current;
      const [resT, resM] = await Promise.all([fetch(targetUrl), fetch(modelUrl)]);
      if (!resT.ok || !resM.ok) {
        throw new Error("Could not load preview audio files.");
      }
      const [arrT, arrM] = await Promise.all([resT.arrayBuffer(), resM.arrayBuffer()]);
      const [bufT, bufM] = await Promise.all([
        ctx.decodeAudioData(arrT.slice(0)),
        ctx.decodeAudioData(arrM.slice(0)),
      ]);
      targetBufRef.current = bufT;
      modelBufRef.current = bufM;
      const dur = Math.min(bufT.duration, bufM.duration);
      setDuration(dur);
      setRealWave(extractEnvelope(bufT, WAVE_BARS));
      setModelWave(extractEnvelope(bufM, WAVE_BARS));
      return true;
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Audio decode failed.");
      return false;
    } finally {
      setLoading(false);
    }
  }, [modelUrl, targetUrl]);

  const startAt = useCallback(
    async (startSec: number) => {
      const ok = await ensureLoaded();
      if (!ok || !ctxRef.current || !targetBufRef.current || !modelBufRef.current) return;

      const ctx = ctxRef.current;
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      stopSources();

      const dur = Math.min(targetBufRef.current.duration, modelBufRef.current.duration);
      const clampedStart = ((startSec % dur) + dur) % dur;

      const tSrc = ctx.createBufferSource();
      const mSrc = ctx.createBufferSource();
      tSrc.buffer = targetBufRef.current;
      mSrc.buffer = modelBufRef.current;
      tSrc.loop = loopRef.current;
      mSrc.loop = loopRef.current;
      tSrc.loopStart = 0;
      mSrc.loopStart = 0;
      tSrc.loopEnd = dur;
      mSrc.loopEnd = dur;

      const tGain = ctx.createGain();
      const mGain = ctx.createGain();
      const initialMode = modeRef.current;
      tGain.gain.value = initialMode === "model" ? 0.0 : 1.0;
      mGain.gain.value = initialMode === "real" ? 0.0 : initialMode === "model" ? 1.0 : -1.0;

      tSrc.connect(tGain).connect(ctx.destination);
      mSrc.connect(mGain).connect(ctx.destination);

      const when = ctx.currentTime + 0.02;
      tSrc.start(when, clampedStart);
      mSrc.start(when, clampedStart);

      targetSrcRef.current = tSrc;
      modelSrcRef.current = mSrc;
      targetGainRef.current = tGain;
      modelGainRef.current = mGain;
      startedAtCtxRef.current = when;
      offsetRef.current = clampedStart;
      setIsPlaying(true);

      const tick = () => {
        if (!ctxRef.current) return;
        const elapsed = Math.max(0, ctxRef.current.currentTime - startedAtCtxRef.current);
        const pos = offsetRef.current + elapsed;
        if (!loopRef.current && pos >= dur) {
          stopSources();
          offsetRef.current = 0;
          setCurrentTime(0);
          setIsPlaying(false);
          return;
        }
        setCurrentTime(pos % dur);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    },
    [ensureLoaded, stopSources]
  );

  const togglePlay = useCallback(() => {
    if (isPlaying) {
      if (ctxRef.current) {
        const elapsed = Math.max(0, ctxRef.current.currentTime - startedAtCtxRef.current);
        offsetRef.current = (offsetRef.current + elapsed) % Math.max(0.1, duration);
      }
      stopSources();
      setIsPlaying(false);
    } else {
      void startAt(offsetRef.current);
    }
  }, [duration, isPlaying, startAt, stopSources]);

  const handleModeChange = useCallback(
    (next: AuditionMode) => {
      setMode(next);
      applyGains(next);
    },
    [applyGains]
  );

  const handleScrub = useCallback(
    (pct: number) => {
      const nextTime = Math.max(0, Math.min(duration, pct * duration));
      offsetRef.current = nextTime;
      setCurrentTime(nextTime);
      if (isPlaying) {
        void startAt(nextTime);
      }
    },
    [duration, isPlaying, startAt]
  );

  // Sync loop flag to running sources
  useEffect(() => {
    if (targetSrcRef.current && modelSrcRef.current) {
      targetSrcRef.current.loop = loop;
      modelSrcRef.current.loop = loop;
    }
  }, [loop]);

  // Keyboard shortcuts when not editing a field (Space / A / B / D)
  useEffect(() => {
    if (compact) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (e.target as HTMLElement | null)?.isContentEditable) {
        return;
      }
      if (e.code === "Space") {
        e.preventDefault();
        togglePlay();
      } else if (e.key.toLowerCase() === "a") {
        handleModeChange("real");
      } else if (e.key.toLowerCase() === "b") {
        handleModeChange("model");
      } else if (e.key.toLowerCase() === "d") {
        handleModeChange("diff");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [compact, handleModeChange, togglePlay]);

  // Preload waveform envelopes lazily so real Vox AC30 traces display cleanly
  useEffect(() => {
    return () => {
      stopSources();
      void ctxRef.current?.close();
    };
  }, [stopSources]);

  const progressPct = duration > 0 ? (currentTime / duration) * 100 : 0;

  return (
    <div className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      {/* Header row */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--border-subtle)] px-4 py-3 sm:px-5">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <Volume2 className="h-4 w-4 shrink-0 text-[var(--sig-real)]" strokeWidth={1.75} aria-hidden="true" />
          <p className="text-sm font-semibold text-[var(--fg-primary)]">{title}</p>
          {badgeText && (
            <span className="whitespace-nowrap rounded-sm border border-[var(--border-strong)] bg-[var(--bg-well)] px-2 py-0.5 text-[11px] font-medium text-[var(--sig-pass)]">
              {badgeText}
            </span>
          )}
        </div>

        <div className="flex items-center gap-3">
          {!compact && (
            <span className="hidden text-xs text-[var(--fg-muted)] sm:inline">
              <kbd className="tabular rounded border border-[var(--border-strong)] px-1.5 py-0.5 text-[11px] text-[var(--fg-secondary)]">Space</kbd>{" "}
              <kbd className="tabular rounded border border-[var(--border-strong)] px-1.5 py-0.5 text-[11px] text-[var(--fg-secondary)]">A</kbd>{" "}
              <kbd className="tabular rounded border border-[var(--border-strong)] px-1.5 py-0.5 text-[11px] text-[var(--fg-secondary)]">B</kbd>{" "}
              <kbd className="tabular rounded border border-[var(--border-strong)] px-1.5 py-0.5 text-[11px] text-[var(--fg-secondary)]">D</kbd>
            </span>
          )}
          {onOpenFullReview && (
            <button
              type="button"
              onClick={onOpenFullReview}
              className="cursor-pointer text-xs font-medium text-[var(--ax-lime)] underline-offset-4 hover:underline"
            >
              Details
            </button>
          )}
        </div>
      </div>

      {/* Controls & waveform */}
      <div className={`px-4 py-4 sm:px-5 ${compact ? "space-y-3" : "space-y-4"}`}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={togglePlay}
              disabled={loading}
              aria-label={isPlaying ? "Pause A/B audition" : "Play A/B audition"}
              className={`flex h-10 w-10 cursor-pointer items-center justify-center rounded-full transition-colors disabled:opacity-60 ${
                compact
                  ? "border border-[var(--ax-lime-border)] bg-[var(--ax-lime-soft)] text-[var(--ax-lime)] hover:bg-[var(--ax-lime)] hover:text-[var(--ax-ink-on-lime)]"
                  : "bg-[var(--ax-lime)] text-[var(--ax-ink-on-lime)] hover:bg-[var(--ax-lime-hover)]"
              }`}
            >
              {isPlaying ? (
                <Pause className="h-4 w-4 fill-current" aria-hidden="true" />
              ) : (
                <Play className="ml-0.5 h-4 w-4 fill-current" aria-hidden="true" />
              )}
            </button>

            {/* Sample-synchronous A / B / Diff selector */}
            <div
              role="group"
              aria-label="Audio comparison source"
              className="inline-flex rounded-sm border border-[var(--border-strong)] bg-[var(--bg-well)] p-0.5"
            >
              <button
                type="button"
                aria-pressed={mode === "real"}
                onClick={() => handleModeChange("real")}
                className={`cursor-pointer whitespace-nowrap rounded-sm px-2.5 py-1.5 text-xs font-semibold transition-colors sm:px-3 ${
                  mode === "real"
                    ? "bg-[var(--sig-real)] text-[#09121a]"
                    : "text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
                }`}
              >
                <span>A · Real</span>
                <span className="hidden sm:inline"> Amp</span>
              </button>
              <button
                type="button"
                aria-pressed={mode === "model"}
                onClick={() => handleModeChange("model")}
                className={`cursor-pointer whitespace-nowrap rounded-sm px-2.5 py-1.5 text-xs font-semibold transition-colors sm:px-3 ${
                  mode === "model"
                    ? compact
                      ? "border border-[var(--ax-lime-border)] bg-[var(--ax-lime-soft)] text-[var(--ax-lime)]"
                      : "bg-[var(--ax-lime)] text-[var(--ax-ink-on-lime)]"
                    : "text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
                }`}
              >
                <span>B · </span>
                <span className="hidden sm:inline">Neural </span>
                <span>Model</span>
              </button>
              <button
                type="button"
                aria-pressed={mode === "diff"}
                onClick={() => handleModeChange("diff")}
                className={`cursor-pointer whitespace-nowrap rounded-sm px-2.5 py-1.5 text-xs font-semibold transition-colors sm:px-3 ${
                  mode === "diff"
                    ? "bg-[var(--fg-primary)] text-[var(--bg-ground)]"
                    : "text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
                }`}
              >
                <span>Δ Diff</span>
                <span className="hidden sm:inline">erence</span>
              </button>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span className="tabular text-xs text-[var(--fg-secondary)]">
              {formatClock(currentTime)} / {formatClock(duration)}
            </span>
            <button
              type="button"
              aria-pressed={loop}
              aria-label="Toggle loop playback"
              onClick={() => setLoop((v) => !v)}
              className={`flex h-8 w-8 cursor-pointer items-center justify-center rounded-md border transition-colors ${
                loop
                  ? "border-[var(--ax-lime-border)] bg-[var(--ax-lime-soft)] text-[var(--ax-lime)]"
                  : "border-[var(--border-subtle)] text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]"
              }`}
            >
              <Repeat className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
            </button>
          </div>
        </div>

        {/* Interactive dual-trace waveform scrubber */}
        <div
          role="slider"
          tabIndex={0}
          aria-label="Audition playback position"
          aria-valuemin={0}
          aria-valuemax={Math.round(duration)}
          aria-valuenow={Math.round(currentTime)}
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            handleScrub((e.clientX - rect.left) / rect.width);
          }}
          onKeyDown={(e) => {
            if (e.key === "ArrowRight") handleScrub(Math.min(1, (currentTime + 1) / duration));
            if (e.key === "ArrowLeft") handleScrub(Math.max(0, (currentTime - 1) / duration));
          }}
          className={`relative w-full cursor-pointer overflow-hidden rounded-md border border-[var(--border-subtle)] bg-[var(--bg-well)] ${
            compact ? "h-12" : "h-20"
          }`}
        >
          <svg
            viewBox={`0 0 ${WAVE_BARS * 8} 80`}
            preserveAspectRatio="none"
            className="h-full w-full"
            aria-hidden="true"
          >
            {/* Center zero line */}
            <line x1="0" y1="40" x2={WAVE_BARS * 8} y2="40" stroke="#252b33" strokeWidth="1" />
            {realWave.map((amp, i) => {
              const x = i * 8 + 2;
              const hReal = amp * 34;
              const hModel = (modelWave[i] ?? amp) * 34;
              const passed = (i / WAVE_BARS) * 100 <= progressPct;
              return (
                <g key={i}>
                  <rect
                    x={x}
                    y={40 - hReal}
                    width="2.6"
                    height={hReal * 2}
                    rx="0.5"
                    fill="#38bdf8"
                    opacity={mode === "real" ? (passed ? 0.95 : 0.72) : mode === "diff" ? 0.55 : 0.58}
                  />
                  <rect
                    x={x + 3.0}
                    y={40 - hModel}
                    width="2.6"
                    height={hModel * 2}
                    rx="0.5"
                    fill="#b8f200"
                    opacity={mode === "model" ? (passed ? 0.95 : 0.75) : mode === "diff" ? 0.85 : 0.42}
                  />
                </g>
              );
            })}
          </svg>
          {/* Playhead */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute bottom-0 top-0 w-[2px] bg-[var(--fg-primary)]"
            style={{ left: `${progressPct}%` }}
          />
        </div>

        {/* Minimal trace legend & error status */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span role="status" aria-live="polite" className="text-[var(--fg-secondary)]">
            {loadError ? (
              <span className="text-[var(--sig-err)]">{loadError}</span>
            ) : loading ? (
              "Loading audio…"
            ) : mode === "real" ? (
              "Real Amp"
            ) : mode === "model" ? (
              "Neural Model"
            ) : (
              "Difference (Real − Model)"
            )}
          </span>
          <div className="flex items-center gap-3 text-[11px] text-[var(--fg-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-xs bg-[var(--sig-real)]" aria-hidden="true" />
              <span>Real</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-xs bg-[var(--ax-lime)]" aria-hidden="true" />
              <span>Model</span>
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
