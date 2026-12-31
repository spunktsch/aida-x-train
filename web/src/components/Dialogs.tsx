"use client";

import { useEffect, useId, useRef } from "react";
import { AlertTriangle, CheckCircle2, History, X } from "lucide-react";
import type { JobSummary } from "@/lib/studio-data";

function useNativeDialog(open: boolean, onClose: () => void, allowLightDismiss = true) {
  const ref = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (open && !el.open) {
      el.showModal();
    } else if (!open && el.open) {
      el.close();
    }
  }, [open]);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    const handleClose = () => {
      el.returnValue = "";
      onClose();
    };
    el.addEventListener("close", handleClose);

    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = el.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = allowLightDismiss && isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (allowLightDismiss && pressedOutside && isOutside(e)) {
        el.close();
      }
      pressedOutside = false;
    };

    el.addEventListener("pointerdown", onPointerDown);
    el.addEventListener("pointerup", onPointerUp);
    return () => {
      el.removeEventListener("close", handleClose);
      el.removeEventListener("pointerdown", onPointerDown);
      el.removeEventListener("pointerup", onPointerUp);
    };
  }, [allowLightDismiss, onClose]);

  return ref;
}

interface JobHistoryDialogProps {
  open: boolean;
  onClose: () => void;
  jobs: JobSummary[];
  onOpenJob: (job: JobSummary) => void;
}

export function JobHistoryDialog({ open, onClose, jobs, onOpenJob }: JobHistoryDialogProps) {
  const dialogRef = useNativeDialog(open, onClose, true);
  const titleId = useId();

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      {...({ closedby: "any" } as Record<string, string>)}
      className="drawer-right"
    >
      <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-6 py-4">
        <div className="flex items-center gap-2.5">
          <History className="h-4 w-4 text-[var(--ax-lime)]" strokeWidth={1.75} aria-hidden="true" />
          <h1 id={titleId} className="text-base font-semibold text-[var(--fg-primary)]">
            Recent Models
          </h1>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close recent models"
          className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-md text-[var(--fg-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--fg-primary)]"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <div className="flex-1 divide-y divide-[var(--border-subtle)] overflow-y-auto px-6 py-2">
        {jobs.map((job) => (
          <button
            key={job.jobId}
            type="button"
            onClick={() => {
              onOpenJob(job);
              onClose();
            }}
            className="flex w-full cursor-pointer items-center justify-between gap-4 py-4 text-left transition-colors hover:bg-[var(--bg-elevated)]/50"
          >
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-[var(--fg-primary)]">{job.title}</p>
              <p className="mt-0.5 text-xs text-[var(--fg-secondary)]">{job.createdAt}</p>
            </div>
            <div className="shrink-0">
              {job.status === "completed" ? (
                <span className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--sig-pass)]">
                  <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Ready</span>
                </span>
              ) : (
                <span className="text-xs font-medium text-[var(--ax-lime)]">{job.status}</span>
              )}
            </div>
          </button>
        ))}
      </div>
    </dialog>
  );
}

interface CancelConfirmDialogProps {
  open: boolean;
  onClose: () => void;
  onConfirmCancel: () => void;
}

export function CancelConfirmDialog({ open, onClose, onConfirmCancel }: CancelConfirmDialogProps) {
  const dialogRef = useNativeDialog(open, onClose, true);
  const titleId = useId();

  return (
    <dialog ref={dialogRef} aria-labelledby={titleId} {...({ closedby: "any" } as Record<string, string>)}>
      <div className="space-y-4 p-6">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[var(--sig-warn)]" aria-hidden="true" />
          <div className="space-y-1.5">
            <h1 id={titleId} className="text-base font-semibold text-[var(--fg-primary)]">
              Stop training?
            </h1>
            <p className="text-sm text-[var(--fg-secondary)]">
              This cancels the current cloud training run. You can start a new capture anytime.
            </p>
          </div>
        </div>

        <div className="flex items-center justify-end gap-3 pt-2">
          <button
            type="button"
            onClick={() => {
              onConfirmCancel();
              onClose();
            }}
            className="cursor-pointer rounded-md border border-[var(--sig-err)]/50 bg-[var(--sig-err-soft)] px-4 py-2 text-sm font-semibold text-[var(--fg-primary)] hover:bg-[var(--sig-err)]/25"
          >
            Stop Training
          </button>
          <button
            type="button"
            autoFocus
            onClick={onClose}
            className="cursor-pointer rounded-md bg-[var(--ax-lime)] px-4 py-2 text-sm font-semibold text-[var(--ax-ink-on-lime)] hover:bg-[var(--ax-lime-hover)]"
          >
            Keep Going
          </button>
        </div>
      </div>
    </dialog>
  );
}
