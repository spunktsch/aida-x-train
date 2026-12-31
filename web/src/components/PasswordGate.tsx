"use client";

import { useState } from "react";
import { AlertTriangle, ArrowRight, Eye, EyeOff, Loader2, Lock } from "lucide-react";
import { loginStudio } from "@/lib/api";

interface PasswordGateProps {
  onUnlocked: () => Promise<void> | void;
}

export function PasswordGate({ onUnlocked }: PasswordGateProps) {
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!password.trim()) {
      setError("Please enter the access password.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      await loginStudio(password);
      await onUnlocked();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Incorrect access password.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-[var(--bg-ground)] px-4 py-12">
      <div className="w-full max-w-sm space-y-6 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6 sm:p-8">
        <div className="flex items-center gap-3">
          <svg width="28" height="28" viewBox="0 0 26 26" aria-hidden="true" className="shrink-0">
            <rect width="26" height="26" rx="5" fill="#13161a" stroke="#343c47" strokeWidth="1" />
            <path d="M5.5 18.5L10 7.5H12.2L15.4 18.5H13.1L11.1 10.7L7.9 18.5H5.5Z" fill="#b8f200" />
            <path d="M15.2 7.5H17.6L19.1 11.2L20.7 7.5H22.8L20.1 13L23 18.5H20.6L18.9 14.7L17.2 18.5H15L17.9 13L15.2 7.5Z" fill="#f3f5f7" />
          </svg>
          <div>
            <h1 className="text-lg font-semibold leading-tight tracking-[-0.01em] text-[var(--fg-primary)]">
              AIDA-X Studio
            </h1>
            <p className="text-xs text-[var(--fg-secondary)]">Private test access</p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-1.5">
            <label htmlFor="studio-access-password" className="block text-xs font-medium text-[var(--fg-secondary)]">
              Access password
            </label>
            <div className="relative">
              <Lock
                className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--fg-muted)]"
                strokeWidth={1.75}
                aria-hidden="true"
              />
              <input
                id="studio-access-password"
                name="password"
                type={showPassword ? "text" : "password"}
                autoComplete="current-password"
                autoFocus
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Enter password"
                className="min-h-12 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-well)] pl-10 pr-11 text-base text-[var(--fg-primary)] placeholder:text-[var(--fg-muted)]"
              />
              <button
                type="button"
                onClick={() => setShowPassword((v) => !v)}
                aria-label={showPassword ? "Hide password" : "Show password"}
                className="absolute right-2 top-1/2 inline-flex h-9 w-9 -translate-y-1/2 cursor-pointer items-center justify-center rounded-md text-[var(--fg-muted)] hover:text-[var(--fg-primary)]"
              >
                {showPassword ? <EyeOff className="h-4 w-4" aria-hidden="true" /> : <Eye className="h-4 w-4" aria-hidden="true" />}
              </button>
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="flex items-center gap-2 rounded-sm border border-[var(--sig-err)]/40 bg-[var(--sig-err-soft)] px-3.5 py-2.5 text-xs text-[var(--fg-primary)]"
            >
              <AlertTriangle className="h-4 w-4 shrink-0 text-[var(--sig-err)]" strokeWidth={1.75} aria-hidden="true" />
              <span>{error}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="chamfer-cta inline-flex min-h-12 w-full cursor-pointer items-center justify-center gap-2 bg-[var(--ax-lime)] px-5 py-2.5 text-sm font-semibold text-[var(--ax-ink-on-lime)] transition-colors hover:bg-[var(--ax-lime-hover)] disabled:opacity-60"
          >
            {submitting && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
            <span>{submitting ? "Checking…" : "Unlock Studio"}</span>
            {!submitting && <ArrowRight className="h-4 w-4" aria-hidden="true" />}
          </button>
        </form>
      </div>
    </div>
  );
}
