"use client";

import { useState } from "react";
import { Check, ChevronDown } from "lucide-react";
import type { StepId } from "@/lib/studio-data";

export interface RouteStation {
  id: StepId;
  index: string;
  label: string;
  done: boolean;
}

interface SignalRouteProps {
  stations: RouteStation[];
  activeStep: StepId;
  onSelectStep: (step: StepId) => void;
}

export function SignalRoute({ stations, activeStep, onSelectStep }: SignalRouteProps) {
  const [mobileExpanded, setMobileExpanded] = useState(false);
  const activeIdx = stations.findIndex((s) => s.id === activeStep);

  return (
    <nav
      aria-label="Capture pipeline progress"
      className="border-b border-[var(--border-subtle)] bg-[var(--bg-shell)]"
    >
      <div className="mx-auto max-w-5xl px-4 py-3.5 sm:px-6">
        {/* Desktop 4-station schematic signal corridor */}
        <ol className="hidden md:flex md:items-center md:justify-between">
          {stations.map((station, idx) => {
            const isActive = station.id === activeStep;
            const canClick = station.done || isActive || idx === 0 || idx <= activeIdx + 1;

            return (
              <li
                key={station.id}
                className={`relative flex items-center ${idx < stations.length - 1 ? "flex-1" : "shrink-0"}`}
              >
                {idx < stations.length - 1 && (
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute left-[30px] right-0 top-[14px] flex items-center"
                  >
                    <svg viewBox="0 0 200 10" preserveAspectRatio="none" className="h-2.5 w-full">
                      <line
                        x1="0"
                        y1="5"
                        x2="200"
                        y2="5"
                        stroke={station.done ? "#22c55e" : isActive ? "#4b5563" : "#2c333d"}
                        strokeWidth="2"
                        strokeDasharray={station.done ? undefined : "5 4"}
                      />
                    </svg>
                  </span>
                )}

                <button
                  type="button"
                  disabled={!canClick}
                  aria-current={isActive ? "step" : undefined}
                  onClick={() => canClick && onSelectStep(station.id)}
                  className={`group relative z-10 flex flex-col items-start pr-4 text-left transition-colors duration-150 ${
                    canClick ? "cursor-pointer" : "cursor-not-allowed"
                  }`}
                >
                  <span className="flex items-center gap-2">
                    <span
                      className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full border-2 transition-colors duration-200 ${
                        isActive
                          ? "border-[var(--ax-lime)] bg-[var(--bg-shell)] ring-2 ring-[var(--ax-lime-soft)]"
                          : station.done
                            ? "border-[var(--sig-pass)] bg-[var(--sig-pass)] text-[var(--bg-shell)]"
                            : "border-[var(--border-strong)] bg-[var(--bg-shell)] group-hover:border-[var(--fg-secondary)]"
                      }`}
                    >
                      {station.done && !isActive ? (
                        <Check className="h-3.5 w-3.5" strokeWidth={2.5} aria-hidden="true" />
                      ) : (
                        <span
                          className={`h-2 w-2 rounded-full ${
                            isActive ? "bg-[var(--ax-lime)]" : "bg-[var(--border-strong)]"
                          }`}
                        />
                      )}
                    </span>
                    <span
                      className={`tabular bg-[var(--bg-shell)] px-1 text-[11px] font-semibold ${
                        isActive
                          ? "text-[var(--ax-lime)]"
                          : station.done
                            ? "text-[var(--sig-pass)]"
                            : "text-[var(--fg-muted)]"
                      }`}
                    >
                      {station.index}
                    </span>
                  </span>

                  <span
                    className={`mt-1.5 block whitespace-nowrap text-[13px] font-semibold leading-tight ${
                      isActive || station.done
                        ? "text-[var(--fg-primary)]"
                        : "text-[var(--fg-secondary)] group-hover:text-[var(--fg-primary)]"
                    }`}
                  >
                    {station.label}
                  </span>
                </button>
              </li>
            );
          })}
        </ol>

        {/* Mobile interactive corridor toggle */}
        <div className="md:hidden">
          <button
            type="button"
            aria-expanded={mobileExpanded}
            aria-controls="mobile-signal-route-list"
            onClick={() => setMobileExpanded((v) => !v)}
            className="flex w-full cursor-pointer items-center justify-between gap-3 py-0.5 text-left"
          >
            <div className="flex min-w-0 items-center gap-2.5">
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border-2 border-[var(--ax-lime)] bg-[var(--bg-shell)]">
                <span className="h-2 w-2 rounded-full bg-[var(--ax-lime)]" />
              </span>
              <p className="truncate text-sm font-semibold text-[var(--fg-primary)]">
                <span className="tabular mr-1.5 text-[var(--ax-lime)]">
                  {stations[activeIdx]?.index}
                </span>
                {stations[activeIdx]?.label}
              </p>
            </div>

            <div className="flex shrink-0 items-center gap-2">
              <div className="flex items-center gap-1" aria-hidden="true">
                {stations.map((s, idx) => (
                  <span
                    key={s.id}
                    className={`h-1.5 rounded-full transition-all ${
                      idx === activeIdx
                        ? "w-5 bg-[var(--ax-lime)]"
                        : s.done
                          ? "w-2 bg-[var(--sig-pass)]"
                          : "w-2 bg-[var(--border-strong)]"
                    }`}
                  />
                ))}
              </div>
              <ChevronDown
                className={`h-4 w-4 text-[var(--fg-secondary)] transition-transform ${
                  mobileExpanded ? "rotate-180" : ""
                }`}
                aria-hidden="true"
              />
            </div>
          </button>

          {mobileExpanded && (
            <ol
              id="mobile-signal-route-list"
              className="mt-2.5 space-y-1 border-t border-[var(--border-subtle)] pt-2.5"
            >
              {stations.map((station, idx) => {
                const isActive = station.id === activeStep;
                const canClick = station.done || isActive || idx === 0 || idx <= activeIdx + 1;
                return (
                  <li key={station.id}>
                    <button
                      type="button"
                      disabled={!canClick}
                      aria-current={isActive ? "step" : undefined}
                      onClick={() => {
                        if (canClick) {
                          onSelectStep(station.id);
                          setMobileExpanded(false);
                        }
                      }}
                      className={`flex w-full items-center justify-between gap-3 rounded-md px-2.5 py-2 text-left text-xs ${
                        isActive
                          ? "bg-[var(--ax-lime-soft)] text-[var(--fg-primary)]"
                          : canClick
                            ? "text-[var(--fg-secondary)] hover:bg-[var(--bg-surface)] hover:text-[var(--fg-primary)]"
                            : "cursor-not-allowed text-[var(--fg-muted)]"
                      }`}
                    >
                      <span className="flex items-center gap-2 font-medium">
                        <span className="tabular text-[var(--ax-lime)]">{station.index}</span>
                        <span>{station.label}</span>
                      </span>
                      {station.done && <Check className="h-3.5 w-3.5 text-[var(--sig-pass)]" aria-hidden="true" />}
                    </button>
                  </li>
                );
              })}
            </ol>
          )}
        </div>
      </div>
    </nav>
  );
}
