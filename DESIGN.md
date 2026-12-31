---
name: AIDA-X Cloud Studio
description: Calm obsidian studio workspace with AIDA-X acid-lime signal routing and sample-synchronous A/B auditioning.
colors:
  obsidian-ground: "#111315"
  obsidian-shell: "#0c0e10"
  obsidian-surface: "#171a1e"
  obsidian-elevated: "#1d2127"
  obsidian-well: "#13161a"
  hairline-subtle: "#252b33"
  hairline-strong: "#343c47"
  porcelain-ink: "#f3f5f7"
  studio-steel: "#a2acb8"
  telemetry-slate: "#8b96a3"
  aida-lime: "#b8f200"
  aida-lime-hover: "#c9ff24"
  aida-ink-on-lime: "#101214"
  signal-cyan: "#38bdf8"
  status-pass: "#22c55e"
  status-warn: "#f59e0b"
  status-error: "#ef4444"
typography:
  headline:
    fontFamily: "Public Sans, system-ui, -apple-system, sans-serif"
    fontSize: "2rem"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "-0.02em"
  title:
    fontFamily: "Public Sans, system-ui, -apple-system, sans-serif"
    fontSize: "1rem"
    fontWeight: 600
    lineHeight: 1.35
    letterSpacing: "-0.01em"
  body:
    fontFamily: "Public Sans, system-ui, -apple-system, sans-serif"
    fontSize: "0.9375rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "Public Sans, system-ui, -apple-system, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 600
    lineHeight: 1.3
  telemetry:
    fontFamily: "JetBrains Mono, ui-monospace, SFMono-Regular, monospace"
    fontSize: "0.75rem"
    fontWeight: 500
    lineHeight: 1.4
    fontFeature: "\"tnum\" 1"
rounded:
  xs: "2px"
  sm: "4px"
  md: "6px"
  lg: "8px"
  full: "9999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "16px"
  lg: "24px"
  xl: "32px"
components:
  button-primary:
    backgroundColor: "{colors.aida-lime}"
    textColor: "{colors.aida-ink-on-lime}"
    typography: "{typography.label}"
    padding: "8px 20px"
    height: "44px"
  button-primary-hover:
    backgroundColor: "{colors.aida-lime-hover}"
  button-secondary:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.porcelain-ink}"
    typography: "{typography.label}"
    rounded: "{rounded.md}"
    padding: "8px 14px"
  input-field:
    backgroundColor: "{colors.obsidian-well}"
    textColor: "{colors.porcelain-ink}"
    typography: "{typography.body}"
    rounded: "{rounded.md}"
    padding: "10px 12px"
    height: "48px"
  panel-surface:
    backgroundColor: "{colors.obsidian-surface}"
    textColor: "{colors.porcelain-ink}"
    rounded: "{rounded.sm}"
    padding: "20px"
---

# Design System: AIDA-X Cloud Studio

## Overview

**Creative North Star: "The Calm Signal Corridor"**

AIDA-X Cloud Studio pairs the disciplined legibility of a schematic wayfinding corridor with the unmistakable matte-obsidian and acid-lime identity of AIDA-X audio hardware. Musicians operate this tool beside a DAW in dim tracking rooms and check progress on a phone away from the desk, so glare, visual clutter, and faux-hardware ornament are systematically refused.

Every surface relies on quiet tonal stepping across neutral obsidian grays, 1px hairline structure, and crisp 45°/90° schematic geometry. Saturated color appears strictly where it carries signal or action meaning — never as decorative glow, gradient wash, or background chrome.

**Key Characteristics:**
- Matte obsidian charcoal layering (`#0c0e10` shell, `#111315` ground, `#171a1e` panels, `#13161a` recessed wells) with zero neon blur halos.
- Signature AIDA-X Acid-Lime (`#b8f200`) reserved exclusively for primary progression controls, the active station on the 5-station Signal Route, and the Neural Model (`B`) audio trace.
- Cool Studio Cyan (`#38bdf8`) paired cleanly for the Real Amp (`A`) hardware reference signal and schematic registration accents.
- Calm single-focus step-by-step progression anchored by a permanent 5-station schematic route bar (`01`–`05`).

## Colors

A restrained dark-studio palette built on neutral obsidian tiers so AIDA-X Lime and Studio Cyan communicate signal state instantly at WCAG AA contrast (`≥ 4.5:1` on all body and metadata text).

### Primary
- **AIDA-X Acid-Lime** (`#b8f200`): Primary progression CTAs (`Choose Files`, `Start Cloud GPU Training`, `Download .aidax`), active Signal Route station ring/index, Neural Model (`B`) waveform trace, and keyboard `:focus-visible` outlines. Paired with **Obsidian Ink on Lime** (`#101214`, >14:1 contrast).
- **AIDA-X Acid-Lime Hover** (`#c9ff24`): Hover state for solid primary buttons.

### Secondary
- **Studio Signal Cyan** (`#38bdf8`): Real hardware amp (`A · Real Amp`) reference waveform trace, DI Input role badge, passband SNR readout, and schematic dropzone registration corner.

### Status & Semantics
- **Studio Pass Green** (`#22c55e`): Completed Signal Route stations and connectors, passing ESR (`< 2%`), and verified RTNeural / 0 NaN checks.
- **Headroom Caution Amber** (`#f59e0b`): Non-blocking audio warnings (stereo downmix, sample-rate conversion, CPU→GPU block notice) and usable ESR (`2–5%`).
- **Clipping Signal Red** (`#ef4444`): Blocking audio errors, clipping alerts, invalid inputs (`:user-invalid`), and `VOID` cancelled phase stamps.

### Neutral
- **Obsidian Shell** (`#0c0e10`): Sticky topbar, 5-station Signal Route rail, and footer chrome.
- **Obsidian Ground** (`#111315`): Primary workspace canvas.
- **Obsidian Surface** (`#171a1e`): Primary panels, capture dropzone, form groups, and A/B player frame.
- **Obsidian Elevated** (`#1d2127`): Interactive hover fills and secondary control surfaces.
- **Obsidian Well** (`#13161a`): Recessed inputs, waveform track well, code logs, and segmented switch tracks.
- **Hairline Subtle / Strong** (`#252b33` / `#343c47`): Structural 1px borders separating regions without drop-shadow clutter.
- **Porcelain Ink** (`#f3f5f7`): Primary headings, button labels, and active readouts.
- **Studio Steel** (`#a2acb8`): Secondary prose and form labels (`> 7.5:1` on surface).
- **Telemetry Slate** (`#8b96a3`): Footer copy, placeholders, and inactive station sublabels (`> 5.7:1` on surface).

### Named Rules
**The Quarantined Signal Rule.** Neutral obsidian owns 90%+ of every viewport; AIDA-X Acid-Lime (`#b8f200`) and Studio Cyan (`#38bdf8`) appear only on primary progression actions, active route nodes, and real-vs-model signal traces.

**The Honest Route State Rule.** A Signal Route connector only turns Pass Green (`#22c55e`) once its preceding station is actually complete; unconnected or idle stations stay neutral hairline gray.

## Typography

**UI & Headings:** `Public Sans` (weights 400, 500, 600, 700, self-hosted via `next/font/google`) — crisp geometric-humanist sans with steady x-height suited for dense studio controls and long-session clarity.
**Data & Telemetry:** `JetBrains Mono` (weights 400, 500, 600) with mandatory `font-variant-numeric: tabular-nums` — strictly reserved for measurements (`1.48%`, `18.31 dB`, `48.0 kHz`, `-3.0 dBFS`, `01`–`05` station codes, epoch counters, and file sizes), never used as decorative prose.

### Hierarchy
- **Step Headline** (600, `28px` mobile / `32px` desktop, `1.2` line-height, `-0.02em` tracking): Single active step heading (`tabIndex={-1}` focus target on transitions).
- **Section Title** (600, `14px`–`16px`, `1.35` line-height): Panel and dialog headings (`h1` inside native `<dialog>`).
- **Body Copy** (400, `15px` / `0.9375rem`, `1.5` line-height, `66ch` max measure): Instructional copy and status descriptions.
- **Control Label** (600, `12px`–`14px`, `1.3` line-height): Buttons, station names, and radio titles.
- **Telemetry Readout** (500/600 mono `tabular-nums`, `11px`–`20px`): Live counters, dBFS peaks, ESR %, and phase receipts.

## Layout

- **Shared Corridor Width:** Header, 5-Station Signal Route, active `<main>` workspace, and footer all lock to `max-w-6xl` (`1152px`) with `16px` mobile / `24px` desktop horizontal padding (`px-4 sm:px-6`).
- **Single-Focus Rhythm:** One active step occupies `<main>` at a time (`space-y-6` / `space-y-7`, `32px` vertical page padding), keeping spacing tight inside related groups (`8px`–`12px`) and generous between distinct sections (`24px`–`28px`).
- **Responsive Breakpoints:** `sm` (`640px`), `md` (`768px` — expands the 5-Station Signal Route from collapsible mobile corridor to full horizontal 5-station track), `lg` (`1024px` — 4-column CPU tier grid and 3:2 spectral fidelity + verification split).

## Elevation & Depth

Flat tonal layering with 1px hairline borders carries all resting hierarchy on the workspace canvas; drop shadows appear strictly on top-layer `<dialog>` overlays.

**Shadow Vocabulary:**
- `none` (default): All workspace panels, tables, and form containers rely on `#111315 → #171a1e → #1d2127` tonal stepping and `#252b33` / `#343c47` 1px seams.
- `0 24px 64px rgba(0, 0, 0, 0.65)`: Reserved exclusively for native modal `<dialog>` overlays over `rgba(7, 9, 12, 0.76)` backdrop.

## Shapes

- **45°/90° Schematic Signature:** Primary progression actions (`Choose Files →`) use an 8px 45° diagonal chamfer (`clip-path: polygon(8px 0, 100% 0, 100% calc(100% - 8px), calc(100% - 8px) 100%, 0 100%, 0 8px)`), and the capture dropzone carries opposing 45° SVG corner registration brackets (Acid-Lime top-left, Studio Cyan bottom-right).
- **Crisp Panel Framing:** Workspace panels and the A/B audition deck use tight architectural corners (`4px` / `rounded-sm`), inputs and secondary buttons use `6px` (`rounded-md`), and Signal Route station nodes + play buttons are true circles (`9999px`).

## Components

### 5-Station Signal Route (`SignalRoute`)
Signature schematic wayfinder uniting step progress, clickable navigation, and station numbering (`01`–`05`) along a dedicated horizontal rail.
- **Desktop:** 5 evenly distributed stations spanning `max-w-6xl`; 2px schematic track lines run dashed gray (`#2c333d`) for upcoming legs and solid Pass Green (`#22c55e`) strictly when the preceding station is completed. Active node displays a double-ring Acid-Lime interchange marker.
- **Mobile (`< 768px`):** Collapses into an interactive expandable corridor header (`aria-expanded`) showing active station index, title, step progress dots, and full reachable station list on tap.

### Primary Chamfered CTA (`button-primary`)
High-contrast Acid-Lime (`#b8f200`) action with Obsidian ink (`#101214`), `44px`–`48px` min-height, `8px` 45° diagonal chamfer, and trailing directional arrow (`→`). Hover shifts cleanly to `#c9ff24`; disabled reduces opacity to `0.45` with `cursor-not-allowed`.

### Sample-Synchronous A/B/Δ Audition Player (`AbAuditionPlayer`)
Web Audio API dual-buffer player with click-free 12ms gain crossfade between `A · Real Amp` (`#38bdf8`), `B · Neural Model` (`#b8f200`), and `Δ Difference` (phase-inverted `target - model`).
- **Compact Mode (Step 2 Demo):** Uses calm tinted/outlined Acid-Lime controls (`rgba(184, 242, 0, 0.11)`) so the primary Capture CTA above retains visual dominance.
- **Full Mode (Step 5 Review):** Solid Acid-Lime Play control, full keyboard shortcuts (`Space`, `A`, `B`, `D`), and tall 80px dual-trace waveform scrubber with visible A/B legend.

### Native `<dialog>` Drawers & Confirmations (`Dialogs`)
Top-layer native `<dialog>` elements opened via `showModal()` with scroll-contained `::backdrop`, light-dismiss (`closedby="any"` + pointer fallback), `Esc` handling, and automatic focus restoration. Destructive confirmations (`CancelConfirmDialog`) put `autoFocus` on the safe **Keep Training** action.

### Accessible Studio Form Controls
Native `<fieldset>`/`<legend>` radio cards (`has-[:checked]`), `48px` minimum tap height inputs (`font-size: 16px` preventing iOS zoom), `:user-invalid` error borders (never premature `:invalid`), and `aria-pressed` password unmask toggles.

## Do's and Don'ts

### Do:
- **Do** keep `Choose Files` or the active step's forward progression as the single solid `#b8f200` CTA per viewport.
- **Do** format every ESR %, SNR dB, sample rate, duration, and epoch counter with `.tabular` (`JetBrains Mono` + `tabular-nums`).
- **Do** pair every color status indicator (`#22c55e`, `#f59e0b`, `#ef4444`) with an explicit text label and Lucide icon (`strokeWidth={1.75}`).
- **Do** label client-side preview or replay flows explicitly whenever no live FastAPI / Cloud Run backend is connected.

### Don't:
- **Don't** place kickers or eyebrows above headings, or draw one-sided accent stripes on rounded boxes.
- **Don't** use nested cards inside cards, faux-hardware rotary knobs, neon glow halos, or gradient text.
- **Don't** paint a Signal Route connector green while its preceding station is incomplete.
- **Don't** drop muted body/footer contrast below `4.5:1` (`#8b96a3` is the floor on dark surfaces).
