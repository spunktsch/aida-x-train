# PRD-03: AIDA-X Cloud Studio — Kostengünstiges Web-UI auf Google Cloud mit Edge-Impulse-Backend

- **Status:** Draft (bereit für `/impeccable` UI-Design & Implementierung)
- **Autor:** spunktsch
- **Datum:** 2026-12-31
- **Repository:** `spunktsch/aida-x-train`
- **Verwandte PRDs:** [PRD-01: RunPod Training Pipeline](./PRD-01-runpod-training-pipeline.md), [PRD-02: Upload Portal & Ecosystem](./PRD-02-upload-portal-ecosystem.md)

---

## 1. Vision & Produktziel

Gitarrist:innen und Bassist:innen sollen eigene Verstärker- und Pedal-Captures (`input.wav` + `target.wav` bzw. mehrere Gain-Stufen) **ohne Python, ohne Terminal, ohne Colab und ohne eigene GPU** in ein spielfertiges, RTNeural-verifiziertes **`.aidax`-Modell** verwandeln können.

Der Trick für extrem niedrige Betriebskosten (**\$0–\$5 / Monat** auf Google Cloud):
- **Kein GPU-Hosting durch den Betreiber:** Das eigentliche PyTorch-Training läuft per **BYOK („Bring Your Own Key“)** auf dem **kostenlosen Edge-Impulse-Account (Tesla T4 GPU)** des jeweiligen Users über den offiziellen / geforkten AIDA-X Custom Learning Block.
- **Google Cloud übernimmt ausschließlich das dünne, blitzschnelle UI + Orchestrierung (Scale-to-Zero):**
  - **Cloud Run (Service):** Modernes Web-UI + FastAPI-Backend (skaliert bei Leerlauf auf 0 Instanzen).
  - **Cloud Storage (GCS):** Direkter Browser-Upload großer WAV-Dateien (100–500 MB) per **V4 Signed URL** mit automatischer 24-Stunden-Löschung (Lifecycle Rule).
  - **Cloud Run Jobs:** Asynchroner CPU-Worker pro Trainingslauf (`prepare` → CBOR → `upload` → `generate-features` → `train` → `poll` → `download` → Metadaten-Patch), abgerechnet auf die Sekunde ohne Timeout-Probleme.
  - **Firestore (Native Mode, Free Tier):** Job-Status, Live-Epochen-Metriken, Fehlerdiagnosen und temporäre Download-Referenzen.

---

## 2. Zielgruppen & Nutzerbedürfnisse

1. **Gitarrist:in / Bassist:in im Homestudio (Primärzielgruppe):**
   - Nimmt zu Hause per Re-Amp-Box `input.wav` + `target.wav` auf (z. B. mit Standard-AIDA-X- oder NAM-Testsignal).
   - Will **keine 21 Hyperparameter** verstehen — will 3 klare Entscheidungen (*Instrument*, *Qualität/CPU-Bedarf*, *Name/Metadaten*), einen ruhigen Fortschritts-Screen, einen **sofortigen A/B-Hörvergleich** (*Echter Amp* vs. *Neural Model*) und den fertigen `.aidax`-Download.
2. **Capture-Creator / Power-User (Sekundärzielgruppe):**
   - Will auch **parametrische Modelle** (1–2 Regler, z. B. `Gain` über 3–5 WAV-Dateien) trainieren, optionale Reaper-Region-`.csv` hochladen und im aufklappbaren *Studio Advanced*-Bereich (`Pre-Emphasis`, `Alignment`, `Epochen`, `Silence-Gate`) feintunen.

---

## 3. Scope & Abgrenzung (MVP vs. Später)

### Im Scope (MVP v1.0)
- **Kein Account-Zwang zum Loslegen:** Anonyme Browser-Session (optional Google Sign-In via Firebase Auth für Geräte-übergreifende Job-Historie).
- **Geführtes 2-Minuten-Edge-Impulse-Onboarding:** Einmaliges Klonen des AIDA-X-Referenzprojekts + Einfügen des `EI_STUDIO_API_KEY` + sofortiger Live-Verbindungstest (`ei.cli check` → zeigt Projekt-ID, GPU-Status & Block-Schema grün/rot).
- **Drag-&-Drop Capture-Analyzer:**
  - Erkennt automatisch **Snapshot** (1 Target-WAV) vs. **Parametric** (mehrere Gain-WAVs wie `g3.wav`, `*-12.wav`, `*_GAIN_5.wav`, bis zu `MAX_EI_PARAMS = 2`).
  - Prüft clientseitig/serverseitig Samplerate (44.1 / 48 kHz), Kanäle (Mono/Stereo-Warnung), Dateigröße, Peak/Clipping-Warnung und **MD5-Auto-Erkennung** von Standard-AIDA-X-/NAM-Testdateien (automatische CSV-Zuordnung!).
- **Presets statt Parameter-Overload:**
  - *Light* (`LSTM-12`, niedrigste CPU für MOD Dwarf / Hardware-Pedale)
  - *Standard* (`LSTM-16`, ausgewogen)
  - *High* (`LSTM-20`, Standard-Empfehlung)
  - *Desktop* (`LSTM-40` / `LSTM-48`, höchste Detailtreue)
  - Instrument-Auswahl: *6-String Guitar* (`awlp`) vs. *7-String / Bass* (`cwlp`)
- **Live-Training-Monitor:**
  - 5-Phasen-Fortschritt (`1. Vorbereiten` → `2. Upload zu EI` → `3. Features` → `4. GPU-Training` → `5. Auswertung & Export`)
  - Live-Epochen-Chart (**Train Loss** & **Val ESR / SNR dB**) + geschätzte Restzeit + Abbrechen-Button (`ei.cli cancel`).
- **Studio-Ergebnis-Ansicht (A/B-Audition & Download):**
  - **Nahtloser Web-Audio A/B-Player:** Synchrones Umschalten per Button oder `Space` / `A` / `B` zwischen `Original Amp (preview_target.wav)` und `Neural Model (preview_pred.wav)` mit Wellenform & Loop-Auswahl.
  - **Qualitäts-Scorecard:** Gesamt-ESR (%), SNR (dB), Passband-SNR (250 Hz–5 kHz), Frequenzband-Auflösung (`spectral_snr.png` oder interaktives Chart).
  - **1-Klick-Download** der validierten, sauber benannten `.aidax`-Datei (RTNeural-geprüft, 0 NaN/Inf, echte Amp-Metadaten, Lizenz `CC BY-NC 4.0` als Default).

### Nicht im Scope (MVP v1.0 — bewusst auf v1.1 / v2 verschoben)
- WaveNet A1/A2 Training (folgt in v1.1 über eigenen Custom Learning Block oder in v2 über hybrides RunPod-Backend aus PRD-01).
- Öffentliche Community-Modellbibliothek / Social Features (siehe PRD-02).
- Live-Gitarren-Echtzeit-Processing im Browser per WASM.
- Dauerhafte Speicherung von User-WAVs (> 24h) oder User-API-Keys auf dem Server.

---

## 4. Design- & UX-Spezifikation (Input für `/impeccable`)

### 4.1 Ästhetische Richtung & Markenidentität
- **Look & Feel:** *Boutique Modern Audio Hardware trifft präzises Studio-Messinstrument* — inspiriert von modernen DAW-Plugins (FabFilter, Neural DSP, Ableton, Teenage Engineering Dark UI), **kein** generisches lila/blaues SaaS-Template.
- **Farbsystem (Dark-First Studio-Theme):**
  - Primärer Hintergrund: tiefes Studio-Anthrazit (`#0E1013`), Karten/Panels: gedämpftes Schiefergrau (`#16191F`), Haarlinien-Rahmen (`rgba(255,255,255,0.08)`).
  - Primärer Akzent: warmes Röhren-Amber / Kupfer (`#F59E0B` / `#FF8A00`) für aktive Aktionen, Gain-Indikatoren und Model-Kurven.
  - Sekundärer Signal-Akzent: kühles Oszilloskop-Cyan (`#38BDF8`) für Original-Amp / DI-Referenz im A/B-Vergleich.
  - Status-Semantik: Studio-LED-Grün (`#22C55E` für ESR < 2 % / „Studio Grade“), Amber (`#F59E0B` für 2–5 %), Signal-Rot (`#EF4444` für Clipping / Fehler / ESR > 5 %).
- **Typografie:**
  - Klare geometrische Sans-Serif für UI-Texte + **Tabellarische Monospace-Ziffern (`tabular-nums`)** für alle Messwerte (`1.48%`, `18.31 dB`, `48.0 kHz`, `Epoch 142/250`, Zeitanzeigen), damit nichts beim Live-Update springt.
- **Bedienprinzipien:**
  - **Progressive Disclosure:** 90 % der User sehen nur den klaren 3-Schritt-Flow. Experten-Parameter (`Pre-Emphasis`, `Alignment`, `Silence-Gate`, `Epochen`, `Learning Rate`, `Reaper CSV`) bleiben sauber hinter einem aufklappbaren *Advanced*-Accordion.
  - **Ruhige Klarheit statt Textwände:** Jede Fehlermeldung erklärt konkret *was passiert ist* und *wie man es mit einem Klick behebt* (z. B. Clipping erkannt, unterschiedliche Samplerate, ungültiger EI-Key, CPU statt GPU im EI-Block).
  - **Mobile-tauglich fürs Monitoring:** Upload passiert primär am Desktop/Laptop (DAW-Rechner), aber der **Live-Training-Screen & A/B-Player** müssen auf dem Smartphone perfekt funktionieren (User startet am PC und checkt Fortschritt auf dem Handy!).

### 4.2 Zentrale Screens & User Journey

```mermaid
flowchart LR
    A["1. Landing & EI-Connect\n(API-Key prüfen / 2-Min-Guide)"] --> B["2. Capture Drop & Setup\n(WAVs, Metadaten, Preset)"]
    B --> C["3. Live Training Monitor\n(5 Phasen, Live-ESR-Chart, ETA)"]
    C --> D["4. Studio Review & Export\n(A/B Audio-Player, SNR-Spektrum, .aidax)"]
```

#### Screen 1: Header & Edge-Impulse-Verbindungsstatus (persistent, kompakt)
- Schlanke Topbar mit Produktlogo (**AIDA-X Cloud Studio**), Status-Pill für die Edge-Impulse-Verbindung (`Verbunden · Projekt #1203157 · Tesla T4 GPU` oder `Edge Impulse verbinden`) und Zugriff auf die eigene **Job-Historie** (Slide-over Drawer).
- Klick auf `Edge Impulse verbinden` öffnet einen **kompakten 3-Schritt-Onboarding-Drawer**:
  1. Button „Referenzprojekt klonen“ (`https://studio.edgeimpulse.com/public/836188/live`, öffnet neuen Tab).
  2. Kurzhinweis mit Screenshot-Vorschau: *Dashboard → Keys → Add Admin Key*.
  3. Passwortfeld für `ei_...` + Button **„Verbindung prüfen“** (ruft `/api/ei/verify` auf, zeigt sofort Projekt-ID, Block-Version `0.1.1-beta` und GPU-Status; Key wird standardmäßig nur im `sessionStorage` des Browsers gehalten — optional mit Opt-in für `localStorage`).

#### Screen 2: Capture-Workspace (Single-Page 2-Spalten-Layout auf Desktop, gestapelt mobil)
- **Linke Spalte — Audio Capture Dropzone:**
  - Großzügige, taktile Drop-Zone für `input.wav` + 1 bis 5 Target-WAVs (+ optional `input.csv`).
  - Nach Drop: sofortige Dateiliste mit automatisch erkannten Badges:
    - **Modus-Badge:** `SNAPSHOT` oder `PARAMETRIC (5 Gain-Stufen: 0.00 → 1.00)`
    - **Audio-Health-Check:** Samplerate (`48 kHz`), Dauer (`10:45 min`), Peak (`-3.0 dBFS`, grün) oder Warnung bei Clipping (`0.0 dBFS`), Längen-Abweichung oder fehlender `input.wav`.
    - **CSV-Status:** `Standard AIDA-X/NAM erkannt (Auto-Split)` / `Eigene input.csv` / `Auto 80/10/10 Split`.
  - Visuelle Upload-Fortschrittsbalken pro Datei (direkt zu GCS per Signed URL, mit Abbrechen-Option).
- **Rechte Spalte — Modell- & Gear-Konfiguration:**
  - **Qualitäts-Karten (Radio-Cards mit CPU- & Dauer-Indikator):**
    - `Light (LSTM-12)` — Ultra-niedrige CPU (Hardware-Pedale) · ~12 Min.
    - `Standard (LSTM-16)` — Ausgewogen · ~18 Min.
    - `High (LSTM-20)` — *Empfohlen* · ~25 Min.
    - `Desktop (LSTM-40)` — Maximale Detailtreue (DAW) · ~35 Min.
  - **Instrument-Toggle:** `Gitarre (6-Saiter · awlp)` | `7-Saiter / Bass (cwlp)`
  - **Gear-Metadaten (kompaktes 2×2-Grid):** Hersteller (`Vox`), Modell (`AC30`), Kanal (`Normal`), Typ (`Amp Head` / `Full Rig` / `Preamp` / `Pedal`), Lizenz-Selector (Default: `CC BY-NC 4.0`).
  - **Aufklappbar „Erweiterte Studio-Optionen“:** Alignment (`Auto` / `Aus`), Pre-Emphasis (`auto` / `awlp` / `cwlp` / `none`), Epochen (`250`), Silence-Gate (`1e-7`), Custom Author-Tag.
  - **Primärer CTA:** Großer, kontrastreicher Button **„Cloud-Training auf GPU starten“** (inkl. ehrlicher Zeitschätzung, z. B. *„~5 Min. Upload/Features + ~25 Min. Tesla T4 Training“*).

#### Screen 3: Live-Training-Monitor (eigene teilbare URL `/jobs/:jobId`)
- **Horizontaler 5-Phasen-Stepper:** `1. Audio-Analyse & CBOR` → `2. Edge Impulse Upload` → `3. DSP Features` → `4. GPU-Training` → `5. Auswertung & Export` (jede Phase mit exakter Dauer, z. B. `21 s`, `4m 56s`).
- **Hero-Metriken (3 große KPI-Karten mit `tabular-nums`):**
  - **Aktuelle Epoche:** `142 / 250` + Fortschrittsbalken + Restzeit
  - **Beste Val-ESR:** `1.44 %` *(grünes Qualitäts-Badge: „Ausgezeichnet“)*
  - **Bestes SNR:** `18.42 dB` + aktuelle Learning Rate (`6.25e-04`)
- **Interaktives Live-Chart (2 Ansichten umschaltbar oder nebeneinander):**
  - Logarithmischer Loss/ESR-Verlauf (`Train Loss` in Cyan, `Val ESR` in Amber, horizontale Best-Linie) + LR-Stufen.
- **Kollabierbares Live-Log-Terminal** (standardmäßig eingeklappt auf 3 letzte Zeilen, aufklappbar für Neugierige/Debugging).
- **Sekundäraktionen:** „Link kopieren“ (Tab kann geschlossen werden, Job läuft in Cloud Run Jobs weiter!) und „Training abbrechen“ (mit Bestätigungsdialog).

#### Screen 4: Studio-Ergebnis & A/B-Hörcheck
- **Hero-Header:** Amp-Titel (`Vox AC30 · Normal · Full Rig`), Gesamt-Qualitäts-Badge (`1.48 % ESR · 18.31 dB SNR`), Dateiname nach AIDA-X-Standard (`vox_ac30_normal_high_snapshot_full_rig_USER.aidax`) und **primärer Download-Button (`.aidax`)**.
- **Interaktiver A/B-Audio-Player (Herzstück des Ergebnis-Screens!):**
  - Lädt `preview_target.wav` (Echter Amp) und `preview_pred.wav` (Neural Model) synchron in die **Web Audio API**.
  - **Nahtloser Echtzeit-Umschalter** ohne Knackser/Zeitversatz: großer Toggle **`[ A · Echter Amp ]`** ↔ **`[ B · Neural Model ]`** (+ Tastenkürzel `Space` = Play/Pause, `A`/`B` oder `Tab` = Umschalten), optionaler **`Δ Differenz`-Modus** (invertiert Phase, um den reinen Restfehler zu hören!).
  - Wellenform-Scrubbing + Loop-Toggle.
- **Spektrale Analyse-Karte:**
  - Darstellung der Frequenzband-Treue (`Sub-Bass <80 Hz`, `Bass 80–250 Hz`, `Body & Mitten 250–1000 Hz`, `Presence & Bite 1–5 kHz`, `Cabinet >5 kHz`) als horizontale Studio-Meter-Balken + `spectral_snr.png`-Ansicht.
- **Validierungs-Checkliste (Vertrauensanker):**
  - `✓ RTNeural Deployability bestanden`
  - `✓ 0 NaN / Inf Gewichte`
  - `✓ Kausalität (CAUSAL_MARGIN ≥ 2)`
  - `✓ Lizenz: CC BY-NC 4.0 eingebettet`
- **Sekundäre Aktionen:** „Neues Capture trainieren“, „Preview-WAVs herunterladen“, „Metadaten anpassen & neu laden“.

---

## 5. Funktionale Anforderungen (Backend & Pipeline)

| ID | Anforderung | Technische Basis im Repo |
| :--- | :--- | :--- |
| **FR-01** | **EI-Verbindungstest & Auto-Konfiguration:** API prüft `EI_STUDIO_API_KEY`, leitet `project_id` ab, validiert Block-Schema (`0.1.1-beta`), setzt `processor=gpu` falls auf `cpu`, und meldet konkrete Fix-Hinweise. | `ei/cli.py` (`cmd_check`, `set-processor`, `configure-impulse`) |
| **FR-02** | **Direkter GCS-Upload per Signed URL:** Browser fordert pro WAV/CSV eine V4 Signed Upload URL an (`POST /api/uploads/sign`), lädt direkt nach GCS (`gs://<bucket>/uploads/<jobId>/...`) und umgeht so das 32-MB-Limit von Cloud Run. | Google Cloud Storage Signed URLs (PUT, Content-Type-Restriktion, max. 500 MB/Datei) |
| **FR-03** | **Automatische Capture-Analyse:** Erkennt Snapshot vs. Parametric (bis 2 Knobs), prüft WAV-Header (SR, Kanäle, Dauer, Clipping), MD5-Hash bekannter Testsignale und baut eine valide **Schema-v1-Config** (`"version": 1`). | `updated_capture_files.py` (`parse_session`, `build_v1_config`), `core/config.py` |
| **FR-04** | **Kausale Datensatz-Aufbereitung:** Nutzt zwingend `core.dataset.prepare` mit unserem `CAUSAL_MARGIN >= 2`-Vorzeichen-Fix, ±4-Sample-Drift-Guard und piece-bounded CBOR-Windows (`ei/dataset.py`), niemals über Region-Grenzen hinweg. | `core/dataset/prepare.py`, `ei/dataset.py` |
| **FR-05** | **Asynchrone Job-Ausführung auf Cloud Run Jobs:** Startet pro Training eine isolierte Cloud-Run-Job-Execution. Der Worker führt `configure-impulse → prepare → upload → generate-features → train → poll → download` aus und schreibt alle 5–10 s Live-Updates (Phase, Epoche, `train`, `val`, `lr`) in Firestore. | Cloud Run Jobs API, `ei/cli.py`, Firestore |
| **FR-06** | **Metadaten-Patch & RTNeural-Integritätsprüfung:** Nach `download` werden Amp-Metadaten (`gear_make`, `gear_model`, `channel`, `geartype`, `license: "CC BY-NC 4.0"`, `esr`, `snr_db`) in `model.aidax` eingetragen, strenge JSON/NaN-Prüfung + RTNeural-Deployability-Check durchgeführt und der kanonische Dateiname erzeugt. | `rename_and_copy_aidax.py` (`load_and_validate_aidax`, `extract_model_info`), `core/models` |
| **FR-07** | **Artefakt-Auslieferung & Auto-Cleanup:** `model.aidax`, `preview_target.wav`, `preview_pred.wav`, `spectral_snr.png` und `metrics.json` werden nach `gs://<bucket>/artifacts/<jobId>/` geschrieben und per kurzlebiger Signed Download URL (15 Min.) ausgeliefert. GCS Lifecycle Rules löschen Roh-WAVs nach **24 h** und Artefakte nach **14 Tagen**. | Google Cloud Storage Lifecycle Policy |
| **FR-08** | **Job-Abbruch:** User kann laufende Jobs abbrechen (`POST /api/jobs/:id/cancel`) → ruft `ei.cli cancel` auf und beendet die Cloud-Run-Job-Execution sauber. | `ei/cli.py` (`cmd_cancel`), Cloud Run Jobs Cancel API |
| **FR-09** | **Eigener EI Custom Learning Block (optionales Upgrade v1.1):** Aktualisiertes `Dockerfile.ei` + `ei/parameters.json` mit unserem `input_silence_threshold`-Gate, NaN-Guards und `scheduler_patience = 20..25`. | `Dockerfile.ei`, `ei/train.py`, `core/train.py` |

---

## 6. Google-Cloud-Architektur & Kostenschätzung

### 6.1 Architekturdiagramm (GCP Scale-to-Zero)

```mermaid
flowchart TB
    User["Browser (React + Tailwind + Web Audio A/B)"]
    CR_Web["Google Cloud Run Service\n(FastAPI + Static SPA)\nScale-to-Zero · 1 vCPU / 512 MB"]
    GCS["Google Cloud Storage\n• uploads/ (TTL 24h)\n• artifacts/ (TTL 14d)"]
    FS["Cloud Firestore (Native)\nJob-Status · Live-Epochen · Metriken"]
    CR_Job["Google Cloud Run Job\n(Python Worker · 1 vCPU / 2 GB RAM)\ncore.dataset.prepare + ei.cli"]
    EI["Edge Impulse Cloud\n(User BYOK · Tesla T4 GPU)\nAIDA-X Custom Learning Block"]

    User -- "1. HTTPS API + SSE / Firestore" --> CR_Web
    User -- "2. Direct WAV Upload\n(V4 Signed URL)" --> GCS
    CR_Web -- "3. Job anlegen & starten" --> FS
    CR_Web -- "4. Trigger Execution\n(ephemerer EI-Key)" --> CR_Job
    CR_Job -- "5. WAVs laden" --> GCS
    CR_Job -- "6. CBOR Upload · Features · GPU Train" --> EI
    CR_Job -- "7. Live-Epochen schreiben" --> FS
    EI -- "8. model.aidax + Previews + SNR-Plot" --> CR_Job
    CR_Job -- "9. Artefakte speichern" --> GCS
    User -- "10. Signed Download & A/B Stream" --> GCS
```

### 6.2 Realistische Google-Cloud-Kosten (sehr günstig!)

| GCP-Dienst | Nutzung (Beispiel: **100 Trainings / Monat**, ~250 MB WAVs/Run) | Free Tier | Geschätzte Kosten / Monat |
| :--- | :--- | :--- | :---: |
| **Cloud Run Service** (UI + API) | ~10.000 Requests, Scale-to-Zero (`min-instances=0`) | 2 Mio. Req + 180k vCPU-s gratis | **\$0,00** |
| **Cloud Run Jobs** (Worker, 1 vCPU, ~35 Min./Job) | 100 × 2.100 s = 210k vCPU-s (davon 180k im Free Tier!) | 180k vCPU-s + 360k GiB-s gratis | **~\$1–\$3** |
| **Cloud Storage (GCS)** (Standard, `europe-west3` / `us-central1`) | Roh-WAVs (24h TTL ≈ <1 GB avg) + Artefakte (14d TTL ≈ <1 GB) | 5 GB (`us-central1`) gratis | **\$0,00 – \$0,50** |
| **Cloud Firestore (Native)** | ~200 Schreibvorgänge/Job = 20k Writes/Monat | 20k Writes + 50k Reads **pro Tag** gratis | **\$0,00** |
| **Edge Impulse GPU (Tesla T4)** | Läuft über kostenlosen Developer-Account des Users (BYOK) | User-seitig gratis | **\$0,00** |
| **Gesamt (Betreiber)** | **100 komplette GPU-Trainings / Monat** | — | **~\$1 – \$4 / Monat** |

> [!TIP]
> **Noch günstiger bei >500 Jobs/Monat:** Wenn der Worker in Phase 4 (*GPU-Training*) nicht aktiv 30 Min. in einem Cloud-Run-Job pollt, sondern Cloud Scheduler / Cloud Tasks alle 15 s leichtgewichtig den EI-Status über den Cloud-Run-Service abfragt und erst bei `finished` einen kurzen 30-Sekunden-Download-Job startet, sinken die Cloud-Run-Job-Kosten auf **< \$0,003 pro Training** (praktisch komplett im Free Tier!). Für MVP v1.0 ist der durchgehende Cloud-Run-Job aber deutlich einfacher zu bauen und kostet trotzdem nur ~2 Cent pro Run.

---

## 7. Datenmodell & API-Vertrag

### 7.1 Firestore-Dokument (`jobs/{jobId}`)

```json
{
  "jobId": "job_20261231_9f4a2c",
  "ownerSessionId": "sess_...",
  "status": "training",
  "phase": "train",
  "createdAt": "2026-12-31T13:37:00Z",
  "updatedAt": "2026-12-31T13:55:12Z",
  "capture": {
    "mode": "snapshot",
    "samplerate": 48000,
    "durationSeconds": 665.0,
    "files": ["input.wav", "target.wav", "input.csv"],
    "csvSource": "uploaded"
  },
  "config": {
    "preset": "high",
    "unitType": "LSTM",
    "hiddenSize": 20,
    "instrument": "guitar",
    "preFilt": "awlp",
    "align": false,
    "epochs": 250,
    "metadata": {
      "gearMake": "Vox",
      "gearModel": "AC30",
      "channel": "Normal",
      "gearType": "Full Rig",
      "license": "CC BY-NC 4.0",
      "author": "SPUNKTSCH"
    }
  },
  "progress": {
    "currentEpoch": 142,
    "totalEpochs": 250,
    "bestValEsr": 0.014393,
    "bestValSnrDb": 18.42,
    "currentLr": 0.000625,
    "eiJobId": 58034581,
    "phaseDurationsSec": { "prepare": 21, "upload": 296, "features": 166 }
  },
  "history": [
    { "epoch": 1, "train": 2.115, "val": 0.172, "lr": 0.0025 }
  ],
  "result": {
    "testEsr": 0.014766,
    "testSnrDb": 18.31,
    "passbandSnrDb": 18.09,
    "canonicalFilename": "vox_ac30_normal_high_snapshot_full_rig_SPUNKTSCH.aidax",
    "artifacts": {
      "model": "artifacts/job_.../model.aidax",
      "previewTarget": "artifacts/job_.../preview_target.wav",
      "previewPred": "artifacts/job_.../preview_pred.wav",
      "spectralSnr": "artifacts/job_.../spectral_snr.png",
      "metrics": "artifacts/job_.../metrics.json"
    }
  },
  "error": null
}
```

### 7.2 REST- & Streaming-Endpoints (FastAPI)

| Methode & Pfad | Zweck |
| :--- | :--- |
| `POST /api/ei/verify` | Prüft den übermittelten `X-EI-API-Key` (Projekt-ID, GPU-Status, Block-Schema) — speichert den Key **nicht**. |
| `POST /api/uploads/sign` | Erstellt eine neue `jobId` + GCS V4 Signed PUT URLs für die ausgewählten WAV/CSV-Dateien. |
| `POST /api/jobs/{jobId}/analyze` | Liest Header der hochgeladenen WAVs aus GCS (Range-Reads!), erkennt Snapshot/Parametric, Clipping & Standard-MD5. |
| `POST /api/jobs/{jobId}/start` | Validiert Config, startet Cloud-Run-Job-Execution (übergibt `X-EI-API-Key` ausschließlich per ephemerer Execution-Env-Override, niemals in Firestore/Logs). |
| `GET /api/jobs/{jobId}` | Liefert aktuellen Job-Status, Metriken, History & bei Abschluss frische 15-Min.-Signed-Download-URLs. |
| `GET /api/jobs/{jobId}/stream` | Server-Sent Events (SSE) für Echtzeit-Fortschritt, Epochen & Log-Zeilen. |
| `POST /api/jobs/{jobId}/cancel` | Bricht aktiven EI-Job + Cloud-Run-Job-Execution ab. |
| `GET /api/jobs` | Listet Jobs der aktuellen Session/des eingeloggten Users. |

---

## 8. Sicherheit & Datenschutz

1. **Zero-Persistence für Edge-Impulse-API-Keys:**
   - Der `EI_STUDIO_API_KEY` wird **niemals** in Firestore, GCS, Logs oder URLs gespeichert.
   - Er wird per HTTPS-Header (`X-EI-API-Key`) gesendet, ausschließlich als ephemeres Env-Override an die einmalige Cloud-Run-Job-Execution übergeben und im Log-Stream aktiv maskiert.
2. **Upload-Härtung:**
   - Signed URLs erlauben nur `audio/wav`, `audio/x-wav`, `text/csv`, max. 500 MB/Datei, max. 7 Dateien pro Job.
   - Rate-Limiting pro IP/Session (z. B. max. 3 parallele Starts / 20 Starts pro Tag).
3. **Automatische Datenlöschung:**
   - GCS Bucket Lifecycle Policy löscht `uploads/` automatisch nach **24 Stunden** und `artifacts/` nach **14 Tagen** — keine DSGVO-Altlasten, keine wachsenden Speicherkosten.
4. **Modell-Integrität & Lizenz-Compliance (`AGENTS.md`):**
   - Jede ausgelieferte `.aidax`-Datei durchläuft `load_and_validate_aidax` (striktes JSON, 0 NaN/Inf) und den RTNeural-Deployability-Check.
   - Default-Lizenz in den Modell-Metadaten ist immer `CC BY-NC 4.0`, sofern der User im UI nichts anderes auswählt.

---

## 9. Umsetzungsplan (Phasen)

### Phase 1 — Design & Clickable UI mit `/impeccable` (1–2 Tage)
- Erstellen des Frontend-Projekts (`web/`, React + Vite + Tailwind + Web Audio A/B-Player) basierend auf Abschnitt 4 dieses PRDs.
- Alle 4 Screens (EI-Onboarding-Drawer, Capture-Drop & Setup, Live-Training-Monitor, Studio-Review mit A/B-Player & Spektral-Metern) mit realistischen Mock-Daten (inkl. echter Vox-AC30-Werte `1.48 % ESR / 18.31 dB SNR`) visuell und interaktiv abnehmen.

### Phase 2 — FastAPI-Backend & lokaler End-to-End-Test (2 Tage)
- `cloud/api/` (FastAPI) + `cloud/worker/` (nutzt direkt `core/`, `ei/`, `updated_capture_files.py`, `rename_and_copy_aidax.py`).
- Lokaler Modus (`STORAGE_BACKEND=local`) zum vollständigen Testen ohne GCP-Deploy.

### Phase 3 — Google-Cloud-Deployment (`gcloud` / Terraform, 1 Tag)
- 1 gemeinsames Multi-Stage-`Dockerfile` (baut Frontend + Python-App) → Deployment als **Cloud Run Service** + **Cloud Run Job** + **GCS Bucket** (mit 24h/14d Lifecycle) + **Firestore** in `europe-west3` (Frankfurt) oder `us-central1`.
- Budget-Alert in Google Cloud Billing auf **\$5 / \$10** setzen.

### Phase 4 — Upgrade v1.1 (Optional)
- Eigener Edge-Impulse Custom Learning Block (mit unserem `input_silence_threshold`-Gate, `scheduler_patience = 25`, NaN-Guards und optional WaveNet).
- Optionaler Google-Sign-In (Firebase Auth) + direktes „In Google Drive speichern“.

---

## 10. Akzeptanzkriterien (Definition of Done für MVP)

- [ ] Ein Erstnutzer ohne Python-Kenntnisse kann in **< 3 Minuten** sein geklontes Edge-Impulse-Projekt verbinden, `input.wav` + `target.wav` (250 MB) per Drag & Drop hochladen und ein Training starten.
- [ ] Das Browser-Tab kann während des ~30-minütigen Trainings geschlossen und über die Job-URL jederzeit wieder geöffnet werden, ohne den Fortschritt zu verlieren.
- [ ] Nach Abschluss lassen sich `Original Amp` und `Neural Model` im Browser **sample-synchron und knackfrei A/B-vergleichen**.
- [ ] Die heruntergeladene `.aidax`-Datei hat 0 NaN/Inf, valide Amp-Metadaten, Standard-Lizenz `CC BY-NC 4.0`, besteht den RTNeural-Check und lädt direkt im AIDA-X Plugin.
- [ ] Roh-WAVs werden nach 24 h automatisch aus GCS gelöscht; der monatliche GCP-Betrieb bleibt bei 100 Runs unter **\$5**.
