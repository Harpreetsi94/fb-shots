# FB-Shots

[![CI](https://github.com/Harpreetsi94/fb-shots/actions/workflows/ci.yml/badge.svg)](https://github.com/Harpreetsi94/fb-shots/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Topics](https://img.shields.io/badge/topics-video%20editing%2C%20ffmpeg%2C%20shorts-red.svg)](https://github.com/Harpreetsi94/fb-shots/topics)

**Free, fully local AI-assisted video clipper for YouTube Shorts / Reels / TikTok.**

FB-Shots takes a long video (or a YouTube link), finds the most interesting moments
with a motion-first scoring engine, and exports square `1920x1920` clips with smart
reframing and scene-aligned cut points.

No API keys. No cloud services. No paid subscriptions. Everything runs on your machine.

---

## Table of Contents

- [Features](#features)
- [Screens](#screens)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [Option A — Desktop GUI](#option-a--desktop-gui)
  - [Option B — Command Line](#option-b--command-line)
- [How It Works](#how-it-works)
- [Scoring Profiles](#scoring-profiles)
- [CLI Reference](#cli-reference)
- [Output](#output)
- [GPU Acceleration](#gpu-acceleration)
- [YouTube Bot-Check / Cookies](#youtube-bot-check--cookies)
- [Project Structure](#project-structure)
- [Tips & Troubleshooting](#tips--troubleshooting)
- [Legal & Ethical Use](#legal--ethical-use)
- [License](#license)

---

## Features

### Core engine (`fbshots_v5.py`)

- **Motion-first highlight detection** — ranks windows by sustained motion energy, motion
  variance and action-beat peaks instead of naive keyword matching. Static cutscene dialogue
  is pushed down automatically.
- **Smart reframing** — the crop window *tracks* the active content (motion + contrast
  saliency) with a smoothed, speed-limited pan, instead of sitting dead-centre.
- **Scene-aware boundaries** — clip start/end points snap to real scene transitions so cuts
  land on a natural beat.
- **Duration variety** — each clip gets a slightly different length so a batch does not look
  machine-generated.
- **Hook bonus** — rewards a strong line near the opening or closing of a clip.
- **Multiple scoring profiles** — `gta6`, `gaming`, `high-cpm`, `general`.
- **Whisper transcription** (optional) — `faster-whisper` with automatic CUDA/CPU selection.
- **GPU accelerated** — NVDEC hardware decode, batched PyTorch motion analysis, NVENC encode,
  with automatic CPU fallback at every stage.
- **Live progress** — per-stage progress bars and a detailed JSON report.
- **Dry-run mode** — preview the clip plan without exporting a single file.

### Desktop GUI (`fb_studio.py`)

- Drag & drop a video onto the window (Windows shell OLE, or `tkinterdnd2` if installed).
- **YouTube source mode** — paste a link, fetch metadata, see available qualities, download up
  to 4K, then clip it.
- **Cookie source selector** — browser cookies or a `cookies.txt` file to get past YouTube's
  "sign in to confirm you're not a bot" wall.
- **Batch queue** — line up multiple videos and process them one after another; queued items
  automatically get their own output sub-folder.
- **Every CLI option exposed** as a labelled control with live tooltips and sensible defaults.
- **Colour-coded live console** with a copy-log button.
- **Live stage progress**: transcription → audio → motion → scenes → selection → export.
- **Results table** showing each clip's window, duration, score and reason — double-click to play.

---

## Screens

> The GUI uses a dark theme with a blue accent (`FB-Shots Studio`, `1240x920`).

**Controls** — source (local file or YouTube URL), output folder, clip settings, scoring
profile, gameplay tuning, transcription and export options on the left; live pipeline
progress, console and results on the right.

![FB-Shots Studio controls](docs/studio-controls.png)

**Status** — a run in progress: pipeline stage bars on the right, colour-coded console log
showing the selected clip windows, scores and per-clip motion metrics, and live export
progress.

![FB-Shots Studio status](docs/studio-status.png)

---

## Requirements

| Requirement | Notes |
|---|---|
| **Python 3.10+** | 3.11+ recommended |
| **FFmpeg + FFprobe** | Must be on `PATH`. `winget install Gyan.FFmpeg` |
| **faster-whisper** | Transcription (optional — skip with `--no-transcription`) |
| **PyTorch** | Optional, for CUDA-accelerated motion analysis |
| **yt-dlp** | Only needed for YouTube sources |

FFmpeg is looked up on `PATH` first, then these fallbacks:

- `C:\ffmpeg\bin\`
- `%USERPROFILE%\scoop\apps\ffmpeg\current\bin\`
- `C:\ProgramData\chocolatey\bin\`

---

## Installation

```bash
git clone https://github.com/Harpreetsi94/fb-shots.git
cd fb-shots

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

`requirements.txt` covers the engine (`faster-whisper`, `tqdm`, `numpy`), GPU acceleration
(`torch`), YouTube downloads (`yt-dlp`) and the optional GUI drag & drop (`tkinterdnd2`).

> **PyTorch note** — the default PyPI wheel is CPU-only. For NVIDIA GPU acceleration install
> the CUDA build that matches your driver from <https://pytorch.org/get-started/locally/>.
> The engine works fine without a GPU; it just falls back to CPU paths.

> The GUI uses the Python standard-library `tkinter` module. On Linux install it with
> `sudo apt install python3-tk`.

---

## Quick Start

### Option A — Desktop GUI

```bash
python fb_studio.py
```

1. Pick **Local file** or **YouTube URL** as the source.
2. (YouTube only) Paste the link → **Fetch info** → choose a quality → optionally
   **Download only** first.
3. Set the **number of clips**, **duration range**, and **scoring profile**.
4. Choose an **output folder**.
5. Press **▶ Start** and watch the stage bars fill up.

### Option B — Command Line

```bash
# 5 clips, 30s target, motion-primary GTA-6 profile
python fbshots_v5.py input.mp4 --clips 5 --target-duration 30

# Any game — generic gameplay vocabulary, no transcription (fastest path)
python fbshots_v5.py input.mp4 --profile gaming --no-transcription

# Talking-head / commentary footage — keyword-niche scoring
python fbshots_v5.py input.mp4 --profile high-cpm --clips 8

# Preview the plan without exporting
python fbshots_v5.py input.mp4 --dry-run
```

---

## How It Works

```
        ┌──────────────┐
        │  1. INPUT    │  local file  OR  YouTube URL (yt-dlp → cache)
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │ 2. TRANSCRIBE│  faster-whisper  (optional — CUDA or CPU)
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │ 3. AUDIO     │  FFmpeg → mono PCM → RMS energy in dBFS
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │ 4. MOTION    │  NVDEC decode → 160x90 grayscale → batched
        │   ANALYSIS   │  PyTorch saliency projection (CUDA) or numpy (CPU)
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │ 5. SCENES    │  FFmpeg `select=gt(scene,...)` → cut timestamps
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │ 6. SELECTION │  score windows → dedupe → enforce non-overlap
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │ 7. REFRAME   │  smoothed, speed-limited pan path → crop x(t)
        └──────┬───────┘
               ▼
        ┌──────────────┐
        │ 8. EXPORT    │  h264_nvenc / libx264 → 1920x1920 MP4 + AAC
        └──────────────┘
```

### Why motion-first?

Measured against real GTA-6 open-world footage, keyword scoring picked the wrong moments
outright:

```
transcript words ....................... 1,455
"drive" occurrences .................... 1
words matching any gaming term .......... ~2%

frames WITH dialogue (static cutscenes) . mean motion = 14.9
frames WITHOUT dialogue (live gameplay) . mean motion = 21.8
```

The speech in gameplay footage is *character dialogue* ("Jason", "Bancroft", "Dobbs"), not
narration — so keywords mean very little. Motion energy turned out to be a far stronger
signal, which is why v5 inverted the model: **motion is primary, dialogue is secondary**.

---

## Scoring Profiles

| Profile | Primary signal | Vocabulary used | Best for |
|---|---|---|---|
| `gta6` | Motion | generic gameplay + GTA-6 specific (diving, wrecks, Leonida, Bancroft…) | GTA-6 / open-world footage with underwater & coastal content |
| `gaming` | Motion | generic gameplay only (vehicles, combat, world, hype) | Any game, any genre |
| `high-cpm` | Keywords | finance, tech, health, education, motivation niches | Talking-head, commentary, finance/tech explainers |
| `general` | Keywords | broad speech (no finance & health niches) | General narration, podcasts, vlogs |

Motion-primary scoring combines:

- **Sustained motion** — live gameplay keeps the frame moving (dominant term).
- **Peak motion** — a good clip contains an actual *action beat*, not just busy background.
- **Motion variance** — action is spiky and irregular; a static conversation has near-zero
  variance.
- **Active fraction** — penalises windows that are mostly static.
- **Dialogue penalty** — measured *relative* to the source's own dialogue density, so
  continuous narration does not cancel the motion signal.
- **Static penalty** — motion below `--static-cutoff` is treated as a cutscene.

---

## CLI Reference

### Input & output

| Flag | Default | Description |
|---|---|---|
| `video` | *(required)* | Path to the input video file |
| `--output` | `shorts_output` | Output directory (created automatically) |
| `--clips` | `5` | Number of clips to produce |
| `--min-duration` | `15.0` | Minimum clip length in seconds |
| `--max-duration` | `58.0` | Maximum clip length in seconds |
| `--target-duration` | `34.0` | Ideal clip length (Shorts sweet spot) |

### Scoring

| Flag | Default | Description |
|---|---|---|
| `--profile` | `gta6` | `gta6`, `gaming`, `high-cpm`, `general` |
| `--min-score` | `5.0` | Minimum score before fallback windows are used |
| `--length-variety` | `0.18` | Fraction of target duration to vary each clip by |
| `--hook-bonus` | `8.0` | Bonus multiplier for a strong line at the start/end |
| `--motion-weight` | `3.0` | Weight on sustained motion energy |
| `--peak-weight` | `4.0` | Weight on sharp motion spikes / action beats |
| `--variance-weight` | `1.5` | Weight on motion variance |
| `--dialogue-penalty` | `0.55` | How strongly static dialogue scenes are pushed down |
| `--static-cutoff` | `6.0` | Motion magnitude below which a frame counts as static |

### Transcription

| Flag | Default | Description |
|---|---|---|
| `--model` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--device` | `auto` | `auto`, `cuda`, `cpu` |
| `--compute` | `auto` | `auto`, `int8`, `float16`, `float32` |
| `--language` | *(auto-detect)* | Force a language code, e.g. `en` |
| `--no-transcription` | off | Skip Whisper entirely (fastest path for silent gameplay) |

### Reframing & export

| Flag | Default | Description |
|---|---|---|
| `--reframe` | `smart` | `smart` (tracking), `center`, `none` |
| `--width` / `--height` | `1920` / `1920` | Output resolution (must be even) |
| `--fps` | `30` | Output frame rate |
| `--crf` | `21` | x264 quality (lower = better) |
| `--preset` | `medium` | x264 preset |
| `--encoder` | `auto` | `auto`, `nvenc`, `libx264` |
| `--subtitle-guard` | `0.10` | Fraction of height kept clear at the bottom |
| `--pan-speed` | `0.18` | Max crop shift per second (fraction of frame width) |
| `--smooth` | `0.72` | Pan smoothing, `0`–`1` (higher = slower) |
| `--saliency-samples` | `30` | Frames analysed per second for tracking |
| `--focus-batch` | `64` | Frames per GPU batch during motion analysis |
| `--scene-threshold` | `0.35` | Scene-change sensitivity (lower = more scenes) |
| `--no-scene-aware` | off | Do not snap clip boundaries to scene changes |
| `--dry-run` | off | Select clips and print the plan without exporting |

---

## Output

Each run writes into the output folder:

```
shorts_output/
├── short_01.mp4      # exported 1:1 (1920x1920) clip
├── short_02.mp4
├── short_03.mp4
├── clips.json        # full report: config, timings, per-clip metrics, pan paths
└── clipper.log       # diagnostic log
```

`clips.json` contains the source path, resolutions, the complete config, per-stage timings,
and for every clip: window, duration, score, reason, scene flags, motion metrics and the
crop path used during export.

---

## GPU Acceleration

Everything degrades gracefully — the pipeline picks the best available path at each stage.

| Stage | GPU path | CPU fallback |
|---|---|---|
| Transcription | Whisper on CUDA, `float16` | Whisper on CPU, `int8` |
| Motion analysis | NVDEC decode + batched PyTorch CUDA kernels | software decode + numpy |
| Export | NVDEC → `scale_cuda` → `h264_nvenc` | `libx264` |

Additional notes:

- Motion frames are uploaded to the GPU as **batches** rather than one kernel per frame —
  small per-frame kernels leave the GPU idle (a naive implementation reports ~8% utilisation
  while doing the same total work).
- The CUDA frame path is pinned to an exact `160x90` using `force_divisible_by` + an explicit
  `crop`, so the raw frame stride can never desync.
- A truncated or empty motion track triggers an automatic CPU retry.
- If an NVENC export fails, the clip is automatically re-exported with `libx264`.

---

## YouTube Bot-Check / Cookies

YouTube increasingly answers anonymous requests with a *"Sign in to confirm you're not a bot"*
wall. FB-Shots handles this by trying, in order:

1. The cookie source you selected in the GUI (`auto` / a specific browser / a `cookies.txt`).
2. Every other browser with a readable cookie store.

**Chrome, Edge, Brave, Opera and Vivaldi lock their cookie database while running** — close
the browser before selecting it as the cookie source. Firefox is usually the least troublesome.

You can also export cookies to a `cookies.txt` file (via a browser extension) and point the
GUI at it with the **cookies.txt…** button.

Other options: a different network/VPN, or downloading the video manually and using it as a
local file.

---

## Project Structure

```
FB-shots/
├── fb_studio.py                    # Desktop GUI (Tkinter) — main entry point for most users
├── fbshots_v5.py                   # ★ Current engine — motion-primary gameplay scoring
├── youtube_download.py             # YouTube fetch/list/download helper (yt-dlp) + cookies
├── fbshots_v4.py                   # Previous engine — keyword + gaming scoring
├── fbshots_v3.py                   # Previous engine — profiles, scene detection
├── fbshots_v2.py                   # Previous engine — smart reframing baseline
├── high_cpm_clipper_improved.py    # Legacy standalone clipper (pre-v2)
├── high_cpm_clipper_free.py        # Original prototype
├── requirements.txt                # Python dependencies
├── scripts/
│   ├── test_engine_core.py         # Smoke tests for the engine core (no FFmpeg needed)
│   └── capture_screenshot.py       # Regenerates the README screenshots
├── .github/workflows/ci.yml        # CI: byte-compile + CLI checks + smoke tests
├── docs/                           # Screenshots used by the README
├── shorts_output/                  # Default output folder
└── upload/                         # Staging folder for finished clips
```

### Version history

| Version | Highlights |
|---|---|
| **v5** (current) | Motion-primary gameplay scoring, `gta6` profile, gameplay tuning knobs, per-clip motion metrics |
| **v4** | Fixed duplicate fallback windows, hard `--max-duration`, scene-boundary detection, hook bonus, duration variety, `--dry-run`, O(1) motion index |
| **v3** | Scoring profiles (`high-cpm` / `general` / `gaming`), scene detection, NVENC→CPU fallback, live FFmpeg progress |
| **v2** | Smart reframing with saliency tracking, word-boundary keyword matching, whole-window scoring, JSON sidecar |
| **prototype** | Basic keyword scoring + centre crop → 1:1 |

---

## Tips & Troubleshooting

**"ffmpeg not found"**
Install FFmpeg and reopen your terminal:
```bash
winget install Gyan.FFmpeg
```

**"ffprobe failed" / duration errors**
`ffprobe` must be on `PATH` alongside `ffmpeg`. Verify with `ffprobe -version`.

**Whisper model download stalls**
The first run downloads model weights. Use `--model tiny` for the fastest start.

**CUDA requested but unavailable**
The engine logs a warning and falls back to CPU automatically. To force CPU:
`--device cpu --encoder libx264`.

**"Source is only Xs, shorter than --min-duration"**
Lower `--min-duration` for short sources.

**The crop loses the subject**
`smart` reframing uses motion + contrast saliency, **not** face or object recognition. If the
subject moves without much contrast change, raise `--smooth` and lower `--pan-speed` for a
gentler camera, or try `--reframe center`.

**Too few / too many clips**
Raise `--clips` for more output. If the source is long and the interesting parts are rare,
raise `--min-score` to only keep high-confidence windows.

**Everything looks the same / identical clips**
That was a v3 bug (fallback windows collapsing onto one timestamp) — fixed in v4. Use
`fbshots_v5.py`.

**YouTube says "sign in to confirm you're not a bot"**
See [YouTube Bot-Check / Cookies](#youtube-bot-check--cookies).

---

## Testing

The engine's pure-Python logic (scoring, clip selection, reframing geometry, keyword
matching) is covered by a smoke-test suite that runs **without FFmpeg, a GPU or a source
video**:

```bash
python scripts/test_engine_core.py
```

It verifies config validation, word-boundary keyword matching, motion-primary scoring,
scene snapping, crop geometry, clip duration/overlap rules, fallback-window uniqueness
(a v3 regression) and the motion index.

A GitHub Actions workflow runs the same suite plus byte-compilation and `--help` checks on
every push and pull request, across Python 3.10–3.13.

### Regenerating the screenshots

```bash
python scripts/capture_screenshot.py docs/studio-status.png <source-video.mp4>
```

The script launches the GUI, starts a real processing run, waits for the pipeline to
advance and captures the window. Requires Pillow.

---

## Legal & Ethical Use

This tool processes video **you have the right to use**. Please:

- Only download and clip content you own or are licensed to use.
- Respect YouTube's Terms of Service and the copyright of the original creators.
- Credit original creators when reposting clips.
- Do not use this to impersonate, defame, or mislead.

The authors are not responsible for how the tool is used.

---

## License

Released under the **MIT License** — see [LICENSE](LICENSE).

> If you don't have a `LICENSE` file yet, add one (MIT is the usual choice for this kind of
> project).
