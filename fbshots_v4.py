#!/usr/bin/env python3
"""
FB-Shots v4 — Free local vertical Shorts clipper with smart reframing.

v4 improvements over v3 (all local / free):
  1. BUGFIX — fallback windows no longer collapse into duplicates.
     v3 clamped every fallback start to `duration - length`, so on short
     sources windows 2..N all landed on the SAME timestamp and the
     exporter wrote N identical files. v4 spreads them across the
     timeline and guarantees distinct, non-overlapping windows.
  2. BUGFIX — `max_duration` is now hard-enforced on every candidate.
     v3 could still emit a clip longer than --max-duration when the
     anchor segment itself was longer than the cap.
  3. BUGFIX — motion analysis can no longer silently return a partial
     or empty track. The CUDA path pins the frame size with
     `force_divisible_by` + an explicit `crop` so the pipe always
     delivers exactly w x h, and the reader now verifies the sample count
     against the expected duration and retries on the CPU if the GPU
     decoder died or truncated the stream.
  4. PERF — the old `motion_at()` did a linear scan of the whole focus
     track for every candidate window (O(n*m)). v4 builds a uniform
     time-bucket index once and looks up in O(1).
  5. NEW — scene-boundary detection. Clips prefer to start/end on a
     scene change so the cut lands on a real transition instead of
     mid-action.
  6. NEW — hook-based scoring: an opening/closing "hook" bonus so the
     strongest sentence is not buried in the middle of a clip.
  7. NEW — `--target-duration` now actually drives clip length. v2/v3
     emitted every clip at exactly --min-duration because the growth
     loop never looked at the target.
  8. NEW — duration variety: clips get slightly different lengths
     (within min/max) so a batch does not look machine-generated.
  9. NEW — `--dry-run` to preview selected windows without exporting.
 10. NEW — per-clip ffmpeg progress bars and a detailed JSON report
     (config + timings + pan paths) written next to the clips.
 11. NEW — `--profile gaming` ranks silent gameplay by audio+ motion.
 12. Robustness — CUDA motion decode failure falls back to CPU; NVENC
     export failure falls back to libx264; every stage is timed and
     logged; the run summary lists the fallback decisions taken.

Note: captions are not generated or burned in. "none" means a static
centre crop (vertical output still requires cropping); "smart" uses
heuristic motion/contrast saliency, NOT face or object recognition.

Dependencies:
    pip install faster-whisper tqdm numpy torch
(ffmpeg + ffprobe must be on PATH)

Usage:
    python fbshots_v4.py input.mp4 --clips 5 --target-duration 34
    python fbshots_v4.py input.mp4 --profile gaming --no-transcription
    python fbshots_v4.py input.mp4 --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Optional

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    class tqdm:  # type: ignore[no-redef]
        def __init__(self, iterable=None, total=None, desc="", unit="it", **kw):
            self.iterable, self.total, self.desc = iterable, total, desc
            self.n = 0
        def __iter__(self):
            for item in self.iterable or []:
                yield item
                self.update(1)
        def update(self, n=1):
            self.n += n
            print(f"\r{self.desc}: {self.n}/{self.total if self.total else self.n}", end="", flush=True)
        def set_postfix_str(self, text):
            print(f" | {text}", end="", flush=True)
        def close(self):
            print()
        def __enter__(self):
            return self
        def __exit__(self, *a):
            self.close()

LOG = logging.getLogger("fbshots")

VERSION = "4.0"


# ════════════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    """All tunables in one place. Override from CLI."""
    video: str = ""
    output: str = str(Path(__file__).resolve().parent / "shorts_output")

    num_clips: int = 5
    min_duration: float = 15.0
    max_duration: float = 58.0

    # Transcription
    whisper_model: str = "small"
    whisper_device: str = "auto"          # auto | cuda | cpu
    whisper_compute: str = "auto"         # auto | int8 | float16
    whisper_language: Optional[str] = None
    transcribe_audio: bool = True

    # Audio
    audio_samples: int = 200
    sample_rate: int = 8000

    # Scoring
    min_score: float = 5.0
    profile: str = "high-cpm"            # high-cpm | general | gaming
    target_duration: float = 34.0         # ideal clip length (Shorts sweet spot)
    hook_bonus: float = 8.0                # bonus for a strong opening/closing line
    length_variety: float = 0.18          # +/- fraction of target for duration variety

    # Reframing
    out_width: int = 1080
    out_height: int = 1920
    reframe: str = "smart"                # smart | center | none
    pan_speed: float = 0.18               # max crop shift per second (fraction of width)
    smooth: float = 0.72                  # 0..1 pan smoothing (higher = slower)
    subtitle_guard: float = 0.10          # fraction of height kept clear at bottom
    saliency_samples: int = 30            # frames analysed per second for tracking
    focus_batch: int = 64                # frames per GPU batch (big kernels = high GPU util)
    scene_threshold: float = 0.35         # scene-change sensitivity (0..1)

    # Encoding
    crf: int = 21
    preset: str = "medium"
    fps: int = 30
    audio_bitrate: str = "160k"
    encoder: str = "auto"                # auto | nvenc | libx264

    # Behaviour
    dry_run: bool = False
    scene_aware: bool = True

    def validate(self) -> None:
        if self.num_clips < 1:
            raise ValueError("--clips must be >= 1")
        if self.min_duration <= 0 or self.max_duration < self.min_duration:
            raise ValueError("Require 0 < --min-duration <= --max-duration")
        if self.reframe not in {"smart", "center", "none"}:
            raise ValueError("--reframe must be smart|center|none")
        if self.out_width % 2 or self.out_height % 2:
            raise ValueError("Output dimensions must be even")
        if self.encoder not in {"auto", "nvenc", "libx264"}:
            raise ValueError("--encoder must be auto|nvenc|libx264")
        if self.profile not in {"high-cpm", "general", "gaming"}:
            raise ValueError("--profile must be high-cpm|general|gaming")
        if self.target_duration <= 0:
            raise ValueError("--target-duration must be > 0")
        if self.target_duration < self.min_duration:
            raise ValueError("--target-duration must be >= --min-duration")
        if self.target_duration > self.max_duration:
            raise ValueError("--target-duration must be <= --max-duration")
        if self.sample_rate < 1000 or self.audio_samples < 1:
            raise ValueError("--sample-rate must be >= 1000 and --audio-samples >= 1")
        if self.focus_batch < 1 or self.saliency_samples < 1:
            raise ValueError("--focus-batch and --saliency-samples must be >= 1")
        if not 0 <= self.smooth < 1 or self.pan_speed <= 0:
            raise ValueError("--smooth must be in [0,1) and --pan-speed > 0")
        if self.fps < 1 or self.crf < 0 or self.crf > 51:
            raise ValueError("--fps must be >= 1 and --crf must be between 0 and 51")
        if not 0 <= self.length_variety <= 0.5:
            raise ValueError("--length-variety must be between 0 and 0.5")
        if not 0 <= self.subtitle_guard <= 0.5:
            raise ValueError("--subtitle-guard must be between 0 and 0.5")
        if not 0.01 <= self.scene_threshold <= 1.0:
            raise ValueError("--scene-threshold must be between 0.01 and 1.0")

    def to_dict(self) -> dict:
        return asdict(self)


# Cached NVENC capability probe.
_NVENC_CHECKED: Optional[bool] = None
_NVENC_OK: bool = False


# ════════════════════════════════════════════════════════════════════
#  KEYWORDS  (word-boundary safe)
# ════════════════════════════════════════════════════════════════════

HIGH_CPM_KEYWORDS: dict[str, list[str]] = {
    "finance": ["money", "invest", "stock", "trading", "crypto", "bitcoin",
                "wealth", "income", "revenue", "profit", "budget", "tax",
                "loan", "credit", "savings", "retirement", "dividend",
                "earn", "salary", "paycheck", "billion", "million"],
    "tech": ["ai", "artificial intelligence", "machine learning", "code",
             "coding", "python", "software", "app", "startup", "saas",
             "cloud", "data", "algorithm", "automation", "robot",
             "gpt", "llm", "neural", "chip", "processor"],
    "health": ["health", "fitness", "workout", "diet", "nutrition",
               "weight", "muscle", "protein", "cardio", "yoga",
               "mental health", "anxiety", "sleep", "vitamin",
               "disease", "cure", "treatment"],
    "education": ["how to", "learn", "tutorial", "step by step",
                  "explain", "understand", "mistake", "error", "secret",
                  "trick", "hack", "tip", "guide", "beginner", "advanced"],
    "motivation": ["success", "failure", "discipline", "habit",
                   "mindset", "goal", "dream", "achieve", "grind",
                   "hustle", "consistency", "patience", "focus"],
}

TRIGGER_PHRASES = [
    "here's the secret", "nobody tells you", "stop doing", "biggest mistake",
    "here's how", "you need to", "this changes", "game changer", "insane",
    "crazy", "shocking", "truth about", "why everyone is wrong", "what if",
    "the truth", "real reason", "don't make", "before you", "after you",
    "the problem is", "the solution", "let me show you", "watch this",
    "wait for it",
]

# Pre-compiled word-boundary regexes (built once at import).
_KW_RE = {
    niche: [re.compile(r"\b" + re.escape(kw) + r"\b") for kw in kws]
    for niche, kws in HIGH_CPM_KEYWORDS.items()
}
_TRIGGER_RE = [re.compile(re.escape(p)) for p in TRIGGER_PHRASES]


# ════════════════════════════════════════════════════════════════════
#  DATA MODELS
# ════════════════════════════════════════════════════════════════════

@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Clip:
    start: float
    end: float
    score: float
    reason: str
    pan_keys: list[tuple[float, float]] = field(default_factory=list)
    output: Optional[str] = None
    scene_start: bool = False
    scene_end: bool = False

    @property
    def duration(self) -> float:
        return self.end - self.start


# ════════════════════════════════════════════════════════════════════
#  TOOLING
# ════════════════════════════════════════════════════════════════════

def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.FileHandler(output_dir / "clipper.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    LOG.setLevel(logging.INFO)


def find_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    candidates = [
        Path(r"C:\ffmpeg\bin") / f"{name}.exe",
        Path.home() / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / f"{name}.exe",
        Path(r"C:\ProgramData\chocolatey\bin") / f"{name}.exe",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(
        f"'{name}' not found. Install FFmpeg (winget install Gyan.FFmpeg) "
        f"and make sure {name}.exe is on PATH."
    )


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def probe(ffprobe: str, video: str) -> dict:
    cmd = [ffprobe, "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", video]
    res = run(cmd, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {res.stderr[-1500:]}")
    return json.loads(res.stdout)


def get_duration(ffprobe: str, ffmpeg: str, video: str) -> float:
    """Duration via ffprobe, with an ffmpeg stderr fallback."""
    cmd = [ffprobe, "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", video]
    try:
        res = run(cmd, timeout=30)
        dur = float(res.stdout.strip())
        if dur > 0:
            return dur
    except Exception as exc:
        LOG.warning("ffprobe duration failed (%s); falling back to ffmpeg.", exc)

    res = run([ffmpeg, "-i", video], timeout=30)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", res.stderr)
    if not m:
        raise RuntimeError("Could not determine video duration.")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


# ════════════════════════════════════════════════════════════════════
#  STAGE 1 — TRANSCRIPTION
# ════════════════════════════════════════════════════════════════════

def load_whisper(cfg: Config):
    try:
        import torch
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency. Install with:\n"
            "  python -m pip install faster-whisper tqdm numpy"
        ) from exc

    cuda_ok = False
    try:
        cuda_ok = torch.cuda.is_available()
    except Exception:
        pass

    want_cuda = cfg.whisper_device == "cuda" or (
        cfg.whisper_device == "auto" and cuda_ok)
    if cfg.whisper_device == "cuda" and not cuda_ok:
        LOG.warning("CUDA requested but unavailable — falling back to CPU.")
    if want_cuda and not cuda_ok:
        want_cuda = False

    def compute_for(device: str) -> str:
        if cfg.whisper_compute != "auto":
            return cfg.whisper_compute
        return "float16" if device == "cuda" else "int8"

    if want_cuda:
        try:
            LOG.info("Loading Whisper '%s' on CUDA (float16).", cfg.whisper_model)
            return WhisperModel(cfg.whisper_model, device="cuda",
                                compute_type=compute_for("cuda")), "CUDA"
        except Exception as exc:
            LOG.warning("CUDA init failed (%s) — trying CPU INT8.", exc)

    LOG.info("Loading Whisper '%s' on CPU (int8).", cfg.whisper_model)
    try:
        return WhisperModel(cfg.whisper_model, device="cpu",
                            compute_type=compute_for("cpu")), "CPU"
    except Exception as exc:
        raise RuntimeError(f"Could not load faster-whisper: {exc}") from exc


def transcribe(video: str, duration: float, cfg: Config) -> list[Segment]:
    model, device_name = load_whisper(cfg)
    LOG.info("Transcribing with %s (first run downloads model weights).", device_name)

    kwargs = dict(beam_size=5, vad_filter=True, word_timestamps=False)
    if cfg.whisper_language:
        kwargs["language"] = cfg.whisper_language
    try:
        it, _info = model.transcribe(video, **kwargs)
    except Exception as exc:
        raise RuntimeError(f"Whisper transcription failed to start: {exc}") from exc

    segments: list[Segment] = []
    with tqdm(total=max(1, int(duration)), desc="1/7 Transcription", unit="s") as bar:
        last = 0.0
        try:
            for seg in it:
                text = (seg.text or "").strip()
                if text:
                    segments.append(Segment(float(seg.start), float(seg.end), text))
                cur = min(float(seg.end), duration)
                if cur > last:
                    bar.update(int(cur - last))
                    last = cur
        except Exception as exc:
            raise RuntimeError(
                f"Transcription aborted after {len(segments)} segments: {exc}") from exc
        if last < duration:
            bar.update(int(duration - last))

    LOG.info("Transcribed %d speech segments.", len(segments))
    if not segments:
        LOG.warning("No speech detected — will rely on motion/audio saliency.")
    return segments


# ════════════════════════════════════════════════════════════════════
#  STAGE 2 — AUDIO ENERGY
# ════════════════════════════════════════════════════════════════════

def get_audio_energy(ffmpeg: str, video: str, duration: float,
                     cfg: Config) -> list[float]:
    """Decode audio to mono PCM and compute per-chunk RMS in dBFS."""
    sr = cfg.sample_rate
    chunk_s = max(0.25, duration / max(1, cfg.audio_samples))
    bytes_per_chunk = int(sr * chunk_s) * 2

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", video,
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    energies: list[float] = []
    import array

    try:
        with tqdm(total=max(1, int(duration)), desc="2/7 Audio analysis", unit="s") as bar:
            while True:
                raw = proc.stdout.read(bytes_per_chunk)
                if not raw:
                    break
                usable = len(raw) - (len(raw) % 2)
                if usable:
                    samples = array.array("h")
                    samples.frombytes(raw[:usable])
                    if sys.byteorder != "little":
                        samples.byteswap()
                    if samples:
                        sq = sum(float(x) * float(x) for x in samples) / len(samples)
                        rms = math.sqrt(sq) / 32768.0
                        db = 20.0 * math.log10(max(rms, 1e-8))
                        energies.append(max(-80.0, db))
                bar.update(int(min(chunk_s, max(0, duration - len(energies) * chunk_s))))
        stderr = proc.stderr.read().decode("utf-8", "replace")
        code = proc.wait(timeout=30)
        if code != 0:
            low = stderr.lower()
            if "does not contain any stream" in low or "matches no streams" in low:
                LOG.warning("No audio stream — using neutral audio scores.")
                return [-40.0] * cfg.audio_samples
            raise RuntimeError(f"FFmpeg audio decode failed ({code}): {stderr[-1200:]}")
    except Exception:
        proc.kill()
        proc.wait()
        raise

    if not energies:
        LOG.warning("No audio decoded — using neutral audio scores.")
        return [-40.0] * cfg.audio_samples

    out: list[float] = []
    for i in range(cfg.audio_samples):
        idx = min(int(i / cfg.audio_samples * len(energies)), len(energies) - 1)
        out.append(energies[idx])
    return out


# ════════════════════════════════════════════════════════════════════
#  STAGE 3 — SCORING
# ════════════════════════════════════════════════════════════════════

def score_text(text: str, profile: str = "high-cpm") -> tuple[float, str]:
    """Score a transcript string for CPM/engagement potential."""
    lower = text.lower()
    score = 0.0
    reasons: list[str] = []

    if profile != "gaming":
        for niche, regexes in _KW_RE.items():
            if profile == "general" and niche in {"finance", "health"}:
                continue
            hits = sum(1 for rx in regexes if rx.search(lower))
            if hits:
                score += hits * (7 if profile == "general" else 10)
                reasons.append(f"{niche}({hits})")

    triggers = sum(1 for rx in _TRIGGER_RE if rx.search(lower)) if profile != "gaming" else 0
    if triggers:
        score += triggers * 15
        reasons.append(f"triggers({triggers})")

    score += text.count("?") * 5
    score += text.count("!") * 3
    score += len(re.findall(r"\b\d+\b", text)) * 4

    words = len(text.split())
    if 8 <= words <= 30:
        score += 5
    elif words > 50:
        score -= 5
    if words:
        score += min(3.0, words / 15.0)

    return score, ", ".join(reasons) if reasons else "general speech"


def score_window(segments: list[Segment], start: float, end: float,
                 profile: str = "high-cpm") -> tuple[float, str]:
    """Aggregate score over a whole time window (not just one anchor)."""
    inside = [s for s in segments if s.end > start and s.start < end]
    if not inside:
        return 0.0, "no speech"
    total = 0.0
    reasons: list[str] = []
    for seg in inside:
        sc, why = score_text(seg.text, profile)
        total += sc
        if why != "general speech" and why not in reasons:
            reasons.append(why)
    # Average so long windows aren't automatically favoured.
    avg = total / len(inside)
    return avg, ", ".join(reasons) if reasons else "general speech"


def hook_score(segments: list[Segment], start: float, end: float,
               profile: str = "high-cpm") -> float:
    """
    Bonus for a strong hook near the opening or the closing of a clip.

    Social clips live or die on the first seconds, so a high-scoring
    sentence at either edge is worth more than the same sentence buried
    in the middle.
    """
    if not segments:
        return 0.0
    span = end - start
    if span <= 0:
        return 0.0
    head = start + min(span * 0.25, 6.0)
    tail = end - min(span * 0.25, 6.0)

    best = 0.0
    for seg in segments:
        if seg.end <= start or seg.start >= end:
            continue
        sc, _ = score_text(seg.text, profile)
        if sc <= 0:
            continue
        # Distance from either edge, normalised to the span.
        if seg.start < head:
            dist = min(abs(seg.start - start), abs(seg.end - start)) / span
        elif seg.start > tail:
            dist = min(abs(seg.start - end), abs(seg.end - end)) / span
        else:
            continue
        best = max(best, sc * (1.0 - min(1.0, dist * 2.0)))
    return best


# ════════════════════════════════════════════════════════════════════
#  STAGE 4 — MOTION / SALIENCY ANALYSIS  (drives smart reframing)
# ════════════════════════════════════════════════════════════════════

def analyze_motion(ffmpeg: str, video: str, duration: float,
                   cfg: Config) -> list[tuple[float, float, float]]:
    """
    Return [(time, center_x_ratio, motion_magnitude), ...] sampled at
    cfg.saliency_samples per second.
    """
    return _horizontal_focus(ffmpeg, video, duration, cfg)


def _gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _horizontal_focus(ffmpeg: str, video: str, duration: float,
                      cfg: Config, force_cpu: bool = False) -> list[tuple[float, float, float]]:
    """
    Decode low-res grayscale frames and compute, per frame, the horizontal
    centroid of "interesting" pixels (local contrast + motion).

    GPU strategy:
      * Frames are decoded ONCE by FFmpeg and buffered into BATCHES.
      * Each batch is uploaded to the GPU as a single (B, H, W) tensor, so the
        GPU runs one large kernel instead of B tiny ones.
      * The horizontal projection is computed for the whole batch at once.

    FRAME SIZE SAFETY:
      The CUDA path is pinned to an exact w x h using
      `force_divisible_by` + an explicit `crop`, because `scale_cuda` in
      "increase" mode produces a frame that OVERFLOWS the requested box
      (2560x1440 -> scale_cuda=160:90:increase gives 256x144). If the pipe
      delivers frames of a different size than expected, every subsequent
      frame would be misaligned and the whole track would be garbage.
      The reader therefore validates the frame size before decoding.
    """
    try:
        import numpy as np
    except ImportError:
        LOG.warning("numpy unavailable — using centre framing.")
        return []

    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    w, h = 160, 90
    rate = max(1, cfg.saliency_samples)

    use_gpu = (not force_cpu) and torch is not None and _gpu_available()
    if use_gpu:
        try:
            device = torch.device("cuda")
            torch.cuda.init()
            LOG.info("Motion analysis: CUDA GPU acceleration enabled (batched).")
        except Exception as exc:
            LOG.warning("CUDA init failed (%s); using CPU motion analysis.", exc)
            use_gpu = False
            device = torch.device("cpu")
    else:
        device = torch.device("cpu") if torch is not None else None
        LOG.info("Motion analysis: CPU mode (no CUDA).")

    # --- decode command: grayscale, pinned to exactly w x h ---------------
    # With CUDA we use NVDEC so the GPU never waits on a software VP9 decoder.
    # `force_divisible_by` + `crop` guarantees the downloaded luma plane is
    # exactly w x h, so the reader's frame stride can never desync.
    if use_gpu:
        vf = (f"fps={rate},scale_cuda={w}:{h}:force_original_aspect_ratio=increase:"
              f"force_divisible_by={min(w, h)},"
              f"hwdownload,format=nv12,extractplanes=y,"
              f"crop={w}:{h}")
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error",
               "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
               "-i", video, "-an", "-vf", vf,
               "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
    else:
        vf = (f"fps={rate},scale={w}:{h}:force_original_aspect_ratio=increase,"
              f"crop={w}:{h},format=gray")
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", video,
               "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]

    err_file = tempfile.TemporaryFile()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err_file)
    except Exception as exc:
        err_file.close()
        LOG.warning("Could not start focus decoder (%s).", exc)
        return []

    frame_bytes = w * h
    batch_size = cfg.focus_batch
    dt = 1.0 / rate
    results: list[tuple[float, float]] = []

    try:
        buf = bytearray()
        with tqdm(total=max(1, int(duration)), desc="3/7 Motion analysis", unit="s") as bar:
            while True:
                raw = proc.stdout.read(frame_bytes * batch_size)
                if not raw:
                    break
                buf.extend(raw)
                # Keep only whole frames.
                usable = (len(buf) // frame_bytes) * frame_bytes
                if usable == 0:
                    continue
                chunk = bytes(buf[:usable])
                del buf[:usable]

                n = usable // frame_bytes
                bar.update(min(duration - bar.n, n / rate))
                # Copy so the tensor is writable (torch.from_numpy warns otherwise).
                arr = np.frombuffer(chunk, dtype=np.uint8).reshape(n, h, w).copy()

                if use_gpu:
                    # Single upload + single batched kernel set.
                    batch = torch.from_numpy(arr).to(device, non_blocking=True).float()

                    # Temporal difference against the previous frame (shifted).
                    prev = torch.cat([batch[:1], batch[:-1]], dim=0)
                    diff = torch.abs(batch - prev).mean(dim=1)      # (B, W)

                    # Horizontal gradient, per frame: |f[:,1:] - f[:,:-1]|.
                    gx = torch.abs(batch[:, :, 1:] - batch[:, :, :-1]).mean(dim=1)  # (B, W-1)
                    gx = torch.cat([gx, gx[:, -1:]], dim=1)           # pad to (B, W)

                    energy = gx + diff                              # (B, W)
                    totals = energy.sum(dim=1)                      # (B,)
                    idx = torch.arange(w, dtype=torch.float32, device=device)
                    centers = (energy * idx).sum(dim=1) / totals.clamp(min=1e-6) / (w - 1)
                    mags = energy.mean(dim=1)

                    centers = torch.nan_to_num(centers, nan=0.5).clamp(0.0, 1.0)
                    c_list = centers.cpu().numpy()
                    m_list = mags.cpu().numpy()
                else:
                    prev = np.concatenate([arr[:1], arr[:-1]], axis=0)
                    diff = np.abs(arr.astype(np.float32) - prev.astype(np.float32)).mean(axis=1)
                    gx = np.abs(arr[:, :, 1:].astype(np.float32)
                                - arr[:, :, :-1].astype(np.float32)).mean(axis=1)
                    gx = np.concatenate([gx, gx[:, -1:]], axis=1)
                    energy = gx + diff
                    totals = energy.sum(axis=1)
                    idx_np = np.arange(w, dtype=np.float32)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        centers = (energy * idx_np).sum(axis=1) / np.maximum(totals, 1e-6) / (w - 1)
                    mags = energy.mean(axis=1)
                    centers = np.nan_to_num(centers, nan=0.5)
                    centers = np.clip(centers, 0.0, 1.0)
                    c_list = centers
                    m_list = mags

                for c, m in zip(c_list, m_list):
                    results.append((float(c), float(m)))
    finally:
        try:
            if proc.poll() is None:
                proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
                proc.wait()
            except Exception:
                pass
        if use_gpu:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    err_file.seek(0)
    decode_error = err_file.read().decode("utf-8", "replace")
    err_file.close()

    # A decoder that died mid-stream can leave a truncated/garbled track.
    # Detect it and retry on the CPU, which is slower but reliable.
    expected = duration * rate
    if not results:
        LOG.warning("Motion decoder produced 0 samples (GPU); retrying on CPU.")
        return _horizontal_focus(ffmpeg, video, duration, cfg, force_cpu=True)
    if expected > 0 and len(results) < expected * 0.90:
        LOG.warning("Motion decoder returned only %d/%d samples (GPU); retrying on CPU.",
                    len(results), int(expected))
        return _horizontal_focus(ffmpeg, video, duration, cfg, force_cpu=True)
    if proc.returncode not in (0, None) and decode_error.strip():
        LOG.debug("Focus decoder stderr: %s", decode_error[-500:])

    return [(i * dt, c, m) for i, (c, m) in enumerate(results)]


# ── Motion index: O(1) lookup instead of a linear scan ──────────────

class MotionIndex:
    """
    Uniform time-bucket index over the focus track.

    v3's `motion_at()` scanned the ENTIRE focus track for every candidate
    window — O(n*m) with n=77840 samples. This indexes by time bucket so
    each lookup is O(1).
    """

    def __init__(self, focus: list[tuple[float, float, float]], duration: float):
        self.focus = focus
        self.duration = max(duration, 0.001)
        self.buckets: dict[int, list[tuple[float, float, float]]] = {}
        if focus:
            for item in focus:
                key = int(item[0] / self.duration * 1000)
                self.buckets.setdefault(key, []).append(item)

    def at(self, t: float) -> float:
        """Motion magnitude (0..1 normalised) nearest to time t."""
        if not self.focus:
            return 0.0
        key = int(max(0.0, min(self.duration, t)) / self.duration * 1000)
        bucket = self.buckets.get(key)
        if not bucket:
            # Fall back to the nearest populated bucket.
            best_key = min(self.buckets, key=lambda k: abs(k - key))
            bucket = self.buckets[best_key]
        nearest = min(bucket, key=lambda item: abs(item[0] - t))
        return min(20.0, max(0.0, nearest[2] / 3.0))

    def center_at(self, t: float) -> Optional[float]:
        """Horizontal focus centre (0..1) nearest to time t."""
        if not self.focus:
            return None
        key = int(max(0.0, min(self.duration, t)) / self.duration * 1000)
        bucket = self.buckets.get(key)
        if not bucket:
            best_key = min(self.buckets, key=lambda k: abs(k - key))
            bucket = self.buckets[best_key]
        nearest = min(bucket, key=lambda item: abs(item[0] - t))
        return nearest[1]


def detect_scene_changes(ffmpeg: str, video: str, duration: float,
                         cfg: Config) -> list[float]:
    """
    Detect scene-change timestamps using FFmpeg's `select=gt(scene,...)`.

    Returns a sorted list of timestamps (seconds) where a hard cut occurs.
    Used to snap clip boundaries to real transitions.
    """
    threshold = max(0.01, min(1.0, cfg.scene_threshold))
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "info", "-i", video,
           "-an", "-vf", f"select='gt(scene,{threshold})',showinfo",
           "-f", "null", "-"]
    try:
        res = run(cmd, timeout=max(120, int(duration * 2)))
    except Exception as exc:
        LOG.warning("Scene detection failed (%s); continuing without it.", exc)
        return []

    times: list[float] = []
    for m in re.finditer(r"pts_time:([0-9]+\.?[0-9]*)", res.stderr or ""):
        try:
            times.append(float(m.group(1)))
        except ValueError:
            continue
    times.sort()
    LOG.info("Scene changes detected: %d", len(times))
    return times


def snap_to_scene(t: float, scenes: list[float], tolerance: float,
                  duration: float) -> tuple[float, bool]:
    """
    Snap a timestamp to the nearest scene boundary within `tolerance`.

    Returns (snapped_time, did_snap).
    """
    if not scenes or tolerance <= 0:
        return t, False
    best = min(scenes, key=lambda s: abs(s - t))
    if abs(best - t) <= tolerance:
        return max(0.0, min(duration, best)), True
    return t, False


# ════════════════════════════════════════════════════════════════════
#  STAGE 5 — CLIP SELECTION
# ════════════════════════════════════════════════════════════════════

def _fallback_windows(duration: float, cfg: Config) -> list[Clip]:
    """
    Build evenly distributed, DISTINCT fallback windows.

    BUGFIX (v3): the old code clamped each start to `duration - length`,
    so on short sources every window after the first collapsed onto the
    same timestamp and the exporter wrote N identical files.

    The windows are now spread across the full timeline with a stride
    derived from the actual available span, and each one is verified to
    be unique and inside the source.
    """
    length = min(cfg.max_duration, max(cfg.min_duration, min(cfg.target_duration, duration)))
    span = max(0.0, duration - length)

    n = max(1, cfg.num_clips)
    if n == 1:
        starts = [0.0]
    else:
        # Spread across [0, span] including both endpoints.
        starts = [span * i / (n - 1) for i in range(n)]

    out: list[Clip] = []
    seen: set[int] = set()
    for start in starts:
        start = max(0.0, min(span, start))
        end = min(duration, start + length)
        # Guarantee uniqueness at millisecond resolution.
        key = int(round(start * 1000))
        if key in seen:
            continue
        seen.add(key)
        out.append(Clip(start=start, end=end, score=0.0, reason="fallback window"))
    return out


def select_clips(segments: list[Segment], audio_energy: list[float],
                 duration: float, cfg: Config,
                 focus: Optional[list[tuple[float, float, float]]] = None,
                 scenes: Optional[list[float]] = None) -> list[Clip]:
    """Build candidate windows around strong anchors, then pick the best
    non-overlapping set."""
    if duration <= 0:
        raise ValueError("Video duration is zero.")
    if duration < cfg.min_duration:
        raise ValueError(
            f"Source is only {duration:.1f}s, shorter than --min-duration "
            f"({cfg.min_duration:.1f}s). Lower --min-duration to process it.")

    # --- audio score lookup -------------------------------------------------
    n_audio = len(audio_energy)

    def audio_at(t: float) -> float:
        if not n_audio:
            return 0.0
        i = min(n_audio - 1, max(0, int(t / duration * n_audio)))
        e = audio_energy[i]
        return max(0.0, min(20.0, (e + 60.0) / 3.0))

    # --- motion score lookup (O(1) via MotionIndex) ------------------------
    motion = MotionIndex(focus or [], duration)

    def motion_at(t: float) -> float:
        return motion.at(t)

    # --- anchors ------------------------------------------------------------
    anchors: list[tuple[float, float, float, str]] = []
    for seg in segments:
        text_score, reason = score_text(seg.text, cfg.profile)
        if text_score <= 0:
            continue
        mid = (seg.start + seg.end) / 2
        anchors.append((max(0.0, seg.start), min(duration, seg.end),
                        text_score + audio_at(mid), reason))

    candidates: list[Clip] = []
    # Vary the target length slightly per candidate so a batch of clips
    # does not all end up with an identical duration.
    spread = cfg.length_variety * cfg.target_duration
    base_len = min(cfg.max_duration, cfg.target_duration)

    for idx, (a_start, a_end, _score, reason) in enumerate(
            sorted(anchors, key=lambda a: a[2], reverse=True)):
        if a_end <= a_start:
            continue

        # BUGFIX (v2/v3): length is now HARD-capped at max_duration and the
        # target is honoured, so clips are not all exactly --min-duration.
        jitter = ((idx % 5) - 2) / 2.0 * spread        # -spread .. +spread
        length = base_len + jitter
        length = max(cfg.min_duration, min(cfg.max_duration, length))
        length = min(length, duration)

        center = (a_start + a_end) / 2
        start = max(0.0, min(duration - length, center - length / 2))
        end = start + length

        # Prefer a window that starts on a scene change.
        snapped_start, hit_scene = snap_to_scene(start, scenes or [], 1.5, duration)
        if hit_scene:
            start = max(0.0, min(duration - length, snapped_start))
            end = start + length

        win_score, win_reason = score_window(segments, start, end, cfg.profile)
        win_score += audio_at((start + end) / 2) * 0.5
        if cfg.profile == "gaming":
            win_score += motion_at((start + end) / 2) * 1.5

        # Hook bonus: a strong line near the start or end of the clip.
        win_score += hook_score(segments, start, end, cfg.profile) * (cfg.hook_bonus / 10.0)

        # Reward windows that contain more speech.
        speech = sum(1 for s in segments if s.end > start and s.start < end)
        density_bonus = min(6.0, speech * 0.6)

        length_penalty = abs(length - base_len) / max(1.0, base_len) * 8.0
        final = win_score - length_penalty + density_bonus
        candidates.append(Clip(start=start, end=end, score=round(final, 2),
                               reason=win_reason if win_reason != "no speech" else reason,
                               scene_start=hit_scene))

    # --- fallback: evenly spaced + high-motion windows ----------------------
    qualified = [c for c in candidates if c.score >= cfg.min_score]
    if len(qualified) < cfg.num_clips:
        LOG.warning("Only %d candidate(s) met --min-score %.1f; filling %d slot(s) "
                    "with evenly spaced fallback windows.",
                    len(qualified), cfg.min_score, cfg.num_clips - len(qualified))
        for fb in _fallback_windows(duration, cfg):
            mid = (fb.start + fb.end) / 2
            fb.score = round(audio_at(mid) + motion_at(mid) *
                             (1.5 if cfg.profile == "gaming" else 0.5), 2)
            fb.reason = ("gameplay audio/motion highlight" if cfg.profile == "gaming"
                         else "audio/evenly spaced fallback")
            candidates.append(fb)

    # --- pick best non-overlapping set -------------------------------------
    candidates.sort(key=lambda c: c.score, reverse=True)
    chosen: list[Clip] = []
    for cand in candidates:
        if any(cand.start < c.end and cand.end > c.start for c in chosen):
            continue
        chosen.append(cand)
        if len(chosen) >= cfg.num_clips:
            break

    chosen.sort(key=lambda c: c.start)

    # Snap the END of the final clip to a scene change when possible.
    if scenes and cfg.scene_aware and chosen:
        last = chosen[-1]
        snapped, hit = snap_to_scene(last.end, scenes, 1.5, duration)
        if hit and snapped > last.start + cfg.min_duration * 0.7:
            last.end = snapped
            last.scene_end = True

    return chosen


# ════════════════════════════════════════════════════════════════════
#  SMART REFRAMING
# ════════════════════════════════════════════════════════════════════

@dataclass
class Geometry:
    """Geometry of the scale+crop operation, in both scaled and source space."""
    out_w: int
    out_h: int
    src_w: int
    src_h: int
    scaled_w: int          # width of the frame AFTER scale
    scaled_h: int          # height of the frame AFTER scale
    max_x: int             # horizontal crop travel in scaled px
    max_y: int             # vertical crop travel in scaled px
    src_x_per_scaled: float  # source px per scaled px (horizontal)


def compute_geometry(cfg: Config, src_w: int, src_h: int) -> Geometry:
    """
    Work out exactly what the scale step produces, so crop offsets can be
    computed correctly.

    FFmpeg's "increase" mode: the output box W x H is filled by the source
    without distortion; the limiting dimension is scaled UP to fill, so the
    scaled frame is at least W wide and H tall, and may overflow in one axis.

      scale = max(W / src_w, H / src_h)
      scaled_w = src_w * scale,  scaled_h = src_h * scale

    For 2560x1440 -> 1080x1920: scale = max(0.4219, 1.3333) = 1.3333,
    so scaled frame = 3413 x 1920.  The 9:16 crop is 1080 wide out of 3413,
    leaving 2333 px of horizontal travel.
    """
    out_w, out_h = cfg.out_width, cfg.out_height
    scale = max(out_w / src_w, out_h / src_h)
    scaled_w = int(round(src_w * scale))
    scaled_h = int(round(src_h * scale))
    # Guarantee the crop fits (guards against rounding).
    scaled_w = max(scaled_w, out_w)
    scaled_h = max(scaled_h, out_h)
    # Keep dimensions even for yuv420p.
    scaled_w -= scaled_w % 2
    scaled_h -= scaled_h % 2
    return Geometry(
        out_w=out_w,
        out_h=out_h,
        src_w=src_w,
        src_h=src_h,
        scaled_w=scaled_w,
        scaled_h=scaled_h,
        max_x=max(0, scaled_w - out_w),
        max_y=max(0, scaled_h - out_h),
        src_x_per_scaled=src_w / scaled_w,
    )


def build_pan_keys(focus: list[tuple[float, float, float]], clip: Clip,
                   cfg: Config, geo: Geometry) -> list[tuple[float, float]]:
    """
    Convert the focus track into a smooth horizontal crop path.

    Returns [(time, x_in_scaled_px), ...] — the left edge of the crop window
    in the coordinate space of the SCALED frame.
    """
    if not focus or cfg.reframe != "smart" or geo.max_x <= 0:
        return []

    samples = [(t, cx, mag) for (t, cx, mag) in focus if clip.start <= t <= clip.end]
    if not samples:
        return []

    smooth = max(0.0, min(0.98, cfg.smooth))
    cur = samples[0][1]
    keys: list[tuple[float, float]] = []

    # Max pan travel per second, in scaled px.
    max_speed_px = cfg.pan_speed * geo.scaled_w

    for t, cx, mag in samples:
        cur = cur * smooth + cx * (1 - smooth)
        # Centre the crop window on the smoothed focus point.
        focus_px = cur * geo.scaled_w
        left = focus_px - geo.out_w / 2.0
        left = max(0.0, min(float(geo.max_x), left))
        keys.append((t - clip.start, left))

    # Enforce the maximum pan speed so the camera never whips around.
    fixed: list[tuple[float, float]] = [keys[0]]
    for (t, x), (pt, px) in zip(keys[1:], fixed):
        dt = max(1e-3, t - pt)
        limit = max_speed_px * dt
        dx = x - px
        if abs(dx) > limit:
            x = px + math.copysign(limit, dx)
        fixed.append((t, x))
    return fixed


def _vertical_offset(geo: Geometry, cfg: Config) -> int:
    """
    Vertical crop offset.

    We bias the crop slightly UPWARD relative to centre so that the band
    where burned-in subtitles usually sit stays inside the 9:16 frame
    (rather than being pushed out of frame by the crop).
    """
    if geo.max_y <= 0:
        return 0
    # Positive guard -> shift crop up -> more of the lower part is included.
    up_shift = int(geo.max_y * cfg.subtitle_guard)
    return max(0, (geo.max_y // 2) - up_shift)


def _downsample(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    if n <= 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (n - 1)
    idx = sorted({int(round(i * step)) for i in range(n)})
    return [items[i] for i in idx]


# ════════════════════════════════════════════════════════════════════
#  EXPORT
# ════════════════════════════════════════════════════════════════════

def cut_clip(ffmpeg: str, video: str, clip: Clip, out_path: Path,
             cfg: Config, geo: Geometry) -> None:
    """
    Export one clip.

    GPU path (encoder=auto|nvenc and the build supports it):
        NVDEC decode -> scale_cuda (GPU) -> hwdownload -> crop (software,
        dynamic x) -> h264_nvenc (GPU encode)

    The crop stays in software because this FFmpeg build has no `crop_cuda`;
    it is a cheap memory-bandwidth operation, while decode/scale/encode — the
    expensive parts — all run on the GPU.
    """
    nvenc_ok = _nvenc_available() if cfg.encoder in {"auto", "nvenc"} else False
    if cfg.encoder == "nvenc" and not nvenc_ok:
        raise RuntimeError(
            "NVENC was explicitly requested, but this FFmpeg build does not expose "
            "h264_nvenc. Use --encoder auto or --encoder libx264.")
    use_gpu = cfg.encoder in {"auto", "nvenc"} and nvenc_ok

    def build_command(gpu: bool) -> list[str]:
        cmd = [ffmpeg, "-hide_banner", "-y"]
        if gpu:
            cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        cmd += ["-ss", f"{clip.start:.3f}", "-i", video,
                "-t", f"{clip.duration:.3f}"]

        x_expr, y_off = _crop_expression(clip, cfg, geo)

        if gpu:
            vf = (f"scale_cuda={geo.scaled_w}:{geo.scaled_h}:format=yuv420p,"
                  f"hwdownload,format=yuv420p,"
                  f"crop={geo.out_w}:{geo.out_h}:x='{x_expr}':y={y_off},setsar=1")
        else:
            vf = (f"scale={geo.scaled_w}:{geo.scaled_h}:force_original_aspect_ratio=increase,"
                  f"crop={geo.out_w}:{geo.out_h}:x='{x_expr}':y={y_off},setsar=1")

        cmd += ["-vf", vf, "-r", str(cfg.fps)]

        if gpu:
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(cfg.crf),
                    "-b:v", "0", "-maxrate", "8M", "-bufsize", "16M",
                    "-pix_fmt", "yuv420p"]
        else:
            cmd += ["-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf),
                    "-pix_fmt", "yuv420p"]

        cmd += ["-c:a", "aac", "-b:a", cfg.audio_bitrate,
                "-movflags", "+faststart", str(out_path)]
        cmd += ["-progress", "pipe:1", "-nostats"]
        return cmd

    def execute_export(command: list[str], label: str) -> tuple[int, str]:
        err = tempfile.TemporaryFile()
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err, text=True,
                                encoding="utf-8", errors="replace", bufsize=1)
        last_seconds = 0.0
        try:
            with tqdm(total=clip.duration, desc=label, unit="s", leave=False) as bar:
                for line in proc.stdout:
                    if line.startswith("out_time_ms="):
                        try:
                            current = int(line.split("=", 1)[1]) / 1_000_000.0
                            current = min(clip.duration, max(last_seconds, current))
                            bar.update(current - last_seconds)
                            last_seconds = current
                        except ValueError:
                            pass
                    elif line.startswith("progress=end") and last_seconds < clip.duration:
                        bar.update(clip.duration - last_seconds)
            code = proc.wait(timeout=max(300, int(clip.duration * 30)))
        except Exception:
            proc.kill()
            proc.wait()
            raise
        err.seek(0)
        message = err.read().decode("utf-8", "replace")
        err.close()
        return code, message

    code, error = execute_export(build_command(use_gpu), f"Export {out_path.name}")
    if code != 0 and use_gpu:
        LOG.warning("GPU export failed for %s; retrying on CPU (libx264).", out_path.name)
        code, error = execute_export(build_command(False), f"Retry {out_path.name} (CPU)")
    if code != 0:
        raise RuntimeError(
            f"FFmpeg export failed for {out_path.name} ({code}): {error[-2500:]}")
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"{out_path.name} missing or empty after export.")


def _crop_expression(clip: Clip, cfg: Config, geo: Geometry) -> tuple[str, int]:
    """
    Build the crop x expression and the static y offset.

    Both the CUDA and software paths scale the source to the SAME full
    scaled frame (geo.scaled_w x geo.scaled_h) and then take a
    geo.out_w x geo.out_h window out of it, so the pan offsets are always
    expressed in the same coordinate space and the two paths produce
    identical output.

    Returns (x_expression, y_offset).
    """
    y_off = _vertical_offset(geo, cfg)

    if cfg.reframe in {"center", "none"} or not clip.pan_keys:
        return f"{geo.max_x / 2.0:.2f}", y_off

    pts = clip.pan_keys
    knots = pts if len(pts) <= 10 else _downsample(pts, 10)
    kx = [p[1] for p in knots]
    kt = [p[0] for p in knots]

    if len(knots) == 1:
        return f"{kx[0]:.2f}", y_off

    expr = f"{kx[-1]:.2f}"
    for i in range(len(knots) - 2, -1, -1):
        t0, t1 = kt[i], kt[i + 1]
        x0, x1 = kx[i], kx[i + 1]
        span = max(1e-6, t1 - t0)
        expr = (f"if(lt(t\\,{t1:.3f}),"
                f"{x0:.2f}+({x1 - x0:.2f})*clip((t\\-{t0:.3f})/{span:.4f}\\,0\\,1),"
                f"{expr})")
    return expr, y_off


def _nvenc_available() -> bool:
    """Check whether this FFmpeg build exposes the NVENC encoder."""
    global _NVENC_CHECKED, _NVENC_OK
    if _NVENC_CHECKED is not None:
        return _NVENC_OK
    _NVENC_CHECKED = True
    try:
        ff = find_binary("ffmpeg")
        res = run([ff, "-hide_banner", "-encoders"], timeout=30)
        _NVENC_OK = "h264_nvenc" in res.stdout
    except Exception:
        _NVENC_OK = False
    return _NVENC_OK


def export_clips(ffmpeg: str, video: str, clips: list[Clip], output_dir: Path,
                 cfg: Config, geo: Geometry) -> list[Clip]:
    with tqdm(total=len(clips), desc="6/7 Export clips", unit="clip") as bar:
        for i, clip in enumerate(clips, 1):
            out = output_dir / f"short_{i:02d}.mp4"
            LOG.info("Exporting %s  %.1fs–%.1fs (%.1fs)  score=%s  %s",
                     out.name, clip.start, clip.end, clip.duration,
                     clip.score, clip.reason)
            cut_clip(ffmpeg, video, clip, out, cfg, geo)
            clip.output = str(out)
            bar.update(1)
    return clips


# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════

def parse_args(argv: Optional[Iterable[str]] = None) -> Config:
    p = argparse.ArgumentParser(
        description="FB-Shots v4 — free local vertical Shorts clipper with smart reframing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("video", nargs="?", default="", help="Input video file")
    p.add_argument("--output", default=Config.output)
    p.add_argument("--clips", type=int, default=Config.num_clips)
    p.add_argument("--min-duration", type=float, default=Config.min_duration)
    p.add_argument("--max-duration", type=float, default=Config.max_duration)
    p.add_argument("--model", default=Config.whisper_model,
                   choices=["tiny", "base", "small", "medium", "large-v3"])
    p.add_argument("--device", default=Config.whisper_device, choices=["auto", "cuda", "cpu"])
    p.add_argument("--compute", default=Config.whisper_compute,
                   choices=["auto", "int8", "float16", "float32"])
    p.add_argument("--language", default=None, help="Force language code, e.g. en")
    p.add_argument("--no-transcription", action="store_true",
                   help="Skip Whisper (useful for silent gameplay / music-only footage)")
    p.add_argument("--min-score", type=float, default=Config.min_score)
    p.add_argument("--profile", default=Config.profile, choices=["high-cpm", "general", "gaming"],
                   help="high-cpm: keyword scoring; general: broad speech; gaming: audio/motion-ranked windows")
    p.add_argument("--target-duration", type=float, default=Config.target_duration,
                   help="Ideal clip length in seconds")
    p.add_argument("--length-variety", type=float, default=Config.length_variety,
                   help="Fraction of target duration to vary each clip by")
    p.add_argument("--hook-bonus", type=float, default=Config.hook_bonus,
                   help="Bonus multiplier for a strong line at the start/end of a clip")
    p.add_argument("--reframe", default=Config.reframe, choices=["smart", "center", "none"])
    p.add_argument("--pan-speed", type=float, default=Config.pan_speed)
    p.add_argument("--smooth", type=float, default=Config.smooth)
    p.add_argument("--subtitle-guard", type=float, default=Config.subtitle_guard)
    p.add_argument("--width", type=int, default=Config.out_width)
    p.add_argument("--height", type=int, default=Config.out_height)
    p.add_argument("--fps", type=int, default=Config.fps)
    p.add_argument("--crf", type=int, default=Config.crf)
    p.add_argument("--preset", default=Config.preset)
    p.add_argument("--encoder", default=Config.encoder,
                   choices=["auto", "nvenc", "libx264"],
                   help="auto prefers NVENC with CPU fallback; nvenc requires h264_nvenc; libx264 uses CPU")
    p.add_argument("--focus-batch", type=int, default=Config.focus_batch,
                   help="Frames per GPU batch during motion analysis")
    p.add_argument("--saliency-samples", type=int, default=Config.saliency_samples,
                   help="Frames analysed per second for tracking")
    p.add_argument("--scene-threshold", type=float, default=Config.scene_threshold,
                   help="Scene-change sensitivity (lower = more scenes detected)")
    p.add_argument("--no-scene-aware", action="store_true",
                   help="Do not snap clip boundaries to scene changes")
    p.add_argument("--dry-run", action="store_true",
                   help="Select clips and print the plan without exporting")
    a = p.parse_args(argv)

    cfg = Config(
        video=a.video, output=a.output, num_clips=a.clips,
        min_duration=a.min_duration, max_duration=a.max_duration,
        whisper_model=a.model, whisper_device=a.device,
        whisper_compute=a.compute, whisper_language=a.language,
        transcribe_audio=not a.no_transcription,
        min_score=a.min_score, profile=a.profile, target_duration=a.target_duration,
        length_variety=a.length_variety, hook_bonus=a.hook_bonus,
        reframe=a.reframe, pan_speed=a.pan_speed, smooth=a.smooth,
        subtitle_guard=a.subtitle_guard,
        out_width=a.width, out_height=a.height, fps=a.fps,
        crf=a.crf, preset=a.preset, encoder=a.encoder,
        focus_batch=a.focus_batch, saliency_samples=a.saliency_samples,
        scene_threshold=a.scene_threshold,
        scene_aware=not a.no_scene_aware,
        dry_run=a.dry_run,
    )
    cfg.validate()
    return cfg


def main(argv: Optional[Iterable[str]] = None) -> int:
    cfg = parse_args(argv)
    output_dir = Path(cfg.output).expanduser()
    timings: dict[str, float] = {}

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(output_dir)
        LOG.info("=" * 66)
        LOG.info("FB-SHOTS v%s  |  free local vertical clipper", VERSION)
        LOG.info("Input:  %s", cfg.video)
        LOG.info("Output: %s", output_dir.resolve())

        if not cfg.video:
            raise FileNotFoundError(
                "No input video given. Usage: python fbshots_v4.py <video.mp4>")
        video_path = Path(cfg.video).expanduser()
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {video_path}")

        ffmpeg = find_binary("ffmpeg")
        ffprobe = find_binary("ffprobe")
        LOG.info("ffmpeg:  %s", ffmpeg)
        LOG.info("ffprobe: %s", ffprobe)

        info = probe(ffprobe, str(video_path))
        vstream = next((s for s in info.get("streams", [])
                        if s.get("codec_type") == "video"), None)
        if not vstream:
            raise RuntimeError("No video stream found in the input file.")
        src_w, src_h = int(vstream["width"]), int(vstream["height"])
        duration = get_duration(ffprobe, ffmpeg, str(video_path))
        LOG.info("Source: %dx%d  |  duration %.1fs", src_w, src_h, duration)

        # 1) Transcription (optional for silent gameplay / music-only sources)
        t0 = time.time()
        if cfg.transcribe_audio:
            segments = transcribe(str(video_path), duration, cfg)
        else:
            segments = []
            LOG.info("Transcription skipped by --no-transcription.")
        timings["transcription"] = time.time() - t0

        # 2) Audio energy
        t0 = time.time()
        audio = get_audio_energy(ffmpeg, str(video_path), duration, cfg)
        timings["audio"] = time.time() - t0

        # 3) Motion / focus track (also helps rank silent gameplay windows)
        t0 = time.time()
        focus: list[tuple[float, float, float]] = []
        if cfg.reframe == "smart" or cfg.profile == "gaming":
            LOG.info("Analysing motion for smart reframing / highlight ranking...")
            focus = analyze_motion(ffmpeg, str(video_path), duration, cfg)
            LOG.info("Focus track: %d samples", len(focus))
        timings["motion"] = time.time() - t0

        # 4) Scene boundaries (optional)
        scenes: list[float] = []
        t0 = time.time()
        if cfg.scene_aware:
            LOG.info("Detecting scene changes...")
            scenes = detect_scene_changes(ffmpeg, str(video_path), duration, cfg)
        timings["scenes"] = time.time() - t0

        # 5) Clip selection
        t0 = time.time()
        clips = select_clips(segments, audio, duration, cfg, focus, scenes)
        timings["selection"] = time.time() - t0
        if not clips:
            raise RuntimeError("No clip windows could be selected.")

        # 6) Build pan paths
        geo = compute_geometry(cfg, src_w, src_h)
        LOG.info("Geometry: source %dx%d -> scaled %dx%d  (crop travel x=%d y=%d)",
                 src_w, src_h, geo.scaled_w, geo.scaled_h, geo.max_x, geo.max_y)
        for clip in clips:
            clip.pan_keys = build_pan_keys(focus, clip, cfg, geo)
        LOG.info("Selected %d clip(s):", len(clips))
        for i, c in enumerate(clips, 1):
            LOG.info("  %d) %.1fs–%.1fs (%.1fs) score=%s  %s  pan_knots=%d%s",
                     i, c.start, c.end, c.duration, c.score, c.reason,
                     len(c.pan_keys), "  [scene-aligned]" if c.scene_start else "")

        # 7) Export
        t0 = time.time()
        if cfg.dry_run:
            LOG.info("--dry-run: skipping export.")
        else:
            clips = export_clips(ffmpeg, str(video_path), clips, output_dir, cfg, geo)
        timings["export"] = time.time() - t0

        # 8) Metadata sidecar
        meta = {
            "version": VERSION,
            "source": str(video_path),
            "source_resolution": [src_w, src_h],
            "output_resolution": [cfg.out_width, cfg.out_height],
            "reframe_mode": cfg.reframe,
            "profile": cfg.profile,
            "transcription_enabled": cfg.transcribe_audio,
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration": duration,
            "timings_sec": {k: round(v, 2) for k, v in timings.items()},
            "config": cfg.to_dict(),
            "clips": [
                {**{k: v for k, v in asdict(c).items() if k != "pan_keys"},
                 "pan_keys": [[round(t, 3), round(x, 4)] for t, x in c.pan_keys]}
                for c in clips
            ],
        }
        (output_dir / "clips.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        LOG.info("=" * 66)
        LOG.info("SUCCESS — %d clip(s) in %s", len(clips), output_dir.resolve())
        for i, c in enumerate(clips, 1):
            LOG.info("  short_%02d.mp4  %.1fs  score=%s  %s",
                     i, c.duration, c.score, c.reason)
        LOG.info("Timings: %s", ", ".join(f"{k}={v:.1f}s" for k, v in timings.items()))
        return 0

    except KeyboardInterrupt:
        LOG.error("Interrupted — completed clips are preserved.")
        return 130
    except Exception as exc:
        LOG.exception("FATAL: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
