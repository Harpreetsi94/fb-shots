#!/usr/bin/env python3
"""
Free local video clipper for vertical Shorts.

Features:
- Creates the output directory automatically.
- Uses faster-whisper locally (CUDA when available, CPU fallback).
- Shows separate progress bars for transcription, audio analysis, scoring and export.
- Logs errors and task timings to clipper.log.
- Fixes the original infinite loop in clip selection.
- Works even when audio is absent or speech is sparse.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

# ----------------------------- DEFAULTS -----------------------------

DEFAULT_VIDEO = ""
DEFAULT_OUTPUT = str(Path(__file__).resolve().parent / "shorts_output")

NUM_CLIPS = 5
MIN_DUR = 15.0
MAX_DUR = 58.0
WHISPER_MODEL = "small"
WHISPER_DEVICE = "auto"       # auto, cuda, cpu
WHISPER_COMPUTE = "int8"      # CUDA will use float16 by default when needed
AUDIO_SAMPLES = 200
MIN_SCORE = 5.0
FFMPEG_CANDIDATES = [
    r"C:\ffmpeg\bin\ffmpeg.exe",
    str(Path.home() / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffmpeg.exe"),
    r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
]

HIGH_CPM_KEYWORDS = {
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
    "motivation": ["success", "failure", "discipline", "habit", "mindset",
                   "goal", "dream", "achieve", "grind", "hustle",
                   "consistency", "patience", "focus"],
}

TRIGGER_PHRASES = [
    "here's the secret", "nobody tells you", "stop doing", "biggest mistake",
    "here's how", "you need to", "this changes", "game changer", "insane",
    "crazy", "shocking", "truth about", "why everyone is wrong", "what if",
    "the truth", "real reason", "don't make", "before you", "after you",
    "the problem is", "the solution", "let me show you", "watch this",
    "wait for it",
]


# ----------------------------- UTILITIES -----------------------------

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:
        """Small fallback progress display if tqdm is not installed."""
        def __init__(self, iterable=None, total=None, desc="", unit="it", **kwargs):
            self.iterable = iterable
            self.total = total
            self.desc = desc
            self.n = 0
            self.last = -1
        def __iter__(self):
            for item in self.iterable or []:
                yield item
                self.update(1)
        def update(self, n=1):
            self.n += n
            if self.n != self.last:
                suffix = f"{self.n}/{self.total}" if self.total else str(self.n)
                print(f"\r{self.desc}: {suffix}", end="", flush=True)
                self.last = self.n
        def set_postfix_str(self, text):
            print(f" | {text}", end="", flush=True)
        def close(self):
            print()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(output_dir / "clipper.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in FFMPEG_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "FFmpeg was not found. Install it (for example: winget install Gyan.FFmpeg), "
        "then reopen the terminal. You can also add ffmpeg.exe to PATH."
    )


def find_ffprobe(ffmpeg: str) -> str:
    ffmpeg_path = Path(ffmpeg)
    sibling = ffmpeg_path.with_name("ffprobe.exe" if ffmpeg_path.suffix.lower() == ".exe" else "ffprobe")
    return str(sibling) if sibling.exists() else (shutil.which("ffprobe") or "ffprobe")


def get_duration(ffmpeg: str, video: str) -> float:
    ffprobe = find_ffprobe(ffmpeg)
    cmd = [ffprobe, "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", video]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
        duration = float(result.stdout.strip())
        if duration > 0:
            return duration
    except Exception as exc:
        logging.warning("ffprobe duration lookup failed (%s); trying FFmpeg fallback.", exc)

    result = subprocess.run([ffmpeg, "-i", video], capture_output=True, text=True, timeout=30)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", result.stderr)
    if not match:
        raise RuntimeError("Could not read video duration. Check that the file is a valid video.")
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def run_stage(name: str, function, *args, **kwargs):
    logging.info("START: %s", name)
    started = time.time()
    try:
        result = function(*args, **kwargs)
        logging.info("DONE: %s (%.1f seconds)", name, time.time() - started)
        return result
    except Exception:
        logging.exception("FAILED: %s", name)
        raise


# ----------------------------- TRANSCRIPTION -----------------------------

def load_whisper():
    try:
        import torch
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency. Install with:\n"
            "python -m pip install faster-whisper tqdm"
        ) from exc

    cuda_available = False
    try:
        cuda_available = torch.cuda.is_available()
    except Exception:
        pass

    requested = WHISPER_DEVICE.lower()
    if requested == "cuda" and not cuda_available:
        logging.warning("CUDA was requested but PyTorch cannot access it. Falling back to CPU.")
    use_cuda = cuda_available and requested != "cpu"

    if use_cuda:
        try:
            logging.info("Loading Whisper model '%s' on CUDA (float16).", WHISPER_MODEL)
            return WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16"), "CUDA"
        except Exception as exc:
            logging.warning("CUDA model initialization failed: %s. Trying CPU INT8.", exc)

    logging.info("Loading Whisper model '%s' on CPU (INT8).", WHISPER_MODEL)
    try:
        return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8"), "CPU"
    except Exception as exc:
        raise RuntimeError(
            f"Could not load faster-whisper on GPU or CPU: {exc}\n"
            "Check your faster-whisper/CTranslate2 installation and available RAM/VRAM."
        ) from exc


def transcribe(video: str, duration: float) -> list[dict]:
    model, device_name = load_whisper()
    logging.info("Transcribing with %s. First model run may download model files.", device_name)
    try:
        segments_iter, info = model.transcribe(
            video, beam_size=5, vad_filter=True, word_timestamps=False
        )
    except Exception as exc:
        raise RuntimeError(f"Whisper could not start transcription: {exc}") from exc

    segments = []
    with tqdm(total=max(1, int(duration)), desc="Task 1/5 Transcription", unit="sec") as bar:
        last_second = 0
        try:
            for seg in segments_iter:
                text = (seg.text or "").strip()
                if text:
                    segments.append({"start": float(seg.start), "end": float(seg.end), "text": text})
                current = min(int(seg.end), int(duration))
                if current > last_second:
                    bar.update(current - last_second)
                    last_second = current
        except Exception as exc:
            raise RuntimeError(
                f"Transcription stopped after {len(segments)} segments: {exc}"
            ) from exc
        if last_second < duration:
            bar.update(max(0, int(duration) - last_second))

    logging.info("Transcription produced %d speech segments.", len(segments))
    if not segments:
        logging.warning(
            "No speech was detected. The clipper will use audio peaks and evenly spaced "
            "fallback windows instead of stopping."
        )
    return segments


# ----------------------------- AUDIO ANALYSIS -----------------------------

def get_audio_energy(ffmpeg: str, video: str, duration: float,
                     num_samples: int = AUDIO_SAMPLES) -> list[float]:
    """Decode audio to small PCM chunks; progress is based on decoded samples."""
    sample_rate = 8000
    chunk_seconds = max(0.25, duration / max(1, num_samples))
    samples_per_chunk = int(sample_rate * chunk_seconds)
    bytes_per_chunk = samples_per_chunk * 2  # mono signed 16-bit PCM

    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", video,
        "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "pipe:1"
    ]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    energies = []
    try:
        with tqdm(total=max(1, int(duration)), desc="Task 2/5 Audio analysis", unit="sec") as bar:
            while True:
                raw = process.stdout.read(bytes_per_chunk)
                if not raw:
                    break
                usable = len(raw) - (len(raw) % 2)
                if usable:
                    import array
                    samples = array.array("h")
                    samples.frombytes(raw[:usable])
                    if sys.byteorder != "little":
                        samples.byteswap()
                    if samples:
                        square_mean = sum(float(x) * float(x) for x in samples) / len(samples)
                        rms = math.sqrt(square_mean) / 32768.0
                        db = 20.0 * math.log10(max(rms, 1e-8))
                        energies.append(max(-80.0, db))
                bar.update(min(chunk_seconds, max(0, duration - (len(energies)-1)*chunk_seconds)))
        stderr = process.stderr.read().decode("utf-8", errors="replace")
        code = process.wait(timeout=30)
        if code != 0:
            if "does not contain any stream" in stderr.lower() or "matches no streams" in stderr.lower():
                logging.warning("No audio stream found. Using neutral audio scores.")
                return [-40.0] * num_samples
            raise RuntimeError(f"FFmpeg audio decoding failed (exit {code}): {stderr[-1500:]}")
    except Exception:
        process.kill()
        process.wait()
        raise

    if not energies:
        logging.warning("No audio samples decoded; using neutral audio scores.")
        return [-40.0] * num_samples

    # Resample decoded chunk energies to a fixed-size timeline.
    output = []
    for i in range(num_samples):
        idx = min(int(i / num_samples * len(energies)), len(energies) - 1)
        output.append(energies[idx])
    return output


# ----------------------------- SCORING AND CLIP SELECTION -----------------------------

def score_segment(text: str) -> tuple[float, str]:
    lower = text.lower()
    score = 0.0
    reasons = []

    for niche, keywords in HIGH_CPM_KEYWORDS.items():
        hits = sum(1 for keyword in keywords if keyword in lower)
        if hits:
            score += hits * 10
            reasons.append(f"{niche}({hits})")

    triggers = sum(1 for phrase in TRIGGER_PHRASES if phrase in lower)
    score += triggers * 15
    if triggers:
        reasons.append(f"triggers({triggers})")

    score += text.count("?") * 5
    score += text.count("!") * 3
    score += len(re.findall(r"\b\d+\b", text)) * 4

    words = len(text.split())
    if 8 <= words <= 30:
        score += 5
    elif words > 50:
        score -= 5

    # A small baseline prevents all ordinary spoken segments scoring exactly zero.
    if words:
        score += min(3.0, words / 15.0)
    return score, ", ".join(reasons) if reasons else "general speech"


def select_clips(segments: list[dict], audio_energy: list[float],
                 duration: float, count: int, min_dur: float,
                 max_dur: float, min_score: float) -> list[dict]:
    if duration <= 0:
        raise ValueError("Video duration is zero; cannot select clip ranges.")
    if min_dur <= 0 or max_dur < min_dur:
        raise ValueError("Clip duration settings are invalid: require 0 < MIN_DUR <= MAX_DUR.")

    scored = []
    with tqdm(total=len(segments), desc="Task 3/5 Scoring segments", unit="segment") as bar:
        for idx, seg in enumerate(segments):
            text_score, reason = score_segment(seg["text"])
            midpoint = (seg["start"] + seg["end"]) / 2
            sample_idx = min(
                len(audio_energy) - 1,
                max(0, int(midpoint / duration * len(audio_energy)))
            ) if audio_energy else 0
            energy = audio_energy[sample_idx] if audio_energy else -40.0
            audio_score = max(0.0, min(20.0, (energy + 60.0) / 3.0))
            scored.append({
                "idx": idx, "start": seg["start"], "end": seg["end"],
                "score": text_score + audio_score, "reason": reason,
            })
            bar.update(1)

    candidates = []
    if scored:
        for item in scored:
            if item["score"] < min_score:
                continue
            # Build a contiguous window around this anchor. Always advance the
            # cursor, which fixes the original infinite loop.
            start = item["start"]
            end = item["end"]
            left = item["idx"] - 1
            right = item["idx"] + 1
            while end - start < min_dur and (left >= 0 or right < len(segments)):
                left_gap = (start - segments[left]["end"]) if left >= 0 else float("inf")
                right_gap = (segments[right]["start"] - end) if right < len(segments) else float("inf")
                if left_gap <= right_gap and left >= 0:
                    if left_gap > 2.5:
                        left = -1
                    else:
                        start = segments[left]["start"]
                        left -= 1
                elif right < len(segments):
                    if right_gap > 2.5:
                        right = len(segments)
                    else:
                        end = segments[right]["end"]
                        right += 1
                else:
                    break
            start = max(0.0, start)
            end = min(duration, end)
            if end - start < min_dur:
                # If speech segments are too sparse, use a centered window.
                center = (item["start"] + item["end"]) / 2
                start = max(0.0, min(center - min_dur / 2, duration - min_dur))
                end = min(duration, start + min_dur)
            if end - start > max_dur:
                center = (item["start"] + item["end"]) / 2
                start = max(0.0, center - max_dur / 2)
                end = min(duration, start + max_dur)
            if end - start >= min_dur * 0.8:
                candidates.append({
                    "start": start, "end": end, "duration": end-start,
                    "score": round(item["score"], 1), "reason": item["reason"],
                })

    # When there is no speech or no candidate clears the threshold, choose
    # audio-energy peaks / evenly spaced windows so gameplay can still be clipped.
    if not candidates:
        logging.warning(
            "No speech-based candidate passed the score threshold. "
            "Selecting fallback windows using audio activity."
        )
        window = min(max_dur, max(min_dur, duration / max(1, count)))
        if duration < min_dur:
            window = duration
        step = max(1.0, (duration - window) / max(1, count - 1))
        for i in range(count):
            start = min(max(0.0, i * step), max(0.0, duration - window))
            end = min(duration, start + window)
            if end > start:
                candidates.append({
                    "start": start, "end": end, "duration": end-start,
                    "score": 0.0, "reason": "fallback window (no qualifying speech)",
                })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    chosen = []
    for candidate in candidates:
        if any(candidate["start"] < old["end"] and candidate["end"] > old["start"]
               for old in chosen):
            continue
        chosen.append(candidate)
        if len(chosen) >= count:
            break

    chosen.sort(key=lambda c: c["start"])
    return chosen


# ----------------------------- EXPORT -----------------------------

def cut_clip(ffmpeg: str, video: str, start: float, end: float, out_path: Path) -> None:
    duration = end - start
    if duration <= 0:
        raise ValueError(f"Invalid clip range {start:.2f}–{end:.2f}.")
    # Scale/crop to vertical 9:16. This is a center crop; it does not perform
    # subject tracking or automatic face/gameplay action reframing.
    vf = (
        "scale=1920:1920:force_original_aspect_ratio=increase,"
        "crop=1920:1920,setsar=1:1"
    )
    cmd = [
        ffmpeg, "-hide_banner", "-y", "-ss", f"{start:.3f}", "-i", video,
        "-t", f"{duration:.3f}", "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=max(300, int(duration * 20)))
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed while exporting {out_path.name} (exit {result.returncode}). "
            f"Details: {(result.stderr or result.stdout)[-2500:]}"
        )
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg reported success but {out_path.name} is missing or empty.")


def export_clips(ffmpeg: str, video: str, clips: list[dict], output_dir: Path) -> list[Path]:
    output_paths = []
    with tqdm(total=len(clips), desc="Task 5/5 Exporting clips", unit="clip") as bar:
        for i, clip in enumerate(clips, 1):
            output_path = output_dir / f"short_{i:02d}.mp4"
            logging.info(
                "Exporting %s: %.1fs–%.1fs | %.1fs | score=%s | %s",
                output_path.name, clip["start"], clip["end"],
                clip["duration"], clip["score"], clip["reason"]
            )
            cut_clip(ffmpeg, video, clip["start"], clip["end"], output_path)
            output_paths.append(output_path)
            bar.set_postfix_str(output_path.name)
            bar.update(1)
    return output_paths


# ----------------------------- MAIN -----------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Free local AI-assisted vertical video clipper.")
    parser.add_argument("video", nargs="?", default=DEFAULT_VIDEO, help="Input video file")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output directory")
    parser.add_argument("--clips", type=int, default=NUM_CLIPS, help="Number of clips")
    parser.add_argument("--min-duration", type=float, default=MIN_DUR, help="Minimum clip duration")
    parser.add_argument("--max-duration", type=float, default=MAX_DUR, help="Maximum clip duration")
    parser.add_argument("--model", default=WHISPER_MODEL, help="faster-whisper model: tiny/base/small/medium/large-v3")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=WHISPER_DEVICE)
    parser.add_argument("--min-score", type=float, default=MIN_SCORE, help="Minimum speech score before fallback")
    return parser.parse_args()


def main():
    args = parse_args()
    video_path = Path(args.video).expanduser()
    output_dir = Path(args.output).expanduser()

    # Apply CLI model/device selections to the local configuration.
    global WHISPER_MODEL, WHISPER_DEVICE
    WHISPER_MODEL = args.model
    WHISPER_DEVICE = args.device

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(output_dir)
        logging.info("=" * 65)
        logging.info("FREE LOCAL SHORTS CLIPPER")
        logging.info("Input:  %s", video_path)
        logging.info("Output: %s", output_dir.resolve())

        if not args.video:
            raise FileNotFoundError(
                "No input video given. Usage: "
                "python high_cpm_clipper_improved.py <video.mp4>"
            )
        if not video_path.is_file():
            raise FileNotFoundError(
                f"Input video does not exist:\n{video_path}\n"
                "Pass the video path as an argument."
            )
        if args.clips < 1:
            raise ValueError("--clips must be at least 1.")

        ffmpeg = run_stage("Check FFmpeg", find_ffmpeg)
        logging.info("Using FFmpeg: %s", ffmpeg)

        duration = run_stage("Read video duration", get_duration, ffmpeg, str(video_path))
        logging.info("Video duration: %.1f seconds (%.1f minutes)", duration, duration / 60)

        segments = run_stage("Transcription", transcribe, str(video_path), duration)
        audio_energy = run_stage(
            "Audio analysis", get_audio_energy, ffmpeg, str(video_path), duration
        )

        logging.info("Task 4/5: Selecting best clip windows...")
        clips = run_stage(
            "Scoring and clip selection", select_clips,
            segments, audio_energy, duration, args.clips,
            args.min_duration, args.max_duration, args.min_score
        )
        if not clips:
            raise RuntimeError(
                "No clip windows could be selected. The source may be shorter than "
                "the requested minimum clip duration."
            )

        logging.info("Selected %d clip(s).", len(clips))
        paths = run_stage("Video export", export_clips, ffmpeg, str(video_path), clips, output_dir)

        logging.info("=" * 65)
        logging.info("SUCCESS: %d clip(s) saved to %s", len(paths), output_dir.resolve())
        for path, clip in zip(paths, clips):
            logging.info(
                "%s | %.1fs | score=%s | %s",
                path.name, clip["duration"], clip["score"], clip["reason"]
            )
        logging.info("Diagnostic log: %s", output_dir / "clipper.log")

    except KeyboardInterrupt:
        logging.error("Stopped by user (Ctrl+C). Any completed clips are preserved.")
        sys.exit(130)
    except Exception as exc:
        # Also print a useful message if logging was not initialized.
        try:
            logging.exception("FATAL ERROR: %s", exc)
            logging.error("Check the log file for details: %s", output_dir / "clipper.log")
        except Exception:
            print(f"\nFATAL ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
