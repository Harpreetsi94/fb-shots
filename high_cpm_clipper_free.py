import subprocess
import sys
import shutil
import re
import torch
import math
from pathlib import Path

# ─── CONFIG ───────────────────────────────────────────────────
VIDEO_PATH   = ""
OUTPUT_DIR   = Path(__file__).resolve().parent / "shorts_output"
NUM_CLIPS    = 5
MIN_DUR      = 15
MAX_DUR      = 58
FFMPEG       = "ffmpeg"
# ──────────────────────────────────────────────────────────────

# High-CPM keywords (finance, tech, health, education, motivation)
HIGH_CPM_KEYWORDS = {
    "finance": ["money", "invest", "stock", "trading", "crypto", "bitcoin",
                "wealth", "income", "revenue", "profit", "budget", "tax",
                "loan", "credit", "savings", "retirement", "dividend",
                "earn", "salary", "paycheck", "billion", "million"],
    "tech": ["ai", "artificial intelligence", "machine learning", "code",
             "coding", "python", "software", "app", "startup", "saaas",
             "cloud", "data", "algorithm", "automation", "robot",
             "gpt", "llm", "neural", "chip", "processor"],
    "health": ["health", "fitness", "workout", "diet", "nutrition",
               "weight", "muscle", "protein", "cardio", "yoga",
               "mental health", "anxiety", "sleep", "vitamin",
               "disease", "cure", "treatment"],
    "education": ["how to", "learn", "tutorial", "step by step",
                  "explain", "understand", "mistake", "error",
                  "secret", "trick", "hack", "tip", "guide",
                  "beginner", "advanced", "master"],
    "motivation": ["success", "failure", "discipline", "habit",
                   "mindset", "goal", "dream", "achieve", "grind",
                   "hustle", "consistency", "patience", "focus"],
}

# Engagement trigger phrases
TRIGGER_PHRASES = [
    "here's the secret", "nobody tells you", "stop doing",
    "biggest mistake", "here's how", "you need to", "this changes",
    "game changer", "insane", "crazy", "shocking", "truth about",
    "why everyone is wrong", "what if", "the truth", "real reason",
    "don't make", "before you", "after you", "the problem is",
    "the solution", "let me show you", "watch this", "wait for it",
]


def find_ffmpeg():
    if shutil.which(FFMPEG):
        return FFMPEG
    candidates = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        str(Path.home() / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffmpeg.exe"),
        r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    raise FileNotFoundError(
        "ffmpeg not found. Run: winget install ffmpeg\n"
        "Or set FFMPEG variable to your ffmpeg.exe path."
    )

 
def transcribe(video: str) -> list[dict]:
    from faster_whisper import WhisperModel

    print("Transcribing... (faster-whisper, INT8 on GPU)")
    model = WhisperModel("small", device="cuda", compute_type="int8")

    print("Running transcription...")
    segments_iter, info = model.transcribe(video, beam_size=5, vad_filter=True)

    segments = []
    for seg in segments_iter:
        segments.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text.strip()
        })

    print(f"  -> {len(segments)} segments ({info.duration:.0f}s audio)")
    return segments      

def get_audio_energy(ffmpeg: str, video: str, num_samples: int = 200) -> list[float]:
    duration = get_duration(ffmpeg, video)
    step = duration / num_samples

    cmd = [
        ffmpeg, "-i", video,
        "-af", f"astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
        "-f", "null", "-"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    values = []
    for line in result.stdout.splitlines():
        m = re.search(r"lavfi\.astats\.Overall\.RMS_level=([-\d.]+)", line)
        if m:
            val = m.group(1)
            if val != '-':
                values.append(float(val))
            else:
                values.append(-60.0)   

    if not values:
        return [-40.0] * num_samples

    energies = []
    for i in range(num_samples):
        idx = min(int(i / num_samples * len(values)), len(values) - 1)
        energies.append(values[idx])

    return energies     


def get_duration(ffmpeg: str, video: str) -> float:
    cmd = [ffmpeg, "-i", video]
    result = subprocess.run(cmd, capture_output=True, text=True)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", result.stderr)
    if match:
        h, m, s = match.groups()
        return int(h) * 3600 + int(m) * 60 + float(s)
    return 0


def score_segment(text: str) -> tuple[float, str]:
    """Score a segment text for virality/CPM potential. Returns (score, reason)."""
    text_lower = text.lower()
    score = 0.0
    reasons = []

    # 1. High-CPM keyword hits (weighted by niche)
    niche_scores = {}
    for niche, keywords in HIGH_CPM_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in text_lower)
        if hits > 0:
            niche_scores[niche] = hits * 10
            reasons.append(f"{niche}({hits})")
    score += sum(niche_scores.values())

    # 2. Trigger phrases (strong engagement signals)
    triggers = sum(1 for p in TRIGGER_PHRASES if p in text_lower)
    score += triggers * 15
    if triggers:
        reasons.append(f"triggers({triggers})")

    # 3. Question marks (curiosity gap)
    score += text.count("?") * 5

    # 4. Exclamation marks (energy)
    score += text.count("!") * 3

    # 5. Number mentions (specificity = credibility)
    score += len(re.findall(r"\b\d+\b", text)) * 4

    # 6. Sentence length sweet spot (not too short, not too long)
    words = len(text.split())
    if 8 <= words <= 30:
        score += 5
    elif words > 50:
        score -= 5

    return score, ", ".join(reasons) if reasons else "general"


def select_clips(segments: list[dict], audio_energy: list[float],
                 duration: float) -> list[dict]:
    """Combine text score + audio energy to pick best clips."""
    num_samples = len(audio_energy)
    if num_samples == 0:
        num_samples = 1

    # Score each segment
    scored = []
    for i, seg in enumerate(segments):
        text_score, reason = score_segment(seg["text"])

        # Get audio energy at this segment's midpoint
        mid_t = (seg["start"] + seg["end"]) / 2
        sample_idx = min(int(mid_t / duration * num_samples), num_samples - 1)
        audio_score = max(0, (audio_energy[sample_idx] + 60) / 3)  # normalize

        total = text_score + audio_score
        scored.append({
            "idx": i,
            "start": seg["start"],
            "end": seg["end"],
            "score": total,
            "reason": reason,
        })

    # Group consecutive high-scoring segments into clips
    scored.sort(key=lambda x: x["score"], reverse=True)

    clips = []
    used_ranges = []

    for s in scored:
        if s["score"] < 5:  # minimum threshold
            break

        # Try to extend to form a MIN_DUR–MAX_DUR clip
        start = s["start"]
        end = s["end"]

        # Extend forward/backward to reach MIN_DUR
        while (end - start) < MIN_DUR:
            if s["idx"] < len(segments) - 1:
                end = segments[s["idx"] + 1]["end"]
            elif s["idx"] > 0:
                start = segments[s["idx"] - 1]["start"]
            else:
                break

        # Clamp to MAX_DUR
        if (end - start) > MAX_DUR:
            end = start + MAX_DUR

        # Check overlap
        overlap = False
        for (us, ue) in used_ranges:
            if start < ue and end > us:
                overlap = True
                break
        if overlap:
            continue

        used_ranges.append((start, end))
        clips.append({
            "start": start,
            "end": end,
            "duration": end - start,
            "score": round(s["score"], 1),
            "reason": s["reason"],
        })

        if len(clips) >= NUM_CLIPS:
            break

    clips.sort(key=lambda x: x["score"], reverse=True)
    return clips


def cut_clip(ffmpeg: str, video: str, start: float, end: float, out_path: Path):
    """Cut + reframe to 9:16 (1080x1920) vertical Shorts."""
    duration = end - start
    cmd = [
        ffmpeg, "-y",
        "-ss", str(start),
        "-i", video,
        "-t", str(duration),
        "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1:1",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def main():
    if len(sys.argv) > 1:
        video = sys.argv[1]
    else:
        video = VIDEO_PATH

    if not video:
        print("No input video given.")
        print("Usage: python high_cpm_clipper_free.py <video.mp4>")
        sys.exit(1)

    if not Path(video).exists():
        print(f"Video not found: {video}")
        sys.exit(1)

    ffmpeg = find_ffmpeg()
    print(f"Using ffmpeg: {ffmpeg}\n")

    # 1. Transcribe (free, local)
    segments = transcribe(video)

    # 2. Get audio energy (free, via ffmpeg)
    print("Analyzing audio energy...")
    duration = get_duration(ffmpeg, video)
    audio_energy = get_audio_energy(ffmpeg, video)

    # 3. Score & select (free heuristic)
    print("Scoring segments (free, no API)...")
    clips = select_clips(segments, audio_energy, duration)

    if not clips:
        print("No good segments found. Try lowering the score threshold.")
        sys.exit(0)

    # 4. Cut
    print(f"\nCutting {len(clips)} clips -> {OUTPUT_DIR.resolve()}")
    for i, c in enumerate(clips, 1):
        out = OUTPUT_DIR / f"short_{i:02d}.mp4"
        print(f"  [{i}/{len(clips)}] {c['start']:.1f}s-{c['end']:.1f}s "
              f"(score {c['score']}) - {c['reason']}")
        cut_clip(ffmpeg, video, c["start"], c["end"], out)

    # 5. Summary
    print(f"\nDone! {len(clips)} clips saved in: {OUTPUT_DIR.resolve()}")
    print("All clips are 9:16 (1080x1920) - ready for YouTube Shorts.\n")
    for i, c in enumerate(clips, 1):
        print(f"  short_{i:02d}.mp4  [{c['duration']:.0f}s]  score={c['score']}  {c['reason']}")


if __name__ == "__main__":
    main()   

#Usage: python high_cpm_clipper_free.py your_video.mp4