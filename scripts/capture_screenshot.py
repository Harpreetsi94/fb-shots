#!/usr/bin/env python3
"""
Capture a screenshot of FB-Shots Studio for the README.

Launches the GUI, loads a source video, starts a real processing run,
waits for the pipeline to advance, then captures the window to a PNG.

Usage:
    python scripts/capture_screenshot.py docs/studio-status.png
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fb_studio  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "studio-status.png"
SRC = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "shorts_output" / "short_01.mp4"

# A short clip the pipeline can chew through quickly.
CLIPS = 3
MIN_DUR = 5.0
MAX_DUR = 8.0
TARGET = 6.0


def capture(root, out_path: Path) -> bool:
    """Grab the window contents as a PNG using Pillow if available."""
    try:
        from PIL import ImageGrab
    except ImportError:
        print("Pillow is required for screenshots: pip install pillow")
        return False

    root.update_idletasks()
    root.update()
    root.lift()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    root.update()
    time.sleep(1.0)

    x = root.winfo_rootx()
    y = root.winfo_rooty()
    w = root.winfo_width()
    h = root.winfo_height()
    img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)

    try:
        root.attributes("-topmost", False)
    except Exception:
        pass

    print(f"Saved {out_path}  ({w}x{h})")
    return True


def trim_left_edge(path: Path, px: int = 14) -> None:
    """
    Trim a strip from the left edge of a capture.

    On Windows the grab can include a few pixels of whatever window sits
    behind the app's left border. Cropping it keeps the screenshot clean.
    """
    try:
        from PIL import Image
    except ImportError:
        return
    im = Image.open(path)
    if im.width > px:
        im.crop((px, 0, im.width, im.height)).save(path)
        print(f"Trimmed {px}px from the left edge")


def main() -> int:
    if not SRC.is_file():
        print(f"Source video not found: {SRC}")
        print("Pass a source video path as the second argument.")
        return 1

    import tkinter as tk

    root = tk.Tk()
    studio = fb_studio.Studio(root)
    root.update()

    # Configure a short run against the sample video.
    studio.var_video.set(str(SRC))
    studio.var_output.set(str(ROOT / "shorts_output"))
    studio.var_clips.set(CLIPS)
    studio.var_min_dur.set(MIN_DUR)
    studio.var_max_dur.set(MAX_DUR)
    studio.var_target.set(TARGET)
    studio.var_profile.set("gaming")
    studio.var_no_tr.set(True)
    studio.var_encoder.set("libx264")
    root.update()

    # Start the run.
    studio.start_run()
    print("Run started; waiting for the pipeline to advance...")

    # Let the pipeline progress so the stage bars show real activity.
    deadline = time.time() + 90
    while time.time() < deadline:
        root.update()
        time.sleep(0.2)
        # Stop once the export stage is reached or the run has finished.
        stage = studio.stage_values.get("export", 0.0)
        if stage > 0:
            break
        if studio.proc is not None and studio.proc.poll() is not None:
            break

    print("Capturing...")
    ok = capture(root, OUT)
    if ok:
        trim_left_edge(OUT)

    # Clean up the child process and the window.
    try:
        studio.stop_run()
    except Exception:
        pass
    try:
        root.destroy()
    except Exception:
        pass
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
