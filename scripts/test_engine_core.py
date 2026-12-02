#!/usr/bin/env python3
"""
Smoke tests for the FB-Shots engine core.

These exercise the pure-Python parts of the pipeline - scoring, clip
selection, reframing geometry and keyword matching - so they can run in
CI without FFmpeg, a GPU, or a source video.

Run directly:
    python scripts/test_engine_core.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the repo root importable so the scripts can be loaded from anywhere.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fbshots_v5 as engine  # noqa: E402

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    """Record a single assertion result."""
    if condition:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f"  ({detail})" if detail else ""))
        FAILURES.append(name)


def test_config_validation() -> None:
    print("Config validation")
    cfg = engine.Config(video="x.mp4", target_duration=30.0,
                        min_duration=15.0, max_duration=58.0)
    try:
        cfg.validate()
        check("valid config accepted", True)
    except Exception as exc:
        check("valid config accepted", False, str(exc))

    # target below min must be rejected
    bad = engine.Config(target_duration=10.0, min_duration=15.0, max_duration=58.0)
    try:
        bad.validate()
        check("target < min rejected", False, "no exception raised")
    except ValueError:
        check("target < min rejected", True)

    # odd output width must be rejected
    bad = engine.Config(out_width=1081)
    try:
        bad.validate()
        check("odd output width rejected", False, "no exception raised")
    except ValueError:
        check("odd output width rejected", True)

    # unknown profile must be rejected
    bad = engine.Config(profile="does-not-exist")
    try:
        bad.validate()
        check("unknown profile rejected", False, "no exception raised")
    except ValueError:
        check("unknown profile rejected", True)


def test_keyword_matching() -> None:
    print("Word-boundary keyword matching")
    # "happen to be" must NOT match the tech keyword "app"
    score, reason = engine.score_text("it could happen to be that", profile="high-cpm")
    check("'happen to be' does not match 'app'", "tech" not in reason, reason)

    # "said the" must NOT match the tech keyword "ai"
    score, reason = engine.score_text("he said the answer", profile="high-cpm")
    check("'said the' does not match 'ai'", "tech" not in reason, reason)

    # a real hit must match
    score, reason = engine.score_text("the money is in the stock market", profile="high-cpm")
    check("'money' matches finance niche", "finance" in reason, reason)
    check("matching text scores above zero", score > 0, f"score={score}")


def test_motion_primary_scoring() -> None:
    print("Motion-primary gameplay scoring")
    cfg = engine.Config(profile="gta6", static_cutoff=6.0)

    # A window with strong, variable motion should beat a flat, static one.
    lively = {"mean": 22.0, "peak": 55.0, "var": 120.0, "active": 0.8, "n": 30}
    # mean is below half the static_cutoff (6.0) -> treated as a cutscene.
    dead = {"mean": 1.5, "peak": 3.0, "var": 0.2, "active": 0.0, "n": 30}
    # mean is below the cutoff but not below half of it -> partially static.
    flat = {"mean": 4.0, "peak": 8.0, "var": 3.0, "active": 0.1, "n": 30}

    live_score, live_reason = engine._gameplay_score(lively, 0.1, 0.2, cfg)
    dead_score, dead_reason = engine._gameplay_score(dead, 0.9, 0.2, cfg)
    flat_score, flat_reason = engine._gameplay_score(flat, 0.3, 0.2, cfg)

    check("lively window scores higher than static window",
          live_score > dead_score,
          f"live={live_score:.2f} static={dead_score:.2f}")
    check("static window is flagged as dialogue/static",
          "dialogue" in dead_reason, dead_reason)
    check("lively window reports motion activity",
          "motion" in live_reason, live_reason)

    # A window with SOME static penalty applied should still say so, so the
    # results table never shows an unexplained score.
    check("partially static window reports the penalty",
          "low motion" in flat_reason, flat_reason)
    check("partially static window scores below lively window",
          flat_score < live_score, f"flat={flat_score:.2f} live={live_score:.2f}")

    # A window MORE dialogue-heavy than the source baseline is penalised.
    over, _ = engine._gameplay_score(lively, 0.95, 0.2, cfg)
    under, _ = engine._gameplay_score(lively, 0.05, 0.2, cfg)
    check("excess dialogue is penalised", under > over,
          f"under={under:.2f} over={over:.2f}")


def test_scene_snapping() -> None:
    print("Scene-boundary snapping")
    scenes = [10.0, 30.0, 50.0]
    t, hit = engine.snap_to_scene(30.4, scenes, 1.5, 60.0)
    check("nearby scene is snapped to", hit and abs(t - 30.0) < 0.01, f"t={t} hit={hit}")

    t, hit = engine.snap_to_scene(42.0, scenes, 1.5, 60.0)
    check("distant timestamp is not snapped", not hit, f"t={t} hit={hit}")

    t, hit = engine.snap_to_scene(30.4, [], 1.5, 60.0)
    check("no scenes means no snapping", not hit, f"t={t} hit={hit}")


def test_geometry() -> None:
    print("Reframing geometry")
    # The engine default output is now 1:1 (1920x1920).
    check("default output is 1920x1920",
          engine.Config().out_width == 1920 and engine.Config().out_height == 1920,
          f"{engine.Config().out_width}x{engine.Config().out_height}")

    cfg = engine.Config(out_width=1920, out_height=1920)
    geo = engine.compute_geometry(cfg, 2560, 1440)

    # 16:9 -> 1:1 means the scaled frame must be wide enough to pan.
    check("scaled frame is at least output width", geo.scaled_w >= 1920, str(geo.scaled_w))
    check("scaled frame is at least output height", geo.scaled_h >= 1920, str(geo.scaled_h))
    check("horizontal crop travel exists", geo.max_x > 0, str(geo.max_x))
    check("scaled dimensions are even",
          geo.scaled_w % 2 == 0 and geo.scaled_h % 2 == 0,
          f"{geo.scaled_w}x{geo.scaled_h}")

    # A portrait source has no horizontal travel to pan across.
    geo_portrait = engine.compute_geometry(cfg, 1080, 1920)
    check("portrait source has no horizontal travel", geo_portrait.max_x == 0,
          str(geo_portrait.max_x))

    # A square source has no travel on either axis.
    geo_square = engine.compute_geometry(cfg, 1920, 1920)
    check("square source has no crop travel",
          geo_square.max_x == 0 and geo_square.max_y == 0,
          f"x={geo_square.max_x} y={geo_square.max_y}")


def test_clip_selection() -> None:
    print("Clip selection")
    cfg = engine.Config(profile="high-cpm", num_clips=2, min_duration=10.0,
                        max_duration=30.0, target_duration=20.0, min_score=1.0)
    segments = [
        engine.Segment(0.0, 4.0, "the money and the stock market"),
        engine.Segment(30.0, 34.0, "investing in crypto and the market"),
        engine.Segment(60.0, 64.0, "the money and the stock market"),
    ]
    audio = [-40.0] * 200
    clips = engine.select_clips(segments, audio, 90.0, cfg)

    check("clips were selected", len(clips) > 0, f"got {len(clips)}")
    check("clip count does not exceed the request", len(clips) <= cfg.num_clips)

    for clip in clips:
        check(f"clip {clip.start:.1f}-{clip.end:.1f} respects min duration",
              clip.duration >= cfg.min_duration - 0.01, f"{clip.duration:.2f}s")
        check(f"clip {clip.start:.1f}-{clip.end:.1f} respects max duration",
              clip.duration <= cfg.max_duration + 0.01, f"{clip.duration:.2f}s")
        check(f"clip {clip.start:.1f}-{clip.end:.1f} is inside the source",
              clip.start >= 0 and clip.end <= 90.0 + 0.01)

    # Clips must never overlap.
    for i in range(len(clips) - 1):
        a, b = clips[i], clips[i + 1]
        check(f"clips {i + 1} and {i + 2} do not overlap",
              a.end <= b.start + 0.01, f"{a.end:.2f} vs {b.start:.2f}")


def test_fallback_windows_are_distinct() -> None:
    print("Fallback window uniqueness (v3 bug regression)")
    cfg = engine.Config(num_clips=5, min_duration=15.0, max_duration=58.0,
                        target_duration=34.0)
    windows = engine._fallback_windows(90.0, cfg)

    check("fallback produced windows", len(windows) > 0, f"got {len(windows)}")
    starts = [round(w.start, 3) for w in windows]
    check("fallback windows are distinct", len(set(starts)) == len(starts), str(starts))
    check("fallback windows fit inside the source",
          all(w.end <= 90.0 + 0.01 for w in windows))


def test_motion_index() -> None:
    print("Motion index lookups")
    focus = [(i * 0.1, 0.5, float(i % 10)) for i in range(100)]
    index = engine.MotionIndex(focus, 10.0)

    check("index returns a value", index.at(1.0) >= 0.0)
    check("index centre is in range",
          index.center_at(1.0) is None or 0.0 <= index.center_at(1.0) <= 1.0)

    stats = index.window_stats(1.0, 3.0)
    check("window stats report a sample count", stats["n"] > 0, str(stats))
    check("window stats report a peak >= mean", stats["peak"] >= stats["mean"],
          str(stats))


def main() -> int:
    print("=" * 66)
    print("FB-Shots engine core smoke tests")
    print("=" * 66)

    for test in (
        test_config_validation,
        test_keyword_matching,
        test_motion_primary_scoring,
        test_scene_snapping,
        test_geometry,
        test_clip_selection,
        test_fallback_windows_are_distinct,
        test_motion_index,
    ):
        test()
        print()

    print("=" * 66)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for name in FAILURES:
            print(f"  - {name}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
