#!/usr/bin/env python3
"""
YouTube download helper for FB-Shots Studio.

Downloads a YouTube video to a local cache folder so the clipping engine
(fbshots_v5.py) can work on a plain local file.

Two entry points:

    fetch_info(url)              -> dict with title / id / duration / thumbnail
    list_formats(url)            -> list of available video quality options
    download(url, dest_dir, ...) -> Path to the downloaded local video file

Quality selection:
    The `quality` argument accepts either a preset name ("best", "2160",
    "1440", "1080", "720", "480", "360") or an explicit yt-dlp format
    selector string. The presets pick the HIGHEST bitrate stream available
    at (or below) the requested resolution, preferring AV1 > VP9 > H.264,
    and always merge with the best available audio track.

Requires:
    pip install yt-dlp
    ffmpeg on PATH (required for merging video+audio streams)
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

# yt-dlp progress hook signature: dict -> None
ProgressHook = Callable[[dict], None]


class YouTubeError(RuntimeError):
    """Raised when a YouTube URL cannot be resolved or downloaded."""


# ── URL validation ───────────────────────────────────────────────────

_VIDEO_PATHS = ("watch", "shorts", "live", "embed", "v")

_URL_RE = re.compile(
    r"^(?:https?://)?(?:[\w-]+\.)*youtube\.com/"
    r"(?:" + "|".join(_VIDEO_PATHS) + r")[/?]"
    r"[^\s]*$"
    r"|^(?:https?://)?(?:www\.)?youtu\.be/[^\s]+$",
    re.IGNORECASE,
)


def is_youtube_url(text: str) -> bool:
    """True when `text` looks like a YouTube video URL (or bare ID)."""
    s = (text or "").strip()
    if not s:
        return False
    if _URL_RE.match(s):
        return True
    # Bare 11-character video id
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{11}", s))


def normalize_url(text: str) -> str:
    """Turn a bare video id or shorthand into a canonical watch URL."""
    s = (text or "").strip()
    if not s:
        raise YouTubeError("No YouTube URL given.")
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return f"https://www.youtube.com/watch?v={s}"
    if not s.lower().startswith(("http://", "https://")):
        s = "https://" + s
    return s


# ── Quality presets ──────────────────────────────────────────────────

#: Ordered presets offered in the UI. `None` height means "no cap".
QUALITY_PRESETS: list[tuple[str, str]] = [
    ("best", "Best available (highest quality, any resolution)"),
    ("2160", "4K — 2160p (up to 3840×2160)"),
    ("1440", "2K — 1440p (up to 2560×1440)"),
    ("1080", "Full HD — 1080p (up to 1920×1080)"),
    ("720", "HD — 720p (1280×720)"),
    ("480", "SD — 480p (854×480)"),
    ("360", "Low — 360p (640×360)"),
]

#: Codec preference, best first.
#: NOTE: YouTube often serves a *low-bitrate* modern stream (AV1/VP9) and a
#: *high-bitrate* legacy H.264 stream at the same resolution. The legacy
#: stream is visibly sharper after the 9:16 crop, so bitrate is weighted
#: ahead of codec when picking a stream.
_CODEC_RANK = ("avc1", "h264", "vp9", "vp09", "av01")

#: Audio preference, best first.
_AUDIO_RANK = ("opus", "mp4a", "aac", "vorbis", "ec-3")


def _codec_rank(codec: str | None) -> int:
    c = (codec or "").lower()
    for i, name in enumerate(_CODEC_RANK):
        if c.startswith(name):
            return i
    return len(_CODEC_RANK)


def _audio_rank(codec: str | None) -> int:
    c = (codec or "").lower()
    for i, name in enumerate(_AUDIO_RANK):
        if c.startswith(name):
            return i
    return len(_AUDIO_RANK)


def build_format_selector(quality: str = "best") -> str:
    """
    Build a yt-dlp format selector string for a quality preset.

    "best"  -> no resolution cap, best codec + best audio.
    "2160"  -> best stream at 2160p or lower, best codec + best audio.
    """
    q = (quality or "best").strip().lower()
    if q in ("best", "", "max", "highest"):
        return (
            "bv*+ba/bv+ba/b"
        )
    if not q.isdigit():
        # Treat anything else as a raw yt-dlp format selector.
        return quality
    h = int(q)
    # Prefer progressive (combined) formats only as a fallback; prefer
    # separate high-bitrate video + best audio, which gives the best result.
    return (
        f"bv*[height<={h}]+ba/b[height<={h}]/bv*+ba/b"
    )


# ── yt-dlp helpers ───────────────────────────────────────────────────

def _load_yt_dlp():
    try:
        import yt_dlp  # type: ignore
        return yt_dlp
    except ImportError as exc:
        raise YouTubeError(
            "yt-dlp is not installed.\n\n"
            "Install it with:\n    pip install yt-dlp"
        ) from exc


def find_ffmpeg() -> Optional[str]:
    """Locate ffmpeg for stream merging (yt-dlp can merge without it too,
    but muxing to mp4 is far more reliable with it present)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for c in (Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
              Path.home() / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffmpeg.exe",
              Path(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe")):
        if c.is_file():
            return str(c)
    return None


# ── Cookie support (YouTube bot-check workaround) ───────────────────

#: Browsers yt-dlp can pull cookies from, in the order we try them.
BROWSER_COOKIE_SOURCES = ["firefox", "chrome", "edge", "brave", "opera",
                          "chromium", "vivaldi"]

#: Substrings in yt-dlp's error output that mean "YouTube wants a login".
_BOT_CHECK_MARKERS = (
    "sign in to confirm",
    "sign in to confirm you're not a bot",
    "confirm you are not a bot",
    "confirm you're not a bot",
    "cookies-from-browser",
    "use --cookies",
    "login required",
    "account associated with this video has been terminated",
    "requested format is not available",
)

#: Substrings that mean "this cookie source could not be loaded".
_COOKIE_LOAD_MARKERS = (
    "could not copy",
    "failed to decrypt",
    "cookie database",
    "cookies database",
    "failed to load cookies",
    "could not find chrome",
    "unable to open database file",
)


def _is_bot_check(text: str) -> bool:
    """True when an error message indicates YouTube's bot / login wall."""
    low = (text or "").lower()
    return any(m in low for m in _BOT_CHECK_MARKERS)


def _is_cookie_load_error(text: str) -> bool:
    """True when an error means the cookie source itself could not be read."""
    low = (text or "").lower()
    return any(m in low for m in _COOKIE_LOAD_MARKERS)


def _should_try_next(text: str) -> bool:
    """True when the error should fall through to the next cookie source."""
    return _is_bot_check(text) or _is_cookie_load_error(text) or \
        "cookie" in (text or "").lower()


def cookie_file_default() -> Path:
    """Where a user-supplied cookies.txt is looked up by default."""
    return Path.home() / ".fb_shots_studio" / "cookies.txt"


def _cookie_opts(source: str) -> dict:
    """
    Build yt-dlp options for a cookie source.

    `source` may be:
      ""            -> no cookies (anonymous)
      "auto"        -> no cookies here; callers iterate browsers themselves
      "firefox"     -> cookies from that browser
      "C:\\path"    -> a cookies.txt file
    """
    s = (source or "").strip()
    if not s or s.lower() in ("none", "auto"):
        # "auto" is handled by the caller, which tries one browser at a time.
        return {}
    if s.lower() in BROWSER_COOKIE_SOURCES:
        return {"cookiesfrombrowser": (s,)}
    # Treat anything else as a file path.
    p = Path(s).expanduser()
    if p.is_file():
        return {"cookiefile": str(p)}
    raise YouTubeError(f"Cookie file not found: {p}")


def _has_usable_browser_cookies() -> list[str]:
    """Return the browsers that appear to have a readable cookie store."""
    usable = []
    try:
        from yt_dlp.cookies import extract_cookies_from_browser
    except Exception:
        return usable
    for browser in BROWSER_COOKIE_SOURCES:
        try:
            jar = extract_cookies_from_browser(browser)
            if jar is not None:
                usable.append(browser)
        except Exception:
            continue
    return usable


def _base_opts() -> dict:
    return {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "socket_timeout": 30,
    }


def _run_extract(url: str, opts: dict, download: bool = False):
    """Run yt-dlp with the given options and return the info dict."""
    yt_dlp = _load_yt_dlp()
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            return ydl.extract_info(url, download=download)
    except Exception as exc:
        raise YouTubeError(str(exc)) from exc


def _friendly_cookie_error(raw: str) -> str:
    """
    Turn yt-dlp's bot-check wall into an actionable message.

    The raw yt-dlp error is long and mentions command-line flags the GUI
    user cannot type, so explain the fix in GUI terms instead.
    """
    raw = (raw or "").strip()
    if not _is_bot_check(raw):
        return f"Could not read YouTube video info:\n{raw}"

    usable = _has_usable_browser_cookies()
    lines = [
        "YouTube is asking for a sign-in (bot check).",
        "",
        "Fix — pick a cookie source in the YouTube section:",
    ]
    if usable:
        lines.append(f"  • Set Cookies to: {', '.join(usable)}")
        lines.append("")
        lines.append("  (These browsers have a readable cookie store.)")
    else:
        lines.append("  • Open YouTube in your browser and sign in, then")
        lines.append("    set Cookies to that browser.")
        lines.append("")
        lines.append("  • Chrome/Edge/Brave: close the browser first —")
        lines.append("    YouTube cookies cannot be read while it is running.")
    lines += [
        "",
        "Other options:",
        "  • Use a VPN / different network.",
        "  • Export cookies to a cookies.txt and point the app at it.",
    ]
    return "\n".join(lines)


def _cookie_attempts(cookie_source: str, make_opts) -> list[dict]:
    """
    Build the list of yt-dlp option sets to try, in order.

    The first entry is the configured source; the remaining entries are the
    other browsers, used as a fallback when YouTube shows its bot wall.
    `make_opts(cookie_opts)` builds the full option dict for each attempt.
    """
    attempts: list[dict] = []
    configured = (cookie_source or "").strip()

    if configured.lower() in BROWSER_COOKIE_SOURCES:
        # A specific browser was chosen — try it first, then the rest.
        attempts.append(make_opts(_cookie_opts(configured)))
    elif configured and configured.lower() not in ("none", "auto"):
        # A cookies.txt path — try it first, then the browsers.
        attempts.append(make_opts(_cookie_opts(configured)))
    else:
        # Anonymous first.
        attempts.append(make_opts({}))

    for browser in BROWSER_COOKIE_SOURCES:
        if browser == configured.lower():
            continue
        attempts.append(make_opts(_cookie_opts(browser)))
    return attempts


def fetch_info(url: str, cookie_source: str = "") -> dict:
    """
    Resolve metadata for a YouTube URL without downloading.

    If YouTube answers with its bot-check wall, the call is retried using
    cookies (either the given source, or any browser that works).
    """
    url = normalize_url(url)

    def _make(cookie_opts: dict) -> dict:
        o = _base_opts()
        o["skip_download"] = True
        o.update(cookie_opts)
        return o

    attempts = _cookie_attempts(cookie_source, _make)

    last_error = ""
    for attempt in attempts:
        try:
            info = _run_extract(url, attempt)
        except YouTubeError as exc:
            last_error = str(exc)
            # Any failure with a cookie source should fall through to the
            # next one; the bot wall is the common case but cookie load
            # errors (locked browser DB) must not abort the whole chain.
            if _should_try_next(last_error):
                continue
            raise YouTubeError(
                f"Could not read YouTube video info:\n{last_error}") from exc
        if not info:
            last_error = "YouTube returned no information for that URL."
            continue
        return {
            "id": info.get("id", ""),
            "title": info.get("title", "YouTube video"),
            "duration": float(info.get("duration") or 0.0),
            "uploader": info.get("uploader") or info.get("channel") or "",
            "thumbnail": info.get("thumbnail", ""),
            "webpage_url": info.get("webpage_url", url),
            "fps": float(info.get("fps") or 0.0),
            "height": int(info.get("height") or 0),
            "width": int(info.get("width") or 0),
        }

    raise YouTubeError(_friendly_cookie_error(last_error))


@dataclass
class FormatOption:
    """A selectable video quality for a YouTube source."""
    height: int
    label: str
    fps: float = 0.0
    vcodec: str = ""
    ext: str = ""
    tbr: float = 0.0
    size_mb: int = 0
    format_id: str = ""

    @property
    def key(self) -> str:
        """Stable identifier used to pick the format."""
        return str(self.height)


def list_formats(url: str, cookie_source: str = "") -> list[FormatOption]:
    """
    List the distinct video qualities available for a YouTube URL.

    Only video streams are considered; the best audio track is always
    merged in automatically.
    """
    url = normalize_url(url)

    def _make(cookie_opts: dict) -> dict:
        o = _base_opts()
        o["skip_download"] = True
        o.update(cookie_opts)
        return o

    attempts = _cookie_attempts(cookie_source, _make)

    info = None
    last_error = ""
    for attempt in attempts:
        try:
            info = _run_extract(url, attempt)
        except YouTubeError as exc:
            last_error = str(exc)
            if _should_try_next(last_error):
                continue
            raise YouTubeError(f"Could not list formats:\n{last_error}") from exc
        if info:
            break
        last_error = "YouTube returned no format information."

    if not info:
        raise YouTubeError(_friendly_cookie_error(last_error))

    best_by_height: dict[int, FormatOption] = {}
    for f in info.get("formats", []) or []:
        vcodec = f.get("vcodec")
        if not vcodec or vcodec == "none":
            continue
        height = int(f.get("height") or 0)
        if height <= 0:
            continue
        fps = float(f.get("fps") or 0.0)
        tbr = float(f.get("tbr") or f.get("vbr") or 0.0)
        size = int(f.get("filesize") or f.get("filesize_approx") or 0)
        ext = f.get("ext") or ""
        codec = vcodec.lower()

        current = best_by_height.get(height)

        # Prefer: higher fps, then HIGHER BITRATE (YouTube's low-bitrate
        # modern streams look softer once cropped), then better codec.
        def _better(a: FormatOption, b: FormatOption) -> bool:
            if a.fps != b.fps:
                return a.fps > b.fps
            if abs(a.tbr - b.tbr) > 1.0:
                return a.tbr > b.tbr
            return _codec_rank(a.vcodec) < _codec_rank(b.vcodec)

        cand = FormatOption(
            height=height,
            label="",
            fps=fps,
            vcodec=vcodec,
            ext=ext,
            tbr=tbr,
            size_mb=size // (1024 * 1024),
            format_id=f.get("format_id", ""),
        )
        if current is None or _better(cand, current):
            best_by_height[height] = cand

    options = sorted(best_by_height.values(), key=lambda o: o.height, reverse=True)
    for o in options:
        fps_txt = f"{int(o.fps)}fps" if o.fps else "—"
        codec_txt = o.vcodec.split(".")[0] if o.vcodec else "?"
        bits = f"{int(o.tbr)}kbps" if o.tbr else "?"
        size_txt = f"~{o.size_mb} MB" if o.size_mb else "size?"
        o.label = (f"{o.height}p  ({fps_txt}, {codec_txt}, {bits}, {size_txt})")
    return options


def _progress_printer(hook: Optional[ProgressHook]) -> ProgressHook:
    """Wrap a user hook and swallow progress-parse errors."""
    def _hook(d: dict) -> None:
        if hook is None:
            return
        try:
            hook(d)
        except Exception:
            pass
    return _hook


def download(
    url: str,
    dest_dir: str | Path,
    progress: Optional[ProgressHook] = None,
    quality: str = "best",
    max_height: int = 1080,
    filename_hint: str = "",
    cookie_source: str = "",
) -> Path:
    """
    Download a YouTube video into `dest_dir` and return the local file path.

    The returned file is an .mp4 that ffmpeg/ffprobe can read normally.
    `quality` selects the maximum resolution ("best", "2160", "1080", ...)
    or an explicit yt-dlp format selector.
    `cookie_source` supplies YouTube cookies when the bot wall appears.
    """
    yt_dlp = _load_yt_dlp()
    url = normalize_url(url)
    dest = Path(dest_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)

    ffmpeg = find_ffmpeg()
    selector = build_format_selector(quality)

    # Include the quality in the file name so switching quality does not
    # silently reuse a lower-resolution file from the cache.
    qtag = quality if quality.isalnum() else "best"

    def _make_opts(cookie_opts: dict) -> dict:
        o = {
            "outtmpl": str(dest / f"%(id)s_{qtag}.%(ext)s"),
            "format": selector,
            # Prefer MP4 container so the engine's ffmpeg/ffprobe path is simple.
            "merge_output_format": "mp4",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "consoletitle": False,
            "progress_hooks": [_progress_printer(progress)],
            "retries": 3,
            "fragment_retries": 3,
            "continuedl": True,
            # Prefer the ORIGINAL high-bitrate streams. Sorting by bitrate
            # before codec avoids YouTube's low-bitrate modern streams, which
            # look noticeably softer once cropped to 9:16.
            "format_sort": ["res", "fps", "br", "codec", "size"],
        }
        o.update(cookie_opts)
        if ffmpeg:
            o["ffmpeg_location"] = Path(ffmpeg).parent
        return o

    attempts = _cookie_attempts(cookie_source, _make_opts)

    info = None
    ydl = None
    last_error = ""
    for attempt in attempts:
        try:
            ydl = yt_dlp.YoutubeDL(attempt)
            info = ydl.extract_info(url, download=True)
        except Exception as exc:
            last_error = str(exc)
            if _should_try_next(last_error):
                continue
            raise YouTubeError(f"Download failed:\n{last_error}") from exc
        if info:
            break
        last_error = "Download produced no file."

    if not info:
        raise YouTubeError(_friendly_cookie_error(last_error))

    # Resolve the final merged file path.
    path = None
    requested = ydl.prepare_filename(info)
    candidate = Path(requested)
    if candidate.exists():
        path = candidate
    else:
        stem = Path(requested).stem
        for p in sorted(dest.glob(stem + ".*")):
            if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov", ".m4v"):
                path = p
                break
    if path is None or not path.exists():
        # Last resort: newest media file in the cache folder.
        media = [p for p in dest.iterdir()
                 if p.is_file() and p.suffix.lower() in
                 (".mp4", ".mkv", ".webm", ".mov", ".m4v", ".webp", ".part")]
        if media:
            path = max(media, key=lambda p: p.stat().st_mtime)
    if path is None or not path.exists():
        raise YouTubeError("Download finished but the output file was not found.")

    # Prefer a stable, readable name for the clipper.
    if filename_hint:
        safe = "".join(c if c.isalnum() or c in "-_ " else "_"
                       for c in filename_hint).strip()[:80]
        if safe:
            target = dest / f"{safe}{path.suffix}"
            if target != path and not target.exists():
                try:
                    path.rename(target)
                    path = target
                except OSError:
                    pass
    return path


@dataclass
class YouTubeSource:
    """A resolved YouTube source, ready to clip."""
    url: str
    local_path: Path
    title: str = ""
    duration: float = 0.0

    @property
    def stem(self) -> str:
        return self.local_path.stem


def cache_size(dest_dir: str | Path) -> int:
    """Total size (bytes) of the YouTube download cache."""
    d = Path(dest_dir).expanduser()
    if not d.is_dir():
        return 0
    return sum(p.stat().st_size for p in d.iterdir()
               if p.is_file() and p.suffix.lower() != ".part")


def clear_cache(dest_dir: str | Path) -> int:
    """Delete every cached download. Returns the number of bytes freed."""
    d = Path(dest_dir).expanduser()
    if not d.is_dir():
        return 0
    freed = 0
    for p in list(d.iterdir()):
        try:
            if p.is_file():
                freed += p.stat().st_size
                p.unlink()
        except OSError:
            pass
    return freed
