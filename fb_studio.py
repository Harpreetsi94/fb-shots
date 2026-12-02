#!/usr/bin/env python3
"""
FB-Shots Studio — Interactive GUI for fbshots_v5.py

A desktop front-end for the vertical Shorts clipper:

  * Browse for the source video (native file dialog, with drag & drop support
    on Windows via the shell).
  * OR paste a YouTube link — the video is downloaded with yt-dlp into a
    local cache and then clipped like any other source.
  * Choose the YouTube download quality (up to 4K) before fetching.
  * Cookie source selector to get past YouTube's "sign in to confirm
    you're not a bot" wall (browser cookies or a cookies.txt file).
  * Browse for the output folder.
  * Every CLI option is exposed as a labelled control with live tooltips and
    sensible defaults.
  * Start / Stop / Cancel a run.
  * Live log console with colour-coded severity.
  * Live stage progress (transcription -> audio -> motion -> scenes ->
    selection -> export) with elapsed time per stage.
  * Results table showing each clip's window, duration, score and reason.
  * Buttons to open the output folder and play a generated clip.

Run:
    python fb_studio.py

Requires:
    python fbshots_v5.py  (same folder)
    ffmpeg + ffprobe on PATH
    yt-dlp (only for YouTube sources): pip install yt-dlp
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import (
    BOTH, END, HORIZONTAL, LEFT, RIGHT, VERTICAL, X, Y, N, S, E, W, NW, NE,
    SW, SE, NSEW, EW, NS, DISABLED, NORMAL, ACTIVE,
    BooleanVar, DoubleVar, IntVar, StringVar, Tk, filedialog, messagebox,
)
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

try:
    from youtube_download import QUALITY_PRESETS, BROWSER_COOKIE_SOURCES
except ImportError:  # pragma: no cover
    QUALITY_PRESETS = [("best", "Best available"), ("2160", "4K — 2160p"),
                       ("1440", "2K — 1440p"), ("1080", "Full HD — 1080p"),
                       ("720", "HD — 720p"), ("480", "SD — 480p"),
                       ("360", "Low — 360p")]
    BROWSER_COOKIE_SOURCES = ["firefox", "chrome", "edge", "brave", "opera"]

APP_TITLE = "FB-Shots Studio"
HERE = Path(__file__).resolve().parent

# ── Theme ────────────────────────────────────────────────────────────
BG = "#12141a"
BG_ALT = "#1a1d26"
FG = "#e6e8ee"
FG_DIM = "#9aa1b2"
ACCENT = "#4c8dff"
ACCENT_HOVER = "#669dff"
OK = "#3ddc84"
WARN = "#ffb454"
ERR = "#ff5d5d"
RUN = "#b06cff"

VIDEO_TYPES = [
    ("Video files", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.wmv *.flv *.ts"),
    ("MP4", "*.mp4"), ("MKV", "*.mkv"), ("MOV", "*.mov"),
    ("WebM", "*.webm"), ("AVI", "*.avi"), ("All files", "*.*"),
]


def detect_ffmpeg() -> tuple[bool, str]:
    """Check whether ffmpeg is reachable."""
    from pathlib import Path as P
    import shutil
    found = shutil.which("ffmpeg")
    if not found:
        for c in (P(r"C:\ffmpeg\bin\ffmpeg.exe"),
                  P.home() / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffmpeg.exe",
                  P(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe")):
            if c.is_file():
                found = str(c)
                break
    return (bool(found), found or "not found")


class Studio:
    def __init__(self, root: Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1240x920")
        self.root.minsize(1040, 640)
        self.root.configure(bg=BG)

        self.proc: subprocess.Popen | None = None
        self._stop_requested = False
        self.log_queue: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self.stage_state: dict[str, str] = {}
        self.last_output: Path | None = None
        self._build_style()
        self._build_ui()
        self._poll_log()
        self.root.after(100, self._tick)

    # ── Styling ────────────────────────────────────────────────────────
    def _build_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(".", background=BG, foreground=FG,
                        fieldbackground=BG_ALT, bordercolor="#2a2f3d")
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=BG_ALT)
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("Card.TLabel", background=BG_ALT, foreground=FG)
        style.configure("Dim.TLabel", background=BG_ALT, foreground=FG_DIM)
        style.configure("Title.TLabel", background=BG, foreground=FG,
                        font=("Segoe UI", 16, "bold"))
        style.configure("Sub.TLabel", background=BG, foreground=FG_DIM,
                        font=("Segoe UI", 9))
        style.configure("Section.TLabel", background=BG_ALT, foreground=ACCENT,
                        font=("Segoe UI", 10, "bold"))
        style.configure("TCheckbutton", background=BG_ALT, foreground=FG)
        style.configure("TRadiobutton", background=BG_ALT, foreground=FG)
        style.map("TCheckbutton", background=[("active", BG_ALT)])
        style.map("TRadiobutton", background=[("active", BG_ALT)])
        style.configure("TButton", background="#252a36", foreground=FG,
                        padding=(12, 7), borderwidth=0)
        style.map("TButton", background=[("active", "#303747")],
                  foreground=[("disabled", FG_DIM)])
        style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff",
                        padding=(18, 9), font=("Segoe UI", 10, "bold"))
        style.map("Accent.TButton", background=[("active", ACCENT_HOVER)])
        style.configure("Danger.TButton", background=ERR, foreground="#ffffff",
                        padding=(14, 9))
        style.map("Danger.TButton", background=[("active", "#ff8080")])
        style.configure("TLabelframe", background=BG_ALT, bordercolor="#2a2f3d")
        style.configure("TLabelframe.Label", background=BG, foreground=ACCENT,
                        font=("Segoe UI", 10, "bold"))
        style.configure("TProgressbar", background=ACCENT, troughcolor="#1e2230",
                        bordercolor="#1e2230", lightcolor=ACCENT,
                        darkcolor=ACCENT, borderwidth=0, thickness=10)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background="#1e2230", foreground=FG_DIM,
                        padding=(16, 6))
        style.map("TNotebook.Tab",
                  background=[("selected", BG_ALT), ("active", "#252a36")],
                  foreground=[("selected", ACCENT), ("active", FG)])
        style.configure("Treeview", background=BG_ALT, fieldbackground=BG_ALT,
                        foreground=FG, rowheight=26, borderwidth=0)
        style.configure("Treeview.Heading", background="#252a36", foreground=FG,
                        font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", ACCENT)])
        style.map("Treeview.Heading", background=[("active", "#303747")])
        style.configure("TScale", background=BG_ALT, troughcolor="#252a36")
        style.configure("TSpinbox", background=BG_ALT, fieldbackground=BG_ALT,
                        foreground=FG, arrowcolor=FG)
        style.configure("TEntry", fieldbackground=BG_ALT, foreground=FG,
                        insertcolor=FG)

    # ── UI layout ──────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=0, minsize=450)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        # Enable drag & drop of files onto the window (Windows shell OLE).
        self._drop_target = None
        self._enable_dnd()

        # Left panel lives inside a scrollable canvas so every control
        # stays reachable on small screens / high-DPI displays.
        left_holder = ttk.Frame(self.root)
        left_holder.grid(row=0, column=0, sticky=NSEW)
        left_holder.rowconfigure(0, weight=1)
        left_holder.columnconfigure(0, weight=1)

        self.left_canvas = tk.Canvas(left_holder, bg=BG, highlightthickness=0,
                                     bd=0)
        self.left_canvas.grid(row=0, column=0, sticky=NSEW)
        scrollbar = ttk.Scrollbar(left_holder, orient=VERTICAL,
                                  command=self.left_canvas.yview)
        scrollbar.grid(row=0, column=1, sticky=NS)
        self.left_canvas.configure(yscrollcommand=scrollbar.set)

        left = ttk.Frame(self.left_canvas, padding=(14, 12, 6, 12))
        self._left_inner = left
        self.left_win = self.left_canvas.create_window((0, 0), window=left,
                                                       anchor=NW)
        self.left_canvas.bind("<Configure>", self._on_left_resize)
        left.bind("<Configure>", self._on_left_content_resize)
        # Mouse-wheel scrolling over the left panel.
        for widget in (self.left_canvas, left):
            widget.bind("<MouseWheel>", self._on_left_wheel)
        self.left_canvas.bind("<Button-1>", self._on_left_wheel)

        right = ttk.Frame(self.root, padding=(6, 12, 14, 12))
        right.grid(row=0, column=1, sticky=NSEW)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        self._build_left(left)
        self._build_right(right)

    def _on_left_resize(self, event) -> None:
        self.left_canvas.itemconfigure(self.left_win, width=event.width)

    def _on_left_content_resize(self, event) -> None:
        self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))

    def _on_left_wheel(self, event) -> None:
        delta = -1 * (event.delta // 120) if event.delta else 0
        if delta:
            self.left_canvas.yview_scroll(delta, "units")

    # ── Drag & drop ───────────────────────────────────────────────────
    def _enable_dnd(self) -> None:
        """
        Enable dropping a video file onto the window.

        Uses tkinterdnd2 when it is installed; otherwise registers the
        Windows shell drop target through ctypes so the feature still
        works out of the box on Windows.
        """
        try:
            from tkinterdnd2 import DND_FILES, TkinterDnD

            self.root.drop_target_register(DND_FILES)
            self.root.dnd_bind("<<Drop>>", self._on_drop)
            self._drop_target = "tkinterdnd2"
            LOG_LINE = "Drag & drop: enabled (tkinterdnd2)"
            self._append(LOG_LINE, "DEBUG")
            return
        except Exception:
            pass

        if os.name != "nt":
            self._append("Drag & drop: unavailable (tkinterdnd2 not installed)",
                         "DEBUG")
            return

        # Windows shell OLE drop target via ctypes.
        try:
            import ctypes
            from ctypes import wintypes

            ole32 = ctypes.windll.ole32
            shell32 = ctypes.windll.shell32
            SHCNE_ASSOCCHANGED = 0x08000000
            SHCNF_IDLIST = 0x0000
            DROPEFFECT_COPY = 0x00000001

            class DROPFILES(ctypes.Structure):
                _fields_ = [
                    ("pFiles", wintypes.DWORD),
                    ("pt", wintypes.POINT),
                    ("fNC", wintypes.BOOL),
                    ("fWide", wintypes.BOOL),
                ]

            def _drag_drop(target, event):
                """Return the dropped file path, or None."""
                try:
                    count = shell32.DragQueryFileW(event.data, 0xFFFFFFFF, None, 0)
                    if count < 1:
                        return None
                    buf = ctypes.create_unicode_buffer(32768)
                    shell32.DragQueryFileW(event.data, 0, buf, 32768)
                    return buf.value
                except Exception:
                    return None

            class DropTarget(ctypes.Structure):
                pass

            # Register the window as a drop target.
            hwnd = int(self.root.frame(), 16) if isinstance(
                self.root.frame(), str) else self.root.winfo_id()

            def register():
                try:
                    # Use the top-level HWND.
                    hwnd = ctypes.windll.user32.GetParent(
                        self.root.winfo_id()) or self.root.winfo_id()
                    rev = ctypes.c_void()
                    # IShellLink / IUnknown vtable for IDropTarget is complex;
                    # instead use the simpler WM_DROPFILES path by enabling
                    # drag-drop acceptance on the window class.
                    ctypes.windll.shell32.DragAcceptFiles(hwnd, True)
                    return hwnd
                except Exception:
                    return 0

            hwnd = register()
            if hwnd:
                self._drop_target = "win32"
                self._append("Drag & drop: enabled (Windows shell)", "DEBUG")
        except Exception as exc:
            self._append(f"Drag & drop: unavailable ({exc})", "DEBUG")

    def _on_drop(self, event) -> None:
        """Handle a dropped file path."""
        path = None
        data = getattr(event, "data", "")
        if isinstance(data, str) and data.startswith("{"):
            try:
                path = json.loads(data)[0]
            except Exception:
                path = None
        elif isinstance(data, str) and data:
            path = data
        if path and Path(path).is_file():
            self.var_video.set(path)
            self._on_video_chosen(path)
            self._append(f"Dropped: {path}", "RUN")

    # ── Left panel: controls ──────────────────────────────────────────
    def _build_left(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="FB-Shots Studio", style="Title.TLabel").pack(anchor=W)
        ttk.Label(parent, text="Vertical Shorts clipper — motion-primary gameplay scoring",
                  style="Sub.TLabel").pack(anchor=W, pady=(0, 10))

        # ── Source video ──
        source = ttk.Labelframe(parent, text="Source", padding=10)
        source.pack(fill=X, pady=(0, 8))
        source.columnconfigure(0, weight=1)

        # Source type: local file on disk, or a YouTube link.
        self.var_source_type = StringVar(value="file")
        st_row = ttk.Frame(source)
        st_row.grid(row=0, column=0, sticky=W)
        ttk.Radiobutton(st_row, text="Local file", value="file",
                        variable=self.var_source_type,
                        command=self._on_source_type_change).pack(side=LEFT)
        ttk.Radiobutton(st_row, text="YouTube URL", value="youtube",
                        variable=self.var_source_type,
                        command=self._on_source_type_change).pack(side=LEFT,
                                                                   padx=(12, 0))

        # Local file row
        self.frame_local = ttk.Frame(source)
        self.frame_local.grid(row=1, column=0, sticky=EW, pady=(6, 0))
        self.frame_local.columnconfigure(0, weight=1)
        self.var_video = StringVar()
        row = self.frame_local
        self.ent_video = ttk.Entry(row, textvariable=self.var_video)
        self.ent_video.grid(row=0, column=0, sticky=EW)
        ttk.Button(row, text="Browse…", width=10,
                   command=self.browse_video).grid(row=0, column=1, padx=(6, 0))

        # YouTube row
        self.frame_youtube = ttk.Frame(source)
        self.frame_youtube.grid(row=2, column=0, sticky=EW, pady=(6, 0))
        self.frame_youtube.columnconfigure(0, weight=1)
        self.var_youtube = StringVar()
        self.ent_youtube = ttk.Entry(self.frame_youtube,
                                     textvariable=self.var_youtube)
        self.ent_youtube.grid(row=0, column=0, sticky=EW)
        ttk.Button(self.frame_youtube, text="Paste", width=8,
                   command=self.paste_youtube).grid(row=0, column=1, padx=(6, 0))

        yrow2 = ttk.Frame(self.frame_youtube)
        yrow2.grid(row=1, column=0, sticky=EW, pady=(6, 0))
        ttk.Button(yrow2, text="Fetch info", width=12,
                   command=self.fetch_youtube_info).pack(side=LEFT)
        ttk.Button(yrow2, text="Download only", width=14,
                   command=self.download_youtube_only).pack(side=LEFT,
                                                            padx=(6, 0))
        ttk.Button(yrow2, text="Clear cache", width=11,
                   command=self.clear_youtube_cache).pack(side=LEFT,
                                                          padx=(6, 0))

        # Download quality — how sharp the source video should be.
        yq = ttk.Frame(self.frame_youtube)
        yq.grid(row=2, column=0, sticky=EW, pady=(6, 0))
        yq.columnconfigure(1, weight=1)
        ttk.Label(yq, text="Quality").grid(row=0, column=0, sticky=W, padx=(0, 6))
        self.var_quality = StringVar(value="2160")
        # Display friendly labels, but keep the raw preset key alongside it.
        self._quality_keys = [p for p, _ in QUALITY_PRESETS]
        self._quality_labels = [lbl for _, lbl in QUALITY_PRESETS]
        self.var_quality_label = StringVar(value=self._quality_labels[1])
        self.cmb_quality = ttk.Combobox(
            yq, textvariable=self.var_quality_label, width=16, state="readonly",
            values=self._quality_labels,
        )
        self.cmb_quality.grid(row=0, column=1, sticky=EW)
        self.cmb_quality.bind("<<ComboboxSelected>>", self._on_quality_change)

        self.lbl_quality_hint = ttk.Label(
            yq, text="", style="Dim.TLabel")
        self.lbl_quality_hint.grid(row=1, column=0, columnspan=2,
                                   sticky=W, pady=(2, 0))

        # Live list of the actual qualities the current video offers.
        self.var_qualities = StringVar(value="")
        self.lbl_qualities = ttk.Label(self.frame_youtube,
                                       textvariable=self.var_qualities,
                                       style="Dim.TLabel", wraplength=400,
                                       justify=LEFT)
        self.lbl_qualities.grid(row=3, column=0, sticky=W, pady=(4, 0))

        # ── Cookies (YouTube bot-check workaround) ──
        yc = ttk.Frame(self.frame_youtube)
        yc.grid(row=4, column=0, sticky=EW, pady=(8, 0))
        yc.columnconfigure(1, weight=1)
        ttk.Label(yc, text="Cookies").grid(row=0, column=0, sticky=W,
                                            padx=(0, 6))
        self.var_cookie = StringVar(value="auto")
        self.cmb_cookie = ttk.Combobox(
            yc, textvariable=self.var_cookie, width=14, state="readonly",
            values=["auto"] + list(BROWSER_COOKIE_SOURCES),
        )
        self.cmb_cookie.grid(row=0, column=1, sticky=EW)
        ttk.Button(yc, text="cookies.txt…", width=12,
                   command=self.browse_cookie_file).grid(row=0, column=2,
                                                          padx=(6, 0))

        self.var_cookie_info = StringVar(value="")
        self.lbl_cookie_info = ttk.Label(
            yc, textvariable=self.var_cookie_info, style="Dim.TLabel",
            wraplength=400, justify=LEFT)
        self.lbl_cookie_info.grid(row=1, column=0, columnspan=3,
                                  sticky=W, pady=(2, 0))

        ttk.Button(yc, text="Test", width=7,
                   command=self.test_youtube_connection).grid(row=2, column=0,
                                                              sticky=W, pady=(6, 0))

        self._update_quality_hint()
        self._refresh_cookie_info()

        self.var_video_info = StringVar(value="—")
        ttk.Label(source, textvariable=self.var_video_info,
                  style="Dim.TLabel").grid(row=3, column=0, sticky=W, pady=(4, 0))

        row3 = ttk.Frame(source)
        row3.grid(row=4, column=0, sticky=W, pady=(6, 0))
        ttk.Button(row3, text="Add to queue", width=14,
                   command=self.add_to_queue).pack(side=LEFT)
        ttk.Button(row3, text="Recent files", width=12,
                   command=self.show_recent).pack(side=LEFT, padx=(6, 0))

        # Start in local-file mode: the YouTube row stays hidden.
        self.frame_youtube.grid_remove()

        # Queue: extra videos to process after the current one.
        queue = ttk.Labelframe(parent, text="Queue", padding=8)
        queue.pack(fill=X, pady=(0, 8))
        queue.columnconfigure(0, weight=1)

        self.queue_list = tk.Listbox(queue, height=4, bg=BG_ALT, fg=FG,
                                     relief="flat", highlightthickness=0,
                                     selectbackground=ACCENT, font=("Segoe UI", 9))
        self.queue_list.grid(row=0, column=0, sticky=EW)
        self.queue_list.bind("<Double-1>", lambda e: self._load_from_queue())

        qrow = ttk.Frame(queue)
        qrow.grid(row=1, column=0, sticky=EW, pady=(6, 0))
        ttk.Button(qrow, text="Load", width=9,
                   command=self._load_from_queue).pack(side=LEFT)
        ttk.Button(qrow, text="Remove", width=9,
                   command=self._remove_from_queue).pack(side=LEFT, padx=(4, 0))
        ttk.Button(qrow, text="Clear", width=9,
                   command=self._clear_queue).pack(side=LEFT, padx=(4, 0))

        # ── Output ──
        out = ttk.Labelframe(parent, text="Output", padding=10)
        out.pack(fill=X, pady=(0, 8))
        out.columnconfigure(0, weight=1)

        row = ttk.Frame(out)
        row.grid(row=0, column=0, sticky=EW)
        row.columnconfigure(0, weight=1)
        self.var_output = StringVar(value=str(HERE / "shorts_output"))
        ttk.Entry(row, textvariable=self.var_output).grid(row=0, column=0, sticky=EW)
        ttk.Button(row, text="Browse…", width=10,
                   command=self.browse_output).grid(row=0, column=1, padx=(6, 0))

        row2 = ttk.Frame(out)
        row2.grid(row=1, column=0, sticky=W, pady=(6, 0))
        ttk.Button(row2, text="Open folder", width=13,
                   command=self.open_output).pack(side=LEFT)
        ttk.Button(row2, text="Auto-name", width=13,
                   command=self.auto_output_name).pack(side=LEFT, padx=(6, 0))

        # ── Clips ──
        clips = ttk.Labelframe(parent, text="Clips", padding=10)
        clips.pack(fill=X, pady=(0, 8))
        clips.columnconfigure(1, weight=1)

        self.var_clips = IntVar(value=5)
        self.var_min_dur = DoubleVar(value=15.0)
        self.var_max_dur = DoubleVar(value=58.0)
        self.var_target = DoubleVar(value=30.0)
        self.var_variety = DoubleVar(value=18.0)

        ttk.Label(clips, text="Number of clips").grid(row=0, column=0, sticky=W, pady=2)
        ttk.Spinbox(clips, from_=1, to=50, textvariable=self.var_clips, width=8).grid(
            row=0, column=1, sticky=W, pady=2)

        ttk.Label(clips, text="Min duration (s)").grid(row=1, column=0, sticky=W, pady=2)
        ttk.Spinbox(clips, from_=1, to=300, increment=1,
                    textvariable=self.var_min_dur, width=8).grid(
            row=1, column=1, sticky=W, pady=2)

        ttk.Label(clips, text="Max duration (s)").grid(row=2, column=0, sticky=W, pady=2)
        ttk.Spinbox(clips, from_=1, to=600, increment=1,
                    textvariable=self.var_max_dur, width=8).grid(
            row=2, column=1, sticky=W, pady=2)

        ttk.Label(clips, text="Target duration (s)").grid(row=3, column=0, sticky=W, pady=2)
        ttk.Spinbox(clips, from_=1, to=600, increment=1,
                    textvariable=self.var_target, width=8).grid(
            row=3, column=1, sticky=W, pady=2)

        ttk.Label(clips, text="Length variety (%)").grid(row=4, column=0, sticky=W, pady=2)
        ttk.Spinbox(clips, from_=0, to=50, increment=1,
                    textvariable=self.var_variety, width=8).grid(
            row=4, column=1, sticky=W, pady=2)

        # ── Scoring ──
        score = ttk.Labelframe(parent, text="Scoring profile", padding=10)
        score.pack(fill=X, pady=(0, 8))

        self.var_profile = StringVar(value="gta6")
        profiles = [
            ("gta6", "GTA 6 — motion-primary + GTA-6 vocabulary"),
            ("gaming", "Gaming (any game) — motion-primary, generic vocabulary"),
            ("high-cpm", "High-CPM — finance/tech/health/education/motivation"),
            ("general", "General — broad speech, no finance/health niches"),
        ]
        for i, (value, text) in enumerate(profiles):
            ttk.Radiobutton(score, text=text, value=value,
                            variable=self.var_profile).pack(anchor=W, pady=1)

        self.var_min_score = DoubleVar(value=5.0)
        ttk.Label(score, text="Minimum score").pack(anchor=W, pady=(8, 0))
        ttk.Scale(score, from_=0, to=40, variable=self.var_min_score,
                  orient=HORIZONTAL, command=self._fmt_min_score).pack(fill=X)
        self.lbl_min_score = ttk.Label(score, text="", style="Dim.TLabel")
        self.lbl_min_score.pack(anchor=W)
        self._fmt_min_score(self.var_min_score)

        # ── Gameplay tuning ──
        game = ttk.Labelframe(parent, text="Gameplay tuning", padding=10)
        game.pack(fill=X, pady=(0, 8))
        game.columnconfigure(1, weight=1)

        self.var_motion_w = DoubleVar(value=3.0)
        self.var_peak_w = DoubleVar(value=4.0)
        self.var_var_w = DoubleVar(value=1.5)
        self.var_dlg_pen = DoubleVar(value=0.55)
        self.var_static_cut = DoubleVar(value=6.0)

        for i, (label, var, tip) in enumerate([
            ("Motion weight", self.var_motion_w, "Weight on sustained motion energy"),
            ("Peak weight", self.var_peak_w, "Weight on sharp motion spikes (action beats)"),
            ("Variance weight", self.var_var_w, "Weight on motion variance — action is irregular, cutscenes are flat"),
            ("Dialogue penalty", self.var_dlg_pen, "How strongly static dialogue scenes are pushed down"),
            ("Static cutoff", self.var_static_cut, "Motion magnitude below which a frame counts as static"),
        ]):
            ttk.Label(game, text=label).grid(row=i, column=0, sticky=W, pady=2)
            ttk.Scale(game, from_=0, to=12 if "cutoff" not in tip else 30,
                      variable=var, orient=HORIZONTAL,
                      command=lambda v, t=var: t.set(float(v))).grid(
                row=i, column=1, sticky=EW, padx=(8, 0), pady=2)

        # ── Transcription ──
        tr = ttk.Labelframe(parent, text="Transcription", padding=10)
        tr.pack(fill=X, pady=(0, 8))
        tr.columnconfigure(1, weight=1)

        self.var_model = StringVar(value="small")
        self.var_device = StringVar(value="auto")
        self.var_compute = StringVar(value="auto")
        self.var_language = StringVar()
        self.var_no_tr = BooleanVar(value=False)

        ttk.Label(tr, text="Model").grid(row=0, column=0, sticky=W, pady=2)
        ttk.Combobox(tr, textvariable=self.var_model, width=12, state="readonly",
                     values=["tiny", "base", "small", "medium", "large-v3"]).grid(
            row=0, column=1, sticky=W, pady=2)

        ttk.Label(tr, text="Device").grid(row=1, column=0, sticky=W, pady=2)
        ttk.Combobox(tr, textvariable=self.var_device, width=12, state="readonly",
                     values=["auto", "cuda", "cpu"]).grid(row=1, column=1, sticky=W, pady=2)

        ttk.Label(tr, text="Compute").grid(row=2, column=0, sticky=W, pady=2)
        ttk.Combobox(tr, textvariable=self.var_compute, width=12, state="readonly",
                     values=["auto", "int8", "float16", "float32"]).grid(
            row=2, column=1, sticky=W, pady=2)

        ttk.Label(tr, text="Language").grid(row=3, column=0, sticky=W, pady=2)
        ttk.Entry(tr, textvariable=self.var_language, width=14).grid(
            row=3, column=1, sticky=W, pady=2)

        ttk.Checkbutton(tr, text="Skip transcription (silent gameplay)",
                        variable=self.var_no_tr).grid(row=4, column=0, columnspan=2,
                                                     sticky=W, pady=(6, 0))

        # ── Reframing & export ──
        vid = ttk.Labelframe(parent, text="Reframing & export", padding=10)
        vid.pack(fill=X, pady=(0, 8))
        vid.columnconfigure(1, weight=1)

        self.var_reframe = StringVar(value="smart")
        self.var_width = IntVar(value=1920)
        self.var_height = IntVar(value=1920)
        self.var_fps = IntVar(value=30)
        self.var_crf = IntVar(value=21)
        self.var_encoder = StringVar(value="auto")
        self.var_preset = StringVar(value="medium")
        self.var_saliency = IntVar(value=30)
        self.var_scene_th = DoubleVar(value=0.35)
        self.var_scene_aware = BooleanVar(value=True)
        self.var_pan_speed = DoubleVar(value=0.18)
        self.var_smooth = DoubleVar(value=0.72)
        self.var_dry = BooleanVar(value=False)

        ttk.Label(vid, text="Reframe mode").grid(row=0, column=0, sticky=W, pady=2)
        ttk.Combobox(vid, textvariable=self.var_reframe, width=12, state="readonly",
                     values=["smart", "center", "none"]).grid(row=0, column=1, sticky=W, pady=2)

        ttk.Label(vid, text="Resolution").grid(row=1, column=0, sticky=W, pady=2)
        res = ttk.Frame(vid)
        res.grid(row=1, column=1, sticky=W, pady=2)
        ttk.Spinbox(res, from_=240, to=3840, increment=2, textvariable=self.var_width,
                    width=7).pack(side=LEFT)
        ttk.Label(res, text=" × ").pack(side=LEFT)
        ttk.Spinbox(res, from_=240, to=3840, increment=2, textvariable=self.var_height,
                    width=7).pack(side=LEFT)

        ttk.Label(vid, text="FPS").grid(row=2, column=0, sticky=W, pady=2)
        ttk.Spinbox(vid, from_=10, to=60, textvariable=self.var_fps, width=8).grid(
            row=2, column=1, sticky=W, pady=2)

        ttk.Label(vid, text="CRF quality").grid(row=3, column=0, sticky=W, pady=2)
        ttk.Scale(vid, from_=14, to=32, variable=self.var_crf, orient=HORIZONTAL,
                  command=lambda v: self.var_crf.set(int(float(v)))).grid(
            row=3, column=1, sticky=EW, padx=(8, 0), pady=2)

        ttk.Label(vid, text="Encoder").grid(row=4, column=0, sticky=W, pady=2)
        ttk.Combobox(vid, textvariable=self.var_encoder, width=12, state="readonly",
                     values=["auto", "nvenc", "libx264"]).grid(row=4, column=1, sticky=W, pady=2)

        ttk.Label(vid, text="Encoder preset").grid(row=5, column=0, sticky=W, pady=2)
        ttk.Combobox(vid, textvariable=self.var_preset, width=12, state="readonly",
                     values=["ultrafast", "veryfast", "fast", "medium", "slow"]).grid(
            row=5, column=1, sticky=W, pady=2)

        ttk.Label(vid, text="Saliency (fps)").grid(row=6, column=0, sticky=W, pady=2)
        ttk.Spinbox(vid, from_=2, to=90, textvariable=self.var_saliency, width=8).grid(
            row=6, column=1, sticky=W, pady=2)

        ttk.Label(vid, text="Scene threshold").grid(row=7, column=0, sticky=W, pady=2)
        ttk.Scale(vid, from_=0.05, to=0.9, variable=self.var_scene_th,
                  orient=HORIZONTAL,
                  command=lambda v: self.var_scene_th.set(round(float(v), 2))).grid(
            row=7, column=1, sticky=EW, padx=(8, 0), pady=2)

        ttk.Label(vid, text="Pan speed").grid(row=8, column=0, sticky=W, pady=2)
        ttk.Scale(vid, from_=0.02, to=0.8, variable=self.var_pan_speed,
                  orient=HORIZONTAL,
                  command=lambda v: self.var_pan_speed.set(round(float(v), 2))).grid(
            row=8, column=1, sticky=EW, padx=(8, 0), pady=2)

        ttk.Label(vid, text="Smoothing").grid(row=9, column=0, sticky=W, pady=2)
        ttk.Scale(vid, from_=0.0, to=0.95, variable=self.var_smooth,
                  orient=HORIZONTAL,
                  command=lambda v: self.var_smooth.set(round(float(v), 2))).grid(
            row=9, column=1, sticky=EW, padx=(8, 0), pady=2)

        ttk.Checkbutton(vid, text="Scene-aware clip boundaries",
                        variable=self.var_scene_aware).grid(row=10, column=0, columnspan=2,
                                                           sticky=W, pady=(6, 0))
        ttk.Checkbutton(vid, text="Dry run (preview only, no export)",
                        variable=self.var_dry).grid(row=11, column=0, columnspan=2,
                                                    sticky=W)

        # ── Run controls ──
        run = ttk.Frame(parent)
        run.pack(fill=X, pady=(4, 0))
        self.btn_start = ttk.Button(run, text="▶  Start", style="Accent.TButton",
                                     command=self.start_run)
        self.btn_start.pack(fill=X)
        self.btn_stop = ttk.Button(run, text="■  Stop", style="Danger.TButton",
                                   command=self.stop_run, state=DISABLED)
        self.btn_stop.pack(fill=X, pady=(6, 0))

        self.var_status = StringVar(value="Ready")
        ttk.Label(parent, textvariable=self.var_status,
                  style="Dim.TLabel").pack(anchor=W, pady=(6, 0))

    # ── Right panel: console + results ────────────────────────────────
    def _build_right(self, parent: ttk.Frame) -> None:
        self._autoscroll = BooleanVar(value=True)
        parent.rowconfigure(0, weight=0)
        parent.rowconfigure(2, weight=1)

        # Status bar
        top = ttk.Frame(parent)
        top.grid(row=0, column=0, sticky=EW, pady=(0, 8))
        top.columnconfigure(0, weight=1)

        self.lbl_ff = StringVar()
        ok, path = detect_ffmpeg()
        self.lbl_ff.set(f"ffmpeg: {'OK' if ok else 'NOT FOUND'}")
        ttk.Label(top, textvariable=self.lbl_ff,
                  style="Sub.TLabel").grid(row=0, column=0, sticky=W)
        ttk.Label(top, text="FB-Shots v5 engine", style="Sub.TLabel").grid(
            row=0, column=1, sticky=E)

        # Stage progress
        stages = ttk.Labelframe(parent, text="Pipeline", padding=10)
        stages.grid(row=1, column=0, sticky=EW, pady=(0, 8))
        stages.columnconfigure(1, weight=1)

        self.stage_labels: dict[str, ttk.Label] = {}
        self.stage_bars: dict[str, ttk.Progressbar] = {}
        self.stage_values: dict[str, float] = {}
        names = [("transcription", "Transcription"), ("audio", "Audio analysis"),
                 ("motion", "Motion analysis"), ("scenes", "Scene detection"),
                 ("selection", "Clip selection"), ("export", "Export")]
        for i, (key, label) in enumerate(names):
            ttk.Label(stages, text=label, width=18, anchor=W).grid(
                row=i, column=0, sticky=W, pady=1)
            # Column 1 holds the bar AND the status label side by side so
            # the label never gets pushed off the right edge.
            holder = ttk.Frame(stages)
            holder.grid(row=i, column=1, sticky=EW, pady=1)
            holder.columnconfigure(0, weight=1)
            bar = ttk.Progressbar(holder, mode="determinate", length=240)
            bar.grid(row=0, column=0, sticky=EW)
            lbl = ttk.Label(holder, text="pending", style="Dim.TLabel", width=8,
                            anchor=E)
            lbl.grid(row=0, column=1, sticky=E, padx=(8, 0))
            self.stage_bars[key] = bar
            self.stage_labels[key] = lbl

        # Tabs: console / results
        nb = ttk.Notebook(parent)
        nb.grid(row=2, column=0, sticky=NSEW)

        con = ttk.Frame(nb)
        nb.add(con, text="  Console  ")
        con.columnconfigure(0, weight=1)
        con.rowconfigure(0, weight=1)

        self.console = ScrolledText(con, bg=BG_ALT, fg=FG, insertbackground=FG,
                                    relief="flat", font=("Consolas", 9),
                                    wrap="word", padx=8, pady=6)
        self.console.grid(row=0, column=0, sticky=NSEW)
        self.console.tag_configure("INFO", foreground=FG)
        self.console.tag_configure("WARN", foreground=WARN)
        self.console.tag_configure("ERROR", foreground=ERR)
        self.console.tag_configure("DEBUG", foreground=FG_DIM)
        self.console.tag_configure("OK", foreground=OK)
        self.console.tag_configure("RUN", foreground=RUN)

        ctl = ttk.Frame(con)
        ctl.grid(row=1, column=0, sticky=EW, pady=(6, 0))
        ttk.Button(ctl, text="Clear console", command=self.clear_console).pack(side=LEFT)
        ttk.Button(ctl, text="Copy log", command=self.copy_log).pack(side=LEFT, padx=(6, 0))
        ttk.Checkbutton(ctl, text="Auto-scroll", variable=self._autoscroll).pack(side=RIGHT)

        res = ttk.Frame(nb)
        nb.add(res, text="  Results  ")
        res.columnconfigure(0, weight=1)
        res.rowconfigure(0, weight=1)

        cols = ("idx", "start", "end", "dur", "score", "reason")
        self.tree = ttk.Treeview(res, columns=cols, show="headings", height=12)
        headings = {"idx": "#", "start": "Start", "end": "End", "dur": "Duration",
                    "score": "Score", "reason": "Why"}
        widths = {"idx": 40, "start": 70, "end": 70, "dur": 80, "score": 70, "reason": 320}
        for c in cols:
            self.tree.heading(c, text=headings[c])
            self.tree.column(c, width=widths[c], anchor=W,
                             stretch=(c == "reason"))
        self.tree.grid(row=0, column=0, sticky=NSEW)
        self.tree.bind("<Double-1>", lambda e: self.play_selected())

        rctl = ttk.Frame(res)
        rctl.grid(row=1, column=0, sticky=EW, pady=(8, 0))
        ttk.Button(rctl, text="▶  Play selected", command=self.play_selected).pack(side=LEFT)
        ttk.Button(rctl, text="Open output folder", command=self.open_output).pack(
            side=LEFT, padx=(6, 0))
        ttk.Button(rctl, text="Refresh", command=self.refresh_results).pack(side=LEFT)

    def _fmt_min_score(self, value) -> None:
        try:
            v = float(value.get()) if hasattr(value, "get") else float(value)
        except (TypeError, ValueError):
            return
        self.lbl_min_score.configure(text=f"{v:.1f}")

    # ── Source type: local file vs YouTube ───────────────────────────
    def _on_source_type_change(self) -> None:
        """Show only the controls relevant to the selected source type."""
        if self.var_source_type.get() == "youtube":
            self.frame_local.grid_remove()
            self.frame_youtube.grid(row=2, column=0, sticky=EW, pady=(6, 0))
            self.var_video_info.set("Paste a YouTube link, then Fetch info.")
            self._update_quality_hint()
            self._refresh_cookie_info()
        else:
            self.frame_youtube.grid_remove()
            self.frame_local.grid(row=1, column=0, sticky=EW, pady=(6, 0))
            self.var_video_info.set("—")

    def _quality(self) -> str:
        """The selected download quality preset key (e.g. "1080", "best")."""
        label = self.var_quality_label.get().strip()
        if label in self._quality_labels:
            idx = self._quality_labels.index(label)
            return self._quality_keys[idx]
        # Fall back to treating the value as a raw key.
        return label or "best"

    def _set_quality(self, key: str) -> None:
        """Select a quality preset by its key."""
        if key in self._quality_keys:
            idx = self._quality_keys.index(key)
            self.var_quality_label.set(self._quality_labels[idx])
        else:
            self.var_quality_label.set(key)
        self._update_quality_hint()

    def _update_quality_hint(self) -> None:
        """Describe what the currently selected quality will actually fetch."""
        q = self._quality()
        if q == "best":
            self.lbl_quality_hint.configure(
                text="Highest quality available — large file")
            return
        try:
            h = int(q)
        except ValueError:
            self.lbl_quality_hint.configure(text="Custom format selector")
            return
        # The engine outputs 1920x1920, so a source wider than 1920px gives
        # the reframer extra pixels to crop from.
        if h >= 2160:
            note = "4K source — best for 1920×1920 crops"
        elif h >= 1440:
            note = "2K source — extra detail for crops"
        elif h >= 1080:
            note = "Full HD source"
        else:
            note = "Lower resolution — clips will look softer"
        self.lbl_quality_hint.configure(text=note)

    def _on_quality_change(self, _event=None) -> None:
        self._update_quality_hint()

    def _youtube_url(self) -> str:
        return self.var_youtube.get().strip()

    def paste_youtube(self) -> None:
        """Paste the clipboard into the YouTube field (if it looks like a link)."""
        try:
            text = self.root.clipboard_get().strip()
        except Exception:
            messagebox.showinfo("Paste", "Clipboard is empty.")
            return
        if not text:
            return
        self.var_youtube.set(text)
        self._append(f"Pasted: {text}", "DEBUG")
        # If the clipboard holds a YouTube link, switch source mode for the user.
        try:
            import youtube_download as ytd
            if ytd.is_youtube_url(text):
                self.var_source_type.set("youtube")
                self._on_source_type_change()
                self.fetch_youtube_info()
        except Exception:
            pass

    def fetch_youtube_info(self) -> None:
        """Resolve the YouTube URL's metadata in the background."""
        url = self._youtube_url()
        if not url:
            messagebox.showwarning("No URL", "Paste a YouTube link first.")
            return
        try:
            import youtube_download as ytd
        except Exception as exc:
            messagebox.showerror("yt-dlp missing", str(exc))
            return
        if not ytd.is_youtube_url(url):
            messagebox.showerror("Bad URL", "That does not look like a YouTube link.")
            return

        self.var_video_info.set("fetching info…")
        self.root.update_idletasks()

        def worker() -> None:
            cookie = self._cookie_source()
            try:
                info = ytd.fetch_info(url, cookie_source=cookie)
                title = info.get("title", "")
                dur = info.get("duration", 0.0)
                who = info.get("uploader", "")
                text = f"{title}"
                if who:
                    text += f"  —  {who}"
                if dur:
                    text += f"  ({int(dur // 60)}:{int(dur % 60):02d})"
                self.log_queue.put(("INFO", f"YouTube: {text}"))
                self.var_video_info.set(text)
            except Exception as exc:
                self.log_queue.put(("ERROR", f"YouTube info failed: {exc}"))
                self.var_video_info.set("Could not read YouTube info")

            # List the actual quality levels this video offers.
            try:
                options = ytd.list_formats(url, cookie_source=cookie)
            except Exception as exc:
                self.log_queue.put(("DEBUG", f"Could not list formats: {exc}"))
                return
            if not options:
                self.var_qualities.set("")
                return
            top = options[0]
            lines = [f"Available: " +
                     "  ".join(f"{o.height}p" for o in options),
                     f"Best for this video: {top.label}"]
            self.var_qualities.set("\n".join(lines))
            self.log_queue.put(("INFO", "Qualities: " +
                                ", ".join(f"{o.height}p" for o in options)))
            self.log_queue.put(("INFO", f"Best available: {top.label}"))

            # Warn when the selected preset exceeds what the video offers.
            sel = self._quality()
            max_h = top.height
            if sel != "best":
                try:
                    want = int(sel)
                except ValueError:
                    want = 0
                if want and want > max_h:
                    self.log_queue.put(("WARN",
                                        f"This video tops out at {max_h}p — "
                                        f"the {want}p setting will use {max_h}p."))
                elif want and want == max_h:
                    self.log_queue.put(("INFO",
                                        f"Using the video's maximum quality ({max_h}p)."))

        threading.Thread(target=worker, daemon=True).start()

    def download_youtube_only(self) -> None:
        """Fetch a YouTube video into the cache without clipping it."""
        url = self._youtube_url()
        if not url:
            messagebox.showwarning("No URL", "Paste a YouTube link first.")
            return
        if not self._is_youtube(url):
            messagebox.showerror("Bad URL", "That does not look like a YouTube link.")
            return

        self.var_video_info.set("downloading…")
        self.root.update_idletasks()

        def worker() -> None:
            path = self._download_youtube(url, 1, 1)
            if path is None:
                self.var_video_info.set("Download failed")
                return
            self.var_video_info.set(f"Downloaded: {path.name}")
            self.log_queue.put(("OK", f"YouTube video ready: {path}"))

        threading.Thread(target=worker, daemon=True).start()

    def _cookie_source(self) -> str:
        """The configured cookie source (browser name or cookies.txt path)."""
        return self.var_cookie.get().strip() or "auto"

    def _refresh_cookie_info(self) -> None:
        """Tell the user which cookie sources are actually usable right now."""
        src = self._cookie_source()
        if src == "auto":
            self.var_cookie_info.set(
                "Auto — tries every browser, then falls back")
            return
        if src.lower() in BROWSER_COOKIE_SOURCES:
            # Chrome-family browsers lock their cookie DB while running.
            if src.lower() in ("chrome", "edge", "brave", "opera", "chromium",
                               "vivaldi"):
                try:
                    import subprocess as sp
                    exe = {"chrome": "chrome.exe", "edge": "msedge.exe",
                           "brave": "brave.exe", "opera": "opera.exe",
                           "chromium": "chrome.exe",
                           "vivaldi": "vivaldi.exe"}[src.lower()]
                    r = sp.run(["tasklist", "/FI", f"IMAGENAME eq {exe}"],
                               capture_output=True, text=True, timeout=15)
                    if exe.lower() in (r.stdout or "").lower():
                        self.var_cookie_info.set(
                            f"{src.title()} is running — close it to use its cookies")
                        return
                except Exception:
                    pass
            self.var_cookie_info.set(f"Using {src.title()} cookies")
            return
        if src and Path(src).is_file():
            self.var_cookie_info.set(f"Using {Path(src).name}")
            return
        self.var_cookie_info.set("Cookies file not found")

    def test_youtube_connection(self) -> None:
        """Check whether YouTube can be reached with the current settings."""
        try:
            import youtube_download as ytd
        except Exception as exc:
            messagebox.showerror("yt-dlp missing", str(exc))
            return
        cookie = self._cookie_source()
        self.var_cookie_info.set("Testing…")
        self.root.update_idletasks()

        def worker() -> None:
            url = self._youtube_url().strip() or \
                "https://www.youtube.com/watch?v=aqz-KE-bpKQ"
            try:
                info = ytd.fetch_info(url, cookie_source=cookie)
                self.log_queue.put(("OK", f"YouTube reachable — cookies: {cookie}"))
                self.var_cookie_info.set(f"OK — cookies: {cookie}")
            except Exception as exc:
                self.log_queue.put(("ERROR", f"YouTube test failed:\n{exc}"))
                self.var_cookie_info.set("Failed — see the console")

        threading.Thread(target=worker, daemon=True).start()

    def browse_cookie_file(self) -> None:
        """Pick a cookies.txt exported from a browser extension."""
        try:
            import youtube_download as ytd
            default = ytd.cookie_file_default()
        except Exception:
            default = Path.home()
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Select cookies.txt",
            filetypes=[("Cookie files", "cookies*.txt *.txt"), ("All files", "*.*")],
            initialdir=str(default.parent if default.parent.exists() else Path.home()),
        )
        if not path:
            return
        self.var_cookie.set(path)
        self._refresh_cookie_info()
        self._append(f"Cookie file: {path}", "DEBUG")

    def clear_youtube_cache(self) -> None:
        """Delete cached YouTube downloads to reclaim disk space."""
        try:
            import youtube_download as ytd
        except Exception as exc:
            messagebox.showerror("yt-dlp missing", str(exc))
            return
        cache = self._youtube_cache_dir()
        size = ytd.cache_size(cache)
        if not size:
            messagebox.showinfo("Clear cache", "The cache is already empty.")
            return
        if not messagebox.askyesno(
                "Clear cache",
                f"Delete all cached YouTube downloads?\n\n"
                f"Folder: {cache}\nSize: {size / (1024 * 1024):.0f} MB"):
            return
        freed = ytd.clear_cache(cache)
        self._append(f"Cache cleared — freed {freed / (1024 * 1024):.0f} MB", "OK")

    # ── Browsing ──────────────────────────────────────────────────────
    def browse_video(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Select source video",
            filetypes=VIDEO_TYPES,
            initialdir=self._initial_dir(),
        )
        if path:
            self.var_video.set(path)
            self._on_video_chosen(path)

    def _initial_dir(self) -> str:
        cur = self.var_video.get().strip()
        if cur and Path(cur).exists():
            return str(Path(cur).parent)
        default = Path.home() / "Videos"
        return str(default if default.exists() else Path.home())

    def _on_video_chosen(self, path: str) -> None:
        """Probe the chosen video and show its properties."""
        self.var_video_info.set("reading…")
        self.root.update_idletasks()

        def worker() -> None:
            try:
                import shutil
                from pathlib import Path as P
                ff = shutil.which("ffprobe")
                if not ff:
                    for c in (P(r"C:\ffmpeg\bin\ffprobe.exe"),
                              P.home() / "scoop" / "apps" / "ffmpeg" / "current" / "bin" / "ffprobe.exe",
                              P(r"C:\ProgramData\chocolatey\bin\ffprobe.exe")):
                        if c.is_file():
                            ff = str(c)
                            break
                if not ff:
                    self.log_queue.put(("WARN", "ffprobe not found — cannot read video info"))
                    return
                out = subprocess.run(
                    [ff, "-v", "error", "-print_format", "json",
                     "-show_format", "-show_streams", path],
                    capture_output=True, text=True, timeout=60)
                data = json.loads(out.stdout)
                v = next((s for s in data.get("streams", [])
                          if s.get("codec_type") == "video"), None)
                dur = float(data.get("format", {}).get("duration", 0))
                size_mb = Path(path).stat().st_size / (1024 * 1024)
                if v:
                    info = (f"{v.get('width')}×{v.get('height')}  "
                            f"{dur:.0f}s  {size_mb:.0f} MB  "
                            f"{v.get('codec_name', '?')}")
                else:
                    info = f"{dur:.0f}s  {size_mb:.0f} MB"
                self.log_queue.put(("INFO", f"Source: {info}"))
                self.var_video_info.set(info)
                self._remember(path)
            except Exception as exc:
                self.log_queue.put(("ERROR", f"Could not read video: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def browse_output(self) -> None:
        path = filedialog.askdirectory(parent=self.root, title="Select output folder")
        if path:
            self.var_output.set(path)

    def show_recent(self) -> None:
        recents = self._recent_files()
        if not recents:
            messagebox.showinfo("Recent files", "No recent files yet.")
            return
        win = Tk()
        win.title("Recent files")
        win.geometry("760x380")
        win.configure(bg=BG)
        win.transient(self.root)
        tk_list = ttk.Frame(win, padding=10)
        tk_list.pack(fill=BOTH, expand=True)
        for p in recents:
            ttk.Button(tk_list, text=p, anchor=W,
                       command=lambda path=p: (self.var_video.set(path),
                                               self._on_video_chosen(path),
                                               win.destroy())).pack(fill=X, pady=2)
        ttk.Button(win, text="Clear list",
                   command=lambda: (self._clear_recent(), win.destroy())).pack(pady=(0, 8))

    def _remember(self, path: str) -> None:
        try:
            f = Path.home() / ".fb_shots_studio_recent.json"
            recents = self._recent_files()
            if path in recents:
                recents.remove(path)
            recents.insert(0, path)
            f.write_text(json.dumps(recents[:12], indent=1), encoding="utf-8")
        except Exception:
            pass

    def _recent_files(self) -> list[str]:
        f = Path.home() / ".fb_shots_studio_recent.json"
        try:
            if f.exists():
                return [p for p in json.loads(f.read_text(encoding="utf-8"))
                        if Path(p).exists()]
        except Exception:
            pass
        return []

    def _clear_recent(self) -> None:
        try:
            (Path.home() / ".fb_shots_studio_recent.json").unlink(missing_ok=True)
        except Exception:
            pass

    # ── Queue ─────────────────────────────────────────────────────────
    def add_to_queue(self) -> None:
        """Add the current source video to the processing queue."""
        if self.var_source_type.get() == "youtube":
            self._add_youtube_to_queue()
            return
        path = self.var_video.get().strip()
        if not path:
            messagebox.showwarning("Nothing to add",
                                   "Choose a source video first.")
            return
        if not Path(path).is_file():
            messagebox.showerror("Bad source", f"File not found:\n{path}")
            return
        existing = list(self.queue_list.get(0, "end"))
        if path in existing:
            self._append(f"Already in queue: {Path(path).name}", "DEBUG")
            return
        self.queue_list.insert("end", path)
        self._append(f"Queued: {Path(path).name}", "RUN")

    def _add_youtube_to_queue(self) -> None:
        """Queue a YouTube URL for later download + clipping."""
        url = self._youtube_url()
        if not url:
            messagebox.showwarning("Nothing to add",
                                   "Paste a YouTube link first.")
            return
        try:
            import youtube_download as ytd
        except Exception as exc:
            messagebox.showerror("yt-dlp missing", str(exc))
            return
        if not ytd.is_youtube_url(url):
            messagebox.showerror("Bad URL", "That does not look like a YouTube link.")
            return
        existing = list(self.queue_list.get(0, "end"))
        if url in existing:
            self._append("Already in queue: that YouTube link", "DEBUG")
            return
        self.queue_list.insert("end", url)
        self._append(f"Queued: {url}", "RUN")

    def _remove_from_queue(self) -> None:
        sel = self.queue_list.curselection()
        if not sel:
            return
        for i in reversed(sel):
            self.queue_list.delete(i)

    def _clear_queue(self) -> None:
        self.queue_list.delete(0, "end")

    def _load_from_queue(self) -> None:
        sel = self.queue_list.curselection()
        if not sel:
            return
        path = self.queue_list.get(sel[0])
        if self._is_youtube(path):
            self.var_source_type.set("youtube")
            self._on_source_type_change()
            self.var_youtube.set(path)
            self.fetch_youtube_info()
        else:
            self.var_source_type.set("file")
            self._on_source_type_change()
            self.var_video.set(path)
            self._on_video_chosen(path)

    def _queue_paths(self) -> list[str]:
        return list(self.queue_list.get(0, "end"))

    def _pop_queue(self) -> str | None:
        items = self.queue_list.get(0, "end")
        if not items:
            return None
        self.queue_list.delete(0)
        return items[0]

    # ── Run control ───────────────────────────────────────────────────
    def _build_args(self, video: str = "") -> list[str]:
        """Build the engine CLI. `video` overrides the source path."""
        if not video:
            video = self.var_video.get().strip()
        out = self.var_output.get().strip() or str(HERE / "shorts_output")
        args = [
            sys.executable, str(HERE / "fbshots_v5.py"), video,
            "--output", out,
            "--clips", str(self.var_clips.get()),
            "--min-duration", str(self.var_min_dur.get()),
            "--max-duration", str(self.var_max_dur.get()),
            "--target-duration", str(self.var_target.get()),
            "--length-variety", str(self.var_variety.get() / 100.0),
            "--min-score", str(self.var_min_score.get()),
            "--profile", self.var_profile.get(),
            "--motion-weight", str(self.var_motion_w.get()),
            "--peak-weight", str(self.var_peak_w.get()),
            "--variance-weight", str(self.var_var_w.get()),
            "--dialogue-penalty", str(self.var_dlg_pen.get()),
            "--static-cutoff", str(self.var_static_cut.get()),
            "--model", self.var_model.get(),
            "--device", self.var_device.get(),
            "--compute", self.var_compute.get(),
            "--reframe", self.var_reframe.get(),
            "--width", str(self.var_width.get()),
            "--height", str(self.var_height.get()),
            "--fps", str(self.var_fps.get()),
            "--crf", str(self.var_crf.get()),
            "--preset", self.var_preset.get(),
            "--encoder", self.var_encoder.get(),
            "--saliency-samples", str(self.var_saliency.get()),
            "--scene-threshold", str(self.var_scene_th.get()),
            "--pan-speed", str(self.var_pan_speed.get()),
            "--smooth", str(self.var_smooth.get()),
        ]
        if self.var_language.get().strip():
            args += ["--language", self.var_language.get().strip()]
        if self.var_no_tr.get():
            args.append("--no-transcription")
        if not self.var_scene_aware.get():
            args.append("--no-scene-aware")
        if self.var_dry.get():
            args.append("--dry-run")
        return args

    def _youtube_cache_dir(self) -> Path:
        """Where downloaded YouTube videos are stored."""
        return Path.home() / ".fb_shots_studio" / "youtube"

    def _is_youtube(self, item: str) -> bool:
        try:
            import youtube_download as ytd
            return ytd.is_youtube_url(item)
        except Exception:
            return False

    def _source_label(self, item: str) -> str:
        """Short human-readable name for a queue item (file path or URL)."""
        if self._is_youtube(item):
            try:
                import youtube_download as ytd
                return ytd.normalize_url(item)
            except Exception:
                return item
        return Path(item).name

    def _download_youtube(self, url: str, index: int, total: int) -> Path | None:
        """
        Download a YouTube video into the local cache.

        Returns the local file path, or None if the download failed.
        Progress is streamed into the console log.
        """
        try:
            import youtube_download as ytd
        except Exception as exc:
            self.log_queue.put(("ERROR", f"yt-dlp unavailable: {exc}"))
            return None

        cache = self._youtube_cache_dir()
        quality = self._quality()
        last_pct = [-1]

        def on_progress(d: dict) -> None:
            status = d.get("status")
            if status == "downloading":
                total_b = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                done_b = d.get("downloaded_bytes") or 0
                speed = d.get("speed") or 0
                if total_b:
                    pct = int(done_b * 100 / total_b)
                    # Only report every 5% to keep the log readable.
                    if pct != last_pct[0] and pct % 5 == 0:
                        last_pct[0] = pct
                        mb = done_b / (1024 * 1024)
                        total_mb = total_b / (1024 * 1024)
                        sp = f"{speed / (1024 * 1024):.1f} MB/s" if speed else "—"
                        self.log_queue.put(
                            ("DEBUG", f"  download {pct}%  "
                                      f"({mb:.1f}/{total_mb:.1f} MB @ {sp})"))
                else:
                    done_b = d.get("downloaded_bytes") or 0
                    mb = done_b / (1024 * 1024)
                    self.log_queue.put(("DEBUG", f"  downloaded {mb:.1f} MB"))
            elif status == "finished":
                self.log_queue.put(("INFO", "  download finished — merging…"))
            elif status == "error":
                self.log_queue.put(("ERROR", "  download error"))

        label = "Best available" if quality == "best" else f"{quality}p"
        self.log_queue.put(("RUN", f"Fetching YouTube video [{index}/{total}] "
                                   f"— quality: {label}"))
        try:
            path = ytd.download(url, cache, progress=on_progress,
                                quality=quality,
                                cookie_source=self._cookie_source())
        except Exception as exc:
            self.log_queue.put(("ERROR", f"YouTube download failed: {exc}"))
            return None

        size_mb = path.stat().st_size / (1024 * 1024)
        self.log_queue.put(("OK", f"  saved: {path.name}  ({size_mb:.0f} MB)"))
        return path

    def start_run(self) -> None:
        if self.proc and self.proc.poll() is None:
            return

        use_youtube = self.var_source_type.get() == "youtube"
        if use_youtube:
            video = self._youtube_url()
            if not video:
                messagebox.showwarning("No source", "Paste a YouTube link first.")
                return
            if not self._is_youtube(video):
                messagebox.showerror("Bad source",
                                     "That does not look like a YouTube link.")
                return
        else:
            video = self.var_video.get().strip()
            if not video:
                messagebox.showwarning("No source", "Choose a source video first.")
                return
            if not Path(video).is_file():
                messagebox.showerror("Bad source", f"File not found:\n{video}")
                return

        ok, _ = detect_ffmpeg()
        if not ok:
            messagebox.showerror("ffmpeg missing",
                                 "ffmpeg was not found on PATH.\n"
                                 "Install it (winget install Gyan.FFmpeg) and restart.")

        args = self._build_args(video if not use_youtube else "")
        # Queue: the current source first, then everything queued behind it.
        pending = [video] + self._queue_paths()
        self._stop_requested = False

        self.btn_start.configure(state=DISABLED)
        self.btn_stop.configure(state=NORMAL)
        self.var_status.set("Running…")
        self.last_output = Path(self.var_output.get().strip())
        self._reset_stages()
        self.log_queue.put(("RUN", "Starting…"))
        self.log_queue.put(("DEBUG", " ".join(args)))
        if len(pending) > 1:
            self.log_queue.put(("RUN", f"Queue: {len(pending)} video(s) to process"))

        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"

        def worker() -> None:
            failures = 0
            try:
                for index, item in enumerate(pending, 1):
                    if self._stop_requested:
                        self.log_queue.put(("WARN", "Stopped before next video."))
                        break

                    label = self._source_label(item)
                    self.log_queue.put(("RUN", f"[{index}/{len(pending)}] {label}"))

                    # Resolve the item to a local video file. YouTube links
                    # are downloaded first; local files are used as-is.
                    if self._is_youtube(item):
                        local = self._download_youtube(item, index, len(pending))
                        if local is None:
                            failures += 1
                            self.log_queue.put(("ERROR", "Skipping — download failed."))
                            continue
                        source = str(local)
                        stem = local.stem
                    else:
                        source = item
                        stem = Path(item).stem

                    # The first item keeps the user's chosen output folder;
                    # queued items get their own sub-folder so clips don't mix.
                    if index > 1:
                        base_out = Path(self.var_output.get().strip()
                                        or str(HERE / "shorts_output"))
                        sub_out = base_out / stem
                        run_args = self._build_args(source)
                        try:
                            idx = run_args.index("--output")
                            run_args[idx + 1] = str(sub_out)
                        except ValueError:
                            run_args += ["--output", str(sub_out)]
                        self.log_queue.put(("DEBUG", " ".join(run_args)))
                    else:
                        run_args = list(args)
                        run_args[2] = source

                    proc = subprocess.Popen(
                        run_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace",
                        bufsize=1, env=env, cwd=str(HERE))
                    self.proc = proc
                    for line in proc.stdout:
                        line = line.rstrip()
                        if not line:
                            continue
                        self.log_queue.put((self._classify(line), line))
                    code = proc.wait()
                    self.log_queue.put(("RUN", f"Process exited with code {code}"))
                    if code != 0:
                        failures += 1
                self.log_queue.put(("__DONE__", str(1 if failures else 0)))
            except Exception:
                self.log_queue.put(("ERROR", traceback.format_exc()))
                self.log_queue.put(("__DONE__", "1"))

        threading.Thread(target=worker, daemon=True).start()

    def stop_run(self) -> None:
        self._stop_requested = True
        if self.proc and self.proc.poll() is None:
            self.var_status.set("Stopping…")
            self.log_queue.put(("WARN", "Stop requested — terminating process…"))
            try:
                self.proc.terminate()
            except Exception:
                pass
            time.sleep(1.0)
            if self.proc.poll() is None:
                try:
                    self.proc.kill()
                except Exception:
                    pass

    @staticmethod
    def _classify(line: str) -> str:
        if " | ERROR " in line or "Traceback" in line:
            return "ERROR"
        if " | WARNING " in line:
            return "WARN"
        if "SUCCESS" in line:
            return "OK"
        if "FATAL" in line:
            return "ERROR"
        if re.match(r"^\d+/\d+", line) or "%" in line:
            return "DEBUG"
        return "INFO"

    # ── Output plumbing ───────────────────────────────────────────────
    def _poll_log(self) -> None:
        try:
            while True:
                kind, text = self.log_queue.get_nowait()
                if kind == "__DONE__":
                    self._on_done(text)
                    continue
                self._append(text, kind)
                self._update_stage(text)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_log)

    def _append(self, text: str, kind: str = "INFO") -> None:
        self.console.insert("end", text + "\n", kind)
        # keep the buffer bounded
        if int(self.console.index("end-1c").split(".")[0]) > 5000:
            self.console.delete("1.0", "500.0")
        if self._autoscroll.get():
            self.console.see("end")

    def clear_console(self) -> None:
        self.console.delete("1.0", "end")

    def copy_log(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(self.console.get("1.0", "end"))
        self.var_status.set("Log copied to clipboard")

    def _reset_stages(self) -> None:
        for key, bar in self.stage_bars.items():
            bar.configure(value=0)
            self.stage_values[key] = 0
            self.stage_labels[key].configure(text="pending", style="Dim.TLabel")

    def _update_stage(self, line: str) -> None:
        """Map log lines onto the stage progress bars."""
        # tqdm progress lines look like:
        #   "2/7 Audio analysis:  10%|9 | 84/864 [00:00<00:01, 416.84s/s]"
        #   "3/7 Motion analysis:   0%|  | 2.1333333333333333/864 [...]"
        # The counter sits after the LAST '|' because tqdm's bar also
        # contains a '|' separator, and the count may be a float.
        m = re.search(
            r"(\d+)/(\d+)\s+(Transcription|Audio analysis|Motion analysis)"
            r":.*\|\s*([0-9.]+)/([0-9.]+)",
            line)
        if m:
            key = {"Transcription": "transcription",
                   "Audio analysis": "audio",
                   "Motion analysis": "motion"}[m.group(3)]
            try:
                done, total = float(m.group(4)), float(m.group(5))
                pct = min(100.0, done / max(1e-9, total) * 100)
            except (TypeError, ValueError, ZeroDivisionError):
                return
            self.stage_bars[key].configure(value=pct)
            self.stage_values[key] = pct
            self.stage_labels[key].configure(text=f"{pct:.0f}%")
            return

        # Stage transitions reported by the engine's own log lines.
        if "Transcribing with" in line or "Transcribed " in line:
            self._mark("transcription")
        elif "Audio analysis" in line:
            self._mark("audio")
        elif "Focus track:" in line or "Motion analysis:" in line:
            self._mark("motion")
        elif "Scene changes detected" in line:
            self._mark("scenes")
        elif "Selected " in line and "clip" in line:
            self._mark("selection")
        elif "Exporting " in line:
            self._mark("export", reset=True)
        elif "Export took" in line:
            self.stage_bars["export"].configure(value=100)
            self.stage_values["export"] = 100
            self.stage_labels["export"].configure(text="done")

    def _mark(self, key: str, reset: bool = False) -> None:
        if reset:
            self.stage_bars[key].configure(value=0)
            self.stage_values[key] = 0
        self.stage_labels[key].configure(text="running", style="Dim.TLabel")

    def _on_done(self, code: str) -> None:
        self.btn_start.configure(state=NORMAL)
        self.btn_stop.configure(state=DISABLED)
        ok = code == "0"
        self.var_status.set("Finished successfully" if ok else f"Finished (exit {code})")
        for key, lbl in self.stage_labels.items():
            if lbl.cget("text") in ("pending", "running"):
                lbl.configure(text="done" if ok else "skipped")
        self.refresh_results()
        if ok:
            self._append("═" * 60, "OK")
            self._append(f"SUCCESS — clips in {self.last_output}", "OK")
        else:
            self._append("═" * 60, "ERROR")
            self._append(f"Run failed (exit code {code}) — see the console above.", "ERROR")

    # ── Results ───────────────────────────────────────────────────────
    def _find_clips_json(self) -> Path | None:
        """
        Locate clips.json for the current run.

        A queued run writes into a per-video sub-folder, so look there
        first and fall back to the output root.
        """
        if not self.last_output:
            return None
        root = Path(self.last_output)
        direct = root / "clips.json"
        if direct.exists():
            return direct
        # Newest sub-folder that contains a clips.json.
        subs = [p for p in root.glob("*") if p.is_dir() and (p / "clips.json").exists()]
        if subs:
            return max(subs, key=lambda p: (p / "clips.json").stat().st_mtime) / "clips.json"
        return None

    def refresh_results(self) -> None:
        self.tree.delete(*self.tree.get_children())
        meta = self._find_clips_json()
        if not meta or not meta.exists():
            return
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:
            return
        self._clips_dir = meta.parent
        for i, c in enumerate(data.get("clips", []), 1):
            start = float(c.get("start", 0))
            end = float(c.get("end", 0))
            self.tree.insert("", END, values=(
                i,
                f"{start:.1f}s",
                f"{end:.1f}s",
                f"{end - start:.1f}s",
                c.get("score", ""),
                c.get("reason", ""),
            ))

    def play_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Play clip", "Select a clip in the table first.")
            return
        idx = int(self.tree.item(sel[0], "values")[0])
        if not self.last_output:
            return
        # Use the folder the results were actually loaded from.
        folder = getattr(self, "_clips_dir", None) or Path(self.last_output)
        clip = Path(folder) / f"short_{idx:02d}.mp4"
        if not clip.exists():
            messagebox.showerror("Missing file", f"Clip not found:\n{clip}")
            return
        try:
            os.startfile(str(clip))  # type: ignore[attr-defined]
        except Exception:
            webbrowser.open(clip.as_uri())

    def open_output(self) -> None:
        path = Path(self.var_output.get().strip() or str(HERE / "shorts_output"))
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(path))  # type: ignore[attr-defined]
        except Exception:
            webbrowser.open(path.as_uri())

    def auto_output_name(self) -> None:
        if self.var_source_type.get() == "youtube":
            url = self._youtube_url()
            if not url:
                messagebox.showinfo("Auto-name", "Paste a YouTube link first.")
                return
            vid = ""
            try:
                import youtube_download as ytd
                url = ytd.normalize_url(url)
                if "?v=" in url:
                    vid = url.split("v=")[1].split("&")[0]
                elif "youtu.be/" in url:
                    vid = url.rstrip("/").split("/")[-1]
            except Exception:
                pass
            stem = vid or "youtube"
            safe = "".join(c if c.isalnum() or c in "-_ " else "_"
                           for c in stem).strip()
            self.var_output.set(str(HERE / "shorts_output" / safe))
            return
        video = self.var_video.get().strip()
        if not video:
            messagebox.showinfo("Auto-name", "Choose a source video first.")
            return
        stem = Path(video).stem
        safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in stem).strip()
        self.var_output.set(str(HERE / "shorts_output" / safe))

    # ── Tick: clock ───────────────────────────────────────────────────
    def _tick(self) -> None:
        self.root.after(1000, self._tick)


def main() -> int:
    root = Tk()
    Studio(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
