import cv2
import sys
import base64
import requests
import json
import os
import time
import math
import shutil
import ctypes
import subprocess
import threading
import numpy as np
from datetime import datetime
from tkinter import *
from tkinter import scrolledtext, ttk
from PIL import Image, ImageTk

# Optional audio stack — app still runs (video-only) if these are missing
try:
    import sounddevice as sd
    import soundfile as sf
    AUDIO_OK = True
except Exception:
    AUDIO_OK = False

# All data lives in a stable folder so the app works when run as an .exe
APP_DIR = os.path.join(os.path.expanduser("~"), "Watchdog")
REC_DIR = os.path.join(APP_DIR, "recordings")
os.makedirs(REC_DIR, exist_ok=True)
LOG_FILE = os.path.join(APP_DIR, "memory_log.jsonl")
OLLAMA_URL = "http://localhost:11434/api/generate"
MOTION_SENSITIVITY = 0.4    # % of pixels that must change to count as motion
NO_MOTION_STOP = 10         # seconds of stillness before a recording stops
FRAME_SAMPLE_RATIO = 0.8    # fraction of captured frames to describe with LLaVA
REC_FPS = 15.0
AUDIO_SR = 16000

DISCORD_MAX_MB = 25         # Discord's upload limit for a standard webhook

# Discord webhook is configured at runtime in Settings (stored in settings.json),
# so no secret lives in this source file.
DEFAULT_WEBHOOK = ""

# ── User settings (persisted to settings.json in the Watchdog folder) ──
CONFIG_PATH = os.path.join(APP_DIR, "settings.json")
DEFAULT_CONFIG = {
    "audio_device": None,        # None = system default input
    "audio_enabled": True,
    "stop_after": NO_MOTION_STOP,
    "motion_sensitivity": MOTION_SENSITIVITY,
    "webhook_url": DEFAULT_WEBHOOK,
    "upload_enabled": True,
    "delete_after_upload": True,  # remove local video files once on Discord
}


def safe_remove(path):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH, "r") as f:
            cfg.update(json.load(f))
    except Exception:
        pass
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w") as f:
            json.dump(cfg, f, indent=2)
    except Exception:
        pass


def list_input_devices():
    """Return [(index, name), ...] for microphones / input devices."""
    devices = []
    if not AUDIO_OK:
        return devices
    try:
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels", 0) > 0:
                devices.append((i, d["name"]))
    except Exception:
        pass
    return devices

# ── Palette (purple / Spotify-ish) ──────────────────────────────
BG        = "#000000"
PANEL     = "#121212"
CARD      = "#181818"
CARD_HL   = "#282828"
BORDER    = "#282828"
ACCENT    = "#8b5cf6"   # purple
ACCENT_HL = "#a78bfa"   # purple hover
GRAD_TOP  = "#2e1f4d"   # header gradient start (dark purple)
TEXT      = "#ffffff"
MUTED     = "#b3b3b3"
AMBER     = "#f5a623"
RED       = "#e94560"

VIDEO_W, VIDEO_H = 520, 390

# Lazy-loaded Whisper model (shared)
_whisper_model = None
_whisper_lock = threading.Lock()


def get_whisper():
    global _whisper_model
    with _whisper_lock:
        if _whisper_model is None:
            from faster_whisper import WhisperModel
            _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model


def transcribe(wav_path):
    try:
        model = get_whisper()
        segments, _ = model.transcribe(wav_path)
        text = " ".join(s.text.strip() for s in segments).strip()
        return text or "(no speech detected)"
    except Exception:
        return "(transcription unavailable — is faster-whisper installed?)"


def resource_path(rel):
    """Path to a bundled resource, whether run as a script or a PyInstaller exe."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel)


def fmt_time(iso):
    """Convert an ISO timestamp to a friendly 12-hour time like '4:22 pm'."""
    try:
        dt = datetime.fromisoformat(iso)
    except Exception:
        return iso[:19]
    return dt.strftime("%I:%M %p").lstrip("0").lower()


def encode_frame(frame):
    _, buffer = cv2.imencode(".jpg", frame)
    return base64.b64encode(buffer).decode("utf-8")


def describe_frame(frame):
    payload = {
        "model": "llava",
        "prompt": (
            "You are watching a single live webcam frame. In ONE short, factual "
            "sentence, state what is happening. Focus on any people and what they "
            "are doing. Do NOT say 'the image', 'photo', or 'collage'. Be concrete."
        ),
        "images": [encode_frame(frame)],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 80},
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=60)
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception:
        return None


def summarize_event(observations, transcript):
    obs_text = "\n".join(f"- {o}" for o in observations if o)
    prompt = f"""You are a security camera assistant reviewing one recorded event.

What the camera saw over the clip (in order):
{obs_text}

What the microphone heard (transcript):
{transcript}

Write 1-2 clear sentences describing what happened during this event and what was
said. Be specific and factual. If you mention a time, use 12-hour format like 4:22 pm."""
    payload = {"model": "llava", "prompt": prompt, "stream": False,
               "options": {"temperature": 0.3, "num_predict": 160}}
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=120)
        return r.json().get("response", "").strip()
    except Exception:
        # Fall back to stitching the raw observations together
        return " ".join(observations) if observations else "(could not summarize)"


def finalize_video(video_path, wav_path, real_fps):
    """Re-encode the raw clip to H.264 (so Discord/browsers can play it inline)
    at the correct frame rate, muxing in the wav audio if present.
    Returns the path to upload (finalized file if ffmpeg succeeded, else raw)."""
    if shutil.which("ffmpeg") is None:
        return video_path  # no ffmpeg: upload raw (may not play inline)
    out_path = video_path.replace(".mp4", "_final.mp4")
    # -r before -i forces the input to be read at the measured real fps, which
    # fixes playback speed; libx264 + yuv420p makes it widely playable.
    cmd = ["ffmpeg", "-y", "-r", f"{real_fps:.3f}", "-i", video_path]
    if wav_path and os.path.exists(wav_path):
        cmd += ["-i", wav_path, "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", out_path]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=240)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            return out_path
    except Exception:
        pass
    return video_path


def upload_to_discord(video_path, summary, when, webhook_url):
    """POST the event video to a Discord channel via webhook. Returns status text."""
    if not webhook_url:
        return None
    if not os.path.exists(video_path):
        return "upload skipped (no file)"
    size_mb = os.path.getsize(video_path) / (1024 * 1024)
    if size_mb > DISCORD_MAX_MB:
        return f"too big for Discord ({size_mb:.0f}MB)"
    try:
        with open(video_path, "rb") as f:
            r = requests.post(
                webhook_url,
                data={"content": f"🐾 **Watchdog event** at {when}\n{summary}"},
                files={"file": (os.path.basename(video_path), f, "video/mp4")},
                timeout=120,
            )
        return "uploaded to Discord" if r.ok else f"Discord error {r.status_code}"
    except Exception:
        return "Discord upload failed"


def save_event(start_iso, summary, transcript, video_path):
    entry = {
        "timestamp": start_iso,
        "type": "event",
        "description": summary,
        "transcript": transcript,
        "video": video_path,
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def load_log():
    if not os.path.exists(LOG_FILE):
        return []
    entries = []
    with open(LOG_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


# ── Rounded, glossy button drawn on a Canvas ────────────────────
class RoundedButton(Canvas):
    def __init__(self, parent, text, command, bg, hover, fg="#ffffff",
                 width=220, height=46, radius=23, font=("Segoe UI", 12, "bold")):
        Canvas.__init__(self, parent, width=width, height=height,
                        bg=parent["bg"], highlightthickness=0, bd=0)
        self.command = command
        self.bg = bg
        self.hover = hover
        self.enabled = True
        self.width, self.height, self.radius = width, height, radius
        self.shape = self._round_rect(1, 1, width - 1, height - 1, radius, fill=bg)
        self.label = self.create_text(width // 2, height // 2, text=text,
                                       fill=fg, font=font)
        self.bind("<Button-1>", self._click)
        self.bind("<Enter>", lambda e: self.enabled and self.itemconfig(self.shape, fill=self.hover))
        self.bind("<Leave>", lambda e: self.enabled and self.itemconfig(self.shape, fill=self.bg))
        self.config(cursor="hand2")

    def _round_rect(self, x1, y1, x2, y2, r, **kw):
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
               x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        return self.create_polygon(pts, smooth=True, **kw)

    def _click(self, e):
        if self.enabled and self.command:
            self.command()

    def set_text(self, t):
        self.itemconfig(self.label, text=t)

    def set_colors(self, bg, hover):
        self.bg, self.hover = bg, hover
        self.itemconfig(self.shape, fill=bg)

    def set_enabled(self, enabled):
        self.enabled = enabled
        self.itemconfig(self.shape, fill=self.bg if enabled else CARD_HL)


def draw_vertical_gradient(canvas, w, h, c1, c2):
    r1, g1, b1 = canvas.winfo_rgb(c1)
    r2, g2, b2 = canvas.winfo_rgb(c2)
    for i in range(h):
        r = (r1 + (r2 - r1) * i // h) >> 8
        g = (g1 + (g2 - g1) * i // h) >> 8
        b = (b1 + (b2 - b1) * i // h) >> 8
        canvas.create_line(0, i, w, i, fill=f"#{r:02x}{g:02x}{b:02x}")


# ── Settings button: a purple gear drawn inside a grey rounded box ──
class GearButton(Canvas):
    def __init__(self, parent, command, size=46, box=CARD_HL,
                 box_hover="#3a3a3a", gear=ACCENT):
        Canvas.__init__(self, parent, width=size, height=size,
                        bg=parent["bg"], highlightthickness=0, bd=0)
        self.command = command
        self.box, self.box_hover, self.gear, self.size = box, box_hover, gear, size
        self._draw(box)
        self.bind("<Button-1>", lambda e: self.command and self.command())
        self.bind("<Enter>", lambda e: self._draw(self.box_hover))
        self.bind("<Leave>", lambda e: self._draw(self.box))
        self.config(cursor="hand2")

    def _round_rect(self, x1, y1, x2, y2, r, **kw):
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
               x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        return self.create_polygon(pts, smooth=True, **kw)

    def _draw(self, box_color):
        self.delete("all")
        s = self.size
        self._round_rect(2, 2, s - 2, s - 2, 10, fill=box_color)
        cx = cy = s / 2
        outer, inner, teeth = s * 0.30, s * 0.21, 8
        pts = []
        for k in range(teeth * 2):
            ang = math.pi * k / teeth
            rad = outer if k % 2 == 0 else inner
            pts += [cx + rad * math.cos(ang), cy + rad * math.sin(ang)]
        self.create_polygon(pts, fill=self.gear, outline="")
        hole = s * 0.10
        self.create_oval(cx - hole, cy - hole, cx + hole, cy + hole,
                         fill=box_color, outline="")


class RoundedPanel(Frame):
    """A card with rounded corners. Add children to `.inner`, not the panel."""
    def __init__(self, parent, bg=CARD, radius=16, border=BORDER, **kw):
        Frame.__init__(self, parent, bg=parent["bg"], **kw)
        self._bg, self._radius, self._border = bg, radius, border
        self._canvas = Canvas(self, bg=parent["bg"], highlightthickness=0, bd=0)
        self._canvas.place(x=0, y=0, relwidth=1, relheight=1)
        self.inner = Frame(self._canvas, bg=bg)
        self._win = self._canvas.create_window(0, 0, anchor="nw", window=self.inner)
        self.bind("<Configure>", self._on_configure)

    def _on_configure(self, e):
        w, h = e.width, e.height
        if w < 4 or h < 4:
            return
        r = self._radius
        pts = [r, 0, w - r, 0, w, 0, w, r, w, h - r, w, h,
               w - r, h, r, h, 0, h, 0, h - r, 0, r, 0, 0]
        self._canvas.delete("shape")
        self._canvas.create_polygon(pts, smooth=True, fill=self._bg,
                                    outline=self._border, tags="shape")
        self._canvas.tag_lower("shape")
        pad = max(2, r // 2)
        self._canvas.coords(self._win, pad, pad)
        self._canvas.itemconfig(self._win, width=w - 2 * pad, height=h - 2 * pad)


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Watchdog")
        self.root.configure(bg=BG)
        self.root.geometry("1120x780")
        self.root.minsize(980, 700)
        try:
            self.root.iconbitmap(resource_path("watchdog.ico"))
        except Exception:
            pass

        # Borderless window (no native white title bar) with custom controls
        self.root.overrideredirect(True)
        self.root.bind("<Map>", self._on_map)
        self.root.bind("<Configure>", self._on_root_configure)

        self.cfg = load_config()
        self.settings_win = None
        self._round_job = None
        self._last_size = None

        self.watching = False
        self.cap = None
        self.prev_gray = None

        # Recording state
        self.recording = False
        self.writer = None
        self.clip_start = 0.0
        self.clip_start_iso = ""
        self.last_motion = 0.0
        self.last_sample = 0.0
        self.frames_written = 0
        self.video_path = ""
        self.analysis_frames = []
        self.audio_chunks = []
        self.audio_stream = None

        self._build_ui()
        self._check_ollama()
        self.root.after(60, self._round_window)

    def _card(self, parent, **kw):
        return RoundedPanel(parent, bg=CARD, radius=16, **kw)

    def _build_ui(self):
        self.header = Canvas(self.root, height=84, bg=PANEL, highlightthickness=0)
        self.header.pack(fill=X)
        draw_vertical_gradient(self.header, 2400, 84, GRAD_TOP, PANEL)
        self.header.create_oval(22, 34, 40, 52, fill=ACCENT, outline="")
        self.header.create_text(54, 42, anchor=W, text="Watchdog",
                                fill=TEXT, font=("Segoe UI", 19, "bold"))
        self.status_item = self.header.create_text(
            900, 42, anchor=E, text="● Idle", fill=MUTED,
            font=("Segoe UI", 11, "bold"))

        # Custom window buttons (no native title bar)
        self.close_btn = self.header.create_text(
            0, 40, text="✕", fill=MUTED, font=("Segoe UI", 15, "bold"))
        self.min_btn = self.header.create_text(
            0, 38, text="—", fill=MUTED, font=("Segoe UI", 15, "bold"))
        self.header.tag_bind(self.close_btn, "<Button-1>", lambda e: self.on_close())
        self.header.tag_bind(self.min_btn, "<Button-1>", lambda e: self._minimize())
        for item, col in ((self.close_btn, RED), (self.min_btn, TEXT)):
            self.header.tag_bind(item, "<Enter>",
                                 lambda e, i=item, c=col: self.header.itemconfig(i, fill=c))
            self.header.tag_bind(item, "<Leave>",
                                 lambda e, i=item: self.header.itemconfig(i, fill=MUTED))
        # Drag the window by the header
        self.header.bind("<Button-1>", self._start_move)
        self.header.bind("<B1-Motion>", self._on_move)
        self.header.bind("<Configure>", self._layout_header)

        # Footer with a settings (gear) button in the bottom-left
        footer = Frame(self.root, bg=BG)
        footer.pack(fill=X, side=BOTTOM, padx=18, pady=(0, 12))
        self.settings_btn = GearButton(footer, self._open_settings)
        self.settings_btn.pack(side=LEFT)
        Label(footer, text="Settings", fg=MUTED, bg=BG,
              font=("Segoe UI", 10)).pack(side=LEFT, padx=10)

        body = Frame(self.root, bg=BG)
        body.pack(fill=BOTH, expand=True, padx=18, pady=16)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = Frame(body, bg=BG)
        left.grid(row=0, column=0, sticky="n", padx=(0, 16))

        video_card = Frame(left, bg="#000000", width=VIDEO_W, height=VIDEO_H,
                           highlightbackground=BORDER, highlightthickness=1)
        video_card.pack()
        video_card.pack_propagate(False)
        self.video_label = Label(
            video_card, bg="#000000",
            text="◉\n\nWebcam feed will appear here\nClick “Start Watching” below",
            fg="#4a4a4a", font=("Segoe UI", 12), justify=CENTER)
        self.video_label.pack(fill=BOTH, expand=True)

        controls_p = self._card(left, height=126)
        controls_p.pack(fill=X, pady=(14, 0))
        controls = controls_p.inner

        self.watch_btn = RoundedButton(
            controls, "▶   Start Watching", self.toggle_watch,
            ACCENT, ACCENT_HL, width=480, height=48)
        self.watch_btn.pack(padx=14, pady=(14, 10))

        meter = Frame(controls, bg=CARD)
        meter.pack(pady=(0, 14))
        Label(meter, text="Motion:", fg=MUTED, bg=CARD,
              font=("Segoe UI", 10)).pack(side=LEFT)
        self.motion_label = Label(meter, text="0.0%", fg=ACCENT, bg=CARD,
                                  font=("Segoe UI", 10, "bold"), width=6)
        self.motion_label.pack(side=LEFT, padx=(4, 0))

        right = Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=3)
        right.rowconfigure(1, weight=2)
        right.columnconfigure(0, weight=1)

        log_p = self._card(right)
        log_p.grid(row=0, column=0, sticky="nsew", pady=(0, 12))
        log_card = log_p.inner
        Label(log_card, text="Events", font=("Segoe UI", 14, "bold"),
              fg=TEXT, bg=CARD).pack(anchor=W, padx=16, pady=(14, 4))
        self.log_box = scrolledtext.ScrolledText(
            log_card, font=("Segoe UI", 10), bg="#000000", fg=TEXT,
            relief=FLAT, insertbackground=TEXT, wrap=WORD, state=DISABLED,
            padx=14, pady=12, borderwidth=0)
        self.log_box.pack(fill=BOTH, expand=True, padx=14, pady=(0, 14))
        self.log_box.tag_config("time", foreground=ACCENT, font=("Segoe UI", 10, "bold"))
        self.log_box.tag_config("heard", foreground=MUTED, font=("Segoe UI", 9, "italic"))

        ask_p = self._card(right)
        ask_p.grid(row=1, column=0, sticky="nsew")
        ask_card = ask_p.inner
        Label(ask_card, text="Ask about the past", font=("Segoe UI", 14, "bold"),
              fg=TEXT, bg=CARD).pack(anchor=W, padx=16, pady=(14, 4))

        ask_row = Frame(ask_card, bg=CARD)
        ask_row.pack(fill=X, padx=14, pady=4)
        self.ask_entry = Entry(ask_row, font=("Segoe UI", 11), bg="#000000",
                               fg=TEXT, insertbackground=TEXT, relief=FLAT)
        self.ask_entry.pack(side=LEFT, fill=X, expand=True, ipady=9, padx=(0, 10))
        self.ask_entry.bind("<Return>", lambda e: self.ask())
        self.ask_btn = RoundedButton(ask_row, "Ask", self.ask, ACCENT, ACCENT_HL,
                                     width=90, height=40, radius=20)
        self.ask_btn.pack(side=LEFT)

        self.answer_box = scrolledtext.ScrolledText(
            ask_card, font=("Segoe UI", 10), bg="#000000", fg=TEXT,
            relief=FLAT, insertbackground=TEXT, wrap=WORD, state=DISABLED,
            padx=14, pady=12, borderwidth=0)
        self.answer_box.pack(fill=BOTH, expand=True, padx=14, pady=(4, 14))

        self._reload_log_display()

    # ── Ollama check ──
    def _check_ollama(self):
        try:
            requests.get("http://localhost:11434", timeout=3)
            note = "" if AUDIO_OK else "  (no audio libs)"
            self._set_status("● Ollama ready" + note, ACCENT)
        except Exception:
            self._set_status("● Ollama offline", RED)

    def _set_status(self, text, color):
        self.header.itemconfig(self.status_item, text=text, fill=color)

    # ── Watch toggle ──
    def toggle_watch(self):
        if self.watching:
            self.watching = False
            # Finalize and save any in-progress recording instead of dropping it
            was_recording = self.recording
            if self.recording:
                self._stop_recording()
            self.watch_btn.set_text("▶   Start Watching")
            self.watch_btn.set_colors(ACCENT, ACCENT_HL)
            # If we were mid-recording, _stop_recording set "Reviewing event..."
            # and its background thread sets "Stopped" once the clip is saved —
            # so don't clobber that feedback here.
            if not was_recording:
                self._set_status("● Stopped", MUTED)
            if self.cap:
                self.cap.release()
                self.cap = None
        else:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self._set_status("● Could not open webcam", RED)
                return
            self.watching = True
            self.prev_gray = None
            self.watch_btn.set_text("■   Stop Watching")
            self.watch_btn.set_colors("#535353", "#6a6a6a")
            self._set_status("● Watching for motion...", ACCENT)
            self._update_frame()

    # ── Webcam loop ──
    def _update_frame(self):
        if not self.watching or self.cap is None:
            return

        ret, frame = self.cap.read()
        if ret:
            now = time.time()

            # Motion detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (11, 11), 0)
            motion = 0.0
            if self.prev_gray is not None:
                diff = cv2.absdiff(self.prev_gray, gray)
                _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
                motion = cv2.countNonZero(thresh) / thresh.size * 100
            self.prev_gray = gray
            self.motion_label.config(text=f"{motion:4.1f}%")

            moving = motion > self.cfg["motion_sensitivity"]
            if moving:
                self.last_motion = now
                if not self.recording:
                    self._start_recording(frame, now)

            if self.recording:
                self.writer.write(frame)
                self.frames_written += 1
                if now - self.last_sample >= 1.0:
                    self.analysis_frames.append(frame.copy())
                    self.last_sample = now
                if now - self.last_motion >= self.cfg["stop_after"]:
                    self._stop_recording()

            self._display_frame(frame, recording=self.recording)

        self.root.after(33, self._update_frame)

    def _display_frame(self, frame, recording=False):
        disp = frame.copy()
        if recording:
            cv2.circle(disp, (24, 24), 9, (68, 68, 233), -1)  # BGR red dot
            cv2.putText(disp, "REC", (40, 31), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2, cv2.LINE_AA)
        frame_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb).resize((VIDEO_W, VIDEO_H), Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.config(image=imgtk, text="")

    # ── Recording ──
    def _start_recording(self, frame, now):
        ts = datetime.now()
        self.clip_start = now
        self.clip_start_iso = ts.isoformat()
        self.video_path = os.path.join(REC_DIR, ts.strftime('%Y-%m-%d_%H-%M-%S') + ".mp4")
        h, w = frame.shape[:2]
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not (1 < fps < 121):   # some webcams report 0 / nonsense
            fps = REC_FPS
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(self.video_path, fourcc, fps, (w, h))
        self.analysis_frames = [frame.copy()]
        self.last_sample = now
        self.frames_written = 0
        self.recording = True

        # Start audio capture on the chosen microphone
        self.audio_chunks = []
        self.audio_stream = None
        if AUDIO_OK and self.cfg.get("audio_enabled", True):
            try:
                def cb(indata, frames, time_info, status):
                    self.audio_chunks.append(indata.copy())
                self.audio_stream = sd.InputStream(
                    samplerate=AUDIO_SR, channels=1,
                    device=self.cfg.get("audio_device"), callback=cb)
                self.audio_stream.start()
            except Exception:
                self.audio_stream = None

        self._set_status("● Recording event...", RED)

    def _stop_recording(self):
        self.recording = False
        if self.writer:
            self.writer.release()
            self.writer = None

        wav_path = None
        if self.audio_stream is not None:
            try:
                self.audio_stream.stop()
                self.audio_stream.close()
            except Exception:
                pass
            self.audio_stream = None
            if self.audio_chunks:
                data = np.concatenate(self.audio_chunks, axis=0)
                wav_path = self.video_path.replace(".mp4", ".wav")
                try:
                    sf.write(wav_path, data, AUDIO_SR)
                except Exception:
                    wav_path = None

        # Measure the true frame rate so playback isn't sped up / slowed down
        duration = max(0.001, time.time() - self.clip_start)
        real_fps = self.frames_written / duration
        real_fps = min(60.0, max(1.0, real_fps))

        self._set_status("● Reviewing event...", AMBER)
        frames = self.analysis_frames
        start_iso = self.clip_start_iso
        video_path = self.video_path
        threading.Thread(target=self._process_event,
                         args=(start_iso, frames, wav_path, video_path, real_fps),
                         daemon=True).start()

    def _process_event(self, start_iso, frames, wav_path, video_path, real_fps):
        # Sample 80% of the captured frames, evenly spaced across the clip
        if len(frames) > 1:
            n = max(1, int(round(len(frames) * FRAME_SAMPLE_RATIO)))
            idx = np.linspace(0, len(frames) - 1, n).astype(int)
            idx = sorted(set(idx.tolist()))
            frames = [frames[i] for i in idx]
        observations = []
        for f in frames:
            d = describe_frame(f)
            if d:
                observations.append(d)

        transcript = transcribe(wav_path) if wav_path else "(no audio captured)"
        summary = summarize_event(observations, transcript)

        # Re-encode to H.264 at the right speed and mux in the audio
        final_path = finalize_video(video_path, wav_path, real_fps)

        entry = save_event(start_iso, summary, transcript, final_path)
        self.root.after(0, lambda: self._append_entry(entry))

        # Upload the clip to Discord (if enabled and a webhook is configured)
        uploaded_ok = False
        if self.cfg.get("upload_enabled", True):
            upload_msg = upload_to_discord(final_path, summary,
                                           fmt_time(start_iso), self.cfg.get("webhook_url", ""))
            uploaded_ok = upload_msg == "uploaded to Discord"
            if upload_msg:
                self.root.after(0, lambda: self._set_status("● " + upload_msg, ACCENT))
                time.sleep(2)

        # Free up disk space. Always drop the redundant raw clip + wav once a
        # finalized version exists; delete the finalized clip too once it's
        # safely on Discord. (The tiny text log is kept for "Ask about the past".)
        if self.cfg.get("delete_after_upload", True):
            if final_path != video_path:
                safe_remove(video_path)
                safe_remove(wav_path)
            if uploaded_ok:
                safe_remove(final_path)

        status = "● Watching for motion..." if self.watching else "● Stopped"
        self.root.after(0, lambda: self._set_status(status, ACCENT if self.watching else MUTED))

    # ── Log helpers ──
    def _append_entry(self, e):
        self.log_box.config(state=NORMAL)
        self.log_box.insert(END, f"{fmt_time(e['timestamp'])}\n", "time")
        self.log_box.insert(END, f"{e.get('description', '')}\n")
        transcript = e.get("transcript")
        if transcript and not transcript.startswith("(no"):
            self.log_box.insert(END, f"🎤 Heard: {transcript}\n", "heard")
        self.log_box.insert(END, "\n")
        self.log_box.see(END)
        self.log_box.config(state=DISABLED)

    def _reload_log_display(self):
        self.log_box.config(state=NORMAL)
        self.log_box.delete("1.0", END)
        for e in load_log():
            self.log_box.insert(END, f"{fmt_time(e['timestamp'])}\n", "time")
            self.log_box.insert(END, f"{e.get('description', '')}\n")
            transcript = e.get("transcript")
            if transcript and not transcript.startswith("(no"):
                self.log_box.insert(END, f"🎤 Heard: {transcript}\n", "heard")
            self.log_box.insert(END, "\n")
        self.log_box.see(END)
        self.log_box.config(state=DISABLED)

    # ── Ask ──
    def ask(self):
        question = self.ask_entry.get().strip()
        if not question:
            return
        entries = load_log()
        if not entries:
            self._set_answer("No events recorded yet. Start watching first.")
            return
        self.ask_btn.set_enabled(False)
        self.ask_btn.set_text("...")
        self._set_answer("Thinking...")
        threading.Thread(target=self._run_ask, args=(question, entries), daemon=True).start()

    def _run_ask(self, question, entries):
        lines = []
        for e in entries:
            line = f"[{fmt_time(e['timestamp'])}] {e.get('description', '')}"
            t = e.get("transcript")
            if t and not t.startswith("(no"):
                line += f" (heard: {t})"
            lines.append(line)
        context = "\n".join(lines)
        prompt = f"""You are reviewing a log of recorded events from a security camera. Each entry has a time, a description of what happened, and sometimes what was heard.

Log:
{context}

Answer this question based only on the log above:
{question}

Be specific and reference the times when relevant. Always write times in 12-hour format like "4:22 pm"."""
        payload = {"model": "llava", "prompt": prompt, "stream": False}
        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=60)
            answer = r.json().get("response", "").strip()
        except Exception:
            answer = "Could not reach Ollama. Make sure it's running."
        self.root.after(0, lambda: self._set_answer(answer))
        self.root.after(0, lambda: self.ask_btn.set_enabled(True))
        self.root.after(0, lambda: self.ask_btn.set_text("Ask"))

    def _set_answer(self, text):
        self.answer_box.config(state=NORMAL)
        self.answer_box.delete("1.0", END)
        self.answer_box.insert(END, text)
        self.answer_box.config(state=DISABLED)

    # ── Settings window ──
    def _open_settings(self):
        if self.settings_win is not None and self.settings_win.winfo_exists():
            self.settings_win.lift()
            return

        win = Toplevel(self.root, bg=PANEL)
        self.settings_win = win
        win.title("Settings")
        win.geometry("460x600")
        win.configure(bg=PANEL)
        win.transient(self.root)

        Label(win, text="⚙  Settings", font=("Segoe UI", 16, "bold"),
              fg=TEXT, bg=PANEL).pack(anchor=W, padx=20, pady=(18, 12))

        def section(title):
            Label(win, text=title, font=("Segoe UI", 11, "bold"),
                  fg=ACCENT, bg=PANEL).pack(anchor=W, padx=20, pady=(12, 2))

        # ── Audio ──
        section("Microphone")
        self.audio_enabled_var = BooleanVar(value=self.cfg.get("audio_enabled", True))
        Checkbutton(win, text="Record audio with events", variable=self.audio_enabled_var,
                    font=("Segoe UI", 10), fg=TEXT, bg=PANEL, selectcolor=CARD,
                    activebackground=PANEL, activeforeground=TEXT,
                    highlightthickness=0, bd=0).pack(anchor=W, padx=20)

        devices = list_input_devices()
        self._dev_indices = [None] + [i for i, _ in devices]
        dev_names = ["System default"] + [name for _, name in devices]
        self.device_combo = ttk.Combobox(win, values=dev_names, state="readonly",
                                          font=("Segoe UI", 10))
        # Preselect the saved device
        cur = self.cfg.get("audio_device")
        self.device_combo.current(self._dev_indices.index(cur) if cur in self._dev_indices else 0)
        self.device_combo.pack(fill=X, padx=20, pady=(6, 0))
        if not devices:
            Label(win, text="(no input devices found)", fg=MUTED, bg=PANEL,
                  font=("Segoe UI", 9, "italic")).pack(anchor=W, padx=20)

        # ── Recording ──
        section("Recording")
        row = Frame(win, bg=PANEL); row.pack(anchor=W, padx=20, pady=2)
        Label(row, text="Stop after", fg=TEXT, bg=PANEL,
              font=("Segoe UI", 10)).pack(side=LEFT)
        self.stop_var = IntVar(value=self.cfg.get("stop_after", NO_MOTION_STOP))
        Spinbox(row, from_=3, to=120, textvariable=self.stop_var, width=4,
                font=("Segoe UI", 10), bg="#000000", fg=TEXT,
                buttonbackground=CARD_HL, relief=FLAT, highlightthickness=0,
                insertbackground=TEXT).pack(side=LEFT, padx=6)
        Label(row, text="seconds of stillness", fg=MUTED, bg=PANEL,
              font=("Segoe UI", 10)).pack(side=LEFT)

        row2 = Frame(win, bg=PANEL); row2.pack(anchor=W, padx=20, pady=2)
        Label(row2, text="Motion sensitivity", fg=TEXT, bg=PANEL,
              font=("Segoe UI", 10)).pack(side=LEFT)
        self.sens_var = DoubleVar(value=self.cfg.get("motion_sensitivity", MOTION_SENSITIVITY))
        Spinbox(row2, from_=0.1, to=10.0, increment=0.1, textvariable=self.sens_var,
                width=5, font=("Segoe UI", 10), bg="#000000", fg=TEXT,
                buttonbackground=CARD_HL, relief=FLAT, highlightthickness=0,
                insertbackground=TEXT).pack(side=LEFT, padx=6)
        Label(row2, text="% (lower = more sensitive)", fg=MUTED, bg=PANEL,
              font=("Segoe UI", 10)).pack(side=LEFT)

        # ── Discord ──
        section("Discord upload")
        self.upload_var = BooleanVar(value=self.cfg.get("upload_enabled", True))
        Checkbutton(win, text="Upload event clips to Discord", variable=self.upload_var,
                    font=("Segoe UI", 10), fg=TEXT, bg=PANEL, selectcolor=CARD,
                    activebackground=PANEL, activeforeground=TEXT,
                    highlightthickness=0, bd=0).pack(anchor=W, padx=20)
        Label(win, text="Webhook URL", fg=MUTED, bg=PANEL,
              font=("Segoe UI", 9)).pack(anchor=W, padx=20, pady=(6, 0))
        self.webhook_entry = Entry(win, font=("Segoe UI", 9), bg="#000000", fg=TEXT,
                                   insertbackground=TEXT, relief=FLAT)
        self.webhook_entry.insert(0, self.cfg.get("webhook_url", ""))
        self.webhook_entry.pack(fill=X, padx=20, ipady=5, pady=(2, 0))

        # ── Storage ──
        section("Storage")
        self.delete_var = BooleanVar(value=self.cfg.get("delete_after_upload", True))
        Checkbutton(win, text="Delete local clips after uploading (save disk space)",
                    variable=self.delete_var,
                    font=("Segoe UI", 10), fg=TEXT, bg=PANEL, selectcolor=CARD,
                    activebackground=PANEL, activeforeground=TEXT,
                    highlightthickness=0, bd=0).pack(anchor=W, padx=20)

        # ── Save ──
        RoundedButton(win, "Save", self._save_settings, ACCENT, ACCENT_HL,
                      width=120, height=40, radius=20).pack(pady=22)

        win.protocol("WM_DELETE_WINDOW", self._close_settings)

    def _save_settings(self):
        idx = self.device_combo.current()
        self.cfg["audio_device"] = self._dev_indices[idx] if 0 <= idx < len(self._dev_indices) else None
        self.cfg["audio_enabled"] = bool(self.audio_enabled_var.get())
        self.cfg["stop_after"] = int(self.stop_var.get())
        self.cfg["motion_sensitivity"] = float(self.sens_var.get())
        self.cfg["upload_enabled"] = bool(self.upload_var.get())
        self.cfg["webhook_url"] = self.webhook_entry.get().strip()
        self.cfg["delete_after_upload"] = bool(self.delete_var.get())
        save_config(self.cfg)
        # Confirm in the main status bar so it's clear the save worked
        if not self.watching:
            self._set_status("● Settings saved", ACCENT)
        self._close_settings()

    def _close_settings(self):
        if self.settings_win is not None:
            self.settings_win.destroy()
            self.settings_win = None

    # ── Borderless window management ──
    def _layout_header(self, e=None):
        w = self.header.winfo_width()
        self.header.coords(self.close_btn, w - 26, 40)
        self.header.coords(self.min_btn, w - 58, 38)
        self.header.coords(self.status_item, w - 92, 42)

    def _start_move(self, e):
        self._drag_x, self._drag_y = e.x_root, e.y_root
        self._win_x, self._win_y = self.root.winfo_x(), self.root.winfo_y()

    def _on_move(self, e):
        nx = self._win_x + (e.x_root - self._drag_x)
        ny = self._win_y + (e.y_root - self._drag_y)
        self.root.geometry(f"+{nx}+{ny}")

    def _minimize(self):
        # overrideredirect windows can't iconify directly; drop the flag first
        self.root.overrideredirect(False)
        self.root.iconify()

    def _on_map(self, e):
        if e.widget is self.root and self.root.state() == "normal":
            self.root.overrideredirect(True)
            self.root.after(10, self._round_window)

    def _on_root_configure(self, e):
        # Only react to real size changes (not every move), and debounce so we
        # don't loop: re-rounding can itself emit Configure events.
        if e.widget is not self.root:
            return
        size = (e.width, e.height)
        if size == self._last_size:
            return
        self._last_size = size
        if self._round_job:
            self.root.after_cancel(self._round_job)
        self._round_job = self.root.after(120, self._round_window)

    def _round_window(self):
        self._round_job = None
        if sys.platform != "win32":
            return
        try:
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            w, h = self.root.winfo_width(), self.root.winfo_height()
            rgn = ctypes.windll.gdi32.CreateRoundRectRgn(0, 0, w, h, 26, 26)
            ctypes.windll.user32.SetWindowRgn(hwnd, rgn, True)
        except Exception:
            pass

    def on_close(self):
        self.watching = False
        if self.recording:
            try:
                self._stop_recording()
            except Exception:
                pass
        if self.cap:
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
