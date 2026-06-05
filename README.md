# Watchdog

An AI-powered webcam security app. It watches for motion, records the event
(video + microphone audio), then uses a local AI to describe what happened and
transcribe what was said. Each event can be auto-uploaded to a Discord channel,
and you can ask plain-English questions about everything it has seen.

## Features

- **Motion-triggered recording** — starts recording when it sees movement, stops
  after a configurable period of stillness.
- **AI event review** — samples frames from the clip and describes them with a
  local vision model (LLaVA via [Ollama](https://ollama.com)).
- **Audio transcription** — transcribes the microphone with
  [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
- **Discord upload** — posts each event as a playable H.264 clip with sound via a
  webhook.
- **Ask about the past** — query the event log in natural language.
- **Auto cleanup** — deletes local clips after upload to save disk space.
- **Custom UI** — borderless purple-themed window with a settings panel.

## Requirements

These are separate programs the app relies on (not bundled):

- [Python 3.10+](https://www.python.org/)
- [Ollama](https://ollama.com) running locally, with the `llava` model:
  `ollama pull llava`
- [ffmpeg](https://ffmpeg.org/) on your PATH (for encoding clips with sound)

## Setup

```sh
pip install opencv-python pillow requests numpy sounddevice soundfile faster-whisper
python gui.py
```

Open **Settings** (gear icon, bottom-left) to choose your microphone and paste a
Discord webhook URL if you want uploads.

## Building a standalone .exe (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

This produces `dist/Watchdog.exe` and a Start Menu shortcut.

## Configuration

All settings (microphone, motion sensitivity, stop delay, Discord webhook,
auto-delete) are configured in-app and saved to `~/Watchdog/settings.json`.
No secrets are stored in the source.
