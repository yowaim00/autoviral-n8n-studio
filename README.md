# AutoViral Studio — Modular n8n + Python Video Automation

![Type](https://img.shields.io/badge/Classification-Hybrid%20Media%20Prototype-f59e0b?style=flat-square)
![n8n](https://img.shields.io/badge/Workflows-4%20Modular%20n8n%20Flows-6366f1?style=flat-square)
![Python](https://img.shields.io/badge/Engine-Python%20HTTP%20%2B%20OpenCV%20%2B%20FFmpeg-0ea5e9?style=flat-square)

A hybrid automation architecture separating high-level AI content routing (`n8n`) from CPU-intensive video downloading and rendering (`render_engine.py` built with Python `ThreadingHTTPServer`, OpenCV, NumPy, `yt-dlp`, and `FFmpeg`).

## Business Problem

Repurposing long-form livestreams and podcasts into vertical 9:16 short-form clips involves tedious manual timeline scrubbing, facecam/gameplay cropping, and kinetic subtitle syncing.

## Solution Architecture

```mermaid
flowchart LR
  A["YouTube URL Trigger (Chat / Telegram / Manual)"] --> B["Normalize Video ID & oEmbed Metadata"]
  B --> C["Load Active StyleGuide Rules"]
  C --> D["Gemini: Viral Potential Gate"]
  D -- "LOW" --> SKIP["Exit Early (Save Compute & Bandwidth)"]
  D -- "HIGH" --> SW["Switch Category Router (Gaming / Podcast / Vlog / Meme)"]
  SW -- "Gaming" --> GH["Python HTTP /gaming/highlights (Chat & Audio Spike Fusion)"]
  GH --> GR["Python HTTP /gaming/render (FFmpeg 40/60 Split-Screen + ASS)"]
  SW -- "Standard" --> ST["Specialist Prompt -> /render 9:16 Vertical Crop"]
  GR --> LOG["Stagger Schedule (3 Days) & Google Sheets ContentLog"]
  ST --> LOG
```

## Components

- **`/workflows/`** — Master orchestrator plus modular sub-workflows (`SW1 Brain Trainer`, `SW2 Clip Factory`, `SW3 Analytics Watcher`).
- **`/render-engine/render_engine.py`** — Local Python `ThreadingHTTPServer` microservice exposing `/subtitles`, `/gaming/highlights`, `/gaming/render`, and `/render`, combining live-chat JSONL surge detection with 16s stream delay compensation, OpenCV corner facecam detection, center vocal audio isolation (`stereotools`), and styled `.ass` subtitles.
- **`/config/styleguide_seed.json`** — Baseline style configuration seed for Gaming, Podcast, Vlog, and Meme categories.

## Setup Instructions

1. Install Python dependencies plus `ffmpeg` on system `PATH`:
   ```bash
   pip install -r render-engine/requirements.txt
   python render-engine/render_engine.py
   ```
2. Import the workflows in `/workflows/` into n8n, bind Gemini and Google Sheets credentials, and replace placeholder Spreadsheet IDs.
3. Send a sample YouTube URL via n8n Chat Trigger or Manual Trigger to test extraction and local rendering.

## Known Limitations

- `SW1` (reference reel scraping) and `SW3` (retention metrics feedback) contain simulated benchmark fixtures in code nodes ready to wire to live analytics/scraping APIs.
- Social scheduling outputs structured platform payloads; automated multi-platform publishing requires OAuth app credentials for YouTube Data API, Instagram Graph API, and TikTok.
