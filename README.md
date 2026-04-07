# TrackSense

TrackSense is a real-time desktop vision prototype that detects prominent handheld objects, tracks them smoothly, and adds short Turkish labels plus subtitle-style scene summaries on top of a live camera feed.

It combines three layers:

- Local object detection with ONNX YOLO
- Multi-object tracking with Kalman filtering and association
- VLM-based object labels and live scene subtitles through `llama-server`

## What It Does

- Scans for a usable GGUF + `mmproj` model pair on startup
- Detects whether `llama-server` is installed and ready
- Opens directly into live mode when setup is already valid
- Falls back to an in-app onboarding flow when model/runtime is missing
- Downloads the default managed Gemma model from Hugging Face on demand
- Tracks multiple important handheld objects without flooding the screen with boxes
- Prioritizes hand proximity, center proximity, and object size to reduce noise
- Draws modern rounded overlays, short object chips, and a subtitle bar
- Keeps working in local-only tracking mode when VLM is unavailable

## Stack

- Python
- OpenCV
- ONNX Runtime
- MediaPipe Tasks
- SciPy
- Pillow
- `llama-server`

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On first launch, TrackSense will:

1. Look for a saved model
2. Search common local model directories
3. Check whether `llama-server` is available
4. Offer to download the default Gemma model if needed

## Controls

- `q`: quit
- `d`: toggle debug HUD
- `m`: switch active model
- `s`: open settings
- `j` / `k`: move through model lists in overlays

## Default Managed Model

- Repo: `bartowski/google_gemma-4-E2B-it-GGUF`
- Text model: `google_gemma-4-E2B-it-Q4_K_S.gguf`
- Vision projector: `mmproj-google_gemma-4-E2B-it-f16.gguf`

## Notes

- The app supports macOS, Windows, and Linux paths for settings and cache storage.
- If MediaPipe hand detection fails, TrackSense falls back to center-and-size scoring instead of crashing.
- If VLM setup is missing, local tracking still works.
