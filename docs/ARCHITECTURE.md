# Architecture

## Overview

TrackSense is split into four runtime layers:

1. Startup and configuration
2. Local vision pipeline
3. VLM orchestration
4. UI rendering

The main goal is to keep the camera loop responsive while heavier work runs asynchronously.

## Runtime Flow

### 1. App startup

[`main.py`](/Users/ahmert/Developer/gemma-camera-prototype/main.py) loads user settings and calls the bootstrap layer to:

- detect the `llama-server` runtime
- scan model directories
- choose an active model
- decide the initial app state

If setup is incomplete, the app renders onboarding overlays before entering live mode.

### 2. Live camera loop

The camera loop runs in the main thread and is responsible for:

- reading frames from OpenCV
- pushing frames into the vision pipeline
- measuring render FPS
- rendering overlays
- handling keyboard input

This loop is intentionally lightweight.

### 3. Vision worker

[`vision.py`](/Users/ahmert/Developer/gemma-camera-prototype/vision.py) runs a background worker for local perception.

Per processed frame it performs:

- hand analysis with MediaPipe Tasks
- object detection with ONNX YOLO
- detection scoring with hand, center, and area priors
- track association with Hungarian matching
- motion smoothing with Kalman filtering
- selection of confirmed tracks for rendering and subtitle generation

The worker updates a shared `SceneState` snapshot consumed by the UI.

### 4. VLM worker

[`vlm.py`](/Users/ahmert/Developer/gemma-camera-prototype/vlm.py) runs independently from the detector/tracker loop.

It is responsible for:

- checking whether the model/runtime combination is ready
- launching `llama-server` when necessary
- creating crop-based object label requests
- creating full-frame subtitle requests
- applying sanitized text results back into the vision state

This separation prevents slow VLM responses from freezing the camera view.

## Startup State Machine

The app uses these startup states:

- `boot_scanning`
- `setup_model_required`
- `setup_runtime_required`
- `ready`
- `local_only`
- `settings_open`
- `downloading_model`

State transitions are controlled in [`main.py`](/Users/ahmert/Developer/gemma-camera-prototype/main.py).

## Model Discovery Logic

The bootstrap layer scans models in this order:

1. saved active model directory
2. managed model cache
3. remembered model directories
4. project-local legacy config
5. LM Studio model root if available

A directory is valid only if it contains:

- one or more text `.gguf` files
- at least one `mmproj*.gguf`

## Tracking Design

Each tracked object maintains:

- stable `track_id`
- smoothed bounding box
- velocity estimate
- age and hit counters
- miss counter
- label status and cached crop signature

Tracks move through states such as tentative, confirmed, and lost. Only confirmed tracks above the minimum priority threshold are rendered.

## Prioritization Strategy

To avoid noisy overlays, detections are ranked using:

- hand proximity or overlap
- center proximity
- relative size

This biases the UI toward objects intentionally shown by the user instead of every detectable object in the scene.

If hand analysis is unavailable, the app falls back to center-and-size scoring.

## UI Layer

[`ui.py`](/Users/ahmert/Developer/gemma-camera-prototype/ui.py) renders:

- startup and settings overlays
- status pill
- debug HUD
- rounded object boxes
- short label chips
- subtitle bar

The renderer uses Pillow on top of OpenCV frames so the visual layer stays separate from the perception logic.

## Persistence

Persistent user state includes:

- active model id
- active model directory
- remembered model directories
- managed models
- preferred runtime path
- onboarding completion flag

This data is stored in a per-user JSON settings file outside the repo.

## Failure Handling

TrackSense is designed to degrade gracefully:

- missing runtime: onboarding or local-only mode
- missing model: onboarding with download/select options
- failed hand analyzer: fallback scoring
- failed VLM call: local tracking keeps running
- missing detector asset: auto-download attempt

## Test Scope

Current smoke tests cover:

- startup state selection
- model directory validation
- active model choice
- renderer output shape
- VLM text cleanup
- hand-analyzer fallback path

The test suite does not yet simulate full camera sessions or live server responses.
