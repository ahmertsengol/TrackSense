from __future__ import annotations

import json
import os
import platform
from pathlib import Path

from app_types import AppSettings, ModelProfile

APP_NAME = "TrackSense"
LEGACY_APP_NAME = "GemmaCameraPrototype"
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
CACHE_DIR = BASE_DIR / ".cache"
VISION_CACHE_DIR = CACHE_DIR / "vision"
CONFIG_PATH = BASE_DIR / "models.json"
LOG_PATH = BASE_DIR / "llama-server.log"
COCO_LABELS_PATH = ASSETS_DIR / "coco_labels.txt"
DETECTOR_MODEL_PATH = VISION_CACHE_DIR / "yolov8n.onnx"
HAND_LANDMARKER_MODEL_PATH = VISION_CACHE_DIR / "hand_landmarker.task"
DETECTOR_MODEL_URL = os.getenv(
    "DETECTOR_MODEL_URL",
    "https://huggingface.co/Quazim0t0/yolov8-onnx/resolve/main/yolov8n.onnx",
)
HAND_LANDMARKER_MODEL_URL = os.getenv(
    "HAND_LANDMARKER_MODEL_URL",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
)

DEFAULT_MANAGED_MODEL_ID = "gemma-4-e2b-q4"
DEFAULT_MANAGED_MODEL_REPO = "bartowski/google_gemma-4-E2B-it-GGUF"
DEFAULT_MANAGED_MODEL_FILE = "google_gemma-4-E2B-it-Q4_K_S.gguf"
DEFAULT_MANAGED_MMPROJ_FILE = "mmproj-google_gemma-4-E2B-it-f16.gguf"

CAMERA_WIDTH = int(os.getenv("CAMERA_WIDTH", "1280"))
CAMERA_HEIGHT = int(os.getenv("CAMERA_HEIGHT", "720"))
CAMERA_DEVICE_INDEX = int(os.getenv("CAMERA_DEVICE_INDEX", "0"))
CAMERA_BUFFER_SIZE = int(os.getenv("CAMERA_BUFFER_SIZE", "1"))

SERVER_START_TIMEOUT_SECONDS = int(os.getenv("SERVER_START_TIMEOUT_SECONDS", "120"))
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "90"))
DEBUG_API = os.getenv("DEBUG_API", "").lower() in {"1", "true", "yes"}

DETECTION_INTERVAL_SECONDS = float(os.getenv("DETECTION_INTERVAL_SECONDS", "0.14"))
SUBTITLE_INTERVAL_SECONDS = float(os.getenv("SUBTITLE_INTERVAL_SECONDS", "1.4"))
LABEL_INTERVAL_SECONDS = float(os.getenv("LABEL_INTERVAL_SECONDS", "0.8"))
VLM_RETRY_INTERVAL_SECONDS = float(os.getenv("VLM_RETRY_INTERVAL_SECONDS", "5.0"))
VLM_HEALTHCHECK_INTERVAL_SECONDS = float(os.getenv("VLM_HEALTHCHECK_INTERVAL_SECONDS", "2.0"))
TRACK_MAX_MISSES = int(os.getenv("TRACK_MAX_MISSES", "6"))
TRACK_MIN_HITS = int(os.getenv("TRACK_MIN_HITS", "2"))
TRACK_ASSOCIATION_DISTANCE = float(os.getenv("TRACK_ASSOCIATION_DISTANCE", "0.38"))
MIN_PRIORITY_SCORE = float(os.getenv("MIN_PRIORITY_SCORE", "0.17"))
MIN_BOX_AREA_RATIO = float(os.getenv("MIN_BOX_AREA_RATIO", "0.0025"))
MAX_EDGE_CLIP_RATIO = float(os.getenv("MAX_EDGE_CLIP_RATIO", "0.55"))
DETECTOR_INPUT_SIZE = int(os.getenv("DETECTOR_INPUT_SIZE", "960"))
DETECTOR_CONFIDENCE = float(os.getenv("DETECTOR_CONFIDENCE", "0.25"))
DETECTOR_NMS_IOU = float(os.getenv("DETECTOR_NMS_IOU", "0.45"))


def _home() -> Path:
    return Path.home()


def get_user_settings_dir() -> Path:
    system = platform.system()
    if system == "Darwin":
        return _home() / "Library" / "Application Support" / APP_NAME
    if system == "Windows":
        appdata = os.getenv("APPDATA")
        return Path(appdata) / APP_NAME if appdata else _home() / "AppData" / "Roaming" / APP_NAME
    return _home() / ".config" / "gemma-camera-prototype"


def get_user_cache_dir() -> Path:
    system = platform.system()
    if system == "Darwin":
        return _home() / "Library" / "Caches" / APP_NAME
    if system == "Windows":
        local_appdata = os.getenv("LOCALAPPDATA")
        return Path(local_appdata) / APP_NAME if local_appdata else _home() / "AppData" / "Local" / APP_NAME
    return _home() / ".cache" / "gemma-camera-prototype"


USER_SETTINGS_DIR = get_user_settings_dir()
USER_SETTINGS_PATH = USER_SETTINGS_DIR / "settings.json"
USER_CACHE_DIR = get_user_cache_dir()
USER_MODELS_DIR = USER_CACHE_DIR / "models"
MANAGED_MODEL_DIR = USER_MODELS_DIR / DEFAULT_MANAGED_MODEL_ID


def legacy_user_settings_paths() -> list[Path]:
    system = platform.system()
    if system == "Darwin":
        return [_home() / "Library" / "Application Support" / LEGACY_APP_NAME / "settings.json"]
    if system == "Windows":
        appdata = os.getenv("APPDATA")
        if appdata:
            return [Path(appdata) / LEGACY_APP_NAME / "settings.json"]
        return [_home() / "AppData" / "Roaming" / LEGACY_APP_NAME / "settings.json"]
    return [_home() / ".config" / "gemma-camera-prototype" / "settings.json"]


def ensure_runtime_dirs() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    VISION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    USER_SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    USER_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_legacy_profiles() -> list[ModelProfile]:
    if not CONFIG_PATH.exists():
        return []

    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw_profiles = raw.get("profiles", [])
    return [ModelProfile(**profile) for profile in raw_profiles]


def default_settings() -> AppSettings:
    return AppSettings()


def load_settings() -> AppSettings:
    ensure_runtime_dirs()
    settings_path = USER_SETTINGS_PATH
    if not settings_path.exists():
        settings_path = next((path for path in legacy_user_settings_paths() if path.exists()), USER_SETTINGS_PATH)
    if not settings_path.exists():
        return default_settings()

    raw = json.loads(settings_path.read_text(encoding="utf-8"))
    return AppSettings(
        active_model_id=raw.get("active_model_id"),
        active_model_dir=raw.get("active_model_dir"),
        known_model_dirs=list(raw.get("known_model_dirs", [])),
        managed_models=dict(raw.get("managed_models", {})),
        preferred_runtime_path=raw.get("preferred_runtime_path"),
        onboarding_completed=bool(raw.get("onboarding_completed", False)),
    )


def save_settings(settings: AppSettings) -> None:
    ensure_runtime_dirs()
    USER_SETTINGS_PATH.write_text(
        json.dumps(
            {
                "active_model_id": settings.active_model_id,
                "active_model_dir": settings.active_model_dir,
                "known_model_dirs": settings.known_model_dirs,
                "managed_models": settings.managed_models,
                "preferred_runtime_path": settings.preferred_runtime_path,
                "onboarding_completed": settings.onboarding_completed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
