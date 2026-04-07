from __future__ import annotations

import base64
import re
import threading
import time
from typing import Optional

import cv2
import numpy as np
import requests

from app_types import DiscoveredModel, ModelProfile, RuntimeStatus, TrackState
from config import (
    DEBUG_API,
    REQUEST_TIMEOUT_SECONDS,
    VLM_HEALTHCHECK_INTERVAL_SECONDS,
    VLM_RETRY_INTERVAL_SECONDS,
)
from model_server import ensure_server, terminate_process


def _encode_image(image: np.ndarray, max_width: int = 720, quality: int = 86) -> str:
    height, width = image.shape[:2]
    if width > max_width:
        scale = max_width / width
        image = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Goruntu JPG'e cevrilemedi.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def _profile_from_model(model: DiscoveredModel) -> ModelProfile:
    return ModelProfile(
        name=model.label,
        model_path=model.model_path,
        mmproj_path=model.mmproj_path,
        reasoning="off",
    )


def _label_prompt(fallback_label: str) -> dict:
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Kutu icindeki nesne icin Turkce, en fazla 2 kelimelik, kisa ve dogrudan etiket ver. "
                    "Sadece nesne etiketi don. Noktalama kullanma."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Bu crop icin dogru etiketi ver. Gerekirse fallback etiketi '{fallback_label}' olabilir. "
                            "Cevap sadece 1 veya 2 kelime olsun."
                        ),
                    }
                ],
            },
        ],
        "max_tokens": 12,
        "temperature": 0.1,
    }


def _subtitle_prompt(tracks: list[TrackState]) -> dict:
    track_summary = ", ".join(track.subtitle_candidate for track in tracks[:6])
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Kameradaki secilmis nesneleri Turkce tek kisa cumleyle altyazi gibi ozetle. "
                    "Dogrudan gorunene sadik kal. Kisa tut."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Sahnedeki secilmis nesneler: {track_summary}. "
                            "Tek bir kisa cumle yaz."
                        ),
                    }
                ],
            },
        ],
        "max_tokens": 24,
        "temperature": 0.2,
    }


def _compact_whitespace(text: str) -> str:
    return " ".join(text.replace("\n", " ").split())


def _clean_short_label(text: str, fallback_label: str) -> str:
    cleaned = re.sub(r"[^\w\sçğıöşüÇĞİÖŞÜ-]", " ", text, flags=re.UNICODE)
    cleaned = _compact_whitespace(cleaned)
    if not cleaned:
        return fallback_label[:24]
    words = cleaned.split()
    return " ".join(words[:2])[:24]


def _clean_subtitle(text: str, fallback: str = "Goruntu yorumlaniyor.") -> str:
    cleaned = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    cleaned = cleaned.strip("\"' ")
    if not cleaned:
        return fallback
    if cleaned[-1] not in ".!?":
        cleaned = f"{cleaned}."
    return cleaned[:140]


class VLMCoordinator:
    def __init__(self, vision_pipeline) -> None:
        self.vision_pipeline = vision_pipeline
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._session = requests.Session()
        self._desired_runtime: Optional[RuntimeStatus] = None
        self._desired_model: Optional[DiscoveredModel] = None
        self._local_only = False
        self._current_model_id: Optional[str] = None
        self._server_process = None
        self._server_started_by_app = False
        self._last_error_at = 0.0
        self._started = False
        self._ready_runtime_path: Optional[str] = None
        self._ready_model_id: Optional[str] = None
        self._last_healthcheck_at = 0.0

    def start(self) -> None:
        if self._started:
            return
        self._thread.start()
        self._started = True

    def stop(self) -> None:
        self._stop_event.set()
        if self._started:
            self._thread.join(timeout=2)
        self._session.close()
        if self._server_started_by_app:
            terminate_process(self._server_process)

    def configure(
        self,
        runtime_status: Optional[RuntimeStatus],
        model: Optional[DiscoveredModel],
        local_only: bool,
    ) -> None:
        with self._lock:
            changed_model = (model.id if model else None) != self._current_model_id
            if changed_model and self._server_started_by_app:
                terminate_process(self._server_process)
                self._server_process = None
                self._server_started_by_app = False
            if changed_model:
                self._ready_model_id = None
                self._ready_runtime_path = None
                self._last_healthcheck_at = 0.0
            self._desired_runtime = runtime_status
            self._desired_model = model
            self._local_only = local_only
            self._current_model_id = model.id if model else None

    def _ensure_ready(self) -> bool:
        with self._lock:
            runtime_status = self._desired_runtime
            model = self._desired_model
            local_only = self._local_only

        if local_only or model is None:
            self.vision_pipeline.set_vlm_status("kapali", model.label if model else "")
            self.vision_pipeline.set_subtitle_local("VLM kapali.", "kapali")
            return False

        if runtime_status is None or not runtime_status.available or not runtime_status.path:
            self.vision_pipeline.set_vlm_status("runtime-yok", model.label)
            self.vision_pipeline.set_subtitle_local("Runtime bulunamadi.", "hata")
            return False

        try:
            profile = _profile_from_model(model)
            if self._server_started_by_app:
                self.vision_pipeline.set_vlm_status("hazir", model.label)
                return True
            now = time.monotonic()
            if (
                self._ready_model_id == model.id
                and self._ready_runtime_path == runtime_status.path
                and (now - self._last_healthcheck_at) < VLM_HEALTHCHECK_INTERVAL_SECONDS
            ):
                self.vision_pipeline.set_vlm_status("hazir", model.label)
                return True
            process, started = ensure_server(profile, runtime_status.path)
            self._server_process = process
            self._server_started_by_app = started
            self._ready_model_id = model.id
            self._ready_runtime_path = runtime_status.path
            self._last_healthcheck_at = now
            self.vision_pipeline.set_vlm_status("hazir", model.label)
            return True
        except Exception as exc:
            self._last_error_at = time.monotonic()
            self._ready_model_id = None
            self._ready_runtime_path = None
            self.vision_pipeline.set_vlm_status(f"hata: {exc}", model.label)
            self.vision_pipeline.set_subtitle_local("VLM hazirlanamadi.", "hata")
            return False

    def _post(self, model: DiscoveredModel, payload: dict) -> str:
        payload = dict(payload)
        response = self._session.post(
            _profile_from_model(model).api_url,
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        data = response.json()
        if DEBUG_API:
            print(data)
        content = data["choices"][0]["message"].get("content", "")
        if isinstance(content, str) and content.strip():
            return content.strip()
        return ""

    def _run(self) -> None:
        while not self._stop_event.is_set():
            if not self._ensure_ready():
                time.sleep(0.25)
                continue

            with self._lock:
                model = self._desired_model
            if model is None:
                time.sleep(0.25)
                continue

            label_task = self.vision_pipeline.get_next_label_task()
            if label_task is not None:
                started_at = time.monotonic()
                try:
                    payload = _label_prompt(label_task["fallback_label"])
                    payload["messages"][1]["content"].append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{_encode_image(label_task['image'])}"},
                        }
                    )
                    text = self._post(model, payload)
                    if text:
                        self.vision_pipeline.apply_track_label(
                            label_task["track_id"],
                            _clean_short_label(text, label_task["fallback_label"]),
                            label_task["signature"],
                            int((time.monotonic() - started_at) * 1000),
                        )
                    else:
                        self.vision_pipeline.mark_label_error(label_task["track_id"])
                except Exception:
                    self.vision_pipeline.mark_label_error(label_task["track_id"])
                    time.sleep(0.1)
                    continue

            subtitle_task = self.vision_pipeline.get_next_subtitle_task()
            if subtitle_task is not None:
                started_at = time.monotonic()
                try:
                    payload = _subtitle_prompt(subtitle_task["tracks"])
                    payload["messages"][1]["content"].append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{_encode_image(subtitle_task['frame'])}"},
                        }
                    )
                    subtitle = self._post(model, payload)
                    if subtitle:
                        self.vision_pipeline.apply_subtitle(
                            _clean_subtitle(subtitle),
                            int((time.monotonic() - started_at) * 1000),
                        )
                    else:
                        self.vision_pipeline.mark_subtitle_error()
                except Exception:
                    self.vision_pipeline.mark_subtitle_error()
                    if time.monotonic() - self._last_error_at > VLM_RETRY_INTERVAL_SECONDS:
                        self._last_error_at = time.monotonic()
                    time.sleep(0.1)
                    continue

            time.sleep(0.05)
