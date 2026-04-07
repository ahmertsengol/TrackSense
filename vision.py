from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import requests
from scipy.optimize import linear_sum_assignment

from app_types import BBox, Detection, SceneState, TrackState
from config import (
    COCO_LABELS_PATH,
    DETECTOR_CONFIDENCE,
    DETECTOR_INPUT_SIZE,
    DETECTOR_MODEL_PATH,
    DETECTOR_MODEL_URL,
    HAND_LANDMARKER_MODEL_PATH,
    HAND_LANDMARKER_MODEL_URL,
    DETECTOR_NMS_IOU,
    DETECTION_INTERVAL_SECONDS,
    LABEL_INTERVAL_SECONDS,
    MAX_EDGE_CLIP_RATIO,
    MIN_BOX_AREA_RATIO,
    MIN_PRIORITY_SCORE,
    SUBTITLE_INTERVAL_SECONDS,
    TRACK_ASSOCIATION_DISTANCE,
    TRACK_MAX_MISSES,
    TRACK_MIN_HITS,
    ensure_runtime_dirs,
)


COCO_TR_LABELS = {
    "backpack": "canta",
    "baseball bat": "sopa",
    "bottle": "sise",
    "book": "kitap",
    "bowl": "kase",
    "cell phone": "telefon",
    "clock": "saat",
    "cup": "bardak",
    "fork": "catal",
    "handbag": "canta",
    "keyboard": "klavye",
    "knife": "bicak",
    "laptop": "laptop",
    "mouse": "fare",
    "orange": "portakal",
    "remote": "kumanda",
    "scissors": "makas",
    "spoon": "kasik",
    "sports ball": "top",
    "tennis racket": "raket",
    "toothbrush": "fircasi",
    "umbrella": "semsiye",
    "wine glass": "bardak",
    "handheld-object": "nesne",
}


@dataclass
class _HandObservation:
    bbox: BBox
    proposal_bbox: BBox


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def clamp_bbox(bbox: BBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    return (
        clamp(x1, 0, width - 1),
        clamp(y1, 0, height - 1),
        clamp(x2, 0, width - 1),
        clamp(y2, 0, height - 1),
    )


def bbox_area(bbox: BBox) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_iou(left: BBox, right: BBox) -> float:
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    ix1 = max(lx1, rx1)
    iy1 = max(ly1, ry1)
    ix2 = min(lx2, rx2)
    iy2 = min(ly2, ry2)
    inter = bbox_area((ix1, iy1, ix2, iy2))
    union = bbox_area(left) + bbox_area(right) - inter
    if union <= 0:
        return 0.0
    return inter / union


def bbox_center(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_distance_norm(left: BBox, right: BBox, frame_shape: tuple[int, int, int]) -> float:
    height, width = frame_shape[:2]
    diagonal = max(1.0, (width ** 2 + height ** 2) ** 0.5)
    lx, ly = bbox_center(left)
    rx, ry = bbox_center(right)
    return (((lx - rx) ** 2 + (ly - ry) ** 2) ** 0.5) / diagonal


def crop_signature(image: np.ndarray) -> tuple[int, ...]:
    if image.size == 0:
        return tuple()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (12, 12), interpolation=cv2.INTER_AREA)
    return tuple(int(v) for v in small.flatten())


def signature_distance(left: Optional[tuple[int, ...]], right: tuple[int, ...]) -> float:
    if not left or not right:
        return 1.0
    left_arr = np.array(left, dtype=np.float32)
    right_arr = np.array(right, dtype=np.float32)
    return float(np.mean(np.abs(left_arr - right_arr)) / 255.0)


def bbox_clip_ratio(bbox: BBox, width: int, height: int) -> float:
    x1, y1, x2, y2 = bbox
    clipped = clamp_bbox(bbox, width, height)
    full_area = bbox_area((x1, y1, x2, y2))
    if full_area <= 0:
        return 1.0
    return 1.0 - (bbox_area(clipped) / full_area)


def fallback_label_for_class(class_name: str) -> str:
    return COCO_TR_LABELS.get(class_name, class_name.replace("_", " "))


def load_coco_labels(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(".tmp")

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(temp_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)

    temp_path.replace(destination)


def ensure_detector_model() -> Path:
    ensure_runtime_dirs()
    if DETECTOR_MODEL_PATH.exists():
        return DETECTOR_MODEL_PATH

    print(f"Detector modeli indiriliyor: {DETECTOR_MODEL_URL}")
    download_file(DETECTOR_MODEL_URL, DETECTOR_MODEL_PATH)
    return DETECTOR_MODEL_PATH


def ensure_hand_landmarker_model() -> Path:
    ensure_runtime_dirs()
    if HAND_LANDMARKER_MODEL_PATH.exists():
        return HAND_LANDMARKER_MODEL_PATH

    print(f"Hand landmarker modeli indiriliyor: {HAND_LANDMARKER_MODEL_URL}")
    download_file(HAND_LANDMARKER_MODEL_URL, HAND_LANDMARKER_MODEL_PATH)
    return HAND_LANDMARKER_MODEL_PATH


class YoloOnnxDetector:
    def __init__(self) -> None:
        model_path = ensure_detector_model()
        self.class_names = load_coco_labels(COCO_LABELS_PATH)
        self.input_size = DETECTOR_INPUT_SIZE
        self.conf_threshold = DETECTOR_CONFIDENCE
        self.nms_iou = DETECTOR_NMS_IOU
        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def _letterbox(self, frame: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        height, width = frame.shape[:2]
        scale = min(self.input_size / width, self.input_size / height)
        resized_w = int(round(width * scale))
        resized_h = int(round(height * scale))
        resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        pad_x = (self.input_size - resized_w) / 2
        pad_y = (self.input_size - resized_h) / 2
        left = int(round(pad_x - 0.1))
        top = int(round(pad_y - 0.1))
        canvas[top : top + resized_h, left : left + resized_w] = resized
        return canvas, scale, left, top

    def _parse_outputs(
        self,
        outputs: np.ndarray,
        frame_shape: tuple[int, int, int],
        scale: float,
        pad_x: float,
        pad_y: float,
    ) -> list[Detection]:
        detections: list[Detection] = []
        height, width = frame_shape[:2]

        if outputs.ndim == 3:
            outputs = outputs[0]
        if outputs.shape[0] < outputs.shape[1]:
            outputs = outputs.T

        boxes: list[list[float]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        class_names: list[str] = []

        for row in outputs:
            if row.shape[0] < 6:
                continue
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])
            class_name = self.class_names[class_id]

            if confidence < self.conf_threshold or class_name == "person":
                continue

            cx, cy, w, h = row[:4]
            x1 = (cx - (w / 2) - pad_x) / scale
            y1 = (cy - (h / 2) - pad_y) / scale
            x2 = (cx + (w / 2) - pad_x) / scale
            y2 = (cy + (h / 2) - pad_y) / scale
            bbox = clamp_bbox((x1, y1, x2, y2), width, height)

            if bbox_area(bbox) <= 0:
                continue

            boxes.append([bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]])
            scores.append(confidence)
            class_ids.append(class_id)
            class_names.append(class_name)

        if not boxes:
            return detections

        indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.nms_iou)
        if len(indices) == 0:
            return detections

        for index in np.array(indices).reshape(-1):
            x, y, w, h = boxes[index]
            bbox = clamp_bbox((x, y, x + w, y + h), width, height)
            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=scores[index],
                    class_id=class_ids[index],
                    class_name=class_names[index],
                    fallback_label=fallback_label_for_class(class_names[index]),
                    source="detector",
                    hand_score=0.0,
                    center_score=0.0,
                    area_score=0.0,
                    priority_score=0.0,
                )
            )

        return detections

    def detect(self, frame: np.ndarray) -> list[Detection]:
        image, scale, pad_x, pad_y = self._letterbox(frame)
        tensor = image.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        outputs = self.session.run(None, {self.input_name: tensor})[0]
        return self._parse_outputs(outputs, frame.shape, scale, pad_x, pad_y)


class HandAnalyzer:
    def __init__(self) -> None:
        model_path = ensure_hand_landmarker_model()
        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=4,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self.hands = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _bbox_from_points(self, points: list[tuple[int, int]], width: int, height: int) -> BBox:
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        padding = max(12, int(max(max(xs) - min(xs), max(ys) - min(ys)) * 0.18))
        return clamp_bbox(
            (min(xs) - padding, min(ys) - padding, max(xs) + padding, max(ys) + padding),
            width,
            height,
        )

    def analyze(self, frame: np.ndarray) -> list[_HandObservation]:
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.hands.detect(mp_image)
        if not result.hand_landmarks:
            return []

        observations: list[_HandObservation] = []
        for hand_landmarks in result.hand_landmarks:
            points = [
                (
                    int(landmark.x * width),
                    int(landmark.y * height),
                )
                for landmark in hand_landmarks.landmark
            ]
            hand_bbox = self._bbox_from_points(points, width, height)

            wrist = np.array(points[0], dtype=np.float32)
            palm = np.mean(np.array([points[index] for index in [0, 5, 9, 13, 17]], dtype=np.float32), axis=0)
            tips = np.mean(np.array([points[index] for index in [4, 8, 12, 16, 20]], dtype=np.float32), axis=0)
            direction = tips - palm
            norm = np.linalg.norm(direction)
            if norm < 1.0:
                direction = tips - wrist
                norm = np.linalg.norm(direction)
            if norm < 1.0:
                direction = np.array([0.0, -1.0], dtype=np.float32)
                norm = 1.0
            direction = direction / norm

            x1, y1, x2, y2 = hand_bbox
            hand_size = max(x2 - x1, y2 - y1)
            proposal_center = tips + (direction * (0.45 * hand_size))
            proposal_half = hand_size * 0.9
            proposal_bbox = clamp_bbox(
                (
                    proposal_center[0] - proposal_half,
                    proposal_center[1] - proposal_half,
                    proposal_center[0] + proposal_half,
                    proposal_center[1] + proposal_half,
                ),
                width,
                height,
            )

            observations.append(_HandObservation(bbox=hand_bbox, proposal_bbox=proposal_bbox))

        return observations


class _TrackedObject:
    def __init__(self, track_id: int, detection: Detection) -> None:
        self.track_id = track_id
        self.class_name = detection.class_name
        self.fallback_label = detection.fallback_label
        self.source = detection.source
        self.label_text = detection.fallback_label
        self.label_status = "fallback"
        self.priority_score = detection.priority_score
        self.confidence = detection.confidence
        self.age = 1
        self.hits = 1
        self.miss_count = 0
        self.status = "tentative"
        self.last_crop_signature: Optional[tuple[int, ...]] = None
        self.last_label_request_at = 0.0
        self.last_label_update_at = 0.0
        self._bbox = detection.bbox
        self._last_bbox = detection.bbox
        self._velocity = (0.0, 0.0)
        self._kalman = self._create_kalman(detection.bbox)

    def _create_kalman(self, bbox: BBox) -> cv2.KalmanFilter:
        kalman = cv2.KalmanFilter(8, 4)
        kalman.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 1, 0],
                [0, 0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        kalman.measurementMatrix = np.eye(4, 8, dtype=np.float32)
        kalman.processNoiseCov = np.eye(8, dtype=np.float32) * 0.03
        kalman.measurementNoiseCov = np.eye(4, dtype=np.float32) * 0.2
        kalman.errorCovPost = np.eye(8, dtype=np.float32)
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = x2 - x1
        h = y2 - y1
        kalman.statePost = np.array([[cx], [cy], [w], [h], [0], [0], [0], [0]], dtype=np.float32)
        return kalman

    def predict(self) -> BBox:
        predicted = self._kalman.predict()
        cx, cy, w, h = [float(value) for value in predicted[:4].flatten()]
        x1 = cx - (w / 2)
        y1 = cy - (h / 2)
        x2 = cx + (w / 2)
        y2 = cy + (h / 2)
        self._bbox = (x1, y1, x2, y2)
        return self._bbox

    def update(self, detection: Detection) -> None:
        x1, y1, x2, y2 = detection.bbox
        measurement = np.array(
            [[(x1 + x2) / 2.0], [(y1 + y2) / 2.0], [x2 - x1], [y2 - y1]],
            dtype=np.float32,
        )
        self._kalman.correct(measurement)
        predicted_bbox = self.predict()
        prev_cx, prev_cy = bbox_center(self._last_bbox)
        curr_cx, curr_cy = bbox_center(predicted_bbox)
        self._velocity = (curr_cx - prev_cx, curr_cy - prev_cy)
        self._last_bbox = self._bbox
        self._bbox = predicted_bbox
        self.class_name = detection.class_name if detection.class_name != "handheld-object" else self.class_name
        self.fallback_label = detection.fallback_label if detection.source == "detector" else self.fallback_label
        self.source = detection.source
        self.priority_score = detection.priority_score
        self.confidence = detection.confidence
        self.age += 1
        self.hits += 1
        self.miss_count = 0
        self.status = "confirmed" if self.hits >= TRACK_MIN_HITS else "tentative"

    def mark_missed(self) -> None:
        self.age += 1
        self.miss_count += 1
        if self.status == "confirmed" and self.miss_count <= TRACK_MAX_MISSES:
            self.predict()
        if self.miss_count > TRACK_MAX_MISSES:
            self.status = "lost"

    @property
    def bbox(self) -> BBox:
        return self._bbox

    @property
    def velocity(self) -> tuple[float, float]:
        return self._velocity

    def draw_alpha(self) -> float:
        if self.status != "confirmed":
            return 0.0
        fade = 1.0 - (self.miss_count / max(1, TRACK_MAX_MISSES + 1))
        return clamp(fade, 0.15, 1.0)

    def to_public(self) -> TrackState:
        subtitle_candidate = self.label_text if self.label_status == "ready" else self.fallback_label
        return TrackState(
            track_id=self.track_id,
            bbox=self._bbox,
            velocity=self._velocity,
            age=self.age,
            hits=self.hits,
            miss_count=self.miss_count,
            status=self.status,
            confidence=self.confidence,
            class_name=self.class_name,
            fallback_label=self.fallback_label,
            label_text=self.label_text,
            label_status=self.label_status,
            source=self.source,
            priority_score=self.priority_score,
            draw_alpha=self.draw_alpha(),
            subtitle_candidate=subtitle_candidate,
            last_crop_signature=self.last_crop_signature,
        )


class VisionPipeline:
    def __init__(self) -> None:
        ensure_runtime_dirs()
        self.scene_state = SceneState()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._frame_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._latest_frame: Optional[np.ndarray] = None
        self._next_track_id = 1
        self._tracks: dict[int, _TrackedObject] = {}
        self._last_detection_at = 0.0
        self._last_tracker_sample = time.monotonic()
        self._detection_frames = 0
        self._last_subtitle_request_at = 0.0
        self._subtitle_request_pending = False
        try:
            self.detector: Optional[YoloOnnxDetector] = YoloOnnxDetector()
            self.detector_error: Optional[str] = None
        except Exception as exc:
            self.detector = None
            self.detector_error = str(exc)
            print(f"Yerel detector başlatılamadı: {exc}")
        try:
            self.hand_analyzer: Optional[HandAnalyzer] = HandAnalyzer()
            self.hand_error: Optional[str] = None
        except Exception as exc:
            self.hand_analyzer = None
            self.hand_error = str(exc)
            print(f"Hand analyzer başlatılamadı, merkez+boyut fallback kullanılacak: {exc}")
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._thread.start()
        self._started = True

    def stop(self) -> None:
        self._stop_event.set()
        self._frame_event.set()
        if self._started:
            self._thread.join(timeout=2)

    def submit_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._latest_frame = frame.copy()
            self.scene_state.frame_height, self.scene_state.frame_width = frame.shape[:2]
        self._frame_event.set()

    def toggle_debug(self) -> None:
        with self._lock:
            self.scene_state.debug_visible = not self.scene_state.debug_visible

    def set_render_fps(self, fps: float) -> None:
        with self._lock:
            self.scene_state.render_fps = fps

    def set_vlm_status(self, status: str, active_model_name: str) -> None:
        with self._lock:
            self.scene_state.vlm_status = status
            self.scene_state.active_model_name = active_model_name

    def set_app_mode(self, app_mode: str, startup_message: str = "") -> None:
        with self._lock:
            self.scene_state.app_mode = app_mode
            self.scene_state.startup_message = startup_message

    def set_runtime_status_message(self, message: str) -> None:
        with self._lock:
            self.scene_state.runtime_status_message = message

    def set_active_model_source(self, source: str) -> None:
        with self._lock:
            self.scene_state.active_model_source = source

    def set_subtitle_local(self, subtitle_text: str, subtitle_status: str) -> None:
        with self._lock:
            self.scene_state.subtitle_text = subtitle_text
            self.scene_state.subtitle_status = subtitle_status

    def snapshot(self) -> SceneState:
        with self._lock:
            return SceneState(
                active_tracks=[track for track in self.scene_state.active_tracks],
                selected_tracks=[track for track in self.scene_state.selected_tracks],
                subtitle_text=self.scene_state.subtitle_text,
                subtitle_status=self.scene_state.subtitle_status,
                subtitle_latency_ms=self.scene_state.subtitle_latency_ms,
                detector_latency_ms=self.scene_state.detector_latency_ms,
                tracker_fps=self.scene_state.tracker_fps,
                render_fps=self.scene_state.render_fps,
                label_latency_ms=self.scene_state.label_latency_ms,
                vlm_status=self.scene_state.vlm_status,
                active_model_name=self.scene_state.active_model_name,
                active_model_source=self.scene_state.active_model_source,
                frame_width=self.scene_state.frame_width,
                frame_height=self.scene_state.frame_height,
                debug_visible=self.scene_state.debug_visible,
                app_mode=self.scene_state.app_mode,
                startup_message=self.scene_state.startup_message,
                runtime_status_message=self.scene_state.runtime_status_message,
            )

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._frame_event.wait(timeout=0.2)
            self._frame_event.clear()
            if self._stop_event.is_set():
                return

            now = time.monotonic()
            if now - self._last_detection_at < DETECTION_INTERVAL_SECONDS:
                continue

            with self._lock:
                frame = None if self._latest_frame is None else self._latest_frame.copy()
            if frame is None:
                continue

            self._last_detection_at = now
            self._process_frame(frame)

    def _process_frame(self, frame: np.ndarray) -> None:
        started_at = time.monotonic()
        hand_observations = self.hand_analyzer.analyze(frame) if self.hand_analyzer is not None else []
        detections = self.detector.detect(frame) if self.detector is not None else []
        detections = self._score_and_enrich_detections(frame, detections, hand_observations)
        self._update_tracks(frame, detections)
        detector_latency_ms = int((time.monotonic() - started_at) * 1000)

        self._detection_frames += 1
        elapsed = time.monotonic() - self._last_tracker_sample
        tracker_fps = 0.0
        if elapsed >= 0.5:
            tracker_fps = self._detection_frames / elapsed
            self._detection_frames = 0
            self._last_tracker_sample = time.monotonic()

        with self._lock:
            if tracker_fps > 0:
                self.scene_state.tracker_fps = tracker_fps
            self.scene_state.detector_latency_ms = detector_latency_ms
            active_tracks = [
                track.to_public()
                for track in self._tracks.values()
                if track.status in {"tentative", "confirmed"}
            ]
            selected_tracks = [
                track.to_public()
                for track in self._tracks.values()
                if track.status == "confirmed" and track.priority_score >= MIN_PRIORITY_SCORE
            ]
            selected_tracks.sort(key=lambda item: item.priority_score, reverse=True)
            self.scene_state.active_tracks = active_tracks
            self.scene_state.selected_tracks = selected_tracks
            if not selected_tracks and not self._subtitle_request_pending:
                self.scene_state.subtitle_text = "Gosterilecek nesne bekleniyor."
                self.scene_state.subtitle_status = "bekliyor"
            fallback_notes: list[str] = []
            if self.detector_error and self.detector is None:
                fallback_notes.append(f"Detector fallback: {self.detector_error}")
            if self.hand_error and self.hand_analyzer is None:
                fallback_notes.append(f"El algilama fallback: {self.hand_error}")
            if fallback_notes:
                self.scene_state.runtime_status_message = " | ".join(fallback_notes)

    def _score_and_enrich_detections(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        hand_observations: list[_HandObservation],
    ) -> list[Detection]:
        height, width = frame.shape[:2]
        frame_center = (width / 2.0, height / 2.0)
        frame_area = float(width * height)
        enriched: list[Detection] = []
        used_hand_proposals: list[BBox] = []

        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            area_ratio = bbox_area(detection.bbox) / frame_area
            center_x, center_y = bbox_center(detection.bbox)
            center_distance = (((center_x - frame_center[0]) ** 2 + (center_y - frame_center[1]) ** 2) ** 0.5)
            center_score = max(0.0, 1.0 - (center_distance / max(width, height)))
            area_score = clamp((area_ratio ** 0.5) * 5.0, 0.0, 1.0)

            hand_score = 0.0
            for observation in hand_observations:
                overlap = bbox_iou(detection.bbox, observation.bbox)
                proposal_overlap = bbox_iou(detection.bbox, observation.proposal_bbox)
                distance = bbox_distance_norm(detection.bbox, observation.bbox, frame.shape)
                hand_score = max(
                    hand_score,
                    overlap,
                    proposal_overlap * 0.9,
                    max(0.0, 1.0 - (distance / 0.35)),
                )
                if proposal_overlap > 0.18:
                    used_hand_proposals.append(observation.proposal_bbox)

            priority_score = (hand_score * 0.56) + (center_score * 0.24) + (area_score * 0.20)
            clip_ratio = bbox_clip_ratio(detection.bbox, width, height)
            if area_ratio < MIN_BOX_AREA_RATIO or clip_ratio > MAX_EDGE_CLIP_RATIO:
                continue

            enriched.append(
                Detection(
                    bbox=detection.bbox,
                    confidence=detection.confidence,
                    class_id=detection.class_id,
                    class_name=detection.class_name,
                    fallback_label=detection.fallback_label,
                    source=detection.source,
                    hand_score=hand_score,
                    center_score=center_score,
                    area_score=area_score,
                    priority_score=priority_score,
                )
            )

        for observation in hand_observations:
            if any(bbox_iou(observation.proposal_bbox, proposal) > 0.4 for proposal in used_hand_proposals):
                continue

            area_ratio = bbox_area(observation.proposal_bbox) / frame_area
            if area_ratio < MIN_BOX_AREA_RATIO:
                continue
            center_score = max(0.0, 1.0 - (bbox_distance_norm(observation.proposal_bbox, observation.bbox, frame.shape) / 0.45))
            area_score = clamp((area_ratio ** 0.5) * 5.0, 0.0, 1.0)
            hand_score = 1.0
            priority_score = (hand_score * 0.56) + (center_score * 0.24) + (area_score * 0.20)
            enriched.append(
                Detection(
                    bbox=observation.proposal_bbox,
                    confidence=0.4,
                    class_id=-1,
                    class_name="handheld-object",
                    fallback_label=fallback_label_for_class("handheld-object"),
                    source="hand-proposal",
                    hand_score=hand_score,
                    center_score=center_score,
                    area_score=area_score,
                    priority_score=priority_score,
                )
            )

        return enriched

    def _update_tracks(self, frame: np.ndarray, detections: list[Detection]) -> None:
        track_ids = list(self._tracks.keys())
        predicted_boxes = {track_id: self._tracks[track_id].predict() for track_id in track_ids}

        if track_ids and detections:
            cost_matrix = np.ones((len(track_ids), len(detections)), dtype=np.float32)
            for row, track_id in enumerate(track_ids):
                for col, detection in enumerate(detections):
                    iou = bbox_iou(predicted_boxes[track_id], detection.bbox)
                    distance = bbox_distance_norm(predicted_boxes[track_id], detection.bbox, frame.shape)
                    cost_matrix[row, col] = (1.0 - iou) * 0.68 + distance * 0.32

            assigned_rows, assigned_cols = linear_sum_assignment(cost_matrix)
            matched_tracks: set[int] = set()
            matched_detections: set[int] = set()

            for row, col in zip(assigned_rows, assigned_cols):
                track_id = track_ids[row]
                detection = detections[col]
                distance = bbox_distance_norm(predicted_boxes[track_id], detection.bbox, frame.shape)
                cost = float(cost_matrix[row, col])
                if cost > 0.92 or distance > TRACK_ASSOCIATION_DISTANCE:
                    continue
                self._tracks[track_id].update(detection)
                matched_tracks.add(track_id)
                matched_detections.add(col)

            for track_id in track_ids:
                if track_id not in matched_tracks:
                    self._tracks[track_id].mark_missed()

            for index, detection in enumerate(detections):
                if index not in matched_detections and detection.priority_score >= MIN_PRIORITY_SCORE:
                    self._tracks[self._next_track_id] = _TrackedObject(self._next_track_id, detection)
                    self._next_track_id += 1
        else:
            for track_id in track_ids:
                self._tracks[track_id].mark_missed()
            for detection in detections:
                if detection.priority_score >= MIN_PRIORITY_SCORE:
                    self._tracks[self._next_track_id] = _TrackedObject(self._next_track_id, detection)
                    self._next_track_id += 1

        dead_ids = [track_id for track_id, track in self._tracks.items() if track.status == "lost"]
        for track_id in dead_ids:
            del self._tracks[track_id]

    def _crop_for_track(self, frame: np.ndarray, bbox: BBox, padding: float = 0.08) -> np.ndarray:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x = (x2 - x1) * padding
        pad_y = (y2 - y1) * padding
        crop_bbox = clamp_bbox((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), width, height)
        cx1, cy1, cx2, cy2 = [int(value) for value in crop_bbox]
        return frame[cy1:cy2, cx1:cx2].copy()

    def get_next_label_task(self) -> Optional[dict]:
        with self._lock:
            if self._latest_frame is None:
                return None
            frame = self._latest_frame.copy()
            candidates = [
                track
                for track in self._tracks.values()
                if track.status == "confirmed" and track.priority_score >= MIN_PRIORITY_SCORE
            ]
            candidates.sort(key=lambda item: item.priority_score, reverse=True)

            now = time.monotonic()
            for track in candidates:
                if now - track.last_label_request_at < LABEL_INTERVAL_SECONDS:
                    continue
                crop = self._crop_for_track(frame, track.bbox)
                signature = crop_signature(crop)
                if not signature:
                    continue
                changed = signature_distance(track.last_crop_signature, signature)
                if track.label_status == "ready" and changed < 0.12:
                    continue
                track.last_label_request_at = now
                track.label_status = "bekleniyor"
                return {
                    "track_id": track.track_id,
                    "image": crop,
                    "signature": signature,
                    "fallback_label": track.fallback_label,
                }
        return None

    def apply_track_label(
        self,
        track_id: int,
        label_text: str,
        signature: tuple[int, ...],
        latency_ms: int,
    ) -> None:
        with self._lock:
            track = self._tracks.get(track_id)
            if track is None:
                return
            track.label_text = label_text
            track.label_status = "ready"
            track.last_crop_signature = signature
            track.last_label_update_at = time.monotonic()
            self.scene_state.label_latency_ms = latency_ms

    def mark_label_error(self, track_id: int) -> None:
        with self._lock:
            track = self._tracks.get(track_id)
            if track is None:
                return
            track.label_status = "fallback"

    def get_next_subtitle_task(self) -> Optional[dict]:
        with self._lock:
            if self._latest_frame is None or self._subtitle_request_pending:
                return None
            if time.monotonic() - self._last_subtitle_request_at < SUBTITLE_INTERVAL_SECONDS:
                return None

            selected_tracks = [
                track.to_public()
                for track in self._tracks.values()
                if track.status == "confirmed" and track.priority_score >= MIN_PRIORITY_SCORE
            ]
            if not selected_tracks:
                return None

            self._last_subtitle_request_at = time.monotonic()
            self._subtitle_request_pending = True
            return {
                "frame": self._latest_frame.copy(),
                "tracks": selected_tracks,
            }

    def apply_subtitle(self, subtitle_text: str, latency_ms: int) -> None:
        with self._lock:
            self.scene_state.subtitle_text = subtitle_text
            self.scene_state.subtitle_status = "hazir"
            self.scene_state.subtitle_latency_ms = latency_ms
            self._subtitle_request_pending = False

    def mark_subtitle_error(self) -> None:
        with self._lock:
            self.scene_state.subtitle_status = "hata"
            self._subtitle_request_pending = False
