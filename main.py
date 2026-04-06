import base64
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "models.json"
LOG_PATH = BASE_DIR / "llama-server.log"
CALL_INTERVAL_SECONDS = float(os.getenv("CALL_INTERVAL_SECONDS", "2.0"))
SERVER_START_TIMEOUT_SECONDS = int(os.getenv("SERVER_START_TIMEOUT_SECONDS", "120"))
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "90"))
DEFAULT_HOST = os.getenv("MODEL_SERVER_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.getenv("MODEL_SERVER_PORT", "8080"))
CAMERA_WIDTH = int(os.getenv("CAMERA_WIDTH", "1280"))
CAMERA_HEIGHT = int(os.getenv("CAMERA_HEIGHT", "720"))
INFERENCE_MAX_WIDTH = int(os.getenv("INFERENCE_MAX_WIDTH", "768"))
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "85"))
FRAME_CHANGE_THRESHOLD = int(os.getenv("FRAME_CHANGE_THRESHOLD", "6"))
DEBUG_API = os.getenv("DEBUG_API", "").lower() in {"1", "true", "yes"}


@dataclass
class ModelProfile:
    name: str
    model_path: str
    mmproj_path: Optional[str] = None
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    reasoning: Optional[str] = "off"
    extra_args: list[str] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def api_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    @property
    def expected_model_hint(self) -> str:
        return Path(self.model_path).name

    @property
    def expanded_model_path(self) -> str:
        return str(Path(self.model_path).expanduser())

    @property
    def expanded_mmproj_path(self) -> Optional[str]:
        if not self.mmproj_path:
            return None
        return str(Path(self.mmproj_path).expanduser())


@dataclass
class InferenceState:
    last_comment: str = "Model hazirlaniyor..."
    last_error: Optional[str] = None
    last_latency_ms: Optional[int] = None
    last_encode_ms: Optional[int] = None
    last_submit_width: Optional[int] = None
    last_submit_height: Optional[int] = None
    last_payload_bytes: Optional[int] = None
    request_count: int = 0
    status_label: str = "hazirlaniyor"
    busy: bool = False


@lru_cache(maxsize=8)
def load_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_paths = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]

    for path in font_paths:
        try:
            return ImageFont.truetype(path, font_size)
        except Exception:
            continue

    return ImageFont.load_default()


def draw_overlay(frame, lines: list[tuple[str, tuple[int, int], int, tuple[int, int, int]]]):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    for text, position, font_size, color in lines:
        font = load_font(font_size)
        x, y = position
        draw.text((x + 2, y + 2), text, font=font, fill=(0, 0, 0))
        draw.text((x, y), text, font=font, fill=color)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def load_profiles() -> tuple[list[ModelProfile], int]:
    if not CONFIG_PATH.exists():
        raise RuntimeError(
            f"Konfigürasyon bulunamadı: {CONFIG_PATH}. models.json oluşturulmalı."
        )

    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw_profiles = raw.get("profiles", [])
    if not raw_profiles:
        raise RuntimeError("models.json içinde en az 1 profil olmalı.")

    profiles = [ModelProfile(**profile) for profile in raw_profiles]
    default_name = os.getenv("MODEL_PROFILE", raw.get("default_profile", profiles[0].name))

    for index, profile in enumerate(profiles):
        if profile.name == default_name:
            return profiles, index

    available = ", ".join(profile.name for profile in profiles)
    raise RuntimeError(
        f"MODEL_PROFILE={default_name} bulunamadı. Mevcut profiller: {available}"
    )


def build_server_command(profile: ModelProfile) -> list[str]:
    command = ["llama-server", "-m", profile.expanded_model_path]

    if profile.expanded_mmproj_path:
        command.extend(["--mmproj", profile.expanded_mmproj_path])

    command.extend(["--host", profile.host, "--port", str(profile.port)])

    if profile.reasoning:
        command.extend(["--reasoning", profile.reasoning])

    command.extend(profile.extra_args)
    return command


def verify_profile_files(profile: ModelProfile) -> None:
    model_path = Path(profile.expanded_model_path)
    if not model_path.exists():
        raise RuntimeError(f"Model dosyası bulunamadı: {model_path}")

    if profile.expanded_mmproj_path:
        mmproj_path = Path(profile.expanded_mmproj_path)
        if not mmproj_path.exists():
            raise RuntimeError(f"mmproj dosyası bulunamadı: {mmproj_path}")


def fetch_server_models(profile: ModelProfile) -> Optional[dict]:
    try:
        response = requests.get(f"{profile.base_url}/v1/models", timeout=3)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def is_server_ready(profile: ModelProfile) -> bool:
    return fetch_server_models(profile) is not None


def server_matches_profile(profile: ModelProfile) -> bool:
    data = fetch_server_models(profile)
    if not data:
        return False

    expected = profile.expected_model_hint
    serialized = json.dumps(data)
    return expected in serialized or profile.name in serialized


def read_recent_log() -> str:
    if not LOG_PATH.exists():
        return "Sunucu logu henüz oluşmadı."

    try:
        lines = LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return f"Log okunamadı: {LOG_PATH}"

    return "\n".join(lines[-20:]) or "Sunucu logu boş."


def start_server(profile: ModelProfile) -> subprocess.Popen:
    verify_profile_files(profile)
    command = build_server_command(profile)
    log_file = open(LOG_PATH, "a", encoding="utf-8")

    print("\nModel sunucusu başlatılıyor:")
    print(" ".join(command))

    return subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        cwd=BASE_DIR,
    )


def wait_for_server(profile: ModelProfile, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + SERVER_START_TIMEOUT_SECONDS

    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                "llama-server beklenmeden kapandı.\n"
                f"Son log satırları:\n{read_recent_log()}"
            )

        if is_server_ready(profile):
            return

        time.sleep(1)

    terminate_process(process)
    raise RuntimeError(
        "llama-server zamanında hazır olmadı.\n"
        f"Log: {LOG_PATH}\n"
        f"Son log satırları:\n{read_recent_log()}"
    )


def ensure_server(profile: ModelProfile) -> tuple[Optional[subprocess.Popen], bool]:
    if server_matches_profile(profile):
        print(f"Mevcut sunucu profili kullanılıyor: {profile.name}")
        return None, False

    if is_server_ready(profile):
        raise RuntimeError(
            f"{profile.base_url} adresinde başka bir model sunucusu açık görünüyor. "
            "Portu boşalt veya farklı host/port kullan."
        )

    process = start_server(profile)
    wait_for_server(profile, process)
    print(f"Sunucu hazır: {profile.name}")
    return process, True


def terminate_process(process: Optional[subprocess.Popen]) -> None:
    if process is None or process.poll() is not None:
        return

    process.terminate()

    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def make_frame_signature(frame: np.ndarray) -> np.ndarray:
    thumbnail = cv2.resize(frame, (16, 16), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)
    return gray > gray.mean()


def frame_distance(left: Optional[np.ndarray], right: np.ndarray) -> int:
    if left is None:
        return FRAME_CHANGE_THRESHOLD + 1
    return int(np.count_nonzero(left != right))


def prepare_image_for_inference(frame: np.ndarray) -> tuple[str, np.ndarray, tuple[int, int], int]:
    signature = make_frame_signature(frame)
    height, width = frame.shape[:2]

    if width > INFERENCE_MAX_WIDTH:
        scale = INFERENCE_MAX_WIDTH / width
        resized = cv2.resize(
            frame,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = frame

    ok, buffer = cv2.imencode(
        ".jpg",
        resized,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
    )
    if not ok:
        raise RuntimeError("Frame JPG formatına çevrilemedi.")

    return (
        base64.b64encode(buffer.tobytes()).decode("utf-8"),
        signature,
        (resized.shape[1], resized.shape[0]),
        len(buffer),
    )


def ask_model_about_frame(
    session: requests.Session,
    image_b64: str,
    profile: ModelProfile,
) -> str:
    payload = {
        "messages": [
            {
                "role": "system",
                "content": "Kısa, doğrudan ve sadece görünene sadık cevap ver.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Bu görüntüye bak. "
                            "Türkçe olarak yalnızca 1 kısa cümle yaz. "
                            "Sadece gerçekten gördüğün şeyi söyle. "
                            "Belirsizse sadece 'Net değil.' yaz."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        },
                    },
                ],
            },
        ],
        "max_tokens": 80,
        "temperature": 0.2,
    }

    response = session.post(profile.api_url, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    data = response.json()

    if DEBUG_API:
        print("\nHAM API CEVABI:")
        print(data)

    choice = data["choices"][0]["message"]
    content = choice.get("content", "")

    if isinstance(content, str) and content.strip():
        return content.strip()

    return "[Boş cevap]"


class InferenceWorker:
    def __init__(self, profile: ModelProfile):
        self.profile = profile
        self.state = InferenceState()
        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._session = requests.Session()
        self._pending_image: Optional[str] = None
        self._pending_signature: Optional[np.ndarray] = None
        self._last_sent_signature: Optional[np.ndarray] = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        self._thread.join(timeout=2)
        self._session.close()

    def submit_frame(self, frame: np.ndarray) -> bool:
        encode_started_at = time.monotonic()
        image_b64, signature, image_size, payload_bytes = prepare_image_for_inference(frame)
        encode_ms = int((time.monotonic() - encode_started_at) * 1000)

        with self._lock:
            if frame_distance(self._last_sent_signature, signature) < FRAME_CHANGE_THRESHOLD:
                return False

            if (
                self._pending_signature is not None
                and frame_distance(self._pending_signature, signature) < FRAME_CHANGE_THRESHOLD
            ):
                return False

            self._pending_image = image_b64
            self._pending_signature = signature
            self.state.last_encode_ms = encode_ms
            self.state.last_submit_width = image_size[0]
            self.state.last_submit_height = image_size[1]
            self.state.last_payload_bytes = payload_bytes
            self.state.status_label = "sirada"
            self._wake_event.set()
            return True

    def snapshot(self) -> InferenceState:
        with self._lock:
            return InferenceState(
                last_comment=self.state.last_comment,
                last_error=self.state.last_error,
                last_latency_ms=self.state.last_latency_ms,
                last_encode_ms=self.state.last_encode_ms,
                last_submit_width=self.state.last_submit_width,
                last_submit_height=self.state.last_submit_height,
                last_payload_bytes=self.state.last_payload_bytes,
                request_count=self.state.request_count,
                status_label=self.state.status_label,
                busy=self.state.busy,
            )

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.2)
            self._wake_event.clear()

            if self._stop_event.is_set():
                return

            with self._lock:
                image_b64 = self._pending_image
                signature = self._pending_signature
                self._pending_image = None
                self._pending_signature = None

                if image_b64 is None or signature is None:
                    continue

                self.state.busy = True
                self.state.status_label = "dusunuyor"
                self.state.last_error = None

            started_at = time.monotonic()
            try:
                comment = ask_model_about_frame(self._session, image_b64, self.profile)
                latency_ms = int((time.monotonic() - started_at) * 1000)
                with self._lock:
                    self._last_sent_signature = signature
                    self.state.last_comment = comment
                    self.state.last_latency_ms = latency_ms
                    self.state.request_count += 1
                    self.state.status_label = "hazir"
                    self.state.busy = False
                print(f"\n[{self.profile.name}] {comment}\n")
            except Exception as exc:
                with self._lock:
                    self.state.last_error = str(exc)
                    self.state.last_comment = f"Hata: {exc}"
                    self.state.status_label = "hata"
                    self.state.busy = False
                print(f"\n[{self.profile.name}] Hata: {exc}\n")


def open_camera() -> cv2.VideoCapture:
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not camera.isOpened():
        raise RuntimeError(
            "Kamera açılamadı. macOS kamera iznini ve doğru cihazı kontrol et."
        )
    return camera


def format_payload_kb(payload_bytes: Optional[int]) -> str:
    if payload_bytes is None:
        return "-"
    return f"{payload_bytes // 1024} KB"


def build_overlay_lines(
    profile: ModelProfile,
    state: InferenceState,
    fps: float,
) -> list[tuple[str, tuple[int, int], int, tuple[int, int, int]]]:
    latency_text = "-"
    if state.last_latency_ms is not None:
        latency_text = f"{state.last_latency_ms} ms"

    encode_text = "-"
    if state.last_encode_ms is not None:
        encode_text = f"{state.last_encode_ms} ms"

    submit_size_text = "-"
    if state.last_submit_width is not None and state.last_submit_height is not None:
        submit_size_text = f"{state.last_submit_width}x{state.last_submit_height}"

    status_text = f"Model: {profile.name} | Durum: {state.status_label}"
    controls_text = "Tuslar: q cikis, m model degistir"
    debug_text = (
        f"FPS: {fps:4.1f} | Infer: {latency_text} | Encode: {encode_text} | "
        f"Frame: {submit_size_text} | Payload: {format_payload_kb(state.last_payload_bytes)} | "
        f"Istek: {state.request_count}"
    )
    comment_color = (0, 255, 0) if not state.last_error else (0, 180, 255)

    return [
        (status_text[:120], (20, 20), 22, (255, 220, 0)),
        (debug_text[:140], (20, 50), 18, (120, 220, 255)),
        (controls_text, (20, 76), 18, (220, 220, 220)),
        (state.last_comment[:120], (20, 108), 28, comment_color),
    ]


def start_runtime(profile: ModelProfile) -> tuple[Optional[subprocess.Popen], bool, InferenceWorker]:
    server_process, server_started_by_app = ensure_server(profile)
    worker = InferenceWorker(profile)
    worker.start()
    return server_process, server_started_by_app, worker


def switch_profile(
    profiles: list[ModelProfile],
    current_index: int,
    current_process: Optional[subprocess.Popen],
    started_by_app: bool,
    worker: InferenceWorker,
) -> tuple[int, Optional[subprocess.Popen], bool, InferenceWorker]:
    if len(profiles) == 1:
        print("Tek model profili var. models.json dosyasına yeni profil ekleyebilirsin.")
        return current_index, current_process, started_by_app, worker

    next_index = (current_index + 1) % len(profiles)

    if not started_by_app and is_server_ready(profiles[current_index]):
        raise RuntimeError(
            "Harici bir sunucu kullanıldığı için model değişimi otomatik yapılamıyor. "
            "Önce dışarıdan başlattığın sunucuyu kapat."
        )

    if started_by_app:
        terminate_process(current_process)
    worker.stop()

    next_process, next_started_by_app, next_worker = start_runtime(profiles[next_index])
    return next_index, next_process, next_started_by_app, next_worker


def main() -> None:
    profiles, active_index = load_profiles()
    active_profile = profiles[active_index]
    server_process: Optional[subprocess.Popen] = None
    server_started_by_app = False
    worker: Optional[InferenceWorker] = None

    try:
        server_process, server_started_by_app, worker = start_runtime(active_profile)

        camera = open_camera()
        print("Kamera açıldı.")
        print(f"Aktif model: {active_profile.name}")
        print("Çıkmak için q, sonraki model için m tuşuna bas.")

        last_submit_time = 0.0
        last_fps_sample_time = time.monotonic()
        frames_since_sample = 0
        smoothed_fps = 0.0

        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Kameradan görüntü alınamadı.")
                    break

                frames_since_sample += 1
                fps_now = time.monotonic()
                elapsed = fps_now - last_fps_sample_time
                if elapsed >= 0.5:
                    current_fps = frames_since_sample / elapsed
                    if smoothed_fps == 0.0:
                        smoothed_fps = current_fps
                    else:
                        smoothed_fps = (smoothed_fps * 0.7) + (current_fps * 0.3)
                    last_fps_sample_time = fps_now
                    frames_since_sample = 0

                now = time.monotonic()
                if worker is not None and now - last_submit_time >= CALL_INTERVAL_SECONDS:
                    worker.submit_frame(frame)
                    last_submit_time = now

                state = worker.snapshot() if worker is not None else InferenceState()
                display_frame = draw_overlay(
                    frame.copy(),
                    build_overlay_lines(active_profile, state, smoothed_fps),
                )
                cv2.imshow("Gemma Camera Prototype", display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

                if key == ord("m") and worker is not None:
                    try:
                        active_index, server_process, server_started_by_app, worker = switch_profile(
                            profiles,
                            active_index,
                            server_process,
                            server_started_by_app,
                            worker,
                        )
                        active_profile = profiles[active_index]
                        last_submit_time = 0.0
                        print(f"Aktif model: {active_profile.name}")
                    except Exception as exc:
                        print(f"Model degisimi hatasi: {exc}")

        finally:
            camera.release()
            cv2.destroyAllWindows()
            print("Kamera kapatildi.")

    finally:
        if server_started_by_app:
            terminate_process(server_process)
        if worker is not None:
            worker.stop()


if __name__ == "__main__":
    main()
