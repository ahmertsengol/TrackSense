from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

BBox = tuple[float, float, float, float]
StartupState = Literal[
    "boot_scanning",
    "setup_model_required",
    "setup_runtime_required",
    "ready",
    "local_only",
    "settings_open",
    "downloading_model",
]


@dataclass
class ModelProfile:
    name: str
    model_path: str
    mmproj_path: Optional[str] = None
    host: str = "127.0.0.1"
    port: int = 8080
    reasoning: Optional[str] = "off"
    extra_args: list[str] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def api_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    @property
    def expanded_model_path(self) -> str:
        return str(Path(self.model_path).expanduser())

    @property
    def expanded_mmproj_path(self) -> Optional[str]:
        if not self.mmproj_path:
            return None
        return str(Path(self.mmproj_path).expanduser())

    @property
    def expected_model_hint(self) -> str:
        return Path(self.expanded_model_path).name


@dataclass
class RuntimeStatus:
    available: bool
    path: Optional[str]
    source: str
    message: str
    install_hint: str


@dataclass
class DiscoveredModel:
    id: str
    label: str
    model_path: str
    mmproj_path: str
    source: str
    managed: bool
    directory: str


@dataclass
class AppSettings:
    active_model_id: Optional[str] = None
    active_model_dir: Optional[str] = None
    known_model_dirs: list[str] = field(default_factory=list)
    managed_models: dict[str, str] = field(default_factory=dict)
    preferred_runtime_path: Optional[str] = None
    onboarding_completed: bool = False


@dataclass
class OnboardingAction:
    key: str
    title: str
    description: str
    enabled: bool = True


@dataclass
class Detection:
    bbox: BBox
    confidence: float
    class_id: int
    class_name: str
    fallback_label: str
    source: str
    hand_score: float
    center_score: float
    area_score: float
    priority_score: float


@dataclass
class TrackState:
    track_id: int
    bbox: BBox
    velocity: tuple[float, float]
    age: int
    hits: int
    miss_count: int
    status: str
    confidence: float
    class_name: str
    fallback_label: str
    label_text: str
    label_status: str
    source: str
    priority_score: float
    draw_alpha: float
    subtitle_candidate: str
    last_crop_signature: Optional[tuple[int, ...]] = None


@dataclass
class SceneState:
    active_tracks: list[TrackState] = field(default_factory=list)
    selected_tracks: list[TrackState] = field(default_factory=list)
    subtitle_text: str = "Hazir."
    subtitle_status: str = "hazir"
    subtitle_latency_ms: Optional[int] = None
    detector_latency_ms: Optional[int] = None
    tracker_fps: float = 0.0
    render_fps: float = 0.0
    label_latency_ms: Optional[int] = None
    vlm_status: str = "hazirlaniyor"
    active_model_name: str = ""
    active_model_source: str = ""
    frame_width: int = 0
    frame_height: int = 0
    debug_visible: bool = False
    app_mode: StartupState = "boot_scanning"
    startup_message: str = ""
    runtime_status_message: str = ""


@dataclass(frozen=True)
class UiTheme:
    accent: tuple[int, int, int] = (94, 214, 255)
    accent_soft: tuple[int, int, int] = (125, 231, 255)
    warning: tuple[int, int, int] = (255, 190, 92)
    error: tuple[int, int, int] = (255, 122, 122)
    text: tuple[int, int, int] = (245, 247, 250)
    text_muted: tuple[int, int, int] = (191, 200, 212)
    glass_dark: tuple[int, int, int] = (19, 25, 35)
    glass_mid: tuple[int, int, int] = (28, 34, 46)
    subtitle_dark: tuple[int, int, int] = (10, 14, 20)
    shadow: tuple[int, int, int] = (0, 0, 0)
    border: tuple[int, int, int] = (120, 180, 215)
