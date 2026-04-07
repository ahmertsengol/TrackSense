from __future__ import annotations

import os
import platform
import shutil
import threading
from pathlib import Path
from typing import Iterable, Optional
import tkinter as tk
from tkinter import filedialog

import requests

from app_types import AppSettings, DiscoveredModel, RuntimeStatus
from config import (
    BASE_DIR,
    DEFAULT_MANAGED_MODEL_FILE,
    DEFAULT_MANAGED_MODEL_ID,
    DEFAULT_MANAGED_MODEL_REPO,
    DEFAULT_MANAGED_MMPROJ_FILE,
    MANAGED_MODEL_DIR,
    ensure_runtime_dirs,
    load_legacy_profiles,
    load_settings,
    save_settings,
)


class ManagedModelDownload:
    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self.done = False
        self.success = False
        self.message = "Hazirlaniyor..."
        self.error: Optional[str] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            ensure_managed_default_model(self)
            self.success = True
            self.message = "Varsayilan model indirildi."
        except Exception as exc:
            self.error = str(exc)
            self.message = f"Indirme hatasi: {exc}"
        finally:
            self.done = True


def managed_file_url(filename: str) -> str:
    return f"https://huggingface.co/{DEFAULT_MANAGED_MODEL_REPO}/resolve/main/{filename}"


def _download_file(url: str, destination: Path, task: Optional[ManagedModelDownload] = None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".tmp")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", "0"))
        written = 0
        with open(temp_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if task is not None and total > 0:
                    percent = int((written / total) * 100)
                    task.message = f"Model indiriliyor... %{percent}"
    temp_path.replace(destination)


def ensure_managed_default_model(task: Optional[ManagedModelDownload] = None) -> DiscoveredModel:
    ensure_runtime_dirs()
    model_path = MANAGED_MODEL_DIR / DEFAULT_MANAGED_MODEL_FILE
    mmproj_path = MANAGED_MODEL_DIR / DEFAULT_MANAGED_MMPROJ_FILE
    if task is not None:
        task.message = "Varsayilan model kontrol ediliyor..."

    if not model_path.exists():
        _download_file(managed_file_url(DEFAULT_MANAGED_MODEL_FILE), model_path, task)
    if not mmproj_path.exists():
        _download_file(managed_file_url(DEFAULT_MANAGED_MMPROJ_FILE), mmproj_path, task)

    return DiscoveredModel(
        id=DEFAULT_MANAGED_MODEL_ID,
        label="Gemma 4 E2B Q4",
        model_path=str(model_path),
        mmproj_path=str(mmproj_path),
        source="managed-default",
        managed=True,
        directory=str(MANAGED_MODEL_DIR),
    )


def _runtime_hint() -> str:
    system = platform.system()
    if system == "Darwin":
        return "llama-server bulunamadi. Homebrew ile llama.cpp/ggml paketini kur veya binary yolunu ayarlardan sec."
    if system == "Windows":
        return "llama-server bulunamadi. winget veya manuel binary ile kurup ayarlardan yolu sec."
    return "llama-server bulunamadi. Paket yoneticinle kur veya binary yolunu ayarlardan sec."


def detect_runtime(settings: AppSettings) -> RuntimeStatus:
    candidates: list[tuple[str, str]] = []
    if settings.preferred_runtime_path:
        candidates.append((settings.preferred_runtime_path, "settings"))

    path_runtime = shutil.which("llama-server")
    if path_runtime:
        candidates.append((path_runtime, "path"))

    for candidate, source in candidates:
        path = Path(candidate).expanduser()
        if path.exists() and os.access(path, os.X_OK):
            return RuntimeStatus(
                available=True,
                path=str(path),
                source=source,
                message=f"Runtime hazir: {path}",
                install_hint="",
            )

    return RuntimeStatus(
        available=False,
        path=None,
        source="missing",
        message="llama-server bulunamadi.",
        install_hint=_runtime_hint(),
    )


def _normalize_dir(path: Path) -> Path:
    return path.expanduser().resolve()


def _iter_dirs_with_gguf(root: Path, max_depth: int = 4) -> Iterable[Path]:
    root = _normalize_dir(root)
    if not root.exists():
        return []

    result: list[Path] = []
    stack = [(root, 0)]
    seen: set[Path] = set()
    while stack:
        current, depth = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            children = list(current.iterdir())
        except OSError:
            continue

        if any(child.suffix.lower() == ".gguf" for child in children if child.is_file()):
            result.append(current)

        if depth >= max_depth:
            continue

        for child in children:
            if child.is_dir() and not child.name.startswith("."):
                stack.append((child, depth + 1))
    return result


def validate_model_dir(path: str | Path) -> list[DiscoveredModel]:
    directory = _normalize_dir(Path(path))
    if not directory.exists() or not directory.is_dir():
        return []

    files = list(directory.glob("*.gguf"))
    mmprojs = [item for item in files if item.name.startswith("mmproj")]
    text_models = [item for item in files if item not in mmprojs]
    if not mmprojs or not text_models:
        return []

    mmproj = sorted(mmprojs)[0]
    discovered: list[DiscoveredModel] = []
    for model_path in sorted(text_models):
        model_id = f"{directory.name}:{model_path.stem}"
        discovered.append(
            DiscoveredModel(
                id=model_id,
                label=model_path.stem.replace("_", " "),
                model_path=str(model_path),
                mmproj_path=str(mmproj),
                source="directory-scan",
                managed=False,
                directory=str(directory),
            )
        )
    return discovered


def _legacy_model_candidates() -> list[DiscoveredModel]:
    discovered: list[DiscoveredModel] = []
    for profile in load_legacy_profiles():
        model_path = Path(profile.expanded_model_path)
        mmproj_path = Path(profile.expanded_mmproj_path or "")
        if model_path.exists() and mmproj_path.exists():
            discovered.append(
                DiscoveredModel(
                    id=f"legacy:{profile.name}",
                    label=profile.name,
                    model_path=str(model_path),
                    mmproj_path=str(mmproj_path),
                    source="legacy-config",
                    managed=False,
                    directory=str(model_path.parent),
                )
            )
    return discovered


def _lmstudio_root() -> Optional[Path]:
    root = Path.home() / ".lmstudio" / "models"
    return root if root.exists() else None


def _candidate_roots(settings: AppSettings) -> list[Path]:
    roots: list[Path] = []
    if settings.active_model_dir:
        roots.append(Path(settings.active_model_dir))
    roots.extend(Path(path) for path in settings.managed_models.values())
    roots.extend(Path(path) for path in settings.known_model_dirs)
    roots.append(MANAGED_MODEL_DIR)
    roots.append(BASE_DIR)
    lmstudio = _lmstudio_root()
    if lmstudio is not None:
        roots.append(lmstudio)
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root.expanduser())
        if key in seen:
            continue
        seen.add(key)
        unique.append(root)
    return unique


def scan_for_models(settings: AppSettings) -> list[DiscoveredModel]:
    ensure_runtime_dirs()
    discovered: dict[str, DiscoveredModel] = {}

    for item in _legacy_model_candidates():
        discovered[item.id] = item

    for root in _candidate_roots(settings):
        for directory in _iter_dirs_with_gguf(root):
            for model in validate_model_dir(directory):
                model_source = "managed-cache" if str(MANAGED_MODEL_DIR) in str(directory) else model.source
                discovered[model.id] = DiscoveredModel(
                    id=model.id,
                    label=model.label,
                    model_path=model.model_path,
                    mmproj_path=model.mmproj_path,
                    source=model_source,
                    managed=model.managed or (Path(model.directory) == MANAGED_MODEL_DIR),
                    directory=model.directory,
                )

    if MANAGED_MODEL_DIR.exists():
        for model in validate_model_dir(MANAGED_MODEL_DIR):
            discovered[model.id] = DiscoveredModel(
                id=DEFAULT_MANAGED_MODEL_ID,
                label="Gemma 4 E2B Q4",
                model_path=model.model_path,
                mmproj_path=model.mmproj_path,
                source="managed-default",
                managed=True,
                directory=model.directory,
            )

    result = sorted(
        discovered.values(),
        key=lambda item: (0 if item.managed else 1, item.label.lower()),
    )
    return result


def choose_active_model(
    settings: AppSettings,
    discovered_models: list[DiscoveredModel],
) -> Optional[DiscoveredModel]:
    if not discovered_models:
        return None

    if settings.active_model_id:
        for model in discovered_models:
            if model.id == settings.active_model_id:
                return model

    if settings.active_model_dir:
        for model in discovered_models:
            if model.directory == settings.active_model_dir:
                return model

    for preferred_source in ["legacy-config", "managed-default", "managed-cache"]:
        for model in discovered_models:
            if model.source == preferred_source:
                return model

    return discovered_models[0]


def remember_model_choice(settings: AppSettings, model: DiscoveredModel) -> None:
    settings.active_model_id = model.id
    settings.active_model_dir = model.directory
    if model.directory not in settings.known_model_dirs:
        settings.known_model_dirs.insert(0, model.directory)
    if model.managed:
        settings.managed_models[model.id] = model.directory
    settings.onboarding_completed = True
    save_settings(settings)


def remember_model_directory(settings: AppSettings, directory: str) -> None:
    if directory not in settings.known_model_dirs:
        settings.known_model_dirs.insert(0, directory)
        save_settings(settings)


def clear_known_model_dirs(settings: AppSettings) -> None:
    settings.known_model_dirs = []
    save_settings(settings)


def reset_settings() -> AppSettings:
    settings = load_settings()
    settings.active_model_id = None
    settings.active_model_dir = None
    settings.known_model_dirs = []
    settings.preferred_runtime_path = None
    settings.onboarding_completed = False
    save_settings(settings)
    return settings


def _tk_root() -> tk.Tk:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    return root


def pick_model_directory() -> Optional[str]:
    root = _tk_root()
    try:
        selected = filedialog.askdirectory(title="Model klasoru sec")
    finally:
        root.destroy()
    return selected or None


def pick_runtime_executable() -> Optional[str]:
    root = _tk_root()
    try:
        selected = filedialog.askopenfilename(title="llama-server dosyasini sec")
    finally:
        root.destroy()
    return selected or None
