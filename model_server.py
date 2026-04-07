from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import requests

from app_types import ModelProfile
from config import LOG_PATH, SERVER_START_TIMEOUT_SECONDS


def build_server_command(profile: ModelProfile, runtime_path: str) -> list[str]:
    command = [runtime_path, "-m", profile.expanded_model_path]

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


def start_server(profile: ModelProfile, runtime_path: str) -> subprocess.Popen:
    verify_profile_files(profile)
    command = build_server_command(profile, runtime_path)
    log_file = open(LOG_PATH, "a", encoding="utf-8")

    print("\nModel sunucusu başlatılıyor:")
    print(" ".join(command))

    return subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=dict(os.environ),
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


def ensure_server(profile: ModelProfile, runtime_path: str) -> tuple[Optional[subprocess.Popen], bool]:
    if server_matches_profile(profile):
        return None, False

    if is_server_ready(profile):
        raise RuntimeError(
            f"{profile.base_url} adresinde başka bir model sunucusu açık görünüyor. "
            "Portu boşalt veya farklı host/port kullan."
        )

    process = start_server(profile, runtime_path)
    wait_for_server(profile, process)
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
