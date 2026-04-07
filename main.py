from __future__ import annotations

import time
from typing import Optional

import cv2

from app_types import AppSettings, DiscoveredModel, OnboardingAction, RuntimeStatus, StartupState
from bootstrap import (
    ManagedModelDownload,
    choose_active_model,
    clear_known_model_dirs,
    detect_runtime,
    load_settings,
    pick_model_directory,
    pick_runtime_executable,
    remember_model_choice,
    remember_model_directory,
    reset_settings,
    save_settings,
    scan_for_models,
)
from config import CAMERA_BUFFER_SIZE, CAMERA_DEVICE_INDEX, CAMERA_HEIGHT, CAMERA_WIDTH
from ui import render_live_frame, render_startup_screen
from vision import VisionPipeline
from vlm import VLMCoordinator

WINDOW_NAME = "Gemma Camera Prototype"


def open_camera() -> cv2.VideoCapture:
    camera = cv2.VideoCapture(CAMERA_DEVICE_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, CAMERA_BUFFER_SIZE)
    if not camera.isOpened():
        raise RuntimeError("Kamera acilamadi. macOS/Windows/Linux kamera izinlerini kontrol et.")
    return camera


class App:
    def __init__(self) -> None:
        self.settings: AppSettings = load_settings()
        self.runtime_status: RuntimeStatus = detect_runtime(self.settings)
        self.discovered_models: list[DiscoveredModel] = []
        self.active_model: Optional[DiscoveredModel] = None
        self.selected_index = 0
        self.state: StartupState = "boot_scanning"
        self.message = "Ortam taraniyor..."
        self.footer = ""
        self.local_only_session = False
        self.download_task: Optional[ManagedModelDownload] = None
        self.camera: Optional[cv2.VideoCapture] = None
        self.vision: Optional[VisionPipeline] = None
        self.vlm: Optional[VLMCoordinator] = None
        self.settings_open = False
        self.running = True
        self.last_render_sample = time.monotonic()
        self.frames_since_sample = 0
        self.smoothed_render_fps = 0.0
        self.refresh_environment()

    def refresh_environment(self) -> None:
        self.runtime_status = detect_runtime(self.settings)
        self.discovered_models = scan_for_models(self.settings)
        self.active_model = choose_active_model(self.settings, self.discovered_models)
        if self.active_model is not None:
            for index, model in enumerate(self.discovered_models):
                if model.id == self.active_model.id:
                    self.selected_index = index
                    break
        else:
            self.selected_index = 0

        if self.local_only_session:
            self.state = "local_only"
            self.message = "Yerel mod acik. Ayarlardan model/runtime ekleyebilirsin."
        elif self.active_model is None:
            self.state = "setup_model_required"
            self.message = "Kullanilabilir bir model bulunamadi. Varsayilan modeli indirebilir veya baska bir klasor secebilirsin."
        elif not self.runtime_status.available:
            self.state = "setup_runtime_required"
            self.message = "Model bulundu ama llama-server runtime eksik."
        else:
            self.state = "ready"
            self.message = "Sistem hazir."

        if self.vision is not None:
            self.vision.set_app_mode(self.state, self.message)
            self.vision.set_runtime_status_message(self.runtime_status.message)
            self.vision.set_active_model_source(self.active_model.source if self.active_model else "")

    def ensure_live_components(self) -> None:
        if self.camera is None:
            self.camera = open_camera()
        if self.vision is None:
            self.vision = VisionPipeline()
            self.vision.start()
        if self.vlm is None:
            self.vlm = VLMCoordinator(self.vision)
            self.vlm.start()
        self.configure_vlm()

    def configure_vlm(self) -> None:
        if self.vision is None or self.vlm is None:
            return
        self.vision.set_app_mode(self.state, self.message)
        self.vision.set_runtime_status_message(self.runtime_status.message)
        self.vision.set_active_model_source(self.active_model.source if self.active_model else "")
        self.vlm.configure(self.runtime_status, self.active_model, self.local_only_session)

    def enter_local_only(self) -> None:
        self.local_only_session = True
        self.state = "local_only"
        self.message = "Yerel takip modu."
        self.ensure_live_components()
        self.configure_vlm()

    def activate_model(self, model: DiscoveredModel) -> None:
        remember_model_choice(self.settings, model)
        self.active_model = model
        self.local_only_session = False
        self.refresh_environment()
        if self.state in {"ready", "local_only"}:
            self.ensure_live_components()
            self.configure_vlm()

    def cycle_model(self) -> None:
        if not self.discovered_models:
            return
        if self.active_model is None:
            next_index = 0
        else:
            current_index = next(
                (index for index, model in enumerate(self.discovered_models) if model.id == self.active_model.id),
                -1,
            )
            next_index = (current_index + 1) % len(self.discovered_models)
        self.activate_model(self.discovered_models[next_index])

    def start_default_model_download(self) -> None:
        self.download_task = ManagedModelDownload()
        self.download_task.start()
        self.state = "downloading_model"
        self.message = "Varsayilan model indiriliyor..."

    def handle_download_state(self) -> None:
        if self.download_task is None:
            return
        self.message = self.download_task.message
        if not self.download_task.done:
            return
        task = self.download_task
        self.download_task = None
        if task.success:
            self.refresh_environment()
            if self.discovered_models:
                managed = next(
                    (model for model in self.discovered_models if model.managed),
                    self.discovered_models[0],
                )
                self.activate_model(managed)
                self.refresh_environment()
        else:
            self.state = "setup_model_required"
            self.message = task.message

    def startup_actions(self) -> list[OnboardingAction]:
        if self.state in {"setup_model_required", "downloading_model"}:
            return [
                OnboardingAction("1", "Varsayilan modeli indir", "Gemma modelini kullanici cache dizinine kur."),
                OnboardingAction("2", "Simdilik yerel mod", "VLM olmadan sadece takip moduna gec."),
                OnboardingAction("3", "Secili modeli kullan", "Listeden secili modeli aktif et.", enabled=bool(self.discovered_models)),
                OnboardingAction("4", "Klasor sec", "Baska bir model klasoru sec ve tara."),
                OnboardingAction("R", "Yeniden tara", "Model ve runtime durumunu tekrar kontrol et."),
            ]
        return [
            OnboardingAction("1", "Runtime dosyasi sec", "llama-server binary yolunu sec."),
            OnboardingAction("2", "Yeniden tara", "Runtime durumunu tekrar kontrol et."),
            OnboardingAction("3", "Simdilik yerel mod", "VLM olmadan sadece takip moduna gec."),
        ]

    def settings_actions(self) -> list[OnboardingAction]:
        return [
            OnboardingAction("1", "Secili modeli kullan", "Listede secili modeli aktif et.", enabled=bool(self.discovered_models)),
            OnboardingAction("2", "Klasor sec", "Yeni model klasoru ekle."),
            OnboardingAction("3", "Varsayilan modeli indir", "Yonettigimiz default modeli indir veya aktif et."),
            OnboardingAction("4", "Runtime sec", "llama-server yolunu sec."),
            OnboardingAction("5", "Kayitli dizinleri temizle", "Hatirlanan model klasorlerini temizle."),
            OnboardingAction("6", "Ayarlari sifirla", "Aktif model ve runtime secimini sifirla."),
        ]

    def _pick_model_dir(self) -> None:
        selected_dir = pick_model_directory()
        if not selected_dir:
            return
        remember_model_directory(self.settings, selected_dir)
        self.refresh_environment()
        for index, model in enumerate(self.discovered_models):
            if model.directory == selected_dir:
                self.selected_index = index
                self.message = f"Model klasoru eklendi: {selected_dir}"
                break

    def _pick_runtime(self) -> None:
        selected = pick_runtime_executable()
        if not selected:
            return
        self.settings.preferred_runtime_path = selected
        save_settings(self.settings)
        if self.active_model is not None:
            self.local_only_session = False
        self.refresh_environment()

    def _startup_key(self, key: int) -> None:
        if key in (ord("q"), 27):
            self.running = False
            return

        if key in (82, 2490368, ord("k"), ord("K")):  # up
            if self.discovered_models:
                self.selected_index = (self.selected_index - 1) % len(self.discovered_models)
            return
        if key in (84, 2621440, ord("j"), ord("J")):  # down
            if self.discovered_models:
                self.selected_index = (self.selected_index + 1) % len(self.discovered_models)
            return

        if self.state in {"setup_model_required", "downloading_model"}:
            if key == ord("1") and self.state != "downloading_model":
                self.start_default_model_download()
            elif key == ord("2") and self.state != "downloading_model":
                self.enter_local_only()
            elif key == ord("3") and self.discovered_models and self.state != "downloading_model":
                self.activate_model(self.discovered_models[self.selected_index])
            elif key == ord("4") and self.state != "downloading_model":
                self._pick_model_dir()
            elif key in (ord("r"), ord("R")) and self.state != "downloading_model":
                self.refresh_environment()
            return

        if self.state == "setup_runtime_required":
            if key == ord("1"):
                self._pick_runtime()
            elif key == ord("2"):
                self.refresh_environment()
            elif key == ord("3"):
                self.enter_local_only()

    def _settings_key(self, key: int) -> None:
        if key in (ord("s"), 27):
            self.settings_open = False
            self.state = "local_only" if self.local_only_session else "ready"
            if self.vision is not None:
                self.vision.set_app_mode(self.state, self.message)
            return

        if key in (82, 2490368, ord("k"), ord("K")) and self.discovered_models:
            self.selected_index = (self.selected_index - 1) % len(self.discovered_models)
            return
        if key in (84, 2621440, ord("j"), ord("J")) and self.discovered_models:
            self.selected_index = (self.selected_index + 1) % len(self.discovered_models)
            return

        if key == ord("1") and self.discovered_models:
            self.activate_model(self.discovered_models[self.selected_index])
            self.settings_open = False
        elif key == ord("2"):
            self._pick_model_dir()
        elif key == ord("3"):
            self.settings_open = False
            self.start_default_model_download()
        elif key == ord("4"):
            self._pick_runtime()
        elif key == ord("5"):
            clear_known_model_dirs(self.settings)
            self.refresh_environment()
        elif key == ord("6"):
            self.settings = reset_settings()
            self.local_only_session = False
            self.refresh_environment()

    def render_startup(self) -> None:
        self.handle_download_state()
        frame = render_startup_screen(
            CAMERA_WIDTH,
            CAMERA_HEIGHT,
            "Gemma Camera Prototype",
            self.message,
            self.startup_actions(),
            self.discovered_models,
            self.selected_index,
            self.runtime_status,
            footer="Yukari/asagi veya j/k ile model sec. q ile cik.",
        )
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(30) & 0xFF
        if key != 255:
            self._startup_key(key)

    def render_live(self) -> None:
        self.handle_download_state()
        self.ensure_live_components()
        if self.camera is None or self.vision is None:
            return

        ok, frame = self.camera.read()
        if not ok:
            self.message = "Kameradan goruntu alinamadi."
            frame = render_startup_screen(
                CAMERA_WIDTH,
                CAMERA_HEIGHT,
                "Kamera hatasi",
                self.message,
                [OnboardingAction("Q", "Cikis", "Uygulamayi kapat.")],
                self.discovered_models,
                self.selected_index,
                self.runtime_status,
            )
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                self.running = False
            return

        self.frames_since_sample += 1
        now = time.monotonic()
        elapsed = now - self.last_render_sample
        if elapsed >= 0.5:
            current = self.frames_since_sample / elapsed
            self.smoothed_render_fps = current if self.smoothed_render_fps == 0.0 else (self.smoothed_render_fps * 0.7) + (current * 0.3)
            self.frames_since_sample = 0
            self.last_render_sample = now

        self.vision.submit_frame(frame)
        self.vision.set_render_fps(self.smoothed_render_fps)
        self.vision.set_app_mode("settings_open" if self.settings_open else self.state, self.message)
        scene_state = self.vision.snapshot()

        overlay_title = None
        overlay_message = ""
        overlay_actions = None
        if self.settings_open or self.state == "downloading_model":
            overlay_title = "Ayarlar" if self.settings_open else "Model indiriliyor"
            overlay_message = self.message if self.state == "downloading_model" else "Model, runtime ve klasor secimlerini buradan yonet."
            overlay_actions = self.settings_actions() if self.settings_open else self.startup_actions()

        output = render_live_frame(
            frame,
            scene_state,
            self.runtime_status,
            overlay_title=overlay_title,
            overlay_message=overlay_message,
            actions=overlay_actions,
            discovered_models=self.discovered_models,
            selected_index=self.selected_index,
        )
        cv2.imshow(WINDOW_NAME, output)
        key = cv2.waitKey(1) & 0xFF
        if key == 255:
            return
        if self.settings_open or self.state == "downloading_model":
            self._settings_key(key)
            return
        if key == ord("q"):
            self.running = False
        elif key == ord("d"):
            self.vision.toggle_debug()
        elif key == ord("s"):
            self.settings_open = True
            self.state = "settings_open"
        elif key == ord("m"):
            self.cycle_model()

    def run(self) -> None:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, CAMERA_WIDTH, CAMERA_HEIGHT)
        while self.running:
            if self.state in {"ready", "local_only", "settings_open", "downloading_model"} and (
                self.local_only_session or (self.active_model is not None and self.runtime_status.available) or self.camera is not None
            ):
                self.render_live()
            else:
                self.render_startup()

        self.close()

    def close(self) -> None:
        if self.vlm is not None:
            self.vlm.stop()
        if self.vision is not None:
            self.vision.stop()
        if self.camera is not None:
            self.camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    app = App()
    app.run()


if __name__ == "__main__":
    main()
