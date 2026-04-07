from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from app_types import AppSettings, DiscoveredModel, RuntimeStatus, SceneState
from bootstrap import choose_active_model, validate_model_dir
from main import App
from ui import render_live_frame, render_startup_screen
from vision import VisionPipeline
from vlm import _clean_short_label, _clean_subtitle


class BootstrapTests(unittest.TestCase):
    def test_validate_model_dir_requires_model_and_mmproj(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "foo.gguf").write_bytes(b"model")
            self.assertEqual(validate_model_dir(root), [])

            (root / "mmproj-foo.gguf").write_bytes(b"mmproj")
            discovered = validate_model_dir(root)
            self.assertEqual(len(discovered), 1)
            self.assertTrue(discovered[0].model_path.endswith("foo.gguf"))
            self.assertTrue(discovered[0].mmproj_path.endswith("mmproj-foo.gguf"))

    def test_choose_active_model_prefers_legacy(self) -> None:
        models = [
            DiscoveredModel("plain", "plain", "/a.gguf", "/m.gguf", "directory-scan", False, "/tmp/a"),
            DiscoveredModel("legacy:model", "legacy", "/b.gguf", "/m.gguf", "legacy-config", False, "/tmp/b"),
        ]
        active = choose_active_model(AppSettings(), models)
        self.assertIsNotNone(active)
        self.assertEqual(active.id, "legacy:model")


class AppStateTests(unittest.TestCase):
    def test_app_enters_ready_when_model_and_runtime_exist(self) -> None:
        fake_model = DiscoveredModel(
            id="legacy:gemma",
            label="gemma",
            model_path="/tmp/model.gguf",
            mmproj_path="/tmp/mmproj.gguf",
            source="legacy-config",
            managed=False,
            directory="/tmp",
        )
        fake_runtime = RuntimeStatus(True, "/usr/bin/llama-server", "path", "ok", "")
        with mock.patch("main.load_settings", return_value=AppSettings()), \
             mock.patch("main.scan_for_models", return_value=[fake_model]), \
             mock.patch("main.detect_runtime", return_value=fake_runtime):
            app = App()
            try:
                self.assertEqual(app.state, "ready")
                self.assertEqual(app.active_model.id, fake_model.id)
            finally:
                app.close()

    def test_app_requests_model_when_none_found(self) -> None:
        fake_runtime = RuntimeStatus(True, "/usr/bin/llama-server", "path", "ok", "")
        with mock.patch("main.load_settings", return_value=AppSettings()), \
             mock.patch("main.scan_for_models", return_value=[]), \
             mock.patch("main.detect_runtime", return_value=fake_runtime):
            app = App()
            try:
                self.assertEqual(app.state, "setup_model_required")
            finally:
                app.close()


class UiTests(unittest.TestCase):
    def test_render_startup_screen_shape(self) -> None:
        frame = render_startup_screen(
            1280,
            720,
            "Baslik",
            "Mesaj",
            [],
            [],
            0,
            None,
            "",
        )
        self.assertEqual(frame.shape, (720, 1280, 3))

    def test_render_live_frame_shape(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        out = render_live_frame(frame, SceneState(subtitle_text="Deneme"), None)
        self.assertEqual(out.shape, (720, 1280, 3))


class VisionFallbackTests(unittest.TestCase):
    def test_vision_pipeline_survives_hand_analyzer_failure(self) -> None:
        with mock.patch("vision.YoloOnnxDetector"), mock.patch("vision.HandAnalyzer", side_effect=RuntimeError("mp fail")):
            pipeline = VisionPipeline()
            try:
                self.assertIsNone(pipeline.hand_analyzer)
                self.assertIn("mp fail", pipeline.hand_error or "")
            finally:
                pipeline.stop()


class VlmTextCleanupTests(unittest.TestCase):
    def test_clean_short_label_limits_to_two_words(self) -> None:
        self.assertEqual(_clean_short_label('  "Mavi kalem, masa ustu!"  ', "kalem"), "Mavi kalem")

    def test_clean_subtitle_adds_sentence_punctuation(self) -> None:
        self.assertEqual(_clean_subtitle("Kameraya iki kalem gosteriliyor"), "Kameraya iki kalem gosteriliyor.")


if __name__ == "__main__":
    unittest.main()
