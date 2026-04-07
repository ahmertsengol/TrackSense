from __future__ import annotations

from functools import lru_cache
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app_types import DiscoveredModel, OnboardingAction, RuntimeStatus, SceneState, UiTheme

THEME = UiTheme()


@lru_cache(maxsize=12)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_paths = [
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for path in font_paths:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _to_rgba(frame: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).convert("RGBA")


def _from_rgba(image: Image.Image) -> np.ndarray:
    rgb = image.convert("RGB")
    return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def _rounded(draw: ImageDraw.ImageDraw, rect, fill, outline=None, width=1, radius=24):
    draw.rounded_rectangle(rect, radius=radius, fill=fill, outline=outline, width=width)


def _shadow(draw: ImageDraw.ImageDraw, rect, radius=24, offset=(0, 8), alpha=80):
    x1, y1, x2, y2 = rect
    ox, oy = offset
    draw.rounded_rectangle((x1 + ox, y1 + oy, x2 + ox, y2 + oy), radius=radius, fill=(0, 0, 0, alpha))


@lru_cache(maxsize=6)
def _gradient_background(width: int, height: int) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        ratio = y / max(1, height - 1)
        image[y, :, 0] = int(12 + (40 * ratio))
        image[y, :, 1] = int(18 + (30 * ratio))
        image[y, :, 2] = int(28 + (24 * ratio))
    cv2.circle(image, (int(width * 0.78), int(height * 0.24)), int(min(width, height) * 0.24), (85, 40, 18), -1)
    cv2.circle(image, (int(width * 0.24), int(height * 0.72)), int(min(width, height) * 0.28), (24, 46, 60), -1)
    image = cv2.GaussianBlur(image, (0, 0), 45)
    return image


def render_startup_screen(
    width: int,
    height: int,
    title: str,
    message: str,
    actions: list[OnboardingAction],
    discovered_models: list[DiscoveredModel],
    selected_index: int,
    runtime_status: Optional[RuntimeStatus] = None,
    footer: str = "",
) -> np.ndarray:
    base = _to_rgba(_gradient_background(width, height).copy())
    return _from_rgba(
        _apply_modal_panel(
            base,
            title,
            message,
            actions,
            discovered_models,
            selected_index,
            runtime_status,
            footer,
            dim_alpha=0,
        )
    )


def _apply_modal_panel(
    image: Image.Image,
    title: str,
    message: str,
    actions: list[OnboardingAction],
    discovered_models: list[DiscoveredModel],
    selected_index: int,
    runtime_status: Optional[RuntimeStatus],
    footer: str,
    dim_alpha: int,
) -> Image.Image:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = image.size

    if dim_alpha > 0:
        draw.rectangle((0, 0, width, height), fill=(0, 0, 0, dim_alpha))

    card_w = int(width * 0.76)
    card_h = int(height * 0.72)
    card_x = (width - card_w) // 2
    card_y = (height - card_h) // 2
    rect = (card_x, card_y, card_x + card_w, card_y + card_h)
    _shadow(draw, rect, radius=36, alpha=120)
    _rounded(draw, rect, fill=(18, 24, 34, 222), outline=(120, 180, 215, 120), width=2, radius=36)

    draw.text((card_x + 34, card_y + 28), title, font=_font(34), fill=THEME.text)
    draw.text((card_x + 34, card_y + 78), message, font=_font(20), fill=THEME.text_muted)

    action_y = card_y + 132
    for action in actions:
        fill = (41, 67, 88, 210) if action.enabled else (42, 45, 52, 180)
        outline = (94, 214, 255, 120) if action.enabled else (80, 84, 92, 80)
        rect = (card_x + 34, action_y, card_x + 34 + 285, action_y + 62)
        _rounded(draw, rect, fill=fill, outline=outline, width=2, radius=18)
        draw.text((rect[0] + 18, rect[1] + 10), f"[{action.key}] {action.title}", font=_font(21), fill=THEME.text)
        draw.text((rect[0] + 18, rect[1] + 34), action.description, font=_font(15), fill=THEME.text_muted)
        action_y += 76

    list_x = card_x + 350
    list_y = card_y + 132
    list_w = card_w - 384
    list_h = card_h - 230
    _rounded(draw, (list_x, list_y, list_x + list_w, list_y + list_h), fill=(13, 18, 26, 196), outline=(94, 214, 255, 60), width=1, radius=24)
    draw.text((list_x + 22, list_y + 18), "Bulunan modeller", font=_font(23), fill=THEME.text)

    row_y = list_y + 60
    visible_count = 7
    start_index = 0
    if discovered_models and selected_index >= visible_count:
        start_index = max(0, min(selected_index - (visible_count // 2), len(discovered_models) - visible_count))
    visible_models = discovered_models[start_index : start_index + visible_count]
    for index, model in enumerate(visible_models, start=start_index):
        is_selected = index == selected_index
        row_rect = (list_x + 18, row_y, list_x + list_w - 18, row_y + 58)
        fill = (54, 90, 110, 190) if is_selected else (24, 28, 36, 150)
        _rounded(draw, row_rect, fill=fill, outline=(94, 214, 255, 70), width=1, radius=16)
        draw.text((row_rect[0] + 14, row_rect[1] + 10), model.label[:40], font=_font(19), fill=THEME.text)
        meta = f"{model.source} | {model.directory}"
        draw.text((row_rect[0] + 14, row_rect[1] + 32), meta[:62], font=_font(13), fill=THEME.text_muted)
        row_y += 66

    if discovered_models:
        list_footer = f"{selected_index + 1}/{len(discovered_models)} model"
        draw.text((list_x + 22, list_y + list_h - 28), list_footer, font=_font(13), fill=THEME.text_muted)

    if runtime_status is not None:
        draw.text((card_x + 34, card_y + card_h - 76), runtime_status.message, font=_font(17), fill=THEME.warning if not runtime_status.available else THEME.accent_soft)
        if runtime_status.install_hint:
            draw.text((card_x + 34, card_y + card_h - 48), runtime_status.install_hint[:100], font=_font(14), fill=THEME.text_muted)

    if footer:
        draw.text((card_x + 34, card_y + card_h - 28), footer[:110], font=_font(15), fill=THEME.text_muted)

    return Image.alpha_composite(image, overlay)


def _draw_track_boxes(overlay: Image.Image, scene_state: SceneState) -> None:
    draw = ImageDraw.Draw(overlay)
    for track in scene_state.selected_tracks:
        x1, y1, x2, y2 = track.bbox
        alpha = int(255 * track.draw_alpha)
        if alpha <= 0:
            continue
        outline = (*THEME.accent, alpha)
        chip_fill = (15, 24, 35, min(220, alpha + 30))
        chip_text = track.label_text if track.label_status == "ready" else track.fallback_label

        draw.rounded_rectangle((x1, y1, x2, y2), radius=20, outline=outline, width=3)
        chip_w = max(88, min(220, len(chip_text) * 14 + 26))
        chip_rect = (x1 + 6, max(16, y1 - 38), x1 + 6 + chip_w, max(16, y1 - 38) + 30)
        draw.rounded_rectangle(chip_rect, radius=14, fill=chip_fill, outline=(120, 180, 215, alpha), width=1)
        draw.text((chip_rect[0] + 12, chip_rect[1] + 6), chip_text[:24], font=_font(17), fill=THEME.text)


def render_live_frame(
    frame: np.ndarray,
    scene_state: SceneState,
    runtime_status: Optional[RuntimeStatus],
    overlay_title: Optional[str] = None,
    overlay_message: str = "",
    actions: Optional[list[OnboardingAction]] = None,
    discovered_models: Optional[list[DiscoveredModel]] = None,
    selected_index: int = 0,
) -> np.ndarray:
    image = _to_rgba(frame)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    _draw_track_boxes(overlay, scene_state)

    status_rect = (22, 18, 390, 74)
    _shadow(draw, status_rect, radius=22, alpha=70)
    _rounded(draw, status_rect, fill=(18, 24, 34, 210), outline=(94, 214, 255, 110), width=2, radius=22)
    title = scene_state.active_model_name or "Yerel takip"
    status = f"{title} | {scene_state.vlm_status}"
    draw.text((status_rect[0] + 18, status_rect[1] + 12), status[:48], font=_font(21), fill=THEME.text)
    draw.text((status_rect[0] + 18, status_rect[1] + 36), "q cikis  m model  d debug  s ayarlar", font=_font(15), fill=THEME.text_muted)

    if scene_state.debug_visible:
        debug_rect = (22, 86, 448, 148)
        _rounded(draw, debug_rect, fill=(13, 18, 26, 190), outline=(94, 214, 255, 80), width=1, radius=18)
        detector_ms = scene_state.detector_latency_ms if scene_state.detector_latency_ms is not None else "-"
        label_ms = scene_state.label_latency_ms if scene_state.label_latency_ms is not None else "-"
        subtitle_ms = scene_state.subtitle_latency_ms if scene_state.subtitle_latency_ms is not None else "-"
        debug_line = (
            f"Render {scene_state.render_fps:4.1f} FPS | Takip {scene_state.tracker_fps:4.1f} FPS | "
            f"Det {detector_ms} ms | Label {label_ms} ms | Alt {subtitle_ms} ms"
        )
        draw.text((debug_rect[0] + 16, debug_rect[1] + 18), debug_line[:90], font=_font(15), fill=THEME.accent_soft)
        runtime_message = runtime_status.message if runtime_status else scene_state.runtime_status_message
        draw.text((debug_rect[0] + 16, debug_rect[1] + 38), runtime_message[:90], font=_font(13), fill=THEME.text_muted)

    bar_w = int(frame.shape[1] * 0.78)
    bar_h = 82
    bar_x = (frame.shape[1] - bar_w) // 2
    bar_y = frame.shape[0] - bar_h - 28
    subtitle_rect = (bar_x, bar_y, bar_x + bar_w, bar_y + bar_h)
    _shadow(draw, subtitle_rect, radius=28, alpha=120)
    _rounded(draw, subtitle_rect, fill=(10, 14, 20, 230), outline=(94, 214, 255, 70), width=1, radius=28)
    subtitle_title = "Canli yorum"
    draw.text((subtitle_rect[0] + 24, subtitle_rect[1] + 14), subtitle_title, font=_font(17), fill=THEME.accent_soft)
    draw.text((subtitle_rect[0] + 24, subtitle_rect[1] + 38), scene_state.subtitle_text[:110], font=_font(24), fill=THEME.text)

    if overlay_title:
        base_composite = Image.alpha_composite(image, overlay)
        panel = _apply_modal_panel(
            base_composite,
            overlay_title,
            overlay_message,
            actions or [],
            discovered_models or [],
            selected_index,
            runtime_status,
            "Yukari/asagi ile sec. esc veya s ile kapanir.",
            dim_alpha=120,
        )
        return _from_rgba(panel)

    return _from_rgba(Image.alpha_composite(image, overlay))
