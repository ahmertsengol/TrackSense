import base64
import time
from typing import Optional

import cv2
import requests
import numpy as np
from PIL import Image, ImageDraw, ImageFont
API_URL = "http://127.0.0.1:8080/v1/chat/completions"
CALL_INTERVAL_SECONDS = 3


def draw_text_utf8(frame, text: str, position=(20, 20), font_size=28):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    font_paths = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]

    font = None
    for path in font_paths:
        try:
            font = ImageFont.truetype(path, font_size)
            break
        except Exception:
            continue

    if font is None:
        font = ImageFont.load_default()

    x, y = position

    draw.text((x + 2, y + 2), text, font=font, fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=(0, 255, 0))

    result = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return result

def encode_image_to_base64(frame) -> str:
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("Frame JPG formatına çevrilemedi.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def ask_model_about_frame(image_b64: str) -> str:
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
            }
        ],
        "max_tokens": 80,
        "temperature": 0.2,
    }

    response = requests.post(API_URL, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()

    print("\nHAM API CEVABI:")
    print(data)

    choice = data["choices"][0]["message"]
    content = choice.get("content", "")

    if isinstance(content, str) and content.strip():
        return content.strip()

    return "[Boş cevap]"


def open_camera() -> cv2.VideoCapture:
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError(
            "Kamera açılamadı. macOS kamera iznini ve doğru cihazı kontrol et."
        )
    return camera


def main() -> None:
    camera = open_camera()
    print("Kamera açıldı.")
    print("Çıkmak için pencere açıkken q tuşuna bas.")

    last_call_time = 0.0
    last_comment: Optional[str] = None

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Kameradan görüntü alınamadı.")
                break

            now = time.time()
            if now - last_call_time >= CALL_INTERVAL_SECONDS:
                try:
                    image_b64 = encode_image_to_base64(frame)
                    comment = ask_model_about_frame(image_b64)
                    last_comment = comment
                    last_call_time = now
                    print(f"\nModel yorumu: {comment}\n")
                except Exception as exc:
                    last_comment = f"Hata: {exc}"
                    last_call_time = now
                    print(f"\n{last_comment}\n")

            display_frame = frame.copy()
            if last_comment:
                display_frame = draw_text_utf8(
                    display_frame,
                    last_comment[:100],
                    position=(20, 20),
                    font_size=28,
                )


            cv2.imshow("Gemma Camera Prototype", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Kamera kapatildi.")


if __name__ == "__main__":
    main()