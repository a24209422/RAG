"""模擬使用者在手機、電腦上看新聞或影片時截下的圖，當作以圖找 KB 的查詢。"""

import io
import math
import random
from hashlib import sha256
from typing import Literal

from PIL import Image, ImageDraw

Variant = Literal["webpage", "phone", "crop", "recompress", "video"]
VARIANTS: tuple[Variant, ...] = ("webpage", "phone", "crop", "recompress", "video")

_WHITE = (255, 255, 255)
_TEXT_GRAY = (200, 200, 200)


def _rng(seed_key: str, variant: Variant) -> random.Random:
    # 只由 id 與種類決定亂數，產生順序或其他圖不會影響結果
    digest = sha256(f"{seed_key}:{variant}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def to_rgb(image: Image.Image) -> Image.Image:
    # 透明背景直接 convert 會變黑底，新聞網頁上看到的是白底；線上上傳也走這裡，
    # 查詢圖才和校準時的截圖同一套轉換
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        base = Image.new("RGB", rgba.size, _WHITE)
        base.paste(rgba, mask=rgba.getchannel("A"))
        return base
    return image.convert("RGB")


def _resize(image: Image.Image, width: float, height: float) -> Image.Image:
    return image.resize((max(1, round(width)), max(1, round(height))), Image.Resampling.LANCZOS)


def _jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _text_lines(draw: ImageDraw.ImageDraw, rng: random.Random, x0: int, x1: int,
                top: int, bottom: int, line: int = 34) -> None:
    # 內文用灰色長條代替真字，避免結果依賴本機字型
    y = top
    while y + 16 <= bottom:
        right = x1 if rng.random() > 0.2 else x0 + int((x1 - x0) * rng.uniform(0.4, 0.8))
        draw.rectangle((x0, y, right, y + 14), fill=_TEXT_GRAY)
        y += line


def _webpage(image: Image.Image, rng: random.Random) -> Image.Image:
    width = 1280
    image_width = width * rng.uniform(0.6, 0.85)
    image_height = image_width * image.height / image.width
    if image_height > 1400:
        image_width, image_height = image_width * 1400 / image_height, 1400
    fraction = rng.uniform(0.4, 0.6)
    header = 140
    height = max(round(image_width * image_height / (width * fraction)),
                 round(image_height) + header + 60)
    canvas = Image.new("RGB", (width, height), _WHITE)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((80, 40, 80 + int(width * rng.uniform(0.5, 0.8)), 76), fill=(60, 60, 60))
    resized = _resize(image, image_width, image_height)
    space = height - header - resized.height
    top = header + int(space * rng.uniform(0.2, 0.5))
    canvas.paste(resized, ((width - resized.width) // 2, top))
    _text_lines(draw, rng, 80, width - 80, header - 40, top - 20)
    _text_lines(draw, rng, 80, width - 80, top + resized.height + 30, height - 20)
    return canvas


def _phone(image: Image.Image, rng: random.Random) -> Image.Image:
    width, height = 1080, 2340
    status, toolbar = 80, 140
    image_height = width * image.height / image.width
    image_width = width
    room = height - status - toolbar - 200
    if image_height > room:
        image_width, image_height = width * room / image_height, room
    canvas = Image.new("RGB", (width, height), _WHITE)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, width, status), fill=(30, 30, 30))
    draw.rectangle((0, height - toolbar, width, height), fill=(240, 240, 240))
    resized = _resize(image, image_width, image_height)
    space = room + 200 - resized.height
    top = status + int(space * rng.uniform(0.15, 0.45))
    canvas.paste(resized, ((width - resized.width) // 2, top))
    _text_lines(draw, rng, 48, width - 48, status + 40, top - 30, line=44)
    _text_lines(draw, rng, 48, width - 48, top + resized.height + 40, height - toolbar - 20,
                line=44)
    return canvas


def _crop(image: Image.Image, rng: random.Random) -> Image.Image:
    # 面積比例留邊界，四捨五入後仍落在 60–80%
    ratio = rng.uniform(0.62, 0.78)
    width_fraction = rng.uniform(ratio, 1.0)
    width = max(1, min(image.width, round(image.width * width_fraction)))
    height = max(1, min(image.height, round(image.height * ratio / width_fraction)))
    left = rng.randint(0, image.width - width)
    top = rng.randint(0, image.height - height)
    return image.crop((left, top, left + width, top + height))


def _recompress(image: Image.Image, rng: random.Random) -> Image.Image:
    scale = 640 / max(image.size)
    resized = _resize(image, image.width * scale, image.height * scale)
    # 轉傳兩次：LINE、社群各壓一次
    return _jpeg(_jpeg(resized, 35), 35)


def _video(image: Image.Image, rng: random.Random) -> Image.Image:
    width, height = 1920, 1080
    image_height = height * rng.uniform(0.6, 0.7)
    image_width = image_height * image.width / image.height
    if image_width > width * 0.9:
        image_width, image_height = width * 0.9, width * 0.9 * image.height / image.width
    canvas = Image.new("RGB", (width, height), (20, 20, 28))
    resized = _resize(image, image_width, image_height)
    top = math.floor((height - 160 - resized.height) / 2) + 40
    canvas.paste(resized, ((width - resized.width) // 2, max(0, top)))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((width - 260, 40, width - 60, 120), fill=(200, 30, 40))
    draw.rectangle((0, height - 70, width, height), fill=(15, 50, 120))
    _text_lines(draw, rng, 40, width - 40, height - 50, height - 20, line=40)
    subtitle_width = int(width * rng.uniform(0.4, 0.7))
    draw.rectangle(((width - subtitle_width) // 2, height - 150, (width + subtitle_width) // 2,
                    height - 100), fill=(0, 0, 0))
    return _jpeg(canvas, 70)


_BUILDERS = {
    "webpage": _webpage,
    "phone": _phone,
    "crop": _crop,
    "recompress": _recompress,
    "video": _video,
}


def make_screenshot(image: Image.Image, variant: Variant, seed_key: str) -> Image.Image:
    return _BUILDERS[variant](to_rgb(image), _rng(seed_key, variant)).convert("RGB")
