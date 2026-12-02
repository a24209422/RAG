"""圖片 embedding 模型的轉接器，以及依圖檔內容與模型設定快取的向量。

模型套件只在建構時 import：測試與 lint 不需要 torch。
"""

import ctypes
import json
import math
import sys
from collections.abc import Sequence
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Protocol

from PIL import Image

CLIP_MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
CLIP_REVISION = "36e679e65c2a2fead755ae21162091293ad37834"
QWEN_MODEL = "Qwen/Qwen3-VL-Embedding-2B"


class ImageEmbedder(Protocol):
    profile_key: str

    def embed_images(self, images: Sequence[Image.Image]) -> list[list[float]]: ...


def _unit(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(value) ** 2 for value in vector)) or 1.0
    return [float(value) / norm for value in vector]


def fit_max_pixels(image: Image.Image, max_pixels: int | None) -> Image.Image:
    if max_pixels is None or image.width * image.height <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / (image.width * image.height))
    size = (max(1, math.floor(image.width * scale)), max(1, math.floor(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


class ChineseClipEmbedder:
    def __init__(self, revision: str = CLIP_REVISION):
        import torch
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        self._torch = torch
        self.model = ChineseCLIPModel.from_pretrained(
            CLIP_MODEL, revision=revision, dtype=torch.float32,
        ).eval()
        self.processor = ChineseCLIPProcessor.from_pretrained(CLIP_MODEL, revision=revision)
        self.profile_key = f"chinese-clip@{revision}:fp32"

    def embed_images(self, images: Sequence[Image.Image]) -> list[list[float]]:
        with self._torch.no_grad():
            inputs = self.processor(images=list(images), return_tensors="pt")
            output = self.model.get_image_features(**inputs)
        # transformers 新版可能回傳物件而不是張量
        tensor = output if hasattr(output, "tolist") else (
            getattr(output, "image_embeds", None) or output.pooler_output
        )
        return [_unit(row) for row in tensor.tolist()]


class QwenVlEmbedder:
    def __init__(self, revision: str, max_pixels: int | None = None, batch_size: int = 1):
        import torch
        from sentence_transformers import SentenceTransformer

        # fp32 約 8.6 GB，這台 12 GB 記憶體太緊，CPU 上用 bf16
        self.model = SentenceTransformer(
            QWEN_MODEL, revision=revision, device="cpu",
            model_kwargs={"torch_dtype": torch.bfloat16},
        )
        self.max_pixels = max_pixels
        self.batch_size = batch_size
        self.profile_key = (
            f"qwen3-vl-embedding-2b@{revision}:bf16:max_pixels={max_pixels or 'default'}"
        )

    def embed_images(self, images: Sequence[Image.Image]) -> list[list[float]]:
        # 圖片對圖片不加 instruction，用模型預設 prompt
        inputs = [{"image": fit_max_pixels(image, self.max_pixels)} for image in images]
        vectors = self.model.encode(inputs, batch_size=self.batch_size,
                                    convert_to_numpy=True, show_progress_bar=False)
        return [_unit(row) for row in vectors.tolist()]


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def cached_embeddings(embedder: ImageEmbedder, items: Sequence[tuple[str, Path]],
                      cache_dir: Path) -> dict[str, list[float]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    # 以內容雜湊為 key：同一張圖換路徑或檔名不必重算，換圖則一定重算
    cache_path = cache_dir / f"{sha256(embedder.profile_key.encode()).hexdigest()[:16]}.jsonl"
    cached: dict[str, list[float]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cached[row["sha256"]] = row["vector"]
    hashes = {key: file_sha256(path) for key, path in items}
    pending: dict[str, Path] = {}
    for key, path in items:
        if hashes[key] not in cached and hashes[key] not in pending:
            pending[hashes[key]] = path
    if pending:
        images = []
        for path in pending.values():
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        vectors = embedder.embed_images(images)
        with cache_path.open("a", encoding="utf-8") as stream:
            for digest, vector in zip(pending, vectors, strict=True):
                cached[digest] = vector
                stream.write(json.dumps({"sha256": digest, "vector": vector}) + "\n")
    return {key: cached[hashes[key]] for key, _ in items}


def peak_memory_mb() -> float | None:
    if sys.platform != "win32":
        return None

    # repo 沒有 psutil，不為一個數字新增依賴；直接問 Windows 這個行程的尖峰工作集
    class _Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = _Counters()
    counters.cb = ctypes.sizeof(counters)
    # 預設 restype 是 32 位元 int，會把 64 位元的虛擬控制代碼 -1 截斷成無效值
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters),
                                      counters.cb):
        return None
    return counters.PeakWorkingSetSize / 1024 / 1024
