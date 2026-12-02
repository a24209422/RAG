"""圖片 embedding 模型的轉接器，以及依圖檔內容與模型設定快取的向量。

模型套件只在建構時 import：測試與 lint 不需要 torch。
"""

import base64
import ctypes
import io
import json
import math
import sys
from collections.abc import Sequence
from hashlib import file_digest, sha256
from pathlib import Path
from time import sleep
from typing import Protocol

import httpx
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

        # 原本規劃 bf16 省記憶體，實測這台 CPU 沒有原生 bf16：850×600 圖表每張 131 秒；
        # fp32 每張 43.5 秒、尖峰 7.5 GB，12 GB 記憶體放得下
        self.model = SentenceTransformer(
            QWEN_MODEL, revision=revision, device="cpu",
            model_kwargs={"torch_dtype": torch.float32},
        )
        self.max_pixels = max_pixels
        self.batch_size = batch_size
        self.profile_key = (
            f"qwen3-vl-embedding-2b@{revision}:fp32:max_pixels={max_pixels or 'default'}"
        )

    def embed_images(self, images: Sequence[Image.Image]) -> list[list[float]]:
        # 圖片對圖片不加 instruction，用模型預設 prompt
        inputs = [{"image": fit_max_pixels(image, self.max_pixels)} for image in images]
        vectors = self.model.encode(inputs, batch_size=self.batch_size,
                                    convert_to_numpy=True, show_progress_bar=False)
        return [_unit(row) for row in vectors.tolist()]


class OpenRouterImageEmbedder:
    def __init__(self, client: httpx.Client, api_key: str, *, model: str,
                 max_pixels: int | None = 1_000_000, batch_size: int = 8,
                 retry_delay: float = 2.0):
        self.client = client
        self.api_key = api_key
        self.model = model
        self.max_pixels = max_pixels
        self.batch_size = batch_size
        self.retry_delay = retry_delay
        self.usage = {"requests": 0, "total_tokens": 0, "cost": 0.0}
        # 解析度上限跟本機 Qwen 相同，比較時才不會因為輸入大小不同而偏袒某一方
        self.profile_key = f"openrouter:{model}:max_pixels={max_pixels or 'default'}"

    def _data_url(self, image: Image.Image) -> str:
        buffer = io.BytesIO()
        # 存 PNG 不再壓縮：截圖種類該有的 JPEG 失真已經做過
        fit_max_pixels(image, self.max_pixels).save(buffer, "PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    def _post(self, body: dict) -> dict:
        for attempt in range(4):
            try:
                response = self.client.post(
                    "https://openrouter.ai/api/v1/embeddings",
                    headers={"Authorization": f"Bearer {self.api_key}"}, json=body,
                )
            except httpx.TransportError:
                # 長時間批次中連線偶爾被中斷，整輪重跑會重複計費，所以單批重試
                if attempt == 3:
                    raise
                sleep(self.retry_delay * (attempt + 1))
                continue
            if response.status_code != 429 and response.status_code < 500:
                break
            if attempt < 3:
                sleep(self.retry_delay * (attempt + 1))
        response.raise_for_status()
        return response.json()

    def embed_images(self, images: Sequence[Image.Image]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(images), self.batch_size):
            batch = images[start:start + self.batch_size]
            payload = self._post({
                "model": self.model, "encoding_format": "float",
                "input": [{"content": [{"type": "image_url",
                                        "image_url": {"url": self._data_url(image)}}]}
                          for image in batch],
            })
            data = sorted(payload.get("data", []), key=lambda row: row["index"])
            if len(data) != len(batch):
                raise ValueError(f"送出 {len(batch)} 張圖，只拿回 {len(data)} 個向量")
            usage = payload.get("usage") or {}
            self.usage["requests"] += 1
            self.usage["total_tokens"] += usage.get("total_tokens") or 0
            self.usage["cost"] += usage.get("cost") or 0.0
            vectors.extend(_unit(row["embedding"]) for row in data)
        return vectors


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def cached_embeddings(embedder: ImageEmbedder, items: Sequence[tuple[str, Path]],
                      cache_dir: Path, batch_size: int = 8) -> dict[str, list[float]]:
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
    # 每批算完就寫入：本機一輪要數小時、雲端每批都計費，中斷後只補沒算完的
    # 也順便讓圖片一批一批載入，不和 Qwen 的模型搶記憶體
    digests = list(pending)
    for start in range(0, len(digests), batch_size):
        batch = digests[start:start + batch_size]
        images = []
        for digest in batch:
            with Image.open(pending[digest]) as image:
                images.append(image.convert("RGB"))
        vectors = embedder.embed_images(images)
        with cache_path.open("a", encoding="utf-8") as stream:
            for digest, vector in zip(batch, vectors, strict=True):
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
