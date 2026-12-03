"""把來源清單裡的簡報與照片收進圖片 KB：下載、簡報逐頁轉圖、算向量、寫入 SQLite。"""

import argparse
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import httpx
import pypdfium2
from PIL import Image
from pypdf import PdfReader

from news_rag.figures.embedder import (
    ImageEmbedder,
    OpenRouterImageEmbedder,
    cached_embeddings,
    file_sha256,
)
from news_rag.figures.evaluate_embeddings import (
    CLOUD_MODELS,
    _fetch,
    _http_client,
    _openrouter_key,
    original_path,
)
from news_rag.figures.kb_sources import FigureSource, read_sources
from news_rag.figures.kb_store import KbFigure, replace_source
from news_rag.figures.ocr import OcrReader, RapidOcrReader
from news_rag.store import MissingDatabaseError, NewsStore

FIGURE_MODEL = CLOUD_MODELS["voyage-multimodal-3.5"]


@dataclass
class ImportReport:
    imported: int = 0
    missing_news: list[str] = field(default_factory=list)
    failed_downloads: list[str] = field(default_factory=list)


def expand_source(source: FigureSource, path: Path,
                  pages_dir: Path) -> list[tuple[KbFigure, Path]]:
    def make(figure_id: str, kind, page: int | None, period: str | None, text: str,
             image: Path) -> tuple[KbFigure, Path]:
        return KbFigure(
            id=figure_id, news_id=source.news_id, kind=kind, source_id=source.id, page=page,
            period=period, sha256=file_sha256(image), text=text, credit=source.credit,
            source_url=source.source_url,
        ), image

    if source.kind == "photo":
        return [make(source.id, "photo", None, None, source.caption or "", path)]
    if source.kind == "image":
        return [make(source.id, "chart", None, source.period, source.caption or "", path)]
    reader = PdfReader(path)
    document = pypdfium2.PdfDocument(path)
    try:
        count = len(reader.pages)
        pages = source.pages or list(range(1, count + 1))
        outside = [page for page in pages if page > count]
        if outside:
            raise ValueError(f"{source.id} 只有 {count} 頁，pages 超出範圍：{outside}")
        # 每個來源一個資料夾，id 裡的字元不會和頁碼拼成別的來源的檔名
        folder = pages_dir / source.id
        folder.mkdir(parents=True, exist_ok=True)
        figures = []
        for page in pages:
            image = folder / f"p{page}.png"
            # 每次都重畫：PDF 換版後舊頁圖不能沿用；PNG 輸出固定，雜湊不變就不會重算向量
            document[page - 1].render(scale=2).to_pil().save(image)
            text = (reader.pages[page - 1].extract_text() or "").strip()
            figures.append(make(f"{source.id}#p{page}", "chart", page, source.period, text,
                                image))
        return figures
    finally:
        document.close()


def _download(source: FigureSource, files_dir: Path, client: httpx.Client) -> Path | None:
    path = original_path(files_dir, source.id)
    if path is None:
        fetched = _fetch(client, source.file_url)
        if fetched is None:
            return None
        data, suffix = fetched
        files_dir.mkdir(parents=True, exist_ok=True)
        path = files_dir / f"{source.id}{suffix}"
        temporary = path.with_name(path.name + ".part")
        temporary.write_bytes(data)
        temporary.replace(path)
    # 簡報必須是 PDF、照片必須是圖片，種類對不上代表 file_url 填錯，不能硬轉
    if (source.kind in ("deck", "keynote")) != (path.suffix == ".pdf"):
        return None
    return path


def _with_ocr(figures: list[tuple[KbFigure, Path]], ocr: OcrReader | None,
              known: dict[str, tuple[str, str]]) -> list[tuple[KbFigure, Path]]:
    result = []
    for figure, image in figures:
        # 只有簡報頁要 OCR：photo 與單張圖沒有 PDF 頁面可補；
        # 同 id 同 sha256 已有結果就沿用，251 頁重跑要約 15 分鐘
        if figure.kind != "chart" or figure.page is None:
            result.append((figure, image))
            continue
        old = known.get(figure.id)
        if old is not None and old[0] == figure.sha256 and old[1]:
            text = old[1]
        elif ocr is None:
            # 關掉 OCR 時，未變動的頁面已在上面沿用；新頁或換版頁沒得讀，維持空字串
            text = ""
        else:
            with Image.open(image) as opened:
                text = ocr.read_text(opened.convert("RGB"))
        result.append((replace(figure, ocr_text=text), image))
    return result


def import_figures(store: NewsStore, sources: list[FigureSource], *, cache_dir: Path,
                   client: httpx.Client, embedder: ImageEmbedder,
                   ocr: OcrReader | None = None) -> ImportReport:
    report = ImportReport()
    with store.connection() as db:
        report.missing_news = [
            news_id for news_id in dict.fromkeys(source.news_id for source in sources)
            if db.execute("SELECT 1 FROM news WHERE id = ?", (news_id,)).fetchone() is None
        ]
    # 清單有錯就先全部列出，不下載也不寫入，避免收了一半的 KB
    if report.missing_news:
        return report
    # 不論有沒有開 OCR 都要讀舊結果：replace_source 會整批重寫，--no-ocr 不沿用就會洗掉已讀好的文字
    with store.connection() as db:
        known = {row["id"]: (row["sha256"], row["ocr_text"])
                 for row in db.execute("SELECT id, sha256, ocr_text FROM figures")}
    expanded: list[tuple[FigureSource, list[tuple[KbFigure, Path]]]] = []
    for source in sources:
        path = _download(source, cache_dir / "files", client)
        if path is None:
            report.failed_downloads.append(source.id)
            continue
        figures = expand_source(source, path, cache_dir / "pages")
        figures = _with_ocr(figures, ocr, known)
        expanded.append((source, figures))
    vectors = cached_embeddings(
        embedder, [(figure.id, image) for _, figures in expanded for figure, image in figures],
        cache_dir / "embeddings",
    )
    with store.connection() as db:
        for source, figures in expanded:
            replace_source(db, source.id, [(figure, vectors[figure.id]) for figure, _ in figures],
                           embedder.profile_key)
            report.imported += len(figures)
    return report


def _make_embedder(api_key: str) -> OpenRouterImageEmbedder:
    return OpenRouterImageEmbedder(httpx.Client(timeout=120), api_key, model=FIGURE_MODEL,
                                   max_pixels=1_000_000)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把簡報與新聞照片收進圖片 KB")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/figures/kb"))
    parser.add_argument("--no-ocr", action="store_true",
                        help="不對簡報頁跑 OCR（頁面數字只剩 PDF 文字層）")
    args = parser.parse_args(argv)
    try:
        sources = read_sources(args.sources)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    api_key = _openrouter_key()
    # 沒金鑰就算下載完也算不了向量，先停下來免得白下載
    if not api_key:
        print("缺少 OPENROUTER_API_KEY，請設在環境變數或 .env", file=sys.stderr)
        return 1
    store = NewsStore(args.db, create=False)
    embedder = _make_embedder(api_key)
    ocr = None if args.no_ocr else RapidOcrReader()
    try:
        with _http_client() as client:
            report = import_figures(store, sources, cache_dir=args.cache_dir, client=client,
                                    embedder=embedder, ocr=ocr)
    except MissingDatabaseError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        embedder_client = getattr(embedder, "client", None)
        if embedder_client is not None:
            embedder_client.close()
    print(f"imported={report.imported}")
    if report.missing_news:
        print("找不到新聞紀錄，請先匯入：" + "、".join(report.missing_news), file=sys.stderr)
    if report.failed_downloads:
        print("下載失敗，請手動放到 %s：%s" % (args.cache_dir / "files",
                                            "、".join(report.failed_downloads)),
              file=sys.stderr)
    return 1 if report.missing_news or report.failed_downloads else 0


if __name__ == "__main__":
    raise SystemExit(main())
