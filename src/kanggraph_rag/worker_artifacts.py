"""Copy per-document index vectors and source-derived crops to private object storage."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from pathlib import Path, PurePosixPath

from .object_storage import ObjectNotFound, ObjectStore
from .types import DocIndex

MAX_RENDER_PIXELS = 12_000_000


def store_index(store: ObjectStore, object_prefix: str, index_directory: Path) -> None:
    for path in sorted(index_directory.rglob("*")):
        if path.is_file():
            relative = path.relative_to(index_directory).as_posix()
            if relative.endswith(".tmp"):
                continue
            content_type = (
                "application/json" if path.suffix == ".json" else "application/octet-stream"
            )
            store.put(
                f"{object_prefix}/index/{relative}",
                path.read_bytes(),
                content_type=content_type,
            )


def load_index_directory(store: ObjectStore, object_prefix: str, directory: Path) -> Path | None:
    key_prefix = f"{object_prefix}/index/"
    root = directory.resolve()
    found = False
    for key in store.list(key_prefix):
        if not key.startswith(key_prefix):
            continue
        relative = PurePosixPath(key[len(key_prefix) :])
        if (
            relative.is_absolute()
            or not relative.parts
            or any(part in {".", ".."} for part in relative.parts)
        ):
            continue
        path = root.joinpath(*relative.parts).resolve()
        if not path.is_relative_to(root):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(store.get(key))
        found = True
    return directory if found else None


def store_page_crops(
    store: ObjectStore,
    object_prefix: str,
    pdf_path: Path,
    index: DocIndex,
    progress: Callable[[str, int | None, int | None], None] | None = None,
) -> None:
    if not index.chunks:
        return
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(str(pdf_path))
    cached_page = 0
    page_image = None
    page_size = None
    page_bytes: bytes | None = None
    saved_full_pages: set[int] = set()

    for chunk in index.chunks:
        if chunk.page < 1 or chunk.page > len(document):
            raise RuntimeError("A citation page is outside the source PDF")
        if chunk.page != cached_page:
            page = document[chunk.page - 1]
            page_image, page_size = _render_page(page)
            cached_page = chunk.page
            page_bytes = None
        if progress:
            progress("crop", chunk.page, index.num_pages)
        if page_image is None or page_size is None:
            raise RuntimeError("A citation page could not be rendered")

        crop = _crop(page_image, page_size, chunk.bbox)
        if crop is None:
            if chunk.page not in saved_full_pages:
                page_bytes = page_bytes or _png_bytes(page_image)
                store.put(
                    f"{object_prefix}/pages/{chunk.page}.png",
                    page_bytes,
                    content_type="image/png",
                )
                saved_full_pages.add(chunk.page)
            continue
        store.put(
            f"{object_prefix}/crops/{chunk.id}.png",
            _png_bytes(crop),
            content_type="image/png",
        )


def get_chunk_crop(store: ObjectStore, object_prefix: str, index: DocIndex, chunk_id: str) -> bytes:
    chunk = next((chunk for chunk in index.chunks if chunk.id == chunk_id), None)
    if chunk is None:
        raise ObjectNotFound("crop")
    try:
        return store.get(f"{object_prefix}/crops/{chunk.id}.png")
    except ObjectNotFound:
        return store.get(f"{object_prefix}/pages/{chunk.page}.png")


def _render_page(page):
    width, height = page.get_width(), page.get_height()
    if width <= 0 or height <= 0:
        raise RuntimeError("The source PDF contains an invalid page size")
    scale = min(2.0, (MAX_RENDER_PIXELS / (width * height)) ** 0.5)
    return page.render(scale=scale).to_pil(), (width, height)


def _crop(image, page_size: tuple[float, float], bbox):
    if bbox is None:
        return None
    width, height = page_size
    if width <= 0 or height <= 0:
        return None
    scale_x, scale_y = image.width / width, image.height / height
    left = max(0, min(image.width, round(bbox.x0 * scale_x)))
    top = max(0, min(image.height, round(bbox.y0 * scale_y)))
    right = max(0, min(image.width, round(bbox.x1 * scale_x)))
    bottom = max(0, min(image.height, round(bbox.y1 * scale_y)))
    return image.crop((left, top, right, bottom)) if left < right and top < bottom else None


def _png_bytes(image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
