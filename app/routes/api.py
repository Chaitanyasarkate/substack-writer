"""API routes for Substack topic ideation, article drafting, and writing samples."""

from __future__ import annotations

import logging
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import ValidationError

from app.schemas.post_schema import (
    DraftRequest,
    DraftResponse,
    SampleCreateRequest,
    SampleCreateResponse,
    SampleInfo,
    SampleListResponse,
    TopicAngle,
    TopicRequest,
    TopicResponse,
)
from app.services.ai_service import AIServiceError, draft_article, generate_topic_angles
from app.services.rss_service import fetch_feed_items
from app.services.style_service import load_writing_samples

logger = logging.getLogger(__name__)

router = APIRouter(tags=["substack"])

BASE_DIR = Path(__file__).resolve().parent.parent.parent
SAMPLES_DIR = BASE_DIR / "storage" / "samples"
DRAFTS_DIR = BASE_DIR / "storage" / "drafts"
TMP_STORAGE_ROOT = Path(tempfile.gettempdir()) / "substack-writer"
DEFAULT_FEED_URLS: tuple[str, ...] = (
    "https://news.ycombinator.com/rss",
    "https://techcrunch.com/feed/",
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _slugify(text: str, max_length: int = 60) -> str:
    """Convert an arbitrary title into a filesystem-safe lowercase slug."""
    slug = _NON_ALNUM_RE.sub("-", text.lower()).strip("-")
    if len(slug) > max_length:
        slug = slug[:max_length].rstrip("-")
    return slug or "untitled"


def _sanitize_sample_filename(raw_filename: str) -> str:
    """Normalize a sample filename to a safe `.md` basename inside `SAMPLES_DIR`."""
    base_name = Path(raw_filename or "").name.strip()
    if not base_name or base_name in {".", ".."}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A valid sample filename is required.",
        )

    cleaned = _SAFE_FILENAME_RE.sub("-", base_name).strip(".-")
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename contains no valid characters.",
        )

    if not cleaned.lower().endswith(".md"):
        cleaned = f"{cleaned}.md"

    return cleaned


def _ai_http_exception(exc: AIServiceError) -> HTTPException:
    """Map an AIServiceError to an HTTP 500 error with troubleshooting advice."""
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=str(exc),
    )


@router.post("/topics", response_model=TopicResponse)
def generate_topics(payload: TopicRequest) -> TopicResponse:
    """Fetch recent RSS feed items and generate structured Substack topic angles."""
    cleaned_urls = [url.strip() for url in (payload.feed_urls or []) if url and url.strip()]
    target_urls = cleaned_urls if cleaned_urls else list(DEFAULT_FEED_URLS)

    trends = fetch_feed_items(target_urls)
    if not trends:
        return TopicResponse(topics=[])

    try:
        raw_topics = generate_topic_angles(trends, niche=payload.niche)
    except AIServiceError as exc:
        raise _ai_http_exception(exc) from exc

    topics = [TopicAngle.model_validate(item) for item in raw_topics]
    return TopicResponse(topics=topics)


def _write_markdown_with_tmp_fallback(
    primary_dir: Path,
    tmp_subdir: str,
    filename: str,
    content: str,
) -> Path:
    """Write markdown to `primary_dir`, falling back to temp storage on read-only FS."""
    for candidate_dir in (primary_dir, TMP_STORAGE_ROOT / tmp_subdir):
        try:
            candidate_dir.mkdir(parents=True, exist_ok=True)
            target_path = candidate_dir / filename
            target_path.write_text(content, encoding="utf-8")
            return target_path
        except OSError as exc:
            logger.warning("Could not write to %s (%s); trying fallback.", candidate_dir, exc)
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Unable to persist file on primary or temporary storage.",
    )


def _sample_directories() -> list[Path]:
    """Return primary and optional temporary sample directories without duplicates."""
    tmp_samples = TMP_STORAGE_ROOT / "samples"
    dirs = [SAMPLES_DIR]
    if tmp_samples.resolve() != SAMPLES_DIR.resolve():
        dirs.append(tmp_samples)
    return dirs


@router.post("/draft", response_model=DraftResponse)
def create_draft(payload: DraftRequest) -> DraftResponse:
    """Generate a full Markdown Substack post and persist a copy in `storage/drafts/`."""
    style_parts = [
        load_writing_samples(str(sample_dir))
        for sample_dir in _sample_directories()
        if sample_dir.is_dir()
    ]
    non_default = [
        part for part in style_parts if part and "=== WRITING SAMPLE" in part
    ]
    style_context = "\n\n".join(non_default) if non_default else load_writing_samples(str(SAMPLES_DIR))

    try:
        markdown_content = draft_article(
            payload.selected_angle.model_dump(),
            style_context,
            custom_notes=payload.custom_notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except AIServiceError as exc:
        raise _ai_http_exception(exc) from exc

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = _slugify(payload.selected_angle.title)
    try:
        draft_path = _write_markdown_with_tmp_fallback(
            DRAFTS_DIR,
            "drafts",
            f"{timestamp}_{slug}.md",
            markdown_content,
        )
        logger.info("Saved generated draft to %s", draft_path)
    except HTTPException as exc:
        logger.warning("Draft generated but disk persistence skipped: %s", exc.detail)

    word_count = len(markdown_content.split())
    return DraftResponse(
        markdown_content=markdown_content,
        word_count=word_count,
        title=payload.selected_angle.title,
    )


@router.get("/samples", response_model=SampleListResponse)
def list_samples() -> SampleListResponse:
    """List available Markdown writing samples in `storage/samples/`."""
    seen: dict[str, SampleInfo] = {}
    for directory in _sample_directories():
        if not directory.exists() or not directory.is_dir():
            continue
        for path in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
            if path.is_file() and path.suffix.lower() == ".md":
                seen[path.name] = SampleInfo(
                    filename=path.name,
                    size_bytes=path.stat().st_size,
                )

    samples = [seen[name] for name in sorted(seen, key=str.lower)]
    return SampleListResponse(samples=samples)


@router.post(
    "/samples",
    response_model=SampleCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_sample(request: Request) -> SampleCreateResponse:
    """Save a Markdown writing sample from either JSON or multipart form upload."""
    content_type = (request.headers.get("content-type") or "").lower()

    if "multipart/form-data" in content_type:
        try:
            form = await request.form()
        except AssertionError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Multipart upload requires 'python-multipart' to be installed, or send JSON.",
            ) from exc

        uploaded = form.get("file")
        if uploaded is None or not hasattr(uploaded, "read"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Multipart request must include a 'file' field.",
            )
        raw_bytes = await uploaded.read()
        try:
            content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded sample must be valid UTF-8 text.",
            ) from exc
        raw_filename = getattr(uploaded, "filename", "") or ""
    else:
        try:
            body = await request.json()
            parsed = SampleCreateRequest.model_validate(body)
        except (ValueError, ValidationError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid JSON sample payload: {exc}",
            ) from exc
        raw_filename = parsed.filename
        content = parsed.content

    if not content.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Sample content must not be empty.",
        )

    safe_filename = _sanitize_sample_filename(raw_filename)
    target_path = _write_markdown_with_tmp_fallback(
        SAMPLES_DIR,
        "samples",
        safe_filename,
        content,
    )

    return SampleCreateResponse(
        filename=safe_filename,
        size_bytes=target_path.stat().st_size,
        message=f"Saved writing sample '{safe_filename}'.",
    )
