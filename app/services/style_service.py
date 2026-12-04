"""Writing style loader for markdown reference samples."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_STYLE_PROFILE = "Conversational, analytical, concise paragraphs, no buzzwords."


def load_writing_samples(samples_dir: str = "storage/samples") -> str:
    """Load and concatenate all Markdown writing samples with clear headers.

    Args:
        samples_dir: Path to the directory containing `.md` writing samples.

    Returns:
        Combined markdown samples separated by demarcation headers, or a
        fallback baseline style profile if the folder is missing or contains
        no readable `.md` samples.
    """
    directory = Path(samples_dir)
    if not directory.exists() or not directory.is_dir():
        logger.info(
            "Writing samples directory '%s' not found; using fallback style profile.",
            samples_dir,
        )
        return DEFAULT_STYLE_PROFILE

    try:
        markdown_files = sorted(
            (
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() == ".md"
            ),
            key=lambda p: p.name.lower(),
        )
    except OSError as exc:
        logger.warning("Unable to list writing samples in '%s': %s", samples_dir, exc)
        return DEFAULT_STYLE_PROFILE

    if not markdown_files:
        logger.info(
            "No Markdown samples found in '%s'; using fallback style profile.",
            samples_dir,
        )
        return DEFAULT_STYLE_PROFILE

    sections: list[str] = []
    for file_path in markdown_files:
        try:
            content = file_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping unreadable sample '%s': %s", file_path, exc)
            continue

        if not content:
            continue

        sample_index = len(sections) + 1
        header = f"=== WRITING SAMPLE {sample_index}: {file_path.name} ==="
        sections.append(f"{header}\n{content}")

    if not sections:
        logger.info(
            "All Markdown samples in '%s' were empty or unreadable; using fallback style profile.",
            samples_dir,
        )
        return DEFAULT_STYLE_PROFILE

    return "\n\n".join(sections)
