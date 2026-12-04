"""Pydantic validation schemas for Substack post generation and samples API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AngleType = Literal["contrarian", "practical_breakdown", "case_study"]


class TopicRequest(BaseModel):
    """Request payload for discovering trends and generating Substack topic angles."""

    feed_urls: list[str] | None = Field(
        default=None,
        description="Optional list of custom RSS or Atom feed URLs.",
    )
    niche: str = Field(
        default="Tech & Software",
        min_length=1,
        description="Target editorial niche for topic ideation.",
    )


class TopicAngle(BaseModel):
    """Structured Substack topic pitch derived from recent feed trends."""

    title: str = Field(description="Catchy, non-clickbait title.")
    angle_type: AngleType = Field(
        description="One of 'contrarian', 'practical_breakdown', or 'case_study'."
    )
    hook: str = Field(description="2-sentence opening hook.")
    thesis: str = Field(description="Core value proposition for the reader.")


class TopicResponse(BaseModel):
    """Response payload containing generated topic angles."""

    topics: list[TopicAngle] = Field(default_factory=list)


class DraftRequest(BaseModel):
    """Request payload for drafting a full Substack Markdown post."""

    selected_angle: TopicAngle = Field(
        description="Selected topic angle to expand into a full post."
    )
    custom_notes: str | None = Field(
        default=None,
        description="Optional custom notes or editorial instructions.",
    )


class DraftResponse(BaseModel):
    """Response payload containing the drafted Markdown post and metadata."""

    markdown_content: str
    word_count: int = Field(ge=0)
    title: str


class SampleInfo(BaseModel):
    """Metadata for an available Markdown writing sample."""

    filename: str
    size_bytes: int = Field(ge=0)


class SampleListResponse(BaseModel):
    """Response payload listing available writing samples."""

    samples: list[SampleInfo] = Field(default_factory=list)


class SampleCreateRequest(BaseModel):
    """JSON payload for saving a new Markdown writing sample."""

    filename: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class SampleCreateResponse(BaseModel):
    """Response payload confirming a saved writing sample."""

    filename: str
    size_bytes: int = Field(ge=0)
    message: str
