"""Google GenAI reasoning pipeline for topic ideation and Substack drafting."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from google import genai
from google.genai import types
from pydantic import TypeAdapter, ValidationError

from app.config import settings
from app.schemas.post_schema import AngleType, TopicAngle
from app.services.style_service import DEFAULT_STYLE_PROFILE

logger = logging.getLogger(__name__)

TOP_TRENDS_LIMIT = 10
MIN_TOPIC_ANGLES = 5
MAX_TOPIC_ANGLES = 6
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
)
GEMINI_REQUEST_TIMEOUT_MS = 25_000
PROHIBITED_CLICHES: tuple[str, ...] = (
    "In today's fast-paced world",
    "delve",
    "tapestry",
    "game changer",
    "testament",
    "beacon",
    "bespoke",
    "leverage",
    "paramount",
    "multifaceted",
    "furthermore",
    "moreover",
    "ultimately",
    "silent killer",
    "double-edged sword",
    "at the end of the day",
    "hard truth",
    "uncomfortable truth",
    "compounding interest",
    "exorbitant",
)

DRAFT_SYSTEM_INSTRUCTION = (
    "You write a personal, candid Substack newsletter for working builders. "
    "Sound like a real person talking over coffee after a long week—plain spoken words, natural "
    "contractions (don't, isn't, you'll), occasional parenthetical asides, and zero LinkedIn or "
    "self-help theatrics. Never use formulaic AI contrasts ('It's not X, it's Y') or motivational "
    "slogans. Respond strictly with clean GitHub-flavored Markdown and zero meta-commentary."
)

HUMANIZE_SYSTEM_INSTRUCTION = (
    "You are an aggressive human line-editor stripping every trace of LLM cadence out of a Substack draft. "
    "Your #1 goal is to destroy predictable AI symmetry: kill 'not X, it's Y' antitheses, kill "
    "anaphora ('We do A. We do B.'), kill em-dash dramatic clauses, kill grand metaphors ('invoice of progress'), "
    "kill 'Next time you..., pause and ask yourself' endings, and rewrite stiff uncontracted English into "
    "casual, blunt, idiomatic human prose. Respond strictly with clean GitHub-flavored Markdown."
)

class AIServiceError(RuntimeError):
    """Raised when the Gemini service fails to produce valid output."""


class AIConfigurationError(AIServiceError):
    """Raised when GEMINI_API_KEY is missing, empty, or rejected by the API."""


class _JSONDecodeAIServiceError(AIServiceError):
    """Internal error signaling truncated/malformed JSON so fallback can retry."""


_INVALID_KEY_MARKERS: tuple[str, ...] = (
    "api_key_invalid",
    "api key not valid",
    "invalid api key",
    "permission_denied",
    "unauthenticated",
    "401",
    "403",
)
_TRANSIENT_MODEL_MARKERS: tuple[str, ...] = (
    "503",
    "504",
    "unavailable",
    "high demand",
    "deadline_exceeded",
    "deadline expired",
    "timeout",
    "timed out",
    "429",
    "resource_exhausted",
    "404",
    "not_found",
)

_TOPIC_ANGLE_LIST_ADAPTER = TypeAdapter(list[TopicAngle])
_CODE_FENCE_RE = re.compile(
    r"^```(?:markdown|md|json)?\s*\n(?P<body>.*)\n```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def _is_invalid_key_error(exc: Exception) -> bool:
    """Return True when the exception indicates a missing or invalid API key."""
    lowered = str(exc).lower()
    return any(marker in lowered for marker in _INVALID_KEY_MARKERS) or (
        "invalid" in lowered and "key" in lowered
    )


def _is_transient_model_error(exc: Exception) -> bool:
    """Return True when retrying on an alternate model may succeed."""
    lowered = str(exc).lower()
    return any(marker in lowered for marker in _TRANSIENT_MODEL_MARKERS)


def _candidate_models() -> list[str]:
    """Return ordered, deduplicated Gemini models starting with `settings.gemini_model`."""
    candidates: list[str] = []
    for name in (settings.gemini_model, *DEFAULT_FALLBACK_MODELS):
        cleaned = (name or "").strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
    return candidates


def _generate_content_resilient(
    *,
    contents: str,
    config: types.GenerateContentConfig,
    action: str,
    parse_fn: Any = None,
) -> Any:
    """Call Gemini `generate_content`, falling back across models on transient or truncated-JSON errors."""
    client = get_genai_client()
    models = _candidate_models()
    last_exc: Exception | None = None

    for idx, model_name in enumerate(models):
        has_fallback = idx < len(models) - 1
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            return parse_fn(response) if parse_fn is not None else response
        except _JSONDecodeAIServiceError as exc:
            last_exc = exc
            if has_fallback:
                logger.warning(
                    "Gemini %s returned malformed JSON on model '%s' (%s); falling back to '%s'.",
                    action,
                    model_name,
                    exc,
                    models[idx + 1],
                )
                continue
            raise
        except AIServiceError:
            raise
        except Exception as exc:
            last_exc = exc
            if _is_invalid_key_error(exc):
                logger.error("Gemini %s failed with auth/key error on %s: %s", action, model_name, exc)
                raise _wrap_gemini_exception(action, exc) from exc

            if has_fallback and _is_transient_model_error(exc):
                logger.warning(
                    "Gemini %s failed on model '%s' (%s); falling back to '%s'.",
                    action,
                    model_name,
                    exc,
                    models[idx + 1],
                )
                continue

            logger.error("Gemini %s failed on model '%s': %s", action, model_name, exc)
            raise _wrap_gemini_exception(action, exc) from exc

    assert last_exc is not None
    if isinstance(last_exc, AIServiceError):
        raise last_exc
    raise _wrap_gemini_exception(action, last_exc) from last_exc


def get_genai_client(api_key: str | None = None) -> genai.Client:
    """Initialize and return a Google GenAI SDK client from configuration."""
    resolved_key = (api_key if api_key is not None else settings.gemini_api_key) or ""
    resolved_key = resolved_key.strip()
    if not resolved_key:
        raise AIConfigurationError(
            "GEMINI_API_KEY is missing or empty. "
            "Troubleshooting: Create a .env file in the project root (copy .env.example), "
            "set GEMINI_API_KEY=<your_google_ai_studio_key>, and restart the server."
        )
    # Fail fast at SDK level (attempts=1) so `_generate_content_resilient` handles model fallback immediately.
    http_options = types.HttpOptions(
        timeout=GEMINI_REQUEST_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    return genai.Client(api_key=resolved_key, http_options=http_options)


def _wrap_gemini_exception(action: str, exc: Exception) -> AIServiceError:
    """Translate raw Gemini SDK exceptions into actionable AIServiceError instances."""
    detail = str(exc)
    if _is_invalid_key_error(exc):
        return AIConfigurationError(
            f"GEMINI_API_KEY appears invalid or unauthorized while trying to {action}: {detail}. "
            "Troubleshooting: Verify your GEMINI_API_KEY in .env matches an active key in "
            "Google AI Studio, check for stray quotes or spaces, and ensure the Generative "
            "Language API is enabled."
        )
    return AIServiceError(
        f"Gemini request failed while trying to {action}: {detail}. "
        f"Troubleshooting: Check your network connectivity, quota/rate limits, and model "
        f"setting ('{settings.gemini_model}')."
    )


def _format_trends_for_prompt(trends: list[dict]) -> str:
    """Format up to the top 10 trend dictionaries into a numbered prompt block."""
    lines: list[str] = []
    for idx, item in enumerate(trends[:TOP_TRENDS_LIMIT], start=1):
        title = str(item.get("title") or "Untitled").strip()
        link = str(item.get("link") or "").strip()
        snippet = str(item.get("snippet") or "").strip()
        entry_parts = [f"{idx}. Title: {title}"]
        if link:
            entry_parts.append(f"   Link: {link}")
        if snippet:
            entry_parts.append(f"   Snippet: {snippet}")
        lines.append("\n".join(entry_parts))
    return "\n\n".join(lines)


def _parse_topic_angles_response(response: Any) -> list[dict]:
    """Validate structured Gemini output into a list of TopicAngle dictionaries."""
    parsed_payload = getattr(response, "parsed", None)
    if parsed_payload is not None:
        try:
            angles = _TOPIC_ANGLE_LIST_ADAPTER.validate_python(parsed_payload)
            return [angle.model_dump() for angle in angles]
        except ValidationError as exc:
            raise AIServiceError(f"Gemini returned invalid structured topic angles: {exc}") from exc

    raw_text = _strip_outer_markdown_fence(getattr(response, "text", None) or "")
    if not raw_text:
        raise AIServiceError("Gemini returned an empty response for topic angles.")

    try:
        decoded = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise _JSONDecodeAIServiceError(f"Gemini response was not valid JSON: {exc}") from exc

    if isinstance(decoded, dict) and "angles" in decoded:
        decoded = decoded["angles"]

    try:
        angles = _TOPIC_ANGLE_LIST_ADAPTER.validate_python(decoded)
    except ValidationError as exc:
        raise AIServiceError(f"Gemini JSON did not match TopicAngle schema: {exc}") from exc

    return [angle.model_dump() for angle in angles]


def _strip_outer_markdown_fence(text: str) -> str:
    """Remove an outer ```markdown ... ``` wrapper if the model added one."""
    stripped = text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group("body").strip()
    return stripped


def generate_topic_angles(
    trends: list[dict],
    niche: str = "Tech & Software",
) -> list[dict]:
    """Generate structured Substack post angles from the top 10 recent feed snippets.

    Args:
        trends: Feed item dicts (typically containing `title`, `link`, `snippet`).
        niche: Editorial niche used to frame topic pitches.

    Returns:
        List of dictionaries with `title`, `angle_type`, `hook`, and `thesis`.
    """
    if not trends:
        return []

    formatted_trends = _format_trends_for_prompt(trends)
    resolved_niche = (niche or "").strip() or "Tech & Software"

    prompt = (
        f"You are an editorial strategist for a Substack newsletter in the '{resolved_niche}' niche.\n"
        f"Analyze the following top {min(len(trends), TOP_TRENDS_LIMIT)} recent feed snippets and propose "
        f"between {MIN_TOPIC_ANGLES} and {MAX_TOPIC_ANGLES} distinct, high-signal Substack article angles "
        "(aim for 6 unique ideas spanning a balanced mix of 'contrarian', 'practical_breakdown', and "
        "'case_study'—do not stop at 3).\n\n"
        "Requirements for each angle:\n"
        "- title: Catchy, specific, non-clickbait title.\n"
        "- angle_type: Strictly one of 'contrarian', 'practical_breakdown', or 'case_study'.\n"
        "- hook: A sharp 2-sentence opening hook.\n"
        "- thesis: The core value proposition and takeaway for the reader.\n\n"
        "Recent Feed Snippets:\n"
        f"{formatted_trends}"
    )

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=list[TopicAngle],
        temperature=0.7,
        max_output_tokens=4096,
    )

    parsed_angles = _generate_content_resilient(
        contents=prompt,
        config=config,
        action="generate topic angles",
        parse_fn=_parse_topic_angles_response,
    )

    return parsed_angles[:MAX_TOPIC_ANGLES]


def _generate_markdown_text(
    prompt: str,
    system_instruction: str,
    action: str,
    empty_message: str,
    temperature: float = 0.7,
    top_p: float | None = None,
    max_output_tokens: int = 4096,
) -> str:
    """Invoke Gemini for Markdown text generation with shared error handling."""
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if top_p is not None:
        config_kwargs["top_p"] = top_p
    config = types.GenerateContentConfig(**config_kwargs)

    response = _generate_content_resilient(
        contents=prompt,
        config=config,
        action=action,
    )

    raw_output = getattr(response, "text", None) or ""
    cleaned_markdown = _strip_outer_markdown_fence(raw_output)
    if not cleaned_markdown:
        raise AIServiceError(empty_message)

    return cleaned_markdown


def humanize_draft(raw_draft: str, style_context: str | None = None) -> str:
    """Pass 2 editor: strip AI clichés, structural symmetry, and uniform cadence.

    Args:
        raw_draft: Unrefined Markdown draft produced by Pass 1.
        style_context: Optional author voice samples/guidelines to match cadence.

    Returns:
        Polished, human-sounding GitHub-flavored Markdown ready to publish.
    """
    cleaned_input = (raw_draft or "").strip()
    if not cleaned_input:
        raise ValueError("raw_draft must not be empty.")

    resolved_style = (style_context or "").strip()
    style_block = (
        f"[AUTHOR VOICE REFERENCE]\n{resolved_style}\n\n"
        if resolved_style
        else ""
    )
    banned_list = ", ".join(f'"{phrase}"' for phrase in PROHIBITED_CLICHES)

    prompt = (
        "Rewrite the draft below so it reads like an unedited human Substack post rather than LLM prose. "
        "Do NOT lightly copy-edit—actively break uniform AI rhythm, symmetrical phrasing, and predictable structure.\n\n"
        f"{style_block}"
        "Mandatory De-AI-ification & Burstiness Rules:\n"
        "1. KILL 'NOT X, IT'S Y' ANTITHESES: Delete or rewrite phrases like 'It doesn't reward A. It rewards B.', "
        "'You trade X for Y', or 'Treat X like A when it's actually B'. Just state the actual point plainly.\n"
        "2. KILL PARALLELISM & ANAPHORA: Never repeat sentence starters ('He optimized for... He optimized for...', "
        "'You become... You become...', 'We add... We spend...'). Break up neat 3-item lists and Path A / Path B setups.\n"
        "3. BREAK PARAGRAPH & SECTION SYMMETRY: Vary paragraph sizes unpredictably—mix a single blunt 1-sentence "
        "paragraph, an asymmetric 2-sentence note, and a longer 5-sentence concrete story. Do NOT put a bullet list "
        "in every section or make every section the same length.\n"
        "4. NO EM-DASHES (—) OR DRAMATIC APHORISMS: Replace ALL em-dashes with commas, periods, or normal parentheses. "
        "Delete corny metaphors ('invoice of progress', 'monument to cowardice') and LinkedIn-poster pull quotes.\n"
        "5. HIGH-BURSTINESS SPOKEN CADENCE: Use natural contractions (don't, isn't, it's, you'll, wasn't), occasional "
        "sentence fragments, mid-thought parenthetical asides, and plain transitions ('Look,', 'Anyway,', 'Turns out,') "
        "instead of stiff essay connectors ('In practice,', 'More importantly,', 'As a result,').\n"
        "6. PLAIN SUBHEADINGS & NO THROAT-CLEARING: Replace pompous 'The [Noun] of [Noun]' headers with plain "
        "conversational ones. Cut any sweeping opening thesis paragraph and drop straight into a concrete detail. "
        "Cut 'Next time you..., pause and ask yourself...' coaching wrap-ups; end on a blunt trade-off or observation.\n"
        f"7. BANNED WORDS: Never use any of: {banned_list}.\n"
        "8. PRESERVE SUBSTANCE & MARKDOWN: Keep the core argument, concrete details, ## subheadings, occasional bullets, "
        "and > pull quotes (rewritten to sound like a real blunt aside), around 800-1200 words.\n"
        "9. Output ONLY the rewritten Markdown—zero preamble or notes.\n\n"
        "[RAW DRAFT]\n"
        f"{cleaned_input}"
    )

    return _generate_markdown_text(
        prompt=prompt,
        system_instruction=HUMANIZE_SYSTEM_INSTRUCTION,
        action="humanize draft",
        empty_message="Gemini returned an empty humanized draft.",
        temperature=1.0,
        top_p=0.95,
    )


def draft_article(
    selected_angle: dict,
    style_context: str,
    custom_notes: str | None = None,
) -> str:
    """Draft and humanize an 800-1200 word GitHub-flavored Markdown Substack post.

    Runs a two-pass pipeline: Pass 1 drafts the article from the angle and style
    context; Pass 2 sends the raw draft through `humanize_draft` before returning.

    Args:
        selected_angle: Chosen angle dict (`title`, `angle_type`, `hook`, `thesis`).
        style_context: Writing samples or baseline style profile text.
        custom_notes: Optional user notes or specific editorial instructions.

    Returns:
        Clean, humanized GitHub-flavored Markdown article text without filler.
    """
    if not selected_angle or not isinstance(selected_angle, dict):
        raise ValueError("selected_angle must be a non-empty dictionary.")

    title = str(selected_angle.get("title") or "Untitled Post").strip()
    angle_type = str(selected_angle.get("angle_type") or "practical_breakdown").strip()
    hook = str(selected_angle.get("hook") or "").strip()
    thesis = str(selected_angle.get("thesis") or "").strip()

    resolved_style = (style_context or "").strip() or DEFAULT_STYLE_PROFILE
    resolved_notes = (custom_notes or "").strip()
    banned_list = ", ".join(f'"{phrase}"' for phrase in PROHIBITED_CLICHES)

    objective_lines = [
        f"Title: {title}",
        f"Angle Type: {angle_type}",
        f"Opening Hook: {hook or 'Open with a concrete observation grounded in the thesis.'}",
        f"Core Thesis: {thesis or 'Deliver a clear, actionable insight for technical readers.'}",
    ]
    if resolved_notes:
        objective_lines.append(f"Additional Author Notes: {resolved_notes}")

    prompt = (
        "[STYLE GUIDELINES & SAMPLES]\n"
        f"{resolved_style}\n\n"
        "[POST OBJECTIVE]\n"
        + "\n".join(objective_lines)
        + "\n\n"
        "Voice & Tone Rules:\n"
        "- Write with dry realism and plain spoken English as a peer who has broken things in production, not a corporate educator.\n"
        "- Use contractions naturally (don't, isn't, you'll) and short parenthetical asides instead of em-dashes (—).\n"
        "- Sentence variety: mix very short punchy lines (3-6 words) with descriptive compound sentences; never write 3 sentences of equal length in a row.\n"
        "- Avoid AI structural tics: no 'It's not X, it's Y' contrasts, no repetitive sentence starters, no 'Path A / Path B' textbook comparisons, and no pompous 'The [Noun] of [Noun]' subheadings.\n"
        "- Grounding: pair every abstract concept with a concrete scenario, tool, or edge case.\n"
        "- First-person authenticity: use personal pronouns (\"I noticed\", \"we built\", \"my take\") where natural.\n"
        "- No section-ending summaries, no rhetorical question openers (e.g. \"Have you ever wondered...?\"), and no coaching/inspirational conclusions ('Next time you..., pause and ask yourself...')—end on a practical trade-off, a lingering question, or a blunt observation.\n"
        f"- NEVER use banned filler or clichés: {banned_list}.\n\n"
        "Formatting & Length Requirements:\n"
        "- Write an 800-1200 word Substack article in GitHub-flavored Markdown.\n"
        "- Match the cadence and voice from [STYLE GUIDELINES & SAMPLES] alongside the Voice & Tone Rules above.\n"
        "- Structure the article with clear subheadings (##), scannable bullet points, and insightful pull quotes (>).\n"
        "- Output ONLY clean Markdown ready to publish—no preamble, sign-off commentary, or enclosing conversational filler."
    )

    raw_draft = _generate_markdown_text(
        prompt=prompt,
        system_instruction=DRAFT_SYSTEM_INSTRUCTION,
        action="draft article",
        empty_message="Gemini returned an empty article draft.",
        temperature=0.85,
    )
    return humanize_draft(raw_draft, style_context=resolved_style)
