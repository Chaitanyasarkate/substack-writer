"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"


def _read_env_str(name: str, default: str | None = None) -> str | None:
    """Return a stripped environment variable value, or `default` if unset/blank."""
    raw = os.getenv(name)
    if raw is None:
        return default
    cleaned = raw.strip()
    return cleaned if cleaned else default


class Settings(BaseModel):
    """Runtime settings for the Substack AI Post Writer."""

    gemini_api_key: str | None = Field(
        default=None,
        description="Google Gemini API key loaded from GEMINI_API_KEY.",
    )
    gemini_model: str = Field(
        default=DEFAULT_GEMINI_MODEL,
        description="Default Gemini model identifier.",
    )

    @property
    def has_gemini_api_key(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key)


def load_settings(env_path: str | Path | None = None) -> Settings:
    """Load configuration from `.env` (if present) and process environment.

    Missing `.env` files and missing `GEMINI_API_KEY` values are handled
    gracefully without raising errors at import or startup time.
    """
    if env_path is not None:
        path = Path(env_path)
        if path.is_file():
            load_dotenv(dotenv_path=path, override=False)
        else:
            logger.debug("Optional env file not found at %s; using process environment.", path)
    else:
        load_dotenv(override=False)

    api_key = _read_env_str("GEMINI_API_KEY", default=None)
    if api_key is None:
        logger.warning(
            "GEMINI_API_KEY is not set. Gemini-powered features will remain disabled until configured."
        )

    model = _read_env_str("GEMINI_MODEL", default=DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL

    return Settings(
        gemini_api_key=api_key,
        gemini_model=model,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached `Settings` instance."""
    return load_settings()


settings = get_settings()
