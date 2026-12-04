"""Unit tests for Phase 1 modules: config, rss_service, and style_service."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import DEFAULT_GEMINI_MODEL, load_settings
from app.services.rss_service import fetch_feed_items, sanitize_html
from app.services.style_service import DEFAULT_STYLE_PROFILE, load_writing_samples


class TestConfig(unittest.TestCase):
    def test_missing_env_file_and_missing_api_key_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_env = Path(tmpdir) / ".env.does_not_exist"
            with patch.dict(os.environ, {}, clear=True):
                cfg = load_settings(env_path=missing_env)
                self.assertIsNone(cfg.gemini_api_key)
                self.assertFalse(cfg.has_gemini_api_key)
                self.assertEqual(cfg.gemini_model, DEFAULT_GEMINI_MODEL)
                self.assertEqual(cfg.gemini_model, "gemini-3.5-flash-lite")

    def test_loads_from_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text(
                "GEMINI_API_KEY=test-key-123\nGEMINI_MODEL=gemini-2.5-pro\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                cfg = load_settings(env_path=env_file)
                self.assertEqual(cfg.gemini_api_key, "test-key-123")
                self.assertTrue(cfg.has_gemini_api_key)
                self.assertEqual(cfg.gemini_model, "gemini-2.5-pro")


class TestRssService(unittest.TestCase):
    def test_sanitize_html_strips_tags_scripts_and_unescapes(self) -> None:
        raw = (
            "<p>Hello &amp; <strong>welcome</strong></p>"
            "<script>alert('xss')</script>"
            "<div>Second&nbsp;paragraph</div>"
        )
        cleaned = sanitize_html(raw)
        self.assertEqual(cleaned, "Hello & welcome Second paragraph")

    def test_fetch_feed_items_handles_errors_and_sanitizes(self) -> None:
        sample_parsed = {
            "bozo": False,
            "entries": [
                {
                    "title": "AI &amp; <em>Writing</em>",
                    "link": " https://example.com/post-1 ",
                    "summary": "<p>First <b>paragraph</b>.</p><p>Second paragraph.</p>",
                },
                {
                    "title": "Second Post",
                    "link": "https://example.com/post-2",
                    "content": [{"value": "<div>Full <i>content</i> body</div>"}],
                },
                {
                    "title": "Third Post",
                    "link": "https://example.com/post-3",
                    "summary": "Ignored due to limit",
                },
            ],
        }

        def fake_fetch_bytes(url: str, timeout_seconds: float = 5.0) -> bytes:
            self.assertEqual(timeout_seconds, 5.0)
            if "broken" in url:
                raise TimeoutError("timed out after 5s")
            if "bozo" in url:
                return b"<rss><invalid"
            return b"<rss></rss>"

        def fake_parse(payload: bytes):
            if b"invalid" in payload:
                return {"bozo": True, "bozo_exception": ValueError("bad xml"), "entries": []}
            return sample_parsed

        with (
            patch("app.services.rss_service._fetch_feed_bytes", side_effect=fake_fetch_bytes),
            patch("app.services.rss_service.feedparser.parse", side_effect=fake_parse),
        ):
            items = fetch_feed_items(
                [
                    "https://broken.example.com/rss",
                    "https://bozo.example.com/rss",
                    "https://valid.example.com/rss",
                ],
                limit_per_feed=2,
            )

        self.assertEqual(len(items), 2)
        self.assertEqual(
            items[0],
            {
                "title": "AI & Writing",
                "link": "https://example.com/post-1",
                "snippet": "First paragraph. Second paragraph.",
            },
        )
        self.assertEqual(
            items[1],
            {
                "title": "Second Post",
                "link": "https://example.com/post-2",
                "snippet": "Full content body",
            },
        )


class TestStyleService(unittest.TestCase):
    def test_missing_directory_returns_fallback(self) -> None:
        result = load_writing_samples("nonexistent/folder/path")
        self.assertEqual(result, DEFAULT_STYLE_PROFILE)

    def test_empty_directory_returns_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "notes.txt").write_text("Not markdown", encoding="utf-8")
            result = load_writing_samples(tmpdir)
            self.assertEqual(result, DEFAULT_STYLE_PROFILE)

    def test_combines_markdown_samples_with_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "b_second.md").write_text("Second essay text.", encoding="utf-8")
            (Path(tmpdir) / "a_first.md").write_text("First essay text.", encoding="utf-8")
            (Path(tmpdir) / "empty.md").write_text("   \n ", encoding="utf-8")

            result = load_writing_samples(tmpdir)
            self.assertIn("=== WRITING SAMPLE 1: a_first.md ===", result)
            self.assertIn("First essay text.", result)
            self.assertIn("=== WRITING SAMPLE 2: b_second.md ===", result)
            self.assertIn("Second essay text.", result)
            self.assertNotIn("empty.md", result)


if __name__ == "__main__":
    unittest.main()
