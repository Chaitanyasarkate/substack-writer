"""Integration tests for FastAPI routes and Pydantic schemas."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.routes import api as api_module
from app.schemas.post_schema import (
    DraftRequest,
    DraftResponse,
    TopicAngle,
    TopicRequest,
    TopicResponse,
)
from app.services.ai_service import AIConfigurationError, AIServiceError


class TestSchemas(unittest.TestCase):
    def test_topic_and_draft_schemas(self) -> None:
        req = TopicRequest(niche="AI Systems")
        self.assertIsNone(req.feed_urls)
        self.assertEqual(req.niche, "AI Systems")

        angle = TopicAngle(
            title="Why Boring Queues Win",
            angle_type="contrarian",
            hook="Sentence one. Sentence two.",
            thesis="Simpler architectures fail less.",
        )
        topic_resp = TopicResponse(topics=[angle])
        self.assertEqual(len(topic_resp.topics), 1)

        draft_req = DraftRequest(selected_angle=angle, custom_notes="Focus on Postgres.")
        self.assertEqual(draft_req.custom_notes, "Focus on Postgres.")

        draft_resp = DraftResponse(
            markdown_content="## Heading\n\nBody text.",
            word_count=4,
            title=angle.title,
        )
        self.assertEqual(draft_resp.word_count, 4)


class TestApiRoutes(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_root_serves_frontend_and_cors_headers(self) -> None:
        response = self.client.get("/", headers={"Origin": "https://example.com"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("Substack AI Post Writer", response.text)
        self.assertIn("ClipboardItem", response.text)
        self.assertIn("text/html", response.text)
        self.assertIn("text/plain", response.text)
        self.assertEqual(response.headers.get("access-control-allow-origin"), "*")

    def test_post_topics_success_and_default_feeds(self) -> None:
        mock_trends = [
            {
                "title": "Latency Matters",
                "link": "https://news.ycombinator.com/item?id=1",
                "snippet": "A breakdown of p99 latency.",
            }
        ]
        mock_angles = [
            {
                "title": "Stop Ignoring Tail Latency",
                "angle_type": "practical_breakdown",
                "hook": "Averages lie. Your users feel the 99th percentile.",
                "thesis": "How to measure and isolate p99 bottlenecks.",
            }
        ]

        with (
            patch("app.routes.api.fetch_feed_items", return_value=mock_trends) as mock_fetch,
            patch("app.routes.api.generate_topic_angles", return_value=mock_angles) as mock_gen,
        ):
            response = self.client.post("/api/topics", json={"niche": "Backend Engineering"})

        self.assertEqual(response.status_code, 200)
        mock_fetch.assert_called_once_with(list(api_module.DEFAULT_FEED_URLS))
        mock_gen.assert_called_once_with(mock_trends, niche="Backend Engineering")
        body = response.json()
        self.assertEqual(body["topics"], mock_angles)

    def test_post_topics_custom_feeds_and_missing_or_invalid_key_500(self) -> None:
        with (
            patch("app.routes.api.fetch_feed_items", return_value=[{"title": "T", "snippet": "S"}]) as mock_fetch,
            patch(
                "app.routes.api.generate_topic_angles",
                side_effect=AIConfigurationError(
                    "GEMINI_API_KEY is missing or empty. Troubleshooting: Set GEMINI_API_KEY in .env."
                ),
            ),
        ):
            response = self.client.post(
                "/api/topics",
                json={"feed_urls": ["https://example.com/feed.xml"], "niche": "Tech"},
            )

        mock_fetch.assert_called_once_with(["https://example.com/feed.xml"])
        self.assertEqual(response.status_code, 500)
        self.assertIn("Troubleshooting:", response.json()["detail"])

    def test_post_draft_invalid_key_returns_500_with_troubleshooting(self) -> None:
        angle_payload = {
            "title": "Valid Title",
            "angle_type": "contrarian",
            "hook": "Hook.",
            "thesis": "Thesis.",
        }
        with patch(
            "app.routes.api.draft_article",
            side_effect=AIConfigurationError(
                "GEMINI_API_KEY appears invalid. Troubleshooting: Verify your key in .env."
            ),
        ):
            response = self.client.post("/api/draft", json={"selected_angle": angle_payload})

        self.assertEqual(response.status_code, 500)
        self.assertIn("Troubleshooting:", response.json()["detail"])

    def test_post_draft_generates_and_saves_markdown_file(self) -> None:
        markdown_body = "## Why Small Tools Scale\n\nConcise engineering analysis.\n\n> Keep it simple."
        angle_payload = {
            "title": "Why Small Tools Scale: A Field Guide!",
            "angle_type": "case_study",
            "hook": "Big platforms start small. Most die when they forget why.",
            "thesis": "Practical patterns from teams running lean stacks.",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            drafts_dir = Path(tmpdir) / "drafts"
            samples_dir = Path(tmpdir) / "samples"
            tmp_root = Path(tmpdir) / "tmp_fallback"
            samples_dir.mkdir(parents=True)
            (samples_dir / "voice.md").write_text("Write crisply.", encoding="utf-8")

            with (
                patch.object(api_module, "DRAFTS_DIR", drafts_dir),
                patch.object(api_module, "SAMPLES_DIR", samples_dir),
                patch.object(api_module, "TMP_STORAGE_ROOT", tmp_root),
                patch("app.routes.api.draft_article", return_value=markdown_body) as mock_draft,
            ):
                response = self.client.post(
                    "/api/draft",
                    json={
                        "selected_angle": angle_payload,
                        "custom_notes": "Mention SQLite.",
                    },
                )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["markdown_content"], markdown_body)
            self.assertEqual(data["word_count"], len(markdown_body.split()))
            self.assertEqual(data["title"], angle_payload["title"])

            mock_draft.assert_called_once()
            call_args = mock_draft.call_args
            self.assertIn("Write crisply.", call_args.args[1])
            self.assertEqual(call_args.kwargs["custom_notes"], "Mention SQLite.")

            saved_files = list(drafts_dir.glob("*_why-small-tools-scale-a-field-guide.md"))
            self.assertEqual(len(saved_files), 1)
            self.assertEqual(saved_files[0].read_text(encoding="utf-8"), markdown_body)

    def test_samples_list_and_upload_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            samples_dir = Path(tmpdir) / "samples"
            tmp_root = Path(tmpdir) / "tmp_fallback"
            with (
                patch.object(api_module, "SAMPLES_DIR", samples_dir),
                patch.object(api_module, "TMP_STORAGE_ROOT", tmp_root),
            ):
                # Missing directory returns empty list gracefully
                empty_resp = self.client.get("/api/samples")
                self.assertEqual(empty_resp.status_code, 200)
                self.assertEqual(empty_resp.json(), {"samples": []})

                # Upload sample with path traversal attempt -> sanitized to basename
                create_resp = self.client.post(
                    "/api/samples",
                    json={
                        "filename": "../../my_voice",
                        "content": "# Tone\nDirect and analytical.",
                    },
                )
                self.assertEqual(create_resp.status_code, 201)
                self.assertEqual(create_resp.json()["filename"], "my_voice.md")
                self.assertTrue((samples_dir / "my_voice.md").is_file())

                # List now includes the uploaded sample
                list_resp = self.client.get("/api/samples")
                self.assertEqual(list_resp.status_code, 200)
                samples = list_resp.json()["samples"]
                self.assertEqual(len(samples), 1)
                self.assertEqual(samples[0]["filename"], "my_voice.md")

                # Empty content rejected
                bad_resp = self.client.post(
                    "/api/samples",
                    json={"filename": "blank.md", "content": "   "},
                )
                self.assertEqual(bad_resp.status_code, 400)

    def test_read_only_primary_storage_falls_back_to_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Point primary SAMPLES_DIR to a file so mkdir fails with OSError, simulating read-only FS
            blocking_file = Path(tmpdir) / "readonly_blocker"
            blocking_file.write_text("x", encoding="utf-8")
            tmp_root = Path(tmpdir) / "tmp_fallback"

            with (
                patch.object(api_module, "SAMPLES_DIR", blocking_file / "samples"),
                patch.object(api_module, "TMP_STORAGE_ROOT", tmp_root),
            ):
                resp = self.client.post(
                    "/api/samples",
                    json={"filename": "serverless.md", "content": "Short sentences."},
                )
                self.assertEqual(resp.status_code, 201)
                self.assertTrue((tmp_root / "samples" / "serverless.md").is_file())

                list_resp = self.client.get("/api/samples")
                self.assertEqual(list_resp.status_code, 200)
                self.assertEqual(list_resp.json()["samples"][0]["filename"], "serverless.md")


if __name__ == "__main__":
    unittest.main()
