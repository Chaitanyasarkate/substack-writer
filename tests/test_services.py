"""Unit tests for all service modules (RSS, Style, and AI services)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.services import ai_service
from app.services.ai_service import (
    AIConfigurationError,
    AIServiceError,
    TopicAngle,
    draft_article,
    generate_topic_angles,
    humanize_draft,
)
from app.services.rss_service import FEED_FETCH_TIMEOUT_SECONDS, fetch_feed_items, sanitize_html
from app.services.style_service import DEFAULT_STYLE_PROFILE, load_writing_samples


class TestAIService(unittest.TestCase):
    def test_missing_api_key_raises_ai_service_error(self) -> None:
        with patch.object(ai_service.settings, "gemini_api_key", None):
            with self.assertRaises(AIConfigurationError) as ctx:
                ai_service.get_genai_client()
        self.assertIn("Troubleshooting:", str(ctx.exception))

    def test_invalid_api_key_raises_configuration_error_with_advice(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = RuntimeError(
            "400 INVALID_ARGUMENT: API_KEY_INVALID. API key not valid."
        )
        with (
            patch.object(ai_service.settings, "gemini_api_key", "bad-key"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client),
        ):
            with self.assertRaises(AIConfigurationError) as ctx:
                generate_topic_angles([{"title": "Test", "snippet": "Snippet"}])
        self.assertIn("Troubleshooting:", str(ctx.exception))
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_initializes_genai_client_with_config_api_key(self) -> None:
        mock_client = MagicMock()
        with (
            patch.object(ai_service.settings, "gemini_api_key", "secret-key-xyz"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client) as client_cls,
        ):
            client = ai_service.get_genai_client()

        client_cls.assert_called_once()
        call_kwargs = client_cls.call_args.kwargs
        self.assertEqual(call_kwargs["api_key"], "secret-key-xyz")
        self.assertEqual(call_kwargs["http_options"].timeout, ai_service.GEMINI_REQUEST_TIMEOUT_MS)
        self.assertEqual(call_kwargs["http_options"].retry_options.attempts, 1)
        self.assertIs(client, mock_client)

    def test_generate_topic_angles_empty_trends_returns_empty_list(self) -> None:
        with patch("app.services.ai_service.genai.Client") as client_cls:
            result = generate_topic_angles([])
        self.assertEqual(result, [])
        client_cls.assert_not_called()

    def test_generate_topic_angles_sends_top_10_and_parses_structured_output(self) -> None:
        trends = [
            {
                "title": f"Trend {i}",
                "link": f"https://example.com/{i}",
                "snippet": f"Summary snippet {i}",
            }
            for i in range(1, 15)
        ]
        expected_angles = [
            TopicAngle(
                title="Why Small AI Agents Beat Monolithic Prompts",
                angle_type="contrarian",
                hook="Everyone keeps stuffing 50k tokens into one prompt. In production, smaller single-purpose steps win on latency and debuggability.",
                thesis="Show engineering teams how decomposing workflows reduces failure rates and API spend.",
            ),
            TopicAngle(
                title="Building an RSS-to-Newsletter Pipeline in Python",
                angle_type="practical_breakdown",
                hook="Most engineering blogs have great ideas buried under noisy feeds. A 150-line Python pipeline can turn them into structured editorial briefs.",
                thesis="Step-by-step architecture for ingesting, sanitizing, and synthesizing technical feeds.",
            ),
        ]
        mock_response = SimpleNamespace(parsed=expected_angles, text=None)
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with (
            patch.object(ai_service.settings, "gemini_api_key", "fake-key"),
            patch.object(ai_service.settings, "gemini_model", "gemini-3.5-flash-lite"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client),
        ):
            result = generate_topic_angles(trends, niche="Developer Tools")

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["angle_type"], "contrarian")
        self.assertEqual(result[1]["angle_type"], "practical_breakdown")

        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-3.5-flash-lite")
        self.assertIn("Developer Tools", call_kwargs["contents"])
        self.assertIn("between 5 and 6", call_kwargs["contents"])
        self.assertIn("Trend 10", call_kwargs["contents"])
        self.assertNotIn("Trend 11", call_kwargs["contents"])
        self.assertEqual(call_kwargs["config"].response_mime_type, "application/json")
        self.assertGreaterEqual(call_kwargs["config"].max_output_tokens, 4096)

    def test_generate_topic_angles_falls_back_to_json_text_parsing(self) -> None:
        payload = [
            {
                "title": "How Stripe Kept Latency Predictable at Scale",
                "angle_type": "case_study",
                "hook": "Tail latency kills developer trust faster than missing features. Stripe's queue isolation pattern offers a concrete blueprint.",
                "thesis": "Lessons from real-world backpressure and queue shedding patterns.",
            }
        ]
        mock_response = SimpleNamespace(parsed=None, text=f"```json\n{json.dumps(payload)}\n```")
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with (
            patch.object(ai_service.settings, "gemini_api_key", "fake-key"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client),
        ):
            result = generate_topic_angles([{"title": "Queue isolation", "snippet": "Latency post"}])

        self.assertEqual(result, payload)

    def test_generate_topic_angles_retries_next_model_on_truncated_json(self) -> None:
        valid_payload = [
            {
                "title": "Why SQLite Wins Early",
                "angle_type": "contrarian",
                "hook": "Sentence one. Sentence two.",
                "thesis": "Single-node simplicity beats premature clustering.",
            }
        ]
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(parsed=None, text='[{"title": "Cut off'),
            SimpleNamespace(parsed=None, text=json.dumps(valid_payload)),
        ]

        with (
            patch.object(ai_service.settings, "gemini_api_key", "fake-key"),
            patch.object(ai_service.settings, "gemini_model", "gemini-3.1-flash-lite"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client),
        ):
            result = generate_topic_angles([{"title": "SQLite", "snippet": "WAL mode"}])

        self.assertEqual(result, valid_payload)
        self.assertEqual(mock_client.models.generate_content.call_count, 2)

    def test_generate_topic_angles_rejects_invalid_angle_type(self) -> None:
        bad_payload = [
            {
                "title": "Invalid Angle",
                "angle_type": "listicle",
                "hook": "Sentence one. Sentence two.",
                "thesis": "Not allowed.",
            }
        ]
        mock_response = SimpleNamespace(parsed=None, text=json.dumps(bad_payload))
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with (
            patch.object(ai_service.settings, "gemini_api_key", "fake-key"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client),
        ):
            with self.assertRaises(AIServiceError):
                generate_topic_angles([{"title": "Item", "snippet": "Text"}])

    def test_draft_article_builds_prompt_sections_and_strips_outer_fence(self) -> None:
        raw_draft_markdown = (
            "## Why Simpler Pipelines Last\n\n"
            "In today's fast-paced world, teams delve into complex systems.\n\n"
            "> Reliability comes from boring interfaces."
        )
        humanized_markdown = (
            "## Why Simpler Pipelines Last\n\n"
            "Most teams over-engineer ingestion. Keep it boring.\n\n"
            "> Reliability comes from boring interfaces.\n\n"
            "- Keep prompts modular\n"
            "- Validate outputs early"
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(text=f"```markdown\n{raw_draft_markdown}\n```"),
            SimpleNamespace(text=f"```markdown\n{humanized_markdown}\n```"),
        ]

        angle = {
            "title": "Why Simpler Pipelines Last",
            "angle_type": "practical_breakdown",
            "hook": "Complex AI pipelines break quietly. Simple ones tell you why they failed.",
            "thesis": "A minimalist architecture for dependable LLM content workflows.",
        }

        with (
            patch.object(ai_service.settings, "gemini_api_key", "fake-key"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client),
        ):
            article = draft_article(angle, "Short sentences. Direct engineering voice.")

        self.assertEqual(article, humanized_markdown)
        self.assertEqual(mock_client.models.generate_content.call_count, 2)

        pass1_kwargs = mock_client.models.generate_content.call_args_list[0].kwargs
        prompt_sent = pass1_kwargs["contents"]
        system_instruction = pass1_kwargs["config"].system_instruction
        self.assertIn("candid Substack newsletter", system_instruction)
        self.assertIn("dry realism", prompt_sent)
        self.assertIn("[STYLE GUIDELINES & SAMPLES]", prompt_sent)
        self.assertIn("[POST OBJECTIVE]", prompt_sent)
        self.assertIn("800-1200 word", prompt_sent)
        self.assertIn("##", prompt_sent)
        self.assertIn("3-6 words", prompt_sent)
        self.assertIn("I noticed", prompt_sent)
        for banned in (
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
        ):
            self.assertIn(banned, prompt_sent)

        pass2_kwargs = mock_client.models.generate_content.call_args_list[1].kwargs
        humanize_prompt = pass2_kwargs["contents"]
        self.assertIn("[AUTHOR VOICE REFERENCE]", humanize_prompt)
        self.assertIn("Short sentences. Direct engineering voice.", humanize_prompt)
        self.assertIn("[RAW DRAFT]", humanize_prompt)
        self.assertIn(raw_draft_markdown, humanize_prompt)
        self.assertIn("throat-clearing", humanize_prompt.lower())
        self.assertIn("not x, it's y", humanize_prompt.lower())
        self.assertIn("em-dashes", humanize_prompt.lower())
        self.assertIn("contractions", humanize_prompt.lower())
        self.assertIn("line-editor", pass2_kwargs["config"].system_instruction)
        self.assertEqual(pass2_kwargs["config"].temperature, 1.0)
        self.assertEqual(pass2_kwargs["config"].top_p, 0.95)

    def test_humanize_draft_requires_non_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            humanize_draft("   ")

    def test_humanize_draft_empty_model_response_raises_ai_service_error(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text="  ")

        with (
            patch.object(ai_service.settings, "gemini_api_key", "fake-key"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client),
        ):
            with self.assertRaises(AIServiceError):
                humanize_draft("## Draft\n\nSome content.")

    def test_draft_article_requires_non_empty_angle(self) -> None:
        with self.assertRaises(ValueError):
            draft_article({}, DEFAULT_STYLE_PROFILE)

    def test_draft_article_wraps_sdk_failure(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = RuntimeError("429 quota exceeded")

        with (
            patch.object(ai_service.settings, "gemini_api_key", "fake-key"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client),
        ):
            with self.assertRaises(AIServiceError):
                draft_article({"title": "Test", "thesis": "Test thesis"}, "")

    def test_transient_503_falls_back_to_secondary_model(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            RuntimeError("503 UNAVAILABLE: high demand"),
            SimpleNamespace(text="## Fallback Success\n\nRecovered cleanly."),
        ]

        with (
            patch.object(ai_service.settings, "gemini_api_key", "fake-key"),
            patch.object(ai_service.settings, "gemini_model", "gemini-3.1-flash-lite"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client),
        ):
            output = humanize_draft("## Raw\n\nDraft text.")

        self.assertEqual(output, "## Fallback Success\n\nRecovered cleanly.")
        self.assertEqual(
            mock_client.models.generate_content.call_args_list[0].kwargs["model"],
            "gemini-3.1-flash-lite",
        )
        self.assertEqual(
            mock_client.models.generate_content.call_args_list[1].kwargs["model"],
            "gemini-3.5-flash-lite",
        )

    def test_transient_504_deadline_exceeded_falls_back(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            RuntimeError("504 DEADLINE_EXCEEDED: Deadline expired before operation could complete."),
            SimpleNamespace(text="## Recovered Draft\n\nFast fallback worked."),
        ]

        with (
            patch.object(ai_service.settings, "gemini_api_key", "fake-key"),
            patch.object(ai_service.settings, "gemini_model", "gemini-3.5-flash"),
            patch("app.services.ai_service.genai.Client", return_value=mock_client),
        ):
            output = humanize_draft("## Raw\n\nDraft text.")

        self.assertEqual(output, "## Recovered Draft\n\nFast fallback worked.")
        self.assertEqual(
            mock_client.models.generate_content.call_args_list[0].kwargs["model"],
            "gemini-3.5-flash",
        )
        self.assertEqual(
            mock_client.models.generate_content.call_args_list[1].kwargs["model"],
            "gemini-3.1-flash-lite",
        )


class TestRssAndStyleServices(unittest.TestCase):
    def test_rss_sanitize_and_fetch_graceful_handling(self) -> None:
        self.assertEqual(
            sanitize_html("<p>Clean <b>HTML</b></p><style>body{}</style>"),
            "Clean HTML",
        )
        fake_feed = {
            "bozo": False,
            "entries": [
                {
                    "title": "Tech News",
                    "link": "https://example.com/news",
                    "summary": "<p>Key <em>takeaway</em> here.</p>",
                }
            ],
        }
        with (
            patch("app.services.rss_service._fetch_feed_bytes", return_value=b"<rss/>") as mock_fetch,
            patch("app.services.rss_service.feedparser.parse", return_value=fake_feed),
        ):
            items = fetch_feed_items(["https://example.com/rss"], limit_per_feed=5)
        mock_fetch.assert_called_once_with(
            "https://example.com/rss",
            timeout_seconds=FEED_FETCH_TIMEOUT_SECONDS,
        )
        self.assertEqual(FEED_FETCH_TIMEOUT_SECONDS, 5.0)
        self.assertEqual(
            items,
            [{"title": "Tech News", "link": "https://example.com/news", "snippet": "Key takeaway here."}],
        )

    def test_rss_enforces_five_second_timeout_on_urlopen(self) -> None:
        mock_resp = MagicMock()
        mock_resp.__enter__.return_value.read.return_value = b"<rss/>"
        with (
            patch("app.services.rss_service.urllib.request.urlopen", return_value=mock_resp) as mock_open,
            patch("app.services.rss_service.feedparser.parse", return_value={"bozo": False, "entries": []}),
        ):
            fetch_feed_items(["https://slow.example.com/rss"])
        self.assertEqual(mock_open.call_args.kwargs["timeout"], 5.0)

    def test_style_service_fallback_and_loading(self) -> None:
        self.assertEqual(load_writing_samples("missing/dir"), DEFAULT_STYLE_PROFILE)
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "sample.md").write_text("# Voice\nCrisp prose.", encoding="utf-8")
            combined = load_writing_samples(tmpdir)
            self.assertIn("=== WRITING SAMPLE 1: sample.md ===", combined)
            self.assertIn("Crisp prose.", combined)


if __name__ == "__main__":
    unittest.main()
