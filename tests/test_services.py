"""Unit and Streamlit AppTest smoke tests for CertiPost."""

from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import fitz
import httpx
from openai import APIStatusError, AuthenticationError, BadRequestError, NotFoundError, RateLimitError
from streamlit.testing.v1 import AppTest

APP_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import services  # noqa: E402


def _make_response(text: str | None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def _http_response(status_code: int, body: dict | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return httpx.Response(
        status_code=status_code,
        json=body or {"error": {"message": "err"}},
        request=req,
    )


class TestServices(unittest.TestCase):
    def test_resolve_openrouter_config_rejects_placeholders_and_retired_model(self):
        cfg = services.resolve_openrouter_config(
            secrets={
                "openai": {
                    "api_key": "sk-or-v1-REPLACE_WITH_YOUR_OPENROUTER_API_KEY",
                    "base_url": "https://openrouter.ai/api/v1/",
                    "model": "mistralai/mixtral-8x7b-instruct",
                }
            },
            env={},
        )
        self.assertFalse(cfg.is_valid)
        self.assertEqual(cfg.base_url, "https://openrouter.ai/api/v1")
        self.assertIsNone(cfg.configured_model)

    def test_resolve_openrouter_config_precedence(self):
        cfg = services.resolve_openrouter_config(
            secrets={"openai": {"api_key": "sk-or-secret", "base_url": "https://openrouter.ai/api/v1"}},
            override_api_key="sk-or-override",
            env={"OPENROUTER_API_KEY": "sk-or-env"},
        )
        self.assertTrue(cfg.is_valid)
        self.assertEqual(cfg.api_key, "sk-or-override")

    def test_get_candidate_models_filters_retired_and_text_only_for_vision(self):
        text_candidates = services.get_candidate_models(
            configured_model="mistralai/mixtral-8x7b-instruct",
            require_vision=False,
        )
        self.assertNotIn("mistralai/mixtral-8x7b-instruct", text_candidates)
        self.assertEqual(text_candidates[0], "google/gemma-4-26b-a4b-it:free")
        self.assertIn("mistralai/mistral-small-3.2-24b-instruct", text_candidates)

        vision_candidates = services.get_candidate_models(require_vision=True)
        self.assertTrue(all("nemotron-3.5-lightning" not in m for m in vision_candidates))
        self.assertIn("google/gemma-4-26b-a4b-it:free", vision_candidates)

    def test_generate_ai_content_retries_without_effort_none_if_reasoning_mandatory(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            BadRequestError("Reasoning is mandatory for this endpoint", response=_http_response(400), body=None),
            _make_response("Fast post!"),
        ]
        text, used = services.generate_ai_content(
            client=mock_client,
            messages=[{"role": "user", "content": "hi"}],
            candidate_models=["m1:free"],
            allow_dynamic_fallback=False,
        )
        self.assertEqual(text, "Fast post!")
        self.assertEqual(used, "m1:free")
        self.assertEqual(mock_client.chat.completions.create.call_count, 2)

    def test_generate_ai_content_falls_back_on_404_429_and_empty_response(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            NotFoundError("retired", response=_http_response(404), body=None),
            RateLimitError("rate limited", response=_http_response(429), body=None),
            _make_response("   "),
            _make_response("Awesome LinkedIn post!"),
        ]

        text, used = services.generate_ai_content(
            client=mock_client,
            messages=[{"role": "user", "content": "hi"}],
            candidate_models=["m1:free", "m2:free", "m3:free", "m4:free"],
            allow_dynamic_fallback=False,
        )
        self.assertEqual(text, "Awesome LinkedIn post!")
        self.assertEqual(used, "m4:free")
        self.assertEqual(mock_client.chat.completions.create.call_count, 4)

    def test_generate_ai_content_raises_immediately_on_401(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = AuthenticationError(
            "User not found.", response=_http_response(401), body=None
        )

        with self.assertRaises(services.OpenRouterAuthError):
            services.generate_ai_content(
                client=mock_client,
                messages=[{"role": "user", "content": "hi"}],
                candidate_models=["m1:free", "m2:free"],
                allow_dynamic_fallback=False,
            )
        self.assertEqual(mock_client.chat.completions.create.call_count, 1)

    def test_generate_ai_content_skips_paid_after_402_and_uses_free(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            APIStatusError("No credits", response=_http_response(402), body=None),
            _make_response("Generated with free fallback"),
        ]

        text, used = services.generate_ai_content(
            client=mock_client,
            messages=[{"role": "user", "content": "hi"}],
            candidate_models=["paid-1", "paid-2", "free-1:free"],
            allow_dynamic_fallback=False,
        )
        self.assertEqual(text, "Generated with free fallback")
        self.assertEqual(used, "free-1:free")
        self.assertEqual(mock_client.chat.completions.create.call_count, 2)

    def test_generate_ai_content_dynamic_live_model_discovery_fallback(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            NotFoundError("gone", response=_http_response(404), body=None),
            _make_response("Dynamic model worked!"),
        ]

        with patch("services.fetch_live_openrouter_models", return_value=["live/new-model:free"]) as mock_fetch:
            text, used = services.generate_ai_content(
                client=mock_client,
                messages=[{"role": "user", "content": "hi"}],
                candidate_models=["static-gone:free"],
                allow_dynamic_fallback=True,
            )
        mock_fetch.assert_called_once()
        self.assertEqual(text, "Dynamic model worked!")
        self.assertEqual(used, "live/new-model:free")

    def test_calculate_certification_score_picks_highest_keyword_and_2026_bonus(self):
        score = services.calculate_certification_score(
            "Certificate in Google Cloud and Machine Learning, Issued Dec 2026"
        )
        self.assertEqual(score, 95)

        mysql_score = services.calculate_certification_score(
            "Database Creation and Modeling using MYSQL Workbench - Coursera 2026"
        )
        self.assertEqual(mysql_score, 75)

    def test_pdf_text_and_image_extraction_with_real_pdf(self):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Certificate of Completion: Python & AWS 2026")
        pdf_bytes = doc.tobytes()
        doc.close()

        extracted = services.extract_text_from_pdf_bytes(pdf_bytes)
        self.assertIn("Python & AWS 2026", extracted)

        images = services.render_pdf_to_images(pdf_bytes, zoom=2.0)
        self.assertEqual(len(images), 1)
        self.assertTrue(images[0].startswith(b"\x89PNG"))

    def test_validate_and_decode_project_file(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            services.validate_and_decode_project_file(b"")

        with self.assertRaisesRegex(ValueError, "Binary"):
            services.validate_and_decode_project_file(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

        decoded, truncated = services.validate_and_decode_project_file(b"print('hello')\n")
        self.assertEqual(decoded, "print('hello')\n")
        self.assertFalse(truncated)

        decoded_long, truncated_long = services.validate_and_decode_project_file(b"a" * 30000, max_chars=100)
        self.assertEqual(len(decoded_long), 100)
        self.assertTrue(truncated_long)

    def test_build_linkedin_share_url_encodes_special_chars(self):
        url = services.build_linkedin_share_url("Earned #MySQL & 'Cloud' cert!\nNew line 🚀")
        self.assertTrue(url.startswith("https://www.linkedin.com/shareArticle?"))
        self.assertIn("%23MySQL", url)
        self.assertIn("%26", url)
        self.assertNotIn("'", url)


class TestStreamlitAppSmoke(unittest.TestCase):
    def test_homepage_and_page_navigation(self):
        at = AppTest.from_file(str(APP_ROOT / "main.py"), default_timeout=15)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions on Homepage: {at.exception}")
        self.assertEqual(at.session_state["page"], "Homepage")

        # Navigate to LinkedIn Post page
        linkedin_btns = [b for b in at.button if "LinkedIn Post" in b.label]
        self.assertEqual(len(linkedin_btns), 1)
        linkedin_btns[0].click().run()
        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions on LinkedIn page: {at.exception}")
        self.assertEqual(at.session_state["page"], "LinkedIn Post")

        # Back to Homepage
        back_btns = [b for b in at.button if "Back" in b.label]
        self.assertEqual(len(back_btns), 1)
        back_btns[0].click().run()
        self.assertEqual(at.session_state["page"], "Homepage")

        # Navigate to GitHub ReadMe page
        github_btns = [b for b in at.button if "GitHub ReadMe" in b.label]
        self.assertEqual(len(github_btns), 1)
        github_btns[0].click().run()
        self.assertEqual(len(at.exception), 0, f"Unexpected exceptions on GitHub page: {at.exception}")
        self.assertEqual(at.session_state["page"], "GitHub Read Me")

        # Verify centered button CSS, loading button styles, and removal of custom model/key inputs
        html_blobs = "\n".join(m.value for m in at.markdown)
        self.assertIn("certipost-loading-btn", html_blobs)
        self.assertIn("justify-content: center", html_blobs)
        input_labels = [ti.label for ti in at.text_input]
        self.assertFalse(any("Custom OpenRouter Model ID" in lbl for lbl in input_labels))
        self.assertFalse(any("Override OpenRouter API Key" in lbl for lbl in input_labels))
        self.assertTrue(any("Custom Model ID" not in opt for opt in at.selectbox[0].options))

    def test_github_upload_flow_and_buttons(self):
        at = AppTest.from_file(str(APP_ROOT / "main.py"), default_timeout=15)
        at.run()
        github_btns = [b for b in at.button if "GitHub ReadMe" in b.label]
        github_btns[0].click().run()

        with patch(
            "services.generate_ai_content",
            return_value=("# My Sample README\n\nGenerated cleanly.", "google/gemma-4-26b-a4b-it:free"),
        ):
            at.session_state["last_github_digest"] = "abc12345"
            at.session_state["readme_text"] = "# Sample Project\n\nOverview text"
            at.session_state["readme_model"] = "google/gemma-4-26b-a4b-it:free"
            at.run()
            self.assertEqual(len(at.exception), 0)

    def test_loading_button_helper_escapes_html(self):
        import main as app_main

        captured = []

        class DummyPlaceholder:
            def markdown(self, body, unsafe_allow_html=False):
                captured.append((body, unsafe_allow_html))

        app_main.render_loading_button(DummyPlaceholder(), "Generating <README>...")
        self.assertEqual(len(captured), 1)
        body, unsafe = captured[0]
        self.assertTrue(unsafe)
        self.assertIn("certipost-loading-btn", body)
        self.assertIn("Generating &lt;README&gt;...", body)


if __name__ == "__main__":
    unittest.main()
