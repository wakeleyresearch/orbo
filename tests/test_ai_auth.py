from __future__ import annotations

import io
import json
import os
import stat
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbo.ai import ask_gemini, auth_status_summary, clear_auth, resolve_auth, save_api_key
from orbo.config import Config, DEFAULT_GEMINI_MODEL, atomic_write_json, get_paths


class TestAiAndAuth(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_env = {
            k: os.environ.get(k)
            for k in ("ORBO_CONFIG_DIR", "ORBO_DATA_DIR", "ORBO_STATE_DIR", "ORBO_CACHE_DIR", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ORBO_MODEL")
        }
        os.environ["ORBO_CONFIG_DIR"] = str(self.root / "cfg")
        os.environ["ORBO_DATA_DIR"] = str(self.root / "data")
        os.environ["ORBO_STATE_DIR"] = str(self.root / "state")
        os.environ["ORBO_CACHE_DIR"] = str(self.root / "cache")
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("GOOGLE_API_KEY", None)
        os.environ.pop("ORBO_MODEL", None)
        self.paths = get_paths()
        self.paths.ensure_dirs()
        self.cfg = Config()

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_missing_auth_returns_actionable_suggestion(self) -> None:
        with mock.patch("orbo.ai._load_gcloud_adc_token", return_value=(None, None)):
            res = ask_gemini("markdown viewer", self.paths, self.cfg)
        self.assertFalse(res.ok)
        self.assertIn("set-key", res.suggestion or "")
        self.assertIn("auth login", res.suggestion or "")
        self.assertIn("gcloud", res.suggestion or "")

    def test_stored_api_key_and_gemini_json_parsing(self) -> None:
        save_api_key(self.paths, "test-secret-key-123")
        self.assertEqual(stat.S_IMODE(self.paths.credentials_file.stat().st_mode), 0o600)

        captured = {}

        def _fake_post(url: str, payload: dict, headers: dict) -> dict:
            captured["url"] = url
            captured["headers"] = headers
            inner = {
                "answer_summary": "Great terminal markdown viewers for Ubuntu.",
                "recommendations": [
                    {
                        "name": "glow",
                        "summary": "Stylish TUI markdown renderer",
                        "install_route": "github",
                        "command": "orbo https://github.com/charmbracelet/glow",
                        "url": "https://github.com/charmbracelet/glow",
                        "notes": "Single Go binary",
                    }
                ],
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(inner)}]}}]}

        res = ask_gemini("markdown viewer", self.paths, self.cfg, post_json=_fake_post)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.model, DEFAULT_GEMINI_MODEL)
        self.assertEqual(res.auth_mode, "api_key")
        self.assertIn(DEFAULT_GEMINI_MODEL, captured["url"])
        self.assertEqual(captured["headers"]["x-goog-api-key"], "test-secret-key-123")
        self.assertEqual(res.recommendations[0].name, "glow")

        status = auth_status_summary(self.paths, self.cfg)
        self.assertTrue(status["configured"])
        self.assertNotIn("test-secret-key-123", json.dumps(status))
        clear_auth(self.paths)
        self.assertFalse(self.paths.credentials_file.exists())

    def test_oauth_token_auto_refresh_and_bearer_header(self) -> None:
        atomic_write_json(
            self.paths.oauth_token_file,
            {
                "access_token": "expired-tok",
                "refresh_token": "ref-tok-abc",
                "expires_at": int(time.time()) - 10,
                "client_id": "client-123",
            },
            mode=0o600,
        )
        self.cfg.auth_mode = "oauth"
        resolved = resolve_auth(
            self.paths,
            self.cfg,
            post_form=lambda _url, _form: {"access_token": "fresh-tok-xyz", "expires_in": 3600},
        )
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.mode, "oauth")
        self.assertEqual(resolved.bearer_token, "fresh-tok-xyz")

        captured_headers = {}

        def _fake_post(_url: str, _payload: dict, headers: dict) -> dict:
            captured_headers.update(headers)
            return {"candidates": [{"content": {"parts": [{"text": "Plain text suggestion"}]}}]}

        res = ask_gemini("pdf viewer", self.paths, self.cfg, model_override="gemini-4-hydrogen", post_json=_fake_post)
        self.assertTrue(res.ok)
        self.assertEqual(res.model, "gemini-4-hydrogen")
        self.assertEqual(captured_headers["Authorization"], "Bearer fresh-tok-xyz")
        self.assertEqual(res.answer_summary, "Plain text suggestion")

    def test_http_errors_do_not_leak_secrets(self) -> None:
        save_api_key(self.paths, "super-secret-do-not-leak")

        def _err_post(_url: str, _payload: dict, _headers: dict) -> dict:
            raise urllib.error.HTTPError(
                url="https://generativelanguage.googleapis.com",
                code=401,
                msg="Unauthorized",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b"bad key"),
            )

        res = ask_gemini("editor", self.paths, self.cfg, post_json=_err_post)
        self.assertFalse(res.ok)
        self.assertIn("401", res.reason or "")
        self.assertNotIn("super-secret-do-not-leak", json.dumps(res.to_dict()))

    def test_transient_503_falls_back_to_next_model(self) -> None:
        save_api_key(self.paths, "test-key-fallback")
        calls: list[str] = []

        def _flaky_post(url: str, _payload: dict, _headers: dict) -> dict:
            calls.append(url)
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    url=url,
                    code=503,
                    msg="Service Unavailable",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b"busy"),
                )
            return {"candidates": [{"content": {"parts": [{"text": "Fallback worked"}]}}]}

        res = ask_gemini("viewer", self.paths, self.cfg, post_json=_flaky_post)
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.answer_summary, "Fallback worked")
        self.assertNotEqual(res.model, DEFAULT_GEMINI_MODEL)


if __name__ == "__main__":
    unittest.main()
