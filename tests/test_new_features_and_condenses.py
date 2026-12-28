"""Tests for new v2.0.2+ features (catalog, rollback, history, export/import, completions, doctor --fix) and condenses."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from orbo import ai, hooks, net, output, search, security, tui
from orbo.backups import create_backup_snapshot, list_backups
from orbo.bundle import export_bundle, import_bundle, load_bundle
from orbo.catalog import load_user_catalog, lookup_official_candidates
from orbo.cli import build_parser
from orbo.completions import generate_completions, install_completions
from orbo.config import Config, get_paths
from orbo.installers import install_local_path
from orbo.integrity import verify_all
from orbo.models import TrackedInstall
from orbo.registry import Registry
from orbo.security import SecurityError, sha256_file


def _isolated_env(tmp_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["HOME"] = str(tmp_home)
    env["XDG_CONFIG_HOME"] = str(tmp_home / ".config")
    env["XDG_DATA_HOME"] = str(tmp_home / ".local" / "share")
    env["XDG_STATE_HOME"] = str(tmp_home / ".local" / "state")
    env["XDG_CACHE_HOME"] = str(tmp_home / ".cache")
    env["ORBO_BIN_DIR"] = str(tmp_home / ".local" / "bin")
    env["ORBO_APPS_DIR"] = str(tmp_home / ".local" / "share" / "orbo" / "apps")
    env["ORBO_CONFIG_DIR"] = str(tmp_home / ".config" / "orbo")
    env["ORBO_DATA_DIR"] = str(tmp_home / ".local" / "share" / "orbo")
    env["ORBO_STATE_DIR"] = str(tmp_home / ".local" / "state" / "orbo")
    env["ORBO_CACHE_DIR"] = str(tmp_home / ".cache" / "orbo")
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["NO_COLOR"] = "1"
    env.pop("GEMINI_API_KEY", None)
    env.pop("GOOGLE_API_KEY", None)
    return env


def _run_orbo(tmp_home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "orbo", *args],
        cwd=str(REPO_ROOT),
        env=_isolated_env(tmp_home),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _make_fake_appimage(path: Path, payload: bytes) -> Path:
    buf = bytearray(64)
    buf[0:4] = b"\x7fELF"
    buf[4] = 2
    buf[5] = 1
    buf[8:11] = b"AI\x02"
    buf[18:20] = (0x3E).to_bytes(2, "little")
    path.write_bytes(bytes(buf) + payload)
    return path


class TestCondensesAndNet(unittest.TestCase):
    def test_shared_helper_deduplication(self) -> None:
        self.assertIs(tui._paint, output._paint)
        self.assertIs(security.safe_urlopen, net.safe_urlopen)
        self.assertIs(security.SafeRedirectHandler, net.SafeRedirectHandler)
        self.assertIs(hooks._default_cmd_runner, security.run_captured_cmd)
        self.assertIs(search._default_cmd_runner, security.run_captured_cmd)

    def test_signin_error_codes_return_static_messages(self) -> None:
        for code in (
            "missing_client_config",
            "timeout",
            "denied",
            "state_mismatch",
            "missing_code",
            "token_exchange_failed",
            "missing_access_token",
            "unknown_code",
        ):
            msg, hint = ai.describe_signin_error(code)
            self.assertTrue(msg)
            self.assertTrue(hint)
            self.assertNotIn("unknown_code", msg)

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with mock.patch.dict(os.environ, _isolated_env(home), clear=True):
                paths = get_paths()
                paths.ensure_dirs()
                missing = home / "secret-client-path.json"
                ok, status = ai.perform_browser_signin(
                    paths,
                    config_file_path=missing,
                    open_browser=False,
                )
                self.assertFalse(ok)
                self.assertEqual(status, "missing_client_config")
                msg, _hint = ai.describe_signin_error(status)
                self.assertNotIn(str(missing), msg)

    def test_net_fetch_stream_and_download_to_dir(self) -> None:
        body = b"hello-world-orbo-net" * 16
        good_sha = hashlib.sha256(body).hexdigest()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/file":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Content-Disposition", 'attachment; filename="../evil%0d%0aapp.bin"')
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/sums":
                    sums = f"{good_sha}  evilapp.bin\n".encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(sums)))
                    self.end_headers()
                    self.wfile.write(sums)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with self.assertRaises(SecurityError):
                net.fetch_bytes(f"http://127.0.0.1:{port}/file", allow_http=True, max_bytes=8)

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                out_p, actual = net.stream_download(
                    f"http://127.0.0.1:{port}/file",
                    tmp_path / "streamed.bin",
                    allow_http=True,
                )
                self.assertTrue(out_p.is_file())
                self.assertEqual(actual, good_sha)

                dl_path, dl_sha = net.download_to_dir(
                    f"http://127.0.0.1:{port}/file",
                    tmp_path / "dl",
                    allow_http=True,
                    checksum_url=f"http://127.0.0.1:{port}/sums",
                )
                self.assertEqual(dl_path.name, "evilapp.bin")
                self.assertEqual(dl_sha, good_sha)

                with self.assertRaises(SecurityError):
                    net.download_to_dir(
                        f"http://127.0.0.1:{port}/file",
                        tmp_path / "bad",
                        allow_http=True,
                        expected_sha256="0" * 64,
                    )
                self.assertFalse((tmp_path / "bad" / "evilapp.bin").exists())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


class TestOfficialCatalog(unittest.TestCase):
    def test_builtin_catalog_matches_and_offline_mode(self) -> None:
        with mock.patch("orbo.catalog.normalize_host_arch", return_value="x86_64"):
            for query, expect_mgr in (
                ("vscode", "deb"),
                ("visual studio code", "deb"),
                ("brave", "flatpak"),
                ("discord", "deb"),
                ("google chrome beta", "deb"),
                ("1password", "deb"),
                ("zoom", "deb"),
                ("signal", "flatpak"),
            ):
                cands, warns = lookup_official_candidates(
                    query,
                    {"deb", "flatpak", "snap"},
                    offline=False,
                    which_fn=lambda b: f"/usr/bin/{b}",
                )
                self.assertEqual(warns, [])
                self.assertIn(expect_mgr, {c["manager"] for c in cands}, msg=f"Missing {expect_mgr} for {query}")

            # Offline mode must exclude remote deb URLs.
            off_cands, _ = lookup_official_candidates(
                "google chrome beta",
                {"deb", "flatpak"},
                offline=True,
                which_fn=lambda _b: None,
            )
            self.assertEqual(off_cands, [])

    def test_checksummed_user_catalog_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with mock.patch.dict(os.environ, _isolated_env(home), clear=True):
                paths = get_paths()
                paths.ensure_dirs()
                cat_file = paths.config_dir / "catalog.json"
                sha_file = paths.config_dir / "catalog.json.sha256"

                cat_payload = json.dumps({
                    "packages": [
                        {
                            "canonical": "acme-app",
                            "aliases": ["acme app", "acme"],
                            "display_name": "Acme App",
                            "description": "Custom verified app",
                            "source_url": "https://example.com/acme",
                            "deb_urls": {"x86_64": "https://example.com/acme.deb"},
                        },
                        {
                            "canonical": "bad-http",
                            "display_name": "Bad HTTP",
                            "deb_urls": {"x86_64": "http://example.com/bad.deb"},
                        },
                    ]
                })
                cat_file.write_text(cat_payload, encoding="utf-8")

                # Missing sidecar checksum -> rejected
                entries, warns = load_user_catalog(paths)
                self.assertEqual(entries, [])
                self.assertTrue(any("missing required SHA-256" in w for w in warns))

                # Wrong sidecar checksum -> rejected
                sha_file.write_text("0" * 64 + "  catalog.json\n", encoding="utf-8")
                entries, warns = load_user_catalog(paths)
                self.assertEqual(entries, [])
                self.assertTrue(any("SHA-256 mismatch" in w for w in warns))

                # Matching sidecar checksum -> valid entry loaded, insecure http entry skipped
                sha_file.write_text(f"{sha256_file(cat_file)}  catalog.json\n", encoding="utf-8")
                entries, warns = load_user_catalog(paths)
                self.assertEqual([e["canonical"] for e in entries], ["acme-app"])
                self.assertEqual(entries[0]["deb_urls"], {"x86_64": "https://example.com/acme.deb"})
                self.assertTrue(any("bad-http" in w for w in warns))


class TestRollbackHistoryExportImportCompletionsDoctor(unittest.TestCase):
    def test_backup_pruning_rollback_and_history_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            env = _isolated_env(home)
            with mock.patch.dict(os.environ, env, clear=True):
                paths = get_paths()
                paths.ensure_dirs()
                cfg = Config()
                reg = Registry(paths.db_file)

                v1 = _make_fake_appimage(home / "RollApp-1.0.0-x86_64.AppImage", b"version-1")
                v2 = _make_fake_appimage(home / "RollApp-2.0.0-x86_64.AppImage", b"version-2")
                r1 = install_local_path(v1, paths, cfg, reg, name_override="rollapp")
                self.assertTrue(r1.ok)
                r2 = install_local_path(v2, paths, cfg, reg, name_override="rollapp")
                self.assertTrue(r2.ok)

                # Verify pruning helper keeps at most max_keep snapshots
                rec_now = reg.get_install(r2.install_id or "")
                assert rec_now is not None
                for _ in range(4):
                    create_backup_snapshot(rec_now, paths, max_keep=2)
                self.assertLessEqual(len(list_backups(paths, query="rollapp", registry=reg)), 2)

                # Create a clean v1 snapshot specifically for rollback assertion
                v1_only_home = home / "clean"
                v1_only_home.mkdir()
                v1_c = _make_fake_appimage(v1_only_home / "SnapApp-1.0.0-x86_64.AppImage", b"v1-bytes")
                v2_c = _make_fake_appimage(v1_only_home / "SnapApp-2.0.0-x86_64.AppImage", b"v2-bytes")
                self.assertEqual(_run_orbo(v1_only_home, str(v1_c), "--name", "snapapp").returncode, 0)
                self.assertEqual(_run_orbo(v1_only_home, str(v2_c), "--name", "snapapp").returncode, 0)

                ls_rb = _run_orbo(v1_only_home, "rollback", "--list", "--json")
                self.assertEqual(ls_rb.returncode, 0, ls_rb.stdout + ls_rb.stderr)
                snaps = json.loads(ls_rb.stdout)["snapshots"]
                self.assertEqual(len(snaps), 1)
                self.assertEqual(snaps[0]["version"], "1.0.0")

                dry_rb = _run_orbo(v1_only_home, "rollback", "snapapp", "--dry-run", "--json")
                self.assertEqual(dry_rb.returncode, 0, dry_rb.stdout)
                self.assertTrue(json.loads(dry_rb.stdout)["dry_run"])

                real_rb = _run_orbo(v1_only_home, "rollback", "snapapp", "--yes", "--json")
                self.assertEqual(real_rb.returncode, 0, real_rb.stdout + real_rb.stderr)
                rb_data = json.loads(real_rb.stdout)
                self.assertTrue(rb_data["ok"])
                self.assertEqual(rb_data["version"], "1.0.0")
                restored_bytes = Path(rb_data["install_path"]).read_bytes()
                self.assertTrue(restored_bytes.endswith(b"v1-bytes"))

                # Run verify so history contains both rolled_back and verification records
                self.assertEqual(_run_orbo(v1_only_home, "verify", "snapapp").returncode, 0)

                hist_all = _run_orbo(v1_only_home, "history", "--json")
                self.assertEqual(hist_all.returncode, 0, hist_all.stdout)
                hist_json = json.loads(hist_all.stdout)
                self.assertTrue(any(u["status"] == "rolled_back" for u in hist_json["updates"]))
                self.assertTrue(len(hist_json["verifications"]) >= 1)

                hist_upd = json.loads(_run_orbo(v1_only_home, "history", "snapapp", "--updates-only", "--json").stdout)
                self.assertEqual(hist_upd["verifications"], [])
                self.assertTrue(len(hist_upd["updates"]) >= 1)

                hist_ver = json.loads(_run_orbo(v1_only_home, "history", "snapapp", "--verifications-only", "--json").stdout)
                self.assertEqual(hist_ver["updates"], [])
                self.assertTrue(len(hist_ver["verifications"]) >= 1)

    def test_export_import_bundle_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with mock.patch.dict(os.environ, _isolated_env(home), clear=True):
                paths = get_paths()
                paths.ensure_dirs()
                cfg = Config()
                reg = Registry(paths.db_file)
                reg.upsert_install(
                    TrackedInstall(
                        id="rg-1",
                        name="ripgrep",
                        version="14.1.0",
                        manager="apt",
                        install_kind="manager_pkg",
                        source="ripgrep",
                        source_url=None,
                        package_name="ripgrep",
                        install_path=None,
                        bin_paths=[],
                        aliases=["ripgrep"],
                        source_sha256=None,
                        installed_at="2026-01-01T00:00:00+00:00",
                        updated_at="2026-01-01T00:00:00+00:00",
                        metadata={"extracted_dir": "/tmp/local-only", "desktop_entry": "/tmp/a.desktop", "scope": "--user"},
                    )
                )
                reg.upsert_install(
                    TrackedInstall(
                        id="local-1",
                        name="localtool",
                        version="0.1.0",
                        manager="binary",
                        install_kind="binary",
                        source="/tmp/localtool",
                        source_url=None,
                        package_name="localtool",
                        install_path=None,
                        bin_paths=[],
                        aliases=["localtool"],
                        source_sha256=None,
                        installed_at="2026-01-01T00:00:00+00:00",
                        updated_at="2026-01-01T00:00:00+00:00",
                    )
                )

                bundle_file = home / "bundle.json"
                exp = _run_orbo(home, "export", "-o", str(bundle_file))
                self.assertEqual(exp.returncode, 0, exp.stdout + exp.stderr)
                exported = json.loads(bundle_file.read_text(encoding="utf-8"))
                self.assertEqual(exported["schema_version"], 1)
                self.assertEqual(len(exported["packages"]), 2)
                rg_entry = next(p for p in exported["packages"] if p["name"] == "ripgrep")
                self.assertNotIn("extracted_dir", rg_entry["metadata"])
                self.assertEqual(rg_entry["metadata"].get("scope"), "--user")

                # Dry-run import skips already tracked + local-only entries
                imp_dry = _run_orbo(home, "import", str(bundle_file), "--dry-run", "--json")
                self.assertEqual(imp_dry.returncode, 0, imp_dry.stdout + imp_dry.stderr)
                imp_json = json.loads(imp_dry.stdout)
                self.assertEqual(imp_json["skipped"], 2)
                self.assertEqual(imp_json["installed"], 0)

                # --force previews reinstalling manager package
                imp_force = _run_orbo(home, "import", str(bundle_file), "--dry-run", "--force", "--json")
                self.assertEqual(imp_force.returncode, 0, imp_force.stdout + imp_force.stderr)
                imp_f_json = json.loads(imp_force.stdout)
                self.assertEqual(imp_f_json["installed"], 1)
                self.assertEqual(imp_f_json["skipped"], 1)

                # Validation rejects file:// source_url and bad schema version
                bad_url_bundle = home / "bad_url.json"
                bad_url_bundle.write_text(json.dumps({
                    "schema_version": 1,
                    "packages": [{"name": "evil", "manager": "deb", "source_url": "file:///etc/passwd"}],
                }), encoding="utf-8")
                with self.assertRaises(SecurityError):
                    load_bundle(bad_url_bundle)

                bad_schema = home / "bad_schema.json"
                bad_schema.write_text(json.dumps({"schema_version": 99, "packages": []}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_bundle(bad_schema)

                _ = (export_bundle, import_bundle, verify_all)

    def test_completions_bash_zsh_fish_and_install(self) -> None:
        parser = build_parser()
        for shell in ("bash", "zsh", "fish"):
            script = generate_completions(parser, shell)
            for cmd in ("history", "rollback", "export", "import", "completions", "doctor"):
                self.assertIn(cmd, script, msg=f"{shell} completions missing {cmd}")
            if shell == "bash" and shutil.which("bash"):
                proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
                self.assertEqual(proc.returncode, 0, msg=f"bash -n failed: {proc.stderr}")

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            target_dry, _ = install_completions(parser, "fish", home=home, dry_run=True)
            self.assertFalse(target_dry.exists())
            target, _ = install_completions(parser, "fish", home=home, dry_run=False)
            self.assertTrue(target.is_file())

    def test_doctor_fix_cleans_dangling_orbo_symlink_without_ai(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            env = _isolated_env(home)
            bin_dir = Path(env["ORBO_BIN_DIR"])
            data_dir = Path(env["ORBO_DATA_DIR"])
            bin_dir.mkdir(parents=True, exist_ok=True)
            data_dir.mkdir(parents=True, exist_ok=True)
            dangling = bin_dir / "dead-app"
            os.symlink(str(data_dir / "apps" / "gone" / "dead-app"), str(dangling))

            doc_dry = _run_orbo(home, "doctor", "--fix", "--dry-run", "--json")
            self.assertEqual(doc_dry.returncode, 0, doc_dry.stdout + doc_dry.stderr)
            dry_json = json.loads(doc_dry.stdout)
            self.assertTrue(any(r["action"] == "repair_symlinks" for r in dry_json["local_repairs"]))
            self.assertTrue(dangling.is_symlink())

            doc_fix = _run_orbo(home, "doctor", "--fix", "--yes", "--json")
            self.assertEqual(doc_fix.returncode, 0, doc_fix.stdout + doc_fix.stderr)
            self.assertFalse(dangling.is_symlink())


if __name__ == "__main__":
    unittest.main()
