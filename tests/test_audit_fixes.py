"""Regression tests for security, validation, and semantic/syntactic audit fixes."""

from __future__ import annotations

import http.server
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from orbo.hooks import _validate_gemini_repair
from orbo.models import InstallResult, UpdateItem
from orbo.output import format_install_result, format_update_results
from orbo.pathmgr import _build_brew_hook, _build_nix_hook
from orbo.security import (
    SafeRedirectHandler,
    SecurityError,
    safe_extract_tar,
    safe_extract_zip,
    safe_remove_managed_dir,
    safe_urlopen,
    sudo_prefix,
    validate_url,
)


def _run_orbo(tmp_home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["HOME"] = str(tmp_home)
    env["XDG_CONFIG_HOME"] = str(tmp_home / ".config")
    env["XDG_DATA_HOME"] = str(tmp_home / ".local" / "share")
    env["XDG_STATE_HOME"] = str(tmp_home / ".local" / "state")
    env["XDG_CACHE_HOME"] = str(tmp_home / ".cache")
    env["ORBO_BIN_DIR"] = str(tmp_home / ".local" / "bin")
    env["ORBO_APPS_DIR"] = str(tmp_home / ".local" / "share" / "orbo" / "apps")
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["NO_COLOR"] = "1"
    env.pop("GEMINI_API_KEY", None)
    env.pop("GOOGLE_API_KEY", None)
    return subprocess.run(
        [sys.executable, "-m", "orbo", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


class TestSecurityAndUrlHardening(unittest.TestCase):
    def test_validate_url_allow_file_flag(self) -> None:
        self.assertEqual(validate_url("file:///tmp/app.deb").scheme, "file")
        with self.assertRaises(SecurityError):
            validate_url("file:///etc/passwd", allow_file=False)

    def test_redirect_handler_blocks_downgrade_and_file_scheme(self) -> None:
        req = urllib.request.Request("https://api.github.com/repos/a/b/releases/latest")
        handler = SafeRedirectHandler(allow_http=False, allowed_auth_hosts={"api.github.com"})
        with self.assertRaises(SecurityError):
            handler.redirect_request(req, io.BytesIO(b""), 302, "Found", {}, "http://example.com/downgrade")

        permissive = SafeRedirectHandler(allow_http=True)
        with self.assertRaises(SecurityError):
            permissive.redirect_request(req, io.BytesIO(b""), 302, "Found", {}, "file:///etc/passwd")

    def test_redirect_handler_strips_sensitive_headers_cross_host(self) -> None:
        req = urllib.request.Request(
            "https://api.github.com/repos/a/b",
            headers={
                "Authorization": "Bearer secret-token",
                "X-Goog-Api-Key": "secret-key",
                "Cookie": "sid=abc",
                "Accept": "application/json",
            },
        )
        handler = SafeRedirectHandler(allow_http=False, allowed_auth_hosts={"api.github.com"})
        new_req = handler.redirect_request(
            req,
            io.BytesIO(b""),
            302,
            "Found",
            {},
            "https://objects.githubusercontent.com/asset.tar.gz",
        )
        self.assertIsNotNone(new_req)
        assert new_req is not None
        lower_hdrs = {k.lower() for k in (*new_req.headers.keys(), *new_req.unredirected_hdrs.keys())}
        self.assertNotIn("authorization", lower_hdrs)
        self.assertNotIn("x-goog-api-key", lower_hdrs)
        self.assertNotIn("cookie", lower_hdrs)

    def test_safe_urlopen_blocks_file_redirect_and_strips_disallowed_host_auth(self) -> None:
        seen_auth: list[str | None] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/to-file":
                    self.send_response(302)
                    self.send_header("Location", "file:///etc/passwd")
                    self.end_headers()
                    return
                seen_auth.append(self.headers.get("Authorization"))
                body = b"ok"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with self.assertRaises((SecurityError, urllib.error.HTTPError)) as ctx:
                safe_urlopen(f"http://127.0.0.1:{port}/to-file", allow_http=True, allow_file=False, timeout=5)
            if isinstance(ctx.exception, urllib.error.HTTPError):
                ctx.exception.close()

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/echo",
                headers={"Authorization": "Bearer should-be-stripped"},
            )
            with safe_urlopen(req, allow_http=True, allow_file=False, allowed_auth_hosts={"api.github.com"}, timeout=5) as resp:
                self.assertEqual(resp.read(), b"ok")
            self.assertEqual(seen_auth, [None])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_tar_symlink_chain_and_hardlink_to_symlink_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tar_chain = tmp_path / "chain.tar"
            with tarfile.open(tar_chain, "w") as tf:
                sym = tarfile.TarInfo("sub")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "real"
                tf.addfile(sym)

                nested = tarfile.TarInfo("sub/escape")
                data = b"boom"
                nested.size = len(data)
                tf.addfile(nested, io.BytesIO(data))

            with self.assertRaises(SecurityError):
                safe_extract_tar(tar_chain, tmp_path / "out_chain")

            tar_hlink = tmp_path / "hlink.tar"
            with tarfile.open(tar_hlink, "w") as tf:
                sym = tarfile.TarInfo("link")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "target"
                tf.addfile(sym)

                hl = tarfile.TarInfo("hard")
                hl.type = tarfile.LNKTYPE
                hl.linkname = "link"
                tf.addfile(hl)

            with self.assertRaises(SecurityError):
                safe_extract_tar(tar_hlink, tmp_path / "out_hlink")

    def test_zip_symlink_chain_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "chain.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zi = zipfile.ZipInfo("dirlink")
                zi.create_system = 3
                zi.external_attr = 0o120777 << 16
                zf.writestr(zi, "realdir")
                zf.writestr("dirlink/payload.txt", "boom")

            with self.assertRaises(SecurityError):
                safe_extract_zip(zip_path, tmp_path / "out_zip")

    def test_safe_remove_managed_dir_guards_root_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            managed = base / "apps"
            managed.mkdir()
            outside = base / "outside"
            outside.mkdir()
            keep = outside / "keep.txt"
            keep.write_text("safe", encoding="utf-8")

            link = managed / "evil"
            os.symlink(str(outside), str(link))
            safe_remove_managed_dir(link, managed)
            self.assertFalse(link.exists())
            self.assertTrue(keep.exists())

            with self.assertRaises(SecurityError):
                safe_remove_managed_dir(managed, managed)
            with self.assertRaises(SecurityError):
                safe_remove_managed_dir(outside, managed)

    def test_sudo_prefix_shared_helper(self) -> None:
        with mock.patch("orbo.security.os.geteuid", return_value=0):
            self.assertEqual(sudo_prefix(no_sudo=True), [])
        with mock.patch("orbo.security.os.geteuid", return_value=1000):
            self.assertIsNone(sudo_prefix(no_sudo=True))

    def test_pathmgr_hook_builders_reject_unsafe_chars(self) -> None:
        self.assertIsNone(_build_brew_hook(Path('/tmp/$(id)/brew')))
        self.assertIsNone(_build_nix_hook(Path('/tmp/bad"path/nix.sh'), None, Path("/tmp/bin")))
        self.assertIsNotNone(_build_brew_hook(Path("/home/linuxbrew/.linuxbrew/bin/brew")))

    def test_hooks_validate_gemini_repair_rejects_file_url(self) -> None:
        self.assertIsNone(
            _validate_gemini_repair(
                {"target": "foo", "orbo_id": "foo-1", "action": "update_source_url", "value": "file:///etc/passwd"},
                1,
                {},
                {},
            )
        )
        self.assertIsNone(
            _validate_gemini_repair(
                {"target": "foo", "action": "reinstall_via_route", "value": "file:///tmp/evil.deb"},
                2,
                {},
                {},
            )
        )


class TestFormattingAndCliSemantics(unittest.TestCase):
    def test_dry_run_prefixes_are_not_duplicated(self) -> None:
        res = InstallResult(ok=True, dry_run=True, name="ripgrep", manager="apt", message="[dry-run] Would run: apt-get install -y -- ripgrep")
        out = format_install_result(res)
        self.assertIn("[DRY-RUN]", out)
        self.assertNotIn("[dry-run]", out)

        upd = UpdateItem(install_id="rg-1", name="ripgrep", manager="apt", status="updated", message="[dry-run] Would run: apt-get upgrade")
        uout = format_update_results([upd])
        self.assertIn("[DRY-RUN]", uout)
        self.assertNotIn("[UPDATED]", uout)
        self.assertNotIn("[dry-run]", uout)

    def test_cli_double_dash_config_validation_and_multi_name_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)

            dd = _run_orbo(home, "--", "-weirdfile", "--dry-run", "--no-hooks")
            self.assertNotEqual(dd.returncode, 0)
            self.assertIn("Path does not exist: -weirdfile", dd.stdout)

            bad_tb = _run_orbo(home, "config", "set", "tie_break_order", "apt,notamanager")
            self.assertEqual(bad_tb.returncode, 1)
            self.assertIn("Unknown manager(s) in tie_break_order: notamanager", bad_tb.stdout)

            good_tb = _run_orbo(home, "config", "set", "tie_break_order", "apt,flatpak")
            self.assertEqual(good_tb.returncode, 0)

            warn_get = _run_orbo(home, "get", "ripgrep", "bat", "--name", "custom", "--dry-run", "--no-hooks", "--offline")
            self.assertIn("--name is ignored when installing multiple packages", warn_get.stderr)

            off_inst = _run_orbo(home, "install", "google-chrome", "--offline", "--dry-run", "--no-hooks")
            self.assertNotIn("Path does not exist: google-chrome", off_inst.stdout)

            mgr_dry = _run_orbo(home, "managers", "install", "uv", "--dry-run")
            self.assertEqual(mgr_dry.returncode, 0)
            self.assertIn("[DRY-RUN]", mgr_dry.stdout)
            self.assertNotIn("[OK] [dry-run]", mgr_dry.stdout)


if __name__ == "__main__":
    unittest.main()
