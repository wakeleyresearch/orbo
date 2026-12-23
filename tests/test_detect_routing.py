from __future__ import annotations

import io
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbo.config import Config
from orbo.detect import analyze_url_routes, detect_local_file, find_tied_routes, infer_app_name
from orbo.security import SecurityError


def make_elf_bytes(machine: int = 0x3E, appimage_type: int | None = None) -> bytes:
    header = bytearray(64)
    header[0:4] = b"\x7fELF"
    header[4] = 2  # 64-bit
    header[5] = 1  # little-endian
    if appimage_type == 2:
        header[8:11] = b"AI\x02"
    header[18:20] = machine.to_bytes(2, "little")
    return bytes(header)


class TestDetectAndRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_detect_by_magic_and_extension(self) -> None:
        ai_no_ext = self.root / "mystery-app"
        ai_no_ext.write_bytes(make_elf_bytes(0x3E, appimage_type=2))
        det_ai = detect_local_file(ai_no_ext)
        self.assertEqual(det_ai.kind, "appimage")
        self.assertEqual(det_ai.arch, "x86_64")

        elf_arm = self.root / "tool-bin"
        elf_arm.write_bytes(make_elf_bytes(0xB7))
        det_elf = detect_local_file(elf_arm)
        self.assertEqual(det_elf.kind, "binary")
        self.assertEqual(det_elf.arch, "aarch64")

        deb_no_ext = self.root / "pkgfile"
        deb_no_ext.write_bytes(b"!<arch>\ndebian-binary/  0 0 0 644 4 `\n2.0\n")
        self.assertEqual(detect_local_file(deb_no_ext).kind, "deb")

        rpm_no_ext = self.root / "rpmfile"
        rpm_no_ext.write_bytes(b"\xed\xab\xee\xdb" + b"\x00" * 32)
        self.assertEqual(detect_local_file(rpm_no_ext).kind, "rpm")

        node_tgz = self.root / "mytool-1.0.0.tgz"
        with tarfile.open(node_tgz, "w:gz") as tf:
            data = b'{"name": "mytool", "version": "1.2.3"}'
            info = tarfile.TarInfo("package/package.json")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        det_node = detect_local_file(node_tgz)
        self.assertEqual(det_node.kind, "node_pkg")
        self.assertEqual(det_node.version, "1.2.3")

        pyz = self.root / "helper.pyz"
        with zipfile.ZipFile(pyz, "w") as zf:
            zf.writestr("__main__.py", "print('hi')")
        self.assertEqual(detect_local_file(pyz).kind, "pyz")

        sh_file = self.root / "install.sh"
        sh_file.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        self.assertEqual(detect_local_file(sh_file).kind, "script")

        exe_file = self.root / "setup.exe"
        exe_file.write_bytes(b"MZ...")
        det_exe = detect_local_file(exe_file)
        self.assertEqual(det_exe.kind, "unsupported")
        self.assertIn("Windows", det_exe.details["label"])

    def test_infer_app_name(self) -> None:
        self.assertEqual(infer_app_name("Obsidian-1.7.7-x86_64.AppImage"), "obsidian")
        self.assertEqual(infer_app_name("ripgrep_14.1.0_amd64.deb"), "ripgrep")

    def test_url_routing_direct_and_registries(self) -> None:
        cfg = Config()
        enabled = {"apt", "deb", "appimage", "flatpak", "snap", "uv", "pipx", "npm", "cargo", "archive", "binary", "rpm", "wheel", "shell_script"}

        c_deb, _ = analyze_url_routes("https://example.com/foo_1.2.3_amd64.deb", cfg, enabled_override=enabled)
        self.assertEqual(c_deb[0].manager, "deb")
        self.assertEqual(c_deb[0].version, "1.2.3")

        c_fh, _ = analyze_url_routes("https://flathub.org/apps/org.mozilla.firefox", cfg, enabled_override=enabled)
        self.assertEqual(c_fh[0].manager, "flatpak")
        self.assertEqual(c_fh[0].package_name, "org.mozilla.firefox")

        c_sn, _ = analyze_url_routes("https://snapcraft.io/code", cfg, enabled_override=enabled)
        self.assertEqual(c_sn[0].manager, "snap")

        c_pypi, _ = analyze_url_routes("https://pypi.org/project/ruff/", cfg, enabled_override=enabled)
        tied = find_tied_routes(c_pypi)
        self.assertEqual({t.manager for t in tied}, {"uv", "pipx"})

        c_npm, _ = analyze_url_routes("https://www.npmjs.com/package/@scope/cli", cfg, enabled_override=enabled)
        self.assertEqual(c_npm[0].manager, "npm")
        self.assertEqual(c_npm[0].package_name, "@scope/cli")

        c_cr, _ = analyze_url_routes("https://crates.io/crates/bat", cfg, enabled_override=enabled)
        self.assertEqual(c_cr[0].manager, "cargo")

        with self.assertRaises(SecurityError):
            analyze_url_routes("http://insecure.example.com/app.deb", cfg, enabled_override=enabled)
        with self.assertRaises(SecurityError):
            analyze_url_routes("javascript:alert(1)", cfg, enabled_override=enabled)

    def test_github_release_ties_and_arch_filtering(self) -> None:
        cfg = Config()
        fake_release = {
            "tag_name": "v2.0.0",
            "assets": [
                {"name": "demo_2.0.0_amd64.deb", "browser_download_url": "https://github.com/org/demo/releases/download/v2.0.0/demo_2.0.0_amd64.deb", "digest": "sha256:" + "1" * 64},
                {"name": "demo-2.0.0-x86_64.AppImage", "browser_download_url": "https://github.com/org/demo/releases/download/v2.0.0/demo-2.0.0-x86_64.AppImage", "digest": "sha256:" + "2" * 64},
                {"name": "demo-2.0.0-arm64.AppImage", "browser_download_url": "https://github.com/org/demo/releases/download/v2.0.0/demo-2.0.0-arm64.AppImage"},
                {"name": "demo-2.0.0-windows-x64.exe", "browser_download_url": "https://github.com/org/demo/releases/download/v2.0.0/demo-2.0.0-windows-x64.exe"},
                {"name": "SHA256SUMS", "browser_download_url": "https://github.com/org/demo/releases/download/v2.0.0/SHA256SUMS"},
            ],
        }
        cands, _warnings = analyze_url_routes(
            "https://github.com/org/demo",
            cfg,
            json_fetcher=lambda _url: fake_release,
            enabled_override={"deb", "appimage", "archive"},
        )
        tied = find_tied_routes(cands)
        self.assertEqual({t.manager for t in tied}, {"deb", "appimage"})
        for t in tied:
            self.assertNotIn("arm64", t.label)
            self.assertNotIn("windows", t.label)
            self.assertEqual(t.version, "2.0.0")
            self.assertIsNotNone(t.checksum_sha256)

    def test_generic_html_link_discovery(self) -> None:
        cfg = Config()
        html = '<html><body><a href="/dl/widget-1.0.0-x86_64.AppImage">App</a><a href="/dl/win.exe">Win</a></body></html>'
        cands, _ = analyze_url_routes(
            "https://example.org/download",
            cfg,
            text_fetcher=lambda url: (url, html),
            enabled_override={"appimage"},
        )
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].target, "https://example.org/dl/widget-1.0.0-x86_64.AppImage")

    def test_disabled_manager_excluded_with_warning(self) -> None:
        cfg = Config()
        cands, warnings = analyze_url_routes(
            "https://snapcraft.io/vlc",
            cfg,
            enabled_override={"apt", "flatpak"},
        )
        self.assertEqual(cands, [])
        self.assertTrue(any("disabled" in w.lower() for w in warnings))


if __name__ == "__main__":
    unittest.main()
