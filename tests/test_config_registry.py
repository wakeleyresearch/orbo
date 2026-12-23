from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbo.config import Config, DEFAULT_GEMINI_MODEL, get_paths, load_config, parse_bool_value, save_config
from orbo.models import TrackedFile, TrackedInstall
from orbo.pathmgr import MARKER_START, ensure_bin_dir_in_path, is_in_path
from orbo.registry import Registry, utc_now_iso


class TestConfigAndRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_env = {k: os.environ.get(k) for k in ("ORBO_CONFIG_DIR", "ORBO_DATA_DIR", "ORBO_STATE_DIR", "ORBO_CACHE_DIR", "ORBO_BIN_DIR", "ORBO_APPS_DIR")}
        os.environ["ORBO_CONFIG_DIR"] = str(self.root / "cfg")
        os.environ["ORBO_DATA_DIR"] = str(self.root / "data")
        os.environ["ORBO_STATE_DIR"] = str(self.root / "state")
        os.environ["ORBO_CACHE_DIR"] = str(self.root / "cache")
        os.environ["ORBO_BIN_DIR"] = str(self.root / "bin")
        os.environ["ORBO_APPS_DIR"] = str(self.root / "apps")
        self.paths = get_paths()
        self.paths.ensure_dirs()

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_config_roundtrip_and_permissions(self) -> None:
        cfg = load_config(self.paths)
        self.assertTrue(cfg.prompt_on_tie)
        self.assertEqual(cfg.default_model, DEFAULT_GEMINI_MODEL)
        cfg.prompt_on_tie = False
        cfg.on_tie = "first"
        cfg.enabled_managers["snap"] = False
        save_config(self.paths, cfg)

        mode = stat.S_IMODE(self.paths.config_file.stat().st_mode)
        self.assertEqual(mode, 0o600)

        reloaded = load_config(self.paths)
        self.assertFalse(reloaded.prompt_on_tie)
        self.assertEqual(reloaded.on_tie, "first")
        self.assertFalse(reloaded.enabled_managers["snap"])

    def test_parse_bool_value(self) -> None:
        self.assertTrue(parse_bool_value("on"))
        self.assertTrue(parse_bool_value("YES"))
        self.assertFalse(parse_bool_value("off"))
        self.assertFalse(parse_bool_value("false"))
        with self.assertRaises(ValueError):
            parse_bool_value("maybe")

    def test_registry_crud_and_matching(self) -> None:
        reg = Registry(self.paths.db_file)
        now = utc_now_iso()
        rec1 = TrackedInstall(
            id="ripgrep-001",
            name="ripgrep",
            version="14.1.0",
            manager="archive",
            install_kind="archive",
            source="https://github.com/BurntSushi/ripgrep",
            source_url="https://github.com/BurntSushi/ripgrep",
            package_name="ripgrep",
            install_path=str(self.root / "data/apps/ripgrep"),
            bin_paths=[str(self.root / "bin/rg")],
            aliases=["ripgrep", "rg"],
            source_sha256="a" * 64,
            installed_at=now,
            updated_at=now,
            files=[TrackedFile(path=str(self.root / "bin/rg"), kind="symlink", symlink_target="/x/rg")],
        )
        rec2 = TrackedInstall(
            id="ungoogled-002",
            name="ungoogled-chromium",
            version="159.0",
            manager="appimage",
            install_kind="appimage",
            source="/tmp/uc.AppImage",
            source_url=None,
            package_name="ungoogled-chromium",
            install_path=str(self.root / "apps/uc.AppImage"),
            bin_paths=[str(self.root / "bin/ungoogled-chromium")],
            aliases=["chromium"],
            source_sha256="b" * 64,
            installed_at=now,
            updated_at=now,
        )
        reg.upsert_install(rec1)
        reg.upsert_install(rec2)

        self.assertEqual(len(reg.list_installs()), 2)
        self.assertEqual(reg.match_installs("ripgrep-001")[0][1].id, "ripgrep-001")
        self.assertEqual(reg.match_installs("rg")[0][1].name, "ripgrep")
        self.assertEqual(reg.match_installs("ripgre")[0][1].name, "ripgrep")
        self.assertEqual(reg.match_installs("ripgrp")[0][1].name, "ripgrep")
        self.assertEqual(reg.match_installs("chromium")[0][1].name, "ungoogled-chromium")
        self.assertEqual(reg.match_installs("nonexistent-xyz"), [])

        self.assertTrue(reg.remove_install("ripgrep-001"))
        self.assertIsNone(reg.get_install("ripgrep-001"))

    def test_path_manager_idempotent_update_and_backup(self) -> None:
        fake_home = self.root / "home"
        fake_home.mkdir()
        bashrc = fake_home / ".bashrc"
        bashrc.write_text("# existing\n", encoding="utf-8")
        bin_dir = fake_home / ".local" / "bin"

        old_shell = os.environ.get("SHELL")
        os.environ["SHELL"] = "/bin/bash"
        try:
            self.assertFalse(is_in_path(bin_dir, path_env="/usr/bin:/bin"))
            dry = ensure_bin_dir_in_path(bin_dir, dry_run=True, home=fake_home, path_env="/usr/bin:/bin")
            self.assertEqual(dry.modified_files, [])
            self.assertNotIn(MARKER_START, bashrc.read_text(encoding="utf-8"))

            res1 = ensure_bin_dir_in_path(bin_dir, dry_run=False, home=fake_home, path_env="/usr/bin:/bin")
            self.assertIn(str(bashrc), res1.modified_files)
            content1 = bashrc.read_text(encoding="utf-8")
            self.assertIn(MARKER_START, content1)
            self.assertIn(str(bin_dir), content1)
            backups = list(fake_home.glob(".bashrc.orbo-bak-*"))
            self.assertEqual(len(backups), 1)

            # Second run must be idempotent
            res2 = ensure_bin_dir_in_path(bin_dir, dry_run=False, home=fake_home, path_env="/usr/bin:/bin")
            self.assertEqual(res2.modified_files, [])
            self.assertEqual(bashrc.read_text(encoding="utf-8"), content1)
        finally:
            if old_shell is None:
                os.environ.pop("SHELL", None)
            else:
                os.environ["SHELL"] = old_shell


if __name__ == "__main__":
    unittest.main()
