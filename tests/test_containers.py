from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbo.config import Config, get_paths, load_config, save_config
from orbo.containers import (
    ContainerEnvironment,
    build_or_apply_container,
    detect_container_artifact,
    probe_container_environment,
    remove_container_install,
    validate_image_tag,
    verify_container_install,
)
from orbo.detect import detect_local_file
from orbo.installers import install_local_path
from orbo.interactive import run_interactive_config, run_interactive_container_settings
from orbo.managers import list_managers
from orbo.models import ManagerStatus
from orbo.registry import Registry


def _keys(*seq: str):
    it = iter(seq)
    return lambda: next(it)


class TestContainers(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_env = {
            k: os.environ.get(k)
            for k in ("ORBO_CONFIG_DIR", "ORBO_DATA_DIR", "ORBO_STATE_DIR", "ORBO_CACHE_DIR", "ORBO_BIN_DIR", "ORBO_APPS_DIR", "NO_COLOR")
        }
        os.environ["ORBO_CONFIG_DIR"] = str(self.root / "cfg")
        os.environ["ORBO_DATA_DIR"] = str(self.root / "data")
        os.environ["ORBO_STATE_DIR"] = str(self.root / "state")
        os.environ["ORBO_CACHE_DIR"] = str(self.root / "cache")
        os.environ["ORBO_BIN_DIR"] = str(self.root / "bin")
        os.environ["ORBO_APPS_DIR"] = str(self.root / "apps")
        os.environ["NO_COLOR"] = "1"
        self.paths = get_paths()
        self.paths.ensure_dirs()
        self.reg = Registry(self.paths.db_file)

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_detect_container_artifacts(self) -> None:
        app_dir = self.root / "demoapp"
        app_dir.mkdir()
        df = app_dir / "Dockerfile"
        df.write_text("FROM alpine:3.20\nCMD ['echo','hi']\n", encoding="utf-8")
        self.assertEqual(detect_container_artifact(df).kind, "containerfile")
        self.assertEqual(detect_container_artifact(app_dir).kind, "containerfile")
        self.assertEqual(detect_local_file(df).kind, "containerfile")

        comp = self.root / "compose.yaml"
        comp.write_text("services:\n  web:\n    build: .\n", encoding="utf-8")
        self.assertEqual(detect_container_artifact(comp).kind, "compose")

        k8s = self.root / "deploy.yaml"
        k8s.write_text("apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: web\n", encoding="utf-8")
        self.assertEqual(detect_container_artifact(k8s).kind, "k8s_manifest")

        helm_dir = self.root / "mychart"
        helm_dir.mkdir()
        (helm_dir / "Chart.yaml").write_text("apiVersion: v2\nname: mychart\nversion: 0.1.0\n", encoding="utf-8")
        self.assertEqual(detect_container_artifact(helm_dir).kind, "helm_chart")

    def test_disabled_by_default_and_opt_in_managers(self) -> None:
        cfg = Config()
        self.assertFalse(cfg.offer_containers)
        self.assertEqual(cfg.preferred_container_runtime, "auto")

        df = self.root / "Dockerfile"
        df.write_text("FROM scratch\n", encoding="utf-8")
        res = install_local_path(df, self.paths, cfg, self.reg)
        self.assertFalse(res.ok)
        self.assertIn("offer_containers", res.suggestion or "")

        mgrs = {m.name: m for m in list_managers(cfg)}
        for name in ("podman", "docker", "kubernetes"):
            self.assertIn(name, mgrs)
            self.assertEqual(mgrs[name].category, "container")
            self.assertFalse(mgrs[name].baseline)

    def test_build_confirm_dry_run_verify_and_remove(self) -> None:
        cfg = Config(offer_containers=True, preferred_container_runtime="podman")
        df_dir = self.root / "svc"
        df_dir.mkdir()
        df = df_dir / "Containerfile"
        df.write_text("FROM alpine:3.20\n", encoding="utf-8")
        art = detect_container_artifact(df)
        assert art is not None

        fake_env = ContainerEnvironment(
            offer_containers=True,
            preferred_runtime="podman",
            podman="/usr/bin/podman",
            docker=None,
            buildah="/usr/bin/buildah",
            kubectl=None,
            helm=None,
            kind=None,
            minikube=None,
            kube_context=None,
            enabled_runtimes=["podman"],
        )
        with mock.patch("orbo.containers.probe_container_environment", return_value=fake_env):
            # Dry-run succeeds without executing
            dry = build_or_apply_container(art, self.paths, cfg, self.reg, image_tag="localhost/svc:dev", dry_run=True)
            self.assertTrue(dry.ok)
            self.assertIn("podman build", dry.message)

            # Non-interactive without assume_yes refuses to execute
            blocked = build_or_apply_container(art, self.paths, cfg, self.reg, image_tag="localhost/svc:dev", assume_yes=False)
            self.assertFalse(blocked.ok)
            self.assertIn("--yes", blocked.suggestion or "")

            # Confirmed build tracks image and SHA-256
            with mock.patch("orbo.containers.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="ok", stderr="")) as run_mock, \
                 mock.patch("orbo.containers._inspect_image_id", return_value="sha256:abc123"):
                built = build_or_apply_container(art, self.paths, cfg, self.reg, image_tag="localhost/svc:dev", assume_yes=True)
                self.assertTrue(built.ok, built.reason)
                self.assertEqual(run_mock.call_args.args[0][0], "podman")

            rec = self.reg.get_install(built.install_id or "")
            assert rec is not None
            findings = []
            with mock.patch("orbo.containers._inspect_image_id", return_value="sha256:abc123"):
                self.assertFalse(verify_container_install(rec, findings))
                self.assertEqual(findings, [])

            with mock.patch("orbo.containers._inspect_image_id", return_value=None):
                self.assertTrue(verify_container_install(rec, findings))
                self.assertEqual(findings[0].code, "pm_missing")

            with mock.patch("orbo.containers.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="", stderr="")) as rm_mock:
                rm = remove_container_install(rec, self.reg)
                self.assertTrue(rm.ok)
                self.assertEqual(rm_mock.call_args.args[0], ["podman", "rmi", "localhost/svc:dev"])

        with self.assertRaises(ValueError):
            validate_image_tag("bad;rm -rf /")

    def test_interactive_config_and_containers_submenu(self) -> None:
        cfg = Config()
        fake_mgrs = [
            ManagerStatus(
                name="apt", category="system", description="apt",
                installed=True, enabled=True, binary_path="/usr/bin/apt-get",
                baseline=True, install_supported=False, install_hint="",
            ),
            ManagerStatus(
                name="podman", category="container", description="podman",
                installed=True, enabled=False, binary_path="/usr/bin/podman",
                baseline=False, install_supported=True, install_hint="sudo apt-get install -y podman",
            ),
        ]
        # Main menu item 7 is Containers (optional):
        #   7 -> Containers submenu
        #   1 -> Toggle offer_containers ON
        #   2 -> Preferred runtime -> DOWN (podman) -> ENTER
        #   6 -> Back
        #   END -> UP -> ENTER (Save & exit)
        keys = [
            "7",
            "1",
            "2", "DOWN", "ENTER",
            "6",
            "END", "UP", "ENTER",
        ]
        with mock.patch("orbo.interactive.list_managers", return_value=fake_mgrs):
            saved = run_interactive_config(self.paths, cfg, key_reader=_keys(*keys), out=io.StringIO())
        self.assertTrue(saved)
        reloaded = load_config(self.paths)
        self.assertTrue(reloaded.offer_containers)
        self.assertEqual(reloaded.preferred_container_runtime, "podman")

        # Standalone `orbo containers` interactive menu persists immediately
        standalone_keys = ["1", "6"]  # toggle OFF, Done
        run_interactive_container_settings(self.paths, reloaded, key_reader=_keys(*standalone_keys), out=io.StringIO())
        self.assertFalse(load_config(self.paths).offer_containers)


if __name__ == "__main__":
    unittest.main()
