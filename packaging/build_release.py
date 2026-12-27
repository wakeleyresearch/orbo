#!/usr/bin/env python3
"""Build reproducible distribution artifacts for `orbo`:
  - Native Debian/Ubuntu package: `orbo_<version>_all.deb` (via dpkg-deb)
  - Single-file executable zipapp: `orbo-<version>.pyz` (stdlib zipapp)
  - Standard Python wheel & sdist: `orbo-<version>-py3-none-any.whl` + `orbo-<version>.tar.gz`
  - Checksum manifest: `SHA256SUMS`

Zero third-party tools required beyond standard Python (`setuptools` if building wheel/sdist)
and `dpkg-deb` for `.deb`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipapp
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
PACKAGE_DIR = SRC_DIR / "orbo"


def read_orbo_version() -> str:
    text = (PACKAGE_DIR / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    if not m:
        raise RuntimeError("Could not parse __version__ from src/orbo/__init__.py")
    return m.group(1).strip()


def _copy_orbo_package(dest_pkg_dir: Path) -> None:
    """Copy `src/orbo` cleanly excluding caches and compiled bytecode."""
    if dest_pkg_dir.exists():
        shutil.rmtree(dest_pkg_dir)
    shutil.copytree(
        PACKAGE_DIR,
        dest_pkg_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store"),
    )
    for root, dirs, files in os.walk(dest_pkg_dir):
        os.chmod(root, 0o755)
        for d in dirs:
            os.chmod(Path(root) / d, 0o755)
        for f in files:
            os.chmod(Path(root) / f, 0o644)


def _generate_completions_map() -> dict[str, str]:
    sys.path.insert(0, str(SRC_DIR))
    from orbo.cli import build_parser
    from orbo.completions import generate_completions

    parser = build_parser()
    return {shell: generate_completions(parser, shell) for shell in ("bash", "zsh", "fish")}


def build_zipapp(version: str, out_dir: Path) -> Path:
    """Build single-file executable `orbo-<version>.pyz`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"orbo-{version}.pyz"
    with tempfile.TemporaryDirectory(prefix="orbo-pyz-") as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        _copy_orbo_package(stage / "orbo")
        zipapp.create_archive(
            stage,
            target=target,
            interpreter="/usr/bin/env python3",
            main="orbo.cli:main",
            compressed=True,
        )
    os.chmod(target, 0o755)
    return target


def build_deb(
    version: str,
    out_dir: Path,
    *,
    maintainer: str = "Wakeley Research <maintainers@wakeleyresearch.org>",
) -> Path:
    """Build `orbo_<version>_all.deb` with shell completions and Debian control metadata."""
    dpkg_deb = shutil.which("dpkg-deb")
    if not dpkg_deb:
        raise RuntimeError("`dpkg-deb` is required to build .deb packages (install `dpkg`).")

    out_dir.mkdir(parents=True, exist_ok=True)
    deb_path = out_dir / f"orbo_{version}_all.deb"

    with tempfile.TemporaryDirectory(prefix="orbo-deb-") as tmp:
        root = Path(tmp) / f"orbo_{version}_all"
        debian_dir = root / "DEBIAN"
        usr_bin = root / "usr" / "bin"
        dist_pkgs = root / "usr" / "lib" / "python3" / "dist-packages"
        doc_dir = root / "usr" / "share" / "doc" / "orbo"
        bash_dir = root / "usr" / "share" / "bash-completion" / "completions"
        zsh_dir = root / "usr" / "share" / "zsh" / "vendor-completions"
        fish_dir = root / "usr" / "share" / "fish" / "vendor_completions.d"

        for d in (debian_dir, usr_bin, dist_pkgs, doc_dir, bash_dir, zsh_dir, fish_dir):
            d.mkdir(parents=True, exist_ok=True)
            os.chmod(d, 0o755)

        _copy_orbo_package(dist_pkgs / "orbo")

        # Entrypoint pinned to Debian/Ubuntu system python3 so /usr/lib/python3/dist-packages is always visible.
        bin_script = usr_bin / "orbo"
        bin_script.write_text(
            "#!/usr/bin/python3\n"
            "import sys\n"
            "from orbo.cli import main\n\n"
            'if __name__ == "__main__":\n'
            "    sys.exit(main())\n",
            encoding="utf-8",
        )
        os.chmod(bin_script, 0o755)

        comps = _generate_completions_map()
        (bash_dir / "orbo").write_text(comps["bash"], encoding="utf-8")
        (zsh_dir / "_orbo").write_text(comps["zsh"], encoding="utf-8")
        (fish_dir / "orbo.fish").write_text(comps["fish"], encoding="utf-8")
        for f in (bash_dir / "orbo", zsh_dir / "_orbo", fish_dir / "orbo.fish"):
            os.chmod(f, 0o644)

        license_file = REPO_ROOT / "LICENSE"
        if license_file.is_file():
            shutil.copy2(license_file, doc_dir / "copyright")
            os.chmod(doc_dir / "copyright", 0o644)
        readme_file = REPO_ROOT / "README.md"
        if readme_file.is_file():
            shutil.copy2(readme_file, doc_dir / "README.md")
            os.chmod(doc_dir / "README.md", 0o644)

        total_bytes = sum(
            p.stat().st_size
            for p in root.rglob("*")
            if p.is_file() and debian_dir not in p.parents
        )
        installed_kb = max(1, (total_bytes + 1023) // 1024)

        control_text = (
            "Package: orbo\n"
            f"Version: {version}\n"
            "Section: utils\n"
            "Priority: optional\n"
            "Architecture: all\n"
            "Depends: python3 (>= 3.11)\n"
            "Recommends: curl, ca-certificates\n"
            "Suggests: flatpak, snapd, pipx, git\n"
            f"Installed-Size: {installed_kb}\n"
            f"Maintainer: {maintainer}\n"
            "Homepage: https://github.com/wakeleyresearch/orbo\n"
            "Description: Universal Linux CLI installer, updater, integrity verifier & Gemini advisor\n"
            " Zero-dependency Python 3.11+ CLI that installs local packages, archives,\n"
            " AppImages, .deb/.rpm bundles, and upstream URLs, verifies integrity,\n"
            " tracks installations in SQLite, manages bulk/individual/self updates,\n"
            " and integrates optional Gemini-powered recommendation, debugging & setup.\n"
        )
        control_file = debian_dir / "control"
        control_file.write_text(control_text, encoding="utf-8")
        os.chmod(control_file, 0o644)

        proc = subprocess.run(
            [dpkg_deb, "--build", "--root-owner-group", str(root), str(deb_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"dpkg-deb failed: {proc.stderr or proc.stdout}")

    return deb_path


def build_python_dists(out_dir: Path, *, require: bool = False) -> list[Path]:
    """Build wheel and source distribution (`orbo-*.whl` and `orbo-*.tar.gz`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in out_dir.iterdir()}
    egg_info_existed = (SRC_DIR / "orbo.egg-info").exists()
    build_dir_existed = (REPO_ROOT / "build").exists()

    try:
        # Prefer `python -m build` when available, otherwise use setuptools.build_meta directly
        # (no internet / build-isolation overhead required since dependencies = []).
        try:
            import build  # type: ignore[import-not-found]  # noqa: F401

            proc = subprocess.run(
                [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(out_dir), str(REPO_ROOT)],
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"python -m build failed: {proc.stderr or proc.stdout}")
        except ImportError:
            try:
                import setuptools.build_meta  # type: ignore[import-not-found]  # noqa: F401
            except ImportError as exc:
                if require:
                    raise RuntimeError("Neither `build` nor `setuptools` is installed to create wheel/sdist.") from exc
                return []
            for fn_name in ("build_sdist", "build_wheel"):
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            f"import os, sys; from setuptools import build_meta; "
                            f"os.chdir(sys.argv[1]); build_meta.{fn_name}(sys.argv[2])"
                        ),
                        str(REPO_ROOT),
                        str(out_dir),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"setuptools.build_meta.{fn_name} failed: {proc.stderr or proc.stdout}")
    finally:
        if not egg_info_existed and (SRC_DIR / "orbo.egg-info").exists():
            shutil.rmtree(SRC_DIR / "orbo.egg-info", ignore_errors=True)
        if not build_dir_existed and (REPO_ROOT / "build").exists():
            shutil.rmtree(REPO_ROOT / "build", ignore_errors=True)

    return sorted(p for p in out_dir.iterdir() if p.name not in before and p.suffix in {".whl", ".gz"})


def write_sha256sums(out_dir: Path) -> Path:
    """Write `SHA256SUMS` covering all artifacts in `out_dir`."""
    entries: list[str] = []
    for p in sorted(out_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        entries.append(f"{digest}  {p.name}")
    manifest = out_dir / "SHA256SUMS"
    manifest.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build `.deb`, `.pyz`, `.whl`, `.tar.gz`, and `SHA256SUMS` for `orbo`.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "dist", help="Output directory (default: dist/)")
    parser.add_argument("--version", help="Override package version tag (default: src/orbo/__init__.py)")
    parser.add_argument("--skip-deb", action="store_true", help="Skip .deb build")
    parser.add_argument("--skip-pyz", action="store_true", help="Skip .pyz zipapp build")
    parser.add_argument("--skip-python-dist", action="store_true", help="Skip .whl and .tar.gz sdist build")
    parser.add_argument("--require-wheel", action="store_true", help="Fail if setuptools/build is missing")
    args = parser.parse_args(argv)

    version = (args.version or read_orbo_version()).lstrip("vV")
    built: list[Path] = []
    if not args.skip_deb:
        built.append(build_deb(version, args.out_dir))
    if not args.skip_pyz:
        built.append(build_zipapp(version, args.out_dir))
    if not args.skip_python_dist:
        built.extend(build_python_dists(args.out_dir, require=args.require_wheel))
    sums = write_sha256sums(args.out_dir)
    built.append(sums)
    for item in built:
        print(f"[built] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
