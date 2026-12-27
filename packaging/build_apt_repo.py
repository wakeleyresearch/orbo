#!/usr/bin/env python3
"""Generate a standard static APT repository (optionally GPG-signed) from one or more `.deb` files.

Produces:
  <apt-dir>/pool/main/o/orbo/*.deb
  <apt-dir>/dists/stable/main/binary-{all,amd64,arm64}/Packages{,.gz}
  <apt-dir>/dists/stable/Release
  <apt-dir>/dists/stable/Release.gpg     (when --gpg-key is provided)
  <apt-dir>/dists/stable/InRelease       (when --gpg-key is provided)
  <apt-dir>/orbo-archive-keyring.gpg     (when --gpg-key is provided)
  <apt-dir>/setup.sh                     (one-line APT source + keyring installer)
  <apt-dir>/index.html                   (human landing page for GitHub Pages)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import shutil
import subprocess
from email.utils import formatdate
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = "https://wakeleyresearch.github.io/orbo/apt"
ARCHES = ("all", "amd64", "arm64")


def _deb_hashes(deb_path: Path) -> tuple[int, str, str, str]:
    data = deb_path.read_bytes()
    return (
        len(data),
        hashlib.md5(data).hexdigest(),  # noqa: S324 - APT Release/Packages requires legacy MD5 alongside SHA256
        hashlib.sha1(data).hexdigest(),  # noqa: S324 - APT Release/Packages requires SHA1 alongside SHA256
        hashlib.sha256(data).hexdigest(),
    )


def _deb_control_stanza(deb_path: Path, pool_rel: str) -> str:
    dpkg_deb = shutil.which("dpkg-deb")
    if not dpkg_deb:
        raise RuntimeError("`dpkg-deb` is required to extract control metadata.")
    proc = subprocess.run(
        [dpkg_deb, "-f", str(deb_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    size, md5, sha1, sha256 = _deb_hashes(deb_path)
    stanza = proc.stdout.strip()
    return (
        f"{stanza}\n"
        f"Filename: {pool_rel}\n"
        f"Size: {size}\n"
        f"MD5sum: {md5}\n"
        f"SHA1: {sha1}\n"
        f"SHA256: {sha256}\n"
    )


def _build_setup_sh(base_url: str, signed: bool) -> str:
    clean_url = base_url.rstrip("/")
    if signed:
        key_block = (
            'install -d -m 0755 /usr/share/keyrings\n'
            f'curl -fsSL "{clean_url}/orbo-archive-keyring.gpg" -o /usr/share/keyrings/orbo-archive-keyring.gpg\n'
            'chmod 0644 /usr/share/keyrings/orbo-archive-keyring.gpg\n'
        )
        auth_line = "Signed-By: /usr/share/keyrings/orbo-archive-keyring.gpg"
    else:
        key_block = ""
        auth_line = "Trusted: yes"

    return (
        "#!/usr/bin/env sh\n"
        "set -eu\n"
        'if [ "$(id -u)" -ne 0 ]; then\n'
        '  echo "Please run as root (e.g., curl -fsSL ' + clean_url + '/setup.sh | sudo sh)" >&2\n'
        "  exit 1\n"
        "fi\n"
        f"{key_block}"
        "install -d -m 0755 /etc/apt/sources.list.d\n"
        "cat > /etc/apt/sources.list.d/orbo.sources <<EOF\n"
        "Types: deb\n"
        f"URIs: {clean_url}\n"
        "Suites: stable\n"
        "Components: main\n"
        f"Architectures: {' '.join(ARCHES)}\n"
        f"{auth_line}\n"
        "EOF\n"
        "apt-get update\n"
        'echo "Configured orbo APT repository. Install with: sudo apt-get install -y orbo"\n'
    )


def build_apt_repo(
    deb_paths: list[Path],
    apt_dir: Path,
    *,
    base_url: str = DEFAULT_BASE_URL,
    gpg_key: str | None = None,
) -> Path:
    if not deb_paths:
        raise ValueError("At least one .deb file is required.")

    if apt_dir.exists():
        shutil.rmtree(apt_dir)
    pool_dir = apt_dir / "pool" / "main" / "o" / "orbo"
    pool_dir.mkdir(parents=True, exist_ok=True)

    stanzas: list[str] = []
    for deb in sorted(deb_paths):
        dest_deb = pool_dir / deb.name
        shutil.copy2(deb, dest_deb)
        pool_rel = f"pool/main/o/orbo/{deb.name}"
        stanzas.append(_deb_control_stanza(dest_deb, pool_rel))

    packages_text = "\n".join(stanzas) + ("\n" if stanzas else "")
    packages_bytes = packages_text.encode("utf-8")
    packages_gz = gzip.compress(packages_bytes, mtime=0)

    suite_dir = apt_dir / "dists" / "stable"
    index_records: list[tuple[str, bytes]] = []
    for arch in ARCHES:
        bdir = suite_dir / "main" / f"binary-{arch}"
        bdir.mkdir(parents=True, exist_ok=True)
        p_file = bdir / "Packages"
        pgz_file = bdir / "Packages.gz"
        p_file.write_bytes(packages_bytes)
        pgz_file.write_bytes(packages_gz)
        index_records.append((f"main/binary-{arch}/Packages", packages_bytes))
        index_records.append((f"main/binary-{arch}/Packages.gz", packages_gz))

    md5_lines = []
    sha1_lines = []
    sha256_lines = []
    for rel, raw in index_records:
        md5_lines.append(f" {hashlib.md5(raw).hexdigest()} {len(raw):>12} {rel}")  # noqa: S324
        sha1_lines.append(f" {hashlib.sha1(raw).hexdigest()} {len(raw):>12} {rel}")  # noqa: S324
        sha256_lines.append(f" {hashlib.sha256(raw).hexdigest()} {len(raw):>12} {rel}")

    release_text = (
        "Origin: orbo\n"
        "Label: orbo\n"
        "Suite: stable\n"
        "Codename: stable\n"
        f"Date: {formatdate(usegmt=True)}\n"
        f"Architectures: {' '.join(ARCHES)}\n"
        "Components: main\n"
        "Description: APT repository for orbo (wakeleyresearch/orbo)\n"
        "MD5Sum:\n" + "\n".join(md5_lines) + "\n"
        "SHA1:\n" + "\n".join(sha1_lines) + "\n"
        "SHA256:\n" + "\n".join(sha256_lines) + "\n"
    )
    release_file = suite_dir / "Release"
    release_file.write_text(release_text, encoding="utf-8")

    signed = False
    if gpg_key:
        gpg_bin = shutil.which("gpg")
        if not gpg_bin:
            raise RuntimeError("`gpg` is required when --gpg-key is specified.")
        keyring = apt_dir / "orbo-archive-keyring.gpg"
        subprocess.run([gpg_bin, "--yes", "--output", str(keyring), "--export", gpg_key], check=True)
        subprocess.run(
            [gpg_bin, "--batch", "--yes", "--local-user", gpg_key, "--armor", "--detach-sign", "--output", str(suite_dir / "Release.gpg"), str(release_file)],
            check=True,
        )
        subprocess.run(
            [gpg_bin, "--batch", "--yes", "--local-user", gpg_key, "--clearsign", "--output", str(suite_dir / "InRelease"), str(release_file)],
            check=True,
        )
        signed = True

    setup_sh = apt_dir / "setup.sh"
    setup_sh.write_text(_build_setup_sh(base_url, signed=signed), encoding="utf-8")
    os.chmod(setup_sh, 0o755)

    clean_url = base_url.rstrip("/")
    debs_html = "".join(f"<li><code>{d.name}</code></li>" for d in sorted(deb_paths))
    (apt_dir / "index.html").write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>orbo APT Repository</title></head>"
        "<body><h1>orbo APT Repository</h1>"
        "<p>Install <code>orbo</code> on Ubuntu / Debian:</p>"
        f"<pre>curl -fsSL {clean_url}/setup.sh | sudo sh\nsudo apt-get install -y orbo</pre>"
        f"<p>Signed: <strong>{signed}</strong></p>"
        f"<ul>{debs_html}</ul></body></html>\n",
        encoding="utf-8",
    )
    return apt_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build static APT repository from .deb artifacts.")
    parser.add_argument("--dist-dir", type=Path, default=REPO_ROOT / "dist", help="Directory containing `orbo_*_all.deb`")
    parser.add_argument("--apt-dir", type=Path, default=REPO_ROOT / "dist" / "apt", help="Output APT directory")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Public base URL for generated setup.sh")
    parser.add_argument("--gpg-key", default=os.environ.get("APT_GPG_KEY_ID") or None, help="Optional GPG key ID/fingerprint for Release signing")
    parser.add_argument("debs", nargs="*", type=Path, help="Explicit .deb files (default: all *.deb in --dist-dir)")
    args = parser.parse_args(argv)

    debs = list(args.debs) if args.debs else sorted(args.dist_dir.glob("*.deb"))
    build_apt_repo(debs, args.apt_dir, base_url=args.base_url, gpg_key=args.gpg_key)
    print(f"[apt-repo] Built at {args.apt_dir} ({len(debs)} .deb(s), signed={bool(args.gpg_key)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
