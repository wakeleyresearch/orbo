"""Optional container build & deployment support (Podman, Docker, Kubernetes)."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import AppPaths, Config
from .models import InstallResult, IntegrityFinding, TrackedFile, TrackedInstall
from .progress import get_active_session, run_logged_subprocess
from .registry import Registry, utc_now_iso
from .security import safe_name, sha256_file

_REAL_SUBPROCESS_RUN = subprocess.run

CONTAINER_RUNTIMES = ("podman", "docker", "kubernetes")
OCI_BUILD_RUNTIMES = ("podman", "docker")

_SAFE_TAG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/:@-]{0,127}$")
_SAFE_NS_RE = re.compile(r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")
_K8S_API_RE = re.compile(r"^\s*apiVersion\s*:\s*\S+", re.MULTILINE)
_K8S_KIND_RE = re.compile(
    r"^\s*kind\s*:\s*(Deployment|StatefulSet|DaemonSet|ReplicaSet|Job|CronJob|Pod|"
    r"Service|Ingress|ConfigMap|Secret|Namespace|PersistentVolumeClaim|"
    r"ServiceAccount|Role|RoleBinding|ClusterRole|ClusterRoleBinding|"
    r"HorizontalPodAutoscaler|NetworkPolicy|CustomResourceDefinition|List)\b",
    re.MULTILINE,
)

CONTAINERFILE_NAMES = {"dockerfile", "containerfile"}
COMPOSE_NAMES = {
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "compose.yaml",
}
KUSTOMIZE_NAMES = {"kustomization.yaml", "kustomization.yml"}

ConfirmPrompter = Callable[[str], bool]
RuntimePrompter = Callable[[list[str]], str | None]


@dataclass(slots=True)
class ContainerArtifact:
    """Detected container build or orchestration definition."""

    kind: str  # containerfile | compose | k8s_manifest | k8s_kustomize | helm_chart
    target_path: Path
    context_dir: Path
    inferred_name: str
    details: dict[str, Any]


@dataclass(slots=True)
class ContainerEnvironment:
    """Snapshot of container & orchestration tools detected on this system."""

    offer_containers: bool
    preferred_runtime: str
    podman: str | None
    docker: str | None
    buildah: str | None
    kubectl: str | None
    helm: str | None
    kind: str | None
    minikube: str | None
    kube_context: str | None
    enabled_runtimes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "offer_containers": self.offer_containers,
            "preferred_runtime": self.preferred_runtime,
            "installed": {
                "podman": self.podman,
                "docker": self.docker,
                "buildah": self.buildah,
                "kubectl": self.kubectl,
                "helm": self.helm,
                "kind": self.kind,
                "minikube": self.minikube,
            },
            "kube_context": self.kube_context,
            "enabled_runtimes": list(self.enabled_runtimes),
        }


def _current_kube_context(kubectl: str | None) -> str | None:
    if not kubectl:
        return None
    try:
        proc = subprocess.run(
            [kubectl, "config", "current-context"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        ctx = proc.stdout.strip()
        return ctx if proc.returncode == 0 and ctx else None
    except (OSError, subprocess.SubprocessError):
        return None


def _is_runtime_enabled(name: str, installed: bool, config: Config) -> bool:
    if not installed:
        return False
    if name in config.enabled_managers:
        return bool(config.enabled_managers[name])
    return bool(config.offer_containers)


def probe_container_environment(config: Config) -> ContainerEnvironment:
    """Detect installed and enabled container runtimes/orchestrators."""
    podman = shutil.which("podman")
    docker = shutil.which("docker")
    buildah = shutil.which("buildah")
    kubectl = shutil.which("kubectl")
    helm = shutil.which("helm")
    kind = shutil.which("kind")
    minikube = shutil.which("minikube")

    enabled: list[str] = []
    if _is_runtime_enabled("podman", bool(podman), config):
        enabled.append("podman")
    if _is_runtime_enabled("docker", bool(docker), config):
        enabled.append("docker")
    if _is_runtime_enabled("kubernetes", bool(kubectl), config):
        enabled.append("kubernetes")

    return ContainerEnvironment(
        offer_containers=config.offer_containers,
        preferred_runtime=config.preferred_container_runtime,
        podman=podman,
        docker=docker,
        buildah=buildah,
        kubectl=kubectl,
        helm=helm,
        kind=kind,
        minikube=minikube,
        kube_context=_current_kube_context(kubectl),
        enabled_runtimes=enabled,
    )


def _looks_like_k8s_manifest(path: Path) -> bool:
    if path.suffix.lower() not in {".yaml", ".yml"}:
        return False
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")[:65536]
    except OSError:
        return False
    return bool(_K8S_API_RE.search(content) and _K8S_KIND_RE.search(content))


def detect_container_artifact(path_input: str | Path) -> ContainerArtifact | None:
    """Detect Containerfile/Dockerfile, Compose, Kustomize, Helm chart, or K8s manifest."""
    path = Path(path_input).expanduser()
    if not path.exists():
        return None

    if path.is_dir():
        for name in ("Containerfile", "Dockerfile"):
            cf = path / name
            if cf.is_file():
                return ContainerArtifact(
                    kind="containerfile",
                    target_path=cf,
                    context_dir=path,
                    inferred_name=safe_name(path.name),
                    details={"file": name},
                )
        for name in ("compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml"):
            comp = path / name
            if comp.is_file():
                return ContainerArtifact(
                    kind="compose",
                    target_path=comp,
                    context_dir=path,
                    inferred_name=safe_name(path.name),
                    details={"file": name},
                )
        for name in ("kustomization.yaml", "kustomization.yml"):
            kf = path / name
            if kf.is_file():
                return ContainerArtifact(
                    kind="k8s_kustomize",
                    target_path=path,
                    context_dir=path,
                    inferred_name=safe_name(path.name),
                    details={"file": name},
                )
        chart = path / "Chart.yaml"
        if chart.is_file():
            chart_name = safe_name(path.name)
            try:
                for line in chart.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.strip().startswith("name:"):
                        chart_name = safe_name(line.split(":", 1)[1].strip().strip("'\""))
                        break
            except OSError:
                pass
            return ContainerArtifact(
                kind="helm_chart",
                target_path=path,
                context_dir=path,
                inferred_name=chart_name,
                details={"file": "Chart.yaml"},
            )
        return None

    lower = path.name.lower()
    if lower in CONTAINERFILE_NAMES or lower.startswith("dockerfile.") or lower.startswith("containerfile.") or lower.endswith(".dockerfile"):
        return ContainerArtifact(
            kind="containerfile",
            target_path=path,
            context_dir=path.parent,
            inferred_name=safe_name(path.parent.name if lower in CONTAINERFILE_NAMES else path.stem),
            details={"file": path.name},
        )
    if lower in COMPOSE_NAMES:
        return ContainerArtifact(
            kind="compose",
            target_path=path,
            context_dir=path.parent,
            inferred_name=safe_name(path.parent.name),
            details={"file": path.name},
        )
    if lower in KUSTOMIZE_NAMES:
        return ContainerArtifact(
            kind="k8s_kustomize",
            target_path=path.parent,
            context_dir=path.parent,
            inferred_name=safe_name(path.parent.name),
            details={"file": path.name},
        )
    if lower == "chart.yaml":
        return ContainerArtifact(
            kind="helm_chart",
            target_path=path.parent,
            context_dir=path.parent,
            inferred_name=safe_name(path.parent.name),
            details={"file": path.name},
        )
    if _looks_like_k8s_manifest(path):
        return ContainerArtifact(
            kind="k8s_manifest",
            target_path=path,
            context_dir=path.parent,
            inferred_name=safe_name(path.stem),
            details={"file": path.name},
        )
    return None


def validate_image_tag(tag: str) -> str:
    cleaned = tag.strip()
    if not cleaned or not _SAFE_TAG_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid container image tag: {tag!r}")
    return cleaned


def _resolve_runtime_choices(
    artifact: ContainerArtifact,
    env: ContainerEnvironment,
    *,
    runtime_override: str | None,
    allow_disabled_override: bool,
) -> tuple[list[str], str | None]:
    if artifact.kind in {"k8s_manifest", "k8s_kustomize", "helm_chart"}:
        if runtime_override and runtime_override != "kubernetes":
            return [], f"'{artifact.kind}' requires Kubernetes (kubectl/helm), not '{runtime_override}'."
        if artifact.kind == "helm_chart":
            if not env.helm:
                return [], "Helm is not installed on this system (required for Chart.yaml)."
            return ["kubernetes"], None
        if not env.kubectl:
            return [], "kubectl is not installed. Run `orbo managers install kubernetes` or install kubectl manually."
        return ["kubernetes"], None

    # containerfile or compose
    installed_oci = [r for r in OCI_BUILD_RUNTIMES if getattr(env, r)]
    if runtime_override:
        r = runtime_override.lower().strip()
        if r == "k8s":
            r = "kubernetes"
        if r == "kubernetes":
            if artifact.kind == "compose":
                return [], "Compose files require Podman or Docker (not kubectl)."
            if not installed_oci:
                return [], "Building a container image for Kubernetes requires Podman or Docker installed locally."
            return ["kubernetes"], None
        if r not in OCI_BUILD_RUNTIMES:
            return [], f"Unsupported container runtime: {runtime_override!r}"
        if not getattr(env, r):
            return [], f"Container runtime '{r}' is not installed. Run `orbo managers install {r}`."
        return [r], None

    eligible = [r for r in OCI_BUILD_RUNTIMES if r in env.enabled_runtimes]
    if not eligible and allow_disabled_override:
        eligible = installed_oci
    if not eligible:
        if installed_oci:
            return [], f"Installed runtime(s) ({', '.join(installed_oci)}) are disabled. Enable them with `orbo managers enable {installed_oci[0]}`."
        return [], "No container build runtime (podman or docker) is installed. Run `orbo managers install podman` or `orbo managers install docker`."

    pref = env.preferred_runtime
    if pref in eligible:
        return [pref], None
    if pref == "kubernetes" and artifact.kind == "containerfile":
        return ["kubernetes"], None
    return eligible, None


def _compose_cmd(runtime: str, compose_file: Path) -> list[str] | None:
    if runtime == "podman":
        if shutil.which("podman"):
            return ["podman", "compose", "-f", str(compose_file), "build"]
        if shutil.which("podman-compose"):
            return ["podman-compose", "-f", str(compose_file), "build"]
        return None
    if runtime == "docker":
        if shutil.which("docker"):
            return ["docker", "compose", "-f", str(compose_file), "build"]
        if shutil.which("docker-compose"):
            return ["docker-compose", "-f", str(compose_file), "build"]
        return None
    return None


def _inspect_image_id(runtime: str, image_tag: str) -> str | None:
    binary = shutil.which(runtime)
    if not binary:
        return None
    try:
        proc = subprocess.run(
            [binary, "image", "inspect", "--format", "{{.Id}}", image_tag],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        out = proc.stdout.strip()
        return out if proc.returncode == 0 and out else None
    except (OSError, subprocess.SubprocessError):
        return None


def _snapshot_source(path: Path, kind: str) -> list[TrackedFile]:
    if not path.is_file():
        return []
    st = path.lstat()
    return [
        TrackedFile(
            path=str(path.resolve()),
            kind=kind,
            sha256=sha256_file(path),
            size=st.st_size,
            mode=stat.S_IMODE(st.st_mode),
        )
    ]


def build_or_apply_container(
    artifact: ContainerArtifact,
    paths: AppPaths,
    config: Config,
    registry: Registry,
    *,
    runtime_override: str | None = None,
    name_override: str | None = None,
    image_tag: str | None = None,
    namespace: str | None = None,
    kube_context: str | None = None,
    dry_run: bool = False,
    assume_yes: bool = False,
    allow_explicit: bool = False,
    confirm_prompter: ConfirmPrompter | None = None,
    runtime_prompter: RuntimePrompter | None = None,
) -> InstallResult:
    """Build a container image/compose stack or apply a Kubernetes/Helm resource."""
    app_name = safe_name(name_override or artifact.inferred_name)
    if not config.offer_containers and not allow_explicit:
        return InstallResult(
            ok=False,
            name=app_name,
            reason=f"Detected container definition ({artifact.kind}: {artifact.target_path.name}), but optional container support is disabled.",
            suggestion=(
                "Enable it persistently with `orbo config set offer_containers on` "
                "(or `orbo containers enable`), or run once with `--container`."
            ),
        )

    env = probe_container_environment(config)
    choices, err = _resolve_runtime_choices(
        artifact,
        env,
        runtime_override=runtime_override,
        allow_disabled_override=allow_explicit,
    )
    if err or not choices:
        return InstallResult(
            ok=False,
            name=app_name,
            reason=err or "No compatible container runtime available.",
            suggestion="Install/enable podman, docker, or kubernetes (`orbo containers status` / `orbo managers list`).",
        )

    chosen_runtime = choices[0]
    warnings: list[str] = []
    if len(choices) > 1:
        if runtime_prompter is not None and not assume_yes:
            picked = runtime_prompter(choices)
            if not picked:
                return InstallResult(
                    ok=False,
                    name=app_name,
                    reason="Cancelled during container runtime selection.",
                    suggestion=f"Re-run with `--prefer {choices[0]}` or `--runtime {choices[0]}`.",
                )
            chosen_runtime = picked
        else:
            warnings.append(f"Multiple container runtimes available ({', '.join(choices)}); selected '{chosen_runtime}'.")

    # Validate optional namespace
    if namespace and not _SAFE_NS_RE.match(namespace):
        return InstallResult(
            ok=False,
            name=app_name,
            manager=chosen_runtime,
            reason=f"Invalid Kubernetes namespace: {namespace!r}",
            suggestion="Use lowercase DNS-label characters (a-z, 0-9, '-').",
        )

    # Determine concrete command + tracking metadata
    cmd: list[str]
    follow_up_cmd: list[str] | None = None
    install_kind: str
    resolved_tag: str | None = None
    effective_context = kube_context or env.kube_context
    instructions: list[str] = []

    if artifact.kind == "containerfile":
        try:
            resolved_tag = validate_image_tag(image_tag or f"localhost/{app_name}:latest")
        except ValueError as exc:
            return InstallResult(ok=False, name=app_name, manager=chosen_runtime, reason=str(exc), suggestion="Pass a valid tag via `--tag name:tag`.")
        builder = chosen_runtime
        if chosen_runtime == "kubernetes":
            builder = "podman" if env.podman else "docker"
            if not getattr(env, builder):
                return InstallResult(ok=False, name=app_name, manager="kubernetes", reason="Need podman or docker to build image for Kubernetes.")
        cmd = [builder, "build", "-t", resolved_tag, "-f", str(artifact.target_path.resolve()), str(artifact.context_dir.resolve())]
        install_kind = "container_image"
        warnings.append("Container builds execute instructions from the Dockerfile/Containerfile.")
        if chosen_runtime == "kubernetes":
            if env.kind:
                follow_up_cmd = [env.kind, "load", "docker-image", resolved_tag] if builder == "docker" else None
                if follow_up_cmd is None:
                    instructions.append(f"Load into kind if needed: save image with `{builder} save {resolved_tag} -o /tmp/{app_name}.tar && kind load image-archive /tmp/{app_name}.tar`.")
            elif env.minikube:
                instructions.append(f"Load into minikube if needed: `minikube image load {resolved_tag}`.")
            else:
                instructions.append(f"Image built locally with {builder}. Push to a registry or load into your cluster before deploying.")
        else:
            instructions.append(f"Run with: `{builder} run --rm -it {resolved_tag}`")

    elif artifact.kind == "compose":
        compose_cmd = _compose_cmd(chosen_runtime, artifact.target_path.resolve())
        if not compose_cmd:
            return InstallResult(
                ok=False,
                name=app_name,
                manager=chosen_runtime,
                reason=f"Compose tool for '{chosen_runtime}' was not found.",
                suggestion=f"Install `{chosen_runtime}-compose` or Docker/Podman compose plugin.",
            )
        cmd = compose_cmd
        install_kind = "compose"
        warnings.append("Compose builds execute Dockerfile instructions for each service.")
        instructions.append(f"Start services when ready: `{chosen_runtime} compose -f {artifact.target_path} up -d`")

    elif artifact.kind in {"k8s_manifest", "k8s_kustomize"}:
        flag = "-k" if artifact.kind == "k8s_kustomize" else "-f"
        cmd = ["kubectl", "apply", flag, str(artifact.target_path.resolve())]
        if effective_context:
            cmd.extend(["--context", effective_context])
        if namespace:
            cmd.extend(["--namespace", namespace])
        install_kind = artifact.kind
        ctx_label = effective_context or "default"
        warnings.append(f"Applying Kubernetes resources modifies cluster context '{ctx_label}'.")
        instructions.append(f"Inspect resources with: `kubectl get all{f' -n {namespace}' if namespace else ''}`")

    elif artifact.kind == "helm_chart":
        cmd = ["helm", "upgrade", "--install", app_name, str(artifact.target_path.resolve())]
        if effective_context:
            cmd.extend(["--kube-context", effective_context])
        if namespace:
            cmd.extend(["--namespace", namespace, "--create-namespace"])
        install_kind = "helm_chart"
        ctx_label = effective_context or "default"
        warnings.append(f"Installing Helm chart modifies cluster context '{ctx_label}'.")
        instructions.append(f"Inspect release with: `helm status {app_name}{f' -n {namespace}' if namespace else ''}`")
    else:
        return InstallResult(ok=False, name=app_name, reason=f"Unsupported container artifact kind: {artifact.kind}")

    if dry_run:
        if artifact.kind in {"k8s_manifest", "k8s_kustomize"} and env.kubectl:
            cmd_preview = " ".join([*cmd, "--dry-run=client"])
        else:
            cmd_preview = " ".join(cmd)
        return InstallResult(
            ok=True,
            dry_run=True,
            name=app_name,
            manager=chosen_runtime,
            install_path=str(artifact.target_path.resolve()),
            message=f"Would run: {cmd_preview}",
            instructions=instructions,
            warnings=warnings,
        )

    # Always require explicit confirmation for container builds/cluster applies unless --yes.
    if not assume_yes:
        if confirm_prompter is None:
            return InstallResult(
                ok=False,
                name=app_name,
                manager=chosen_runtime,
                reason="Refusing to build container / apply cluster resources without confirmation in non-interactive mode.",
                suggestion=f"Re-run with `--yes` after reviewing: {' '.join(cmd)}",
                warnings=warnings,
            )
        prompt_text = f"Execute via {chosen_runtime}:\n  {' '.join(cmd)}"
        if warnings:
            prompt_text += "\nNote: " + " ".join(warnings)
        if not confirm_prompter(prompt_text):
            return InstallResult(
                ok=False,
                name=app_name,
                manager=chosen_runtime,
                reason="Cancelled by user before container build/apply.",
            )

    if subprocess.run is _REAL_SUBPROCESS_RUN and get_active_session() is not None:
        proc = run_logged_subprocess(cmd, timeout=600, label=chosen_runtime)
    else:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        err_lines = (proc.stderr or proc.stdout or "").strip().splitlines()
        detail = err_lines[-1] if err_lines else f"exit code {proc.returncode}"
        return InstallResult(
            ok=False,
            name=app_name,
            manager=chosen_runtime,
            reason=f"Container operation failed: {detail}",
            suggestion=f"Inspect or retry manually: {' '.join(cmd)}",
            warnings=warnings,
        )

    if follow_up_cmd:
        if subprocess.run is _REAL_SUBPROCESS_RUN and get_active_session() is not None:
            fu = run_logged_subprocess(follow_up_cmd, timeout=180, label="cluster-load")
        else:
            fu = subprocess.run(follow_up_cmd, check=False, capture_output=True, text=True, timeout=180)
        if fu.returncode != 0:
            warnings.append(f"Image built, but loading into cluster failed: {' '.join(follow_up_cmd)}")
        else:
            instructions.append(f"Loaded image '{resolved_tag}' into kind cluster.")

    builder_used = "podman" if (chosen_runtime == "kubernetes" and artifact.kind == "containerfile" and env.podman) else (
        "docker" if (chosen_runtime == "kubernetes" and artifact.kind == "containerfile") else chosen_runtime
    )
    image_id = _inspect_image_id(builder_used, resolved_tag) if resolved_tag else None
    src_files = _snapshot_source(artifact.target_path, "container_spec")
    src_sha = src_files[0].sha256 if src_files else None

    now = utc_now_iso()
    existing = registry.find_existing_by_identity(name=app_name, manager=chosen_runtime, package_name=resolved_tag or app_name)
    record = TrackedInstall(
        id=existing.id if existing else registry.generate_id(app_name),
        name=app_name,
        version=resolved_tag or "latest",
        manager=chosen_runtime,
        install_kind=install_kind,
        source=str(artifact.target_path.resolve()),
        source_url=None,
        package_name=resolved_tag or app_name,
        install_path=str(artifact.target_path.resolve()),
        bin_paths=[],
        aliases=[app_name, *( [resolved_tag] if resolved_tag else [] )],
        source_sha256=src_sha,
        installed_at=existing.installed_at if existing else now,
        updated_at=now,
        last_verified_at=now,
        last_verify_status="OK",
        metadata={
            "container_kind": artifact.kind,
            "runtime": chosen_runtime,
            "builder": builder_used,
            "image_tag": resolved_tag,
            "image_id": image_id,
            "namespace": namespace,
            "kube_context": effective_context,
        },
        files=src_files,
    )
    registry.upsert_install(record)
    return InstallResult(
        ok=True,
        name=app_name,
        version=resolved_tag,
        manager=chosen_runtime,
        install_id=record.id,
        install_path=str(artifact.target_path.resolve()),
        message=f"Completed {install_kind} via {chosen_runtime}" + (f" (image: {resolved_tag})" if resolved_tag else "") + ".",
        instructions=instructions,
        warnings=warnings,
    )


def verify_container_install(record: TrackedInstall, findings: list[IntegrityFinding]) -> bool:
    """Verify container image existence/ID or Kubernetes resource presence."""
    has_missing = False
    kind = record.install_kind
    if kind == "container_image":
        tag = record.metadata.get("image_tag") or record.package_name
        builder = record.metadata.get("builder") or record.manager
        if tag and builder in OCI_BUILD_RUNTIMES:
            actual_id = _inspect_image_id(builder, tag)
            if not actual_id:
                has_missing = True
                findings.append(
                    IntegrityFinding(
                        severity="fail",
                        code="pm_missing",
                        path=None,
                        message=f"Container image '{tag}' was not found in {builder}.",
                        suggestion=f"Rebuild with `orbo containers build {record.source}` or unregister with `orbo remove {record.name}`.",
                    )
                )
            elif record.metadata.get("image_id") and actual_id != record.metadata["image_id"]:
                findings.append(
                    IntegrityFinding(
                        severity="warn",
                        code="image_id_changed",
                        path=None,
                        message=f"Container image ID changed for '{tag}' (rebuilt outside orbo).",
                        suggestion="Confirm the rebuild was intentional.",
                    )
                )
    elif kind in {"k8s_manifest", "k8s_kustomize"} and shutil.which("kubectl"):
        flag = "-k" if kind == "k8s_kustomize" else "-f"
        cmd = ["kubectl", "get", flag, record.source]
        if record.metadata.get("kube_context"):
            cmd.extend(["--context", record.metadata["kube_context"]])
        if record.metadata.get("namespace"):
            cmd.extend(["--namespace", record.metadata["namespace"]])
        try:
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=10)
            if proc.returncode != 0:
                findings.append(
                    IntegrityFinding(
                        severity="warn",
                        code="k8s_check_failed",
                        path=None,
                        message=f"Could not verify Kubernetes resources for '{record.name}'.",
                        suggestion="Check cluster connectivity and context.",
                    )
                )
        except (OSError, subprocess.SubprocessError):
            pass
    return has_missing


def remove_container_install(record: TrackedInstall, registry: Registry, *, dry_run: bool = False) -> InstallResult:
    """Remove a tracked container image, K8s manifest resource, or Helm release."""
    kind = record.install_kind
    cmd: list[str] | None = None
    if kind == "container_image":
        tag = record.metadata.get("image_tag") or record.package_name
        builder = record.metadata.get("builder") or record.manager
        if tag and builder in OCI_BUILD_RUNTIMES:
            cmd = [builder, "rmi", tag]
    elif kind in {"k8s_manifest", "k8s_kustomize"}:
        flag = "-k" if kind == "k8s_kustomize" else "-f"
        cmd = ["kubectl", "delete", flag, record.source]
        if record.metadata.get("kube_context"):
            cmd.extend(["--context", record.metadata["kube_context"]])
        if record.metadata.get("namespace"):
            cmd.extend(["--namespace", record.metadata["namespace"]])
    elif kind == "helm_chart":
        cmd = ["helm", "uninstall", record.name]
        if record.metadata.get("kube_context"):
            cmd.extend(["--kube-context", record.metadata["kube_context"]])
        if record.metadata.get("namespace"):
            cmd.extend(["--namespace", record.metadata["namespace"]])
    elif kind == "compose":
        registry.remove_install(record.id)
        return InstallResult(ok=True, name=record.name, manager=record.manager, message=f"Unregistered compose build '{record.name}' (images kept).")

    if not cmd:
        return InstallResult(ok=False, name=record.name, manager=record.manager, reason="Cannot determine cleanup command for container record.")
    if dry_run:
        return InstallResult(ok=True, dry_run=True, name=record.name, manager=record.manager, message=f"Would run: {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return InstallResult(
            ok=False,
            name=record.name,
            manager=record.manager,
            reason=err[-1] if err else f"exit code {proc.returncode}",
            suggestion=f"Try running manually: {' '.join(cmd)}",
        )
    registry.remove_install(record.id)
    return InstallResult(ok=True, name=record.name, manager=record.manager, message=f"Removed container artifact '{record.name}' via `{cmd[0]}` and unregistered.")
