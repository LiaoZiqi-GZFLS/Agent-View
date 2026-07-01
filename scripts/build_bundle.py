"""Build a relocatable Agent-Controller bundle via conda-pack.

Usage:
    python scripts/build_bundle.py --profile cpu --output dist
    python scripts/build_bundle.py --profile gpu --output dist
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from agent_controller.mcp.manager import (
    FIRECRAWL_MCP_VERSION,
    OPEN_WEBSEARCH_VERSION,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = REPO_ROOT / "scripts" / "bundle_templates"

NODE_VERSION = "24.0.0"
NODE_URL = f"https://nodejs.org/dist/v{NODE_VERSION}/node-v{NODE_VERSION}-win-x64.zip"
# SHA256 of node-v{NODE_VERSION}-win-x64.zip (substitute NODE_VERSION) from
# https://nodejs.org/dist/v{NODE_VERSION}/SHASUMS256.txt
# Update this whenever NODE_VERSION changes.
NODE_SHA256 = "3d0fff80c87bb9a8d7f49f2f27832aa34a1477d137af46f5b14df5498be81304"

# Exact package specs the runtime manager will request via npx. Kept as a
# module-level tuple so tests can assert it stays in sync with the manager's
# version constants.
NPX_MCP_PACKAGES = (
    f"open-websearch@{OPEN_WEBSEARCH_VERSION}",
    f"firecrawl-mcp@{FIRECRAWL_MCP_VERSION}",
)


class BuildStepError(Exception):
    """Raised when a build subprocess step (conda, pip, weights download) fails."""


def run(cmd, **kwargs):
    cmd_str = " ".join(str(c) for c in cmd)
    print("$ " + cmd_str, file=sys.stderr)
    try:
        subprocess.run(cmd, check=True, **kwargs)
    except subprocess.CalledProcessError as exc:
        raise BuildStepError(f"Command failed: {cmd_str}") from exc


class ShasumsFetchError(Exception):
    """Raised when the nodejs.org SHASUMS256.txt cannot be fetched/parsed."""


class NodeIntegrityError(Exception):
    """Raised when the downloaded Node zip fails the SHA256 integrity check."""


class NpmCacheError(Exception):
    """Raised when warming the npm cache fails."""


class VisionAssetError(Exception):
    """Raised when a required GPU vision asset is missing or invalid."""


class NodeDownloadError(Exception):
    """Raised when the Node zip cannot be downloaded."""


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, timeout: int = 300):
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                with open(part, "wb") as f:
                    while True:
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        f.write(chunk)
        except Exception as exc:
            raise NodeDownloadError(f"Failed to download {url}: {exc}") from exc
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def _parse_shasums(text: str) -> dict:
    sums = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        filename = parts[1].lstrip("*").strip()
        sums[filename] = parts[0]
    return sums


def _fetch_shasums(version: str) -> dict:
    url = f"https://nodejs.org/dist/v{version}/SHASUMS256.txt"
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            text = resp.read().decode("utf-8")
    except Exception as exc:
        raise ShasumsFetchError(f"Failed to fetch SHASUMS256.txt: {exc}") from exc
    return _parse_shasums(text)


def download_portable_node(bundle_root: Path):
    node_zip = bundle_root / "node.zip"
    extracted = bundle_root / f"node-v{NODE_VERSION}-win-x64"
    success = False
    try:
        _download_file(NODE_URL, node_zip, timeout=300)

        actual_hash = _sha256_of(node_zip)
        if actual_hash.lower() != NODE_SHA256.lower():
            raise NodeIntegrityError(
                f"Node zip SHA256 mismatch with pinned constant: expected {NODE_SHA256}, got {actual_hash}"
            )

        try:
            shasums = _fetch_shasums(NODE_VERSION)
        except ShasumsFetchError as exc:
            print(
                f"Warning: could not fetch SHASUMS256.txt cross-check: {exc}; "
                "proceeding with pinned constant only",
                file=sys.stderr,
            )
            shasums = {}

        expected_hash = shasums.get(f"node-v{NODE_VERSION}-win-x64.zip")
        if expected_hash:
            if actual_hash.lower() != expected_hash.lower():
                raise NodeIntegrityError(
                    f"Node zip SHA256 mismatch with nodejs.org SHASUMS: expected {expected_hash}, got {actual_hash}"
                )
        elif shasums:
            print(
                "Warning: no SHA256 entry found in SHASUMS256.txt; "
                "proceeding with pinned constant only",
                file=sys.stderr,
            )

        shutil.rmtree(extracted, ignore_errors=True)
        shutil.unpack_archive(node_zip, bundle_root)
        node_dir = bundle_root / "node"
        shutil.rmtree(node_dir, ignore_errors=True)
        extracted.rename(node_dir)
        success = True
    finally:
        node_zip.unlink(missing_ok=True)
        # If unpacking/rename failed, don't leave a stale extracted tree behind.
        if not success:
            shutil.rmtree(extracted, ignore_errors=True)


def warm_npx_cache(bundle_root: Path):
    """Warm the npm cache with the full dependency closure of bundled MCP servers.

    Uses ``npm install --prefer-offline`` in a temp prefix so transitive
    dependencies are cached alongside the top-level packages. This gives the
    best-effort offline behavior documented in README-bundle.txt; fully
    air-gapped targets should still be smoke-tested before deployment because
    npx may re-resolve metadata at runtime.
    """
    npm = bundle_root / "node" / "npm.cmd"
    env = os.environ.copy()
    env["npm_config_cache"] = str(bundle_root / "npm-cache")
    # Resolve and cache the full dependency closure. --prefer-offline avoids
    # network work when the cache already has what it needs, but npx may still
    # contact the registry at runtime for metadata or newly-published transitive
    # versions. See README-bundle.txt for the offline-use caveat.
    for pkg in NPX_MCP_PACKAGES:
        print(f"$ npm install --prefer-offline {pkg}", file=sys.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [
                    str(npm),
                    "install",
                    "--prefer-offline",
                    "--no-save",
                    "--no-package-lock",
                    "--ignore-scripts",
                    pkg,
                ],
                env=env,
                cwd=tmp,
                capture_output=True,
                text=True,
            )
        if result.returncode != 0:
            raise NpmCacheError(
                f"Failed to warm npm cache for {pkg}: {result.stderr}"
            )


def download_weights(bundle_root: Path, caption: bool):
    download_script = REPO_ROOT / "scripts" / "download_omniparser_weights.py"
    cmd = [
        str(bundle_root / "env" / "python.exe"),
        str(download_script),
        "--weights-dir", str(bundle_root / "weights"),
    ]
    if caption:
        cmd.append("--caption")
    run(cmd)


def copy_vision_assets(bundle_root: Path) -> dict:
    """Copy local vision model binaries and GGUFs into the bundle.

    Expects env vars:
        VISION_GROUNDING_GGUF, VISION_GROUNDING_MMPROJ,
        VISION_LOOK_GGUF, VISION_LOOK_MMPROJ,
        LLAMA_SERVER_BIN
    """
    vision_dir = ensure_dir(bundle_root / "vision-models")
    llama_dir = ensure_dir(bundle_root / "llama")

    files = {
        "VISION_GROUNDING_GGUF": vision_dir,
        "VISION_GROUNDING_MMPROJ": vision_dir,
        "VISION_LOOK_GGUF": vision_dir,
        "VISION_LOOK_MMPROJ": vision_dir,
        "LLAMA_SERVER_BIN": llama_dir,
    }
    result = {}
    seen_names: dict[Path, set[str]] = {}
    for env_name, dest in files.items():
        src = os.environ.get(env_name)
        if not src:
            raise VisionAssetError(f"Missing env var {env_name} for GPU bundle")
        src_path = Path(src)
        if not src_path.exists():
            raise VisionAssetError(f"Vision asset not found: {src_path}")
        name = src_path.name
        dest_seen = seen_names.setdefault(dest, set())
        if name in dest_seen:
            raise VisionAssetError(f"Duplicate vision asset basename would collide: {name}")
        dest_seen.add(name)
        try:
            shutil.copy(src_path, dest / name)
        except (OSError, shutil.Error) as exc:
            raise VisionAssetError(
                f"Failed to copy {env_name} ({src_path}): {exc}"
            ) from exc
        result[env_name] = name
    return result


def render_template(src: Path, dst: Path, replacements: dict):
    text = src.read_text(encoding="utf-8")
    for key, value in replacements.items():
        text = text.replace(f"{{{{{key}}}}}", str(value))
    dst.write_text(text, encoding="utf-8")


def render_launchers(bundle_root: Path, profile: str, vision_files: dict):
    render_template(
        TEMPLATES_DIR / "agent-controller.cmd",
        bundle_root / "agent-controller.cmd",
        {},
    )
    if profile == "gpu":
        render_template(
            TEMPLATES_DIR / "start-vision.cmd",
            bundle_root / "start-vision.cmd",
            vision_files,
        )


def build_bundle(profile: str, output_dir: Path, skip_vision: bool = False, caption: bool = True) -> Path:
    work = Path(tempfile.mkdtemp(prefix=f"bundle-{profile}-"))
    try:
        bundle_root = ensure_dir(work / f"agent-controller-{profile}-win64")

        # 1. Create conda env with this package already installed non-editable.
        env_dir = bundle_root / "env"
        env_yml = REPO_ROOT / f"environment-{profile}.yml"
        run(["conda", "env", "create", "-f", str(env_yml), "-p", str(env_dir), "--yes"])

        # 2. Pack and unpack the env so paths become relocatable.
        tar_path = work / "env.tar.gz"
        run(["conda-pack", "-p", str(env_dir), "-o", str(tar_path)])
        shutil.rmtree(env_dir)
        shutil.unpack_archive(tar_path, env_dir)
        # Remove the marker so first-run launcher will call conda-unpack on target machine.
        (env_dir / ".unpacked").unlink(missing_ok=True)

        # 3. Create caption venv using the bundled python.
        cap_env = bundle_root / "env-caption"
        run([
            str(env_dir / "python.exe"), "-m", "venv",
            str(cap_env), "--system-site-packages"
        ])
        cap_pip = cap_env / "Scripts" / "pip.exe"
        run([str(cap_pip), "install", "-r", str(REPO_ROOT / "requirements-caption.txt")])

        # 4. Copy worker script.
        scripts_dir = ensure_dir(bundle_root / "scripts")
        shutil.copy(REPO_ROOT / "scripts" / "caption_worker.py", scripts_dir / "caption_worker.py")

        # 5. Download portable Node and warm npx cache.
        download_portable_node(bundle_root)
        warm_npx_cache(bundle_root)

        # 6. Download OmniParser weights.
        download_weights(bundle_root, caption=caption)

        # 7. GPU-only: vision models.
        if profile == "gpu" and not skip_vision:
            vision_files = copy_vision_assets(bundle_root)
        else:
            vision_files = {}

        # 8. Render launcher templates.
        render_launchers(bundle_root, profile, vision_files)

        # 9. Copy .env.example and README.
        shutil.copy(REPO_ROOT / ".env.example", bundle_root / ".env.example")
        shutil.copy(TEMPLATES_DIR / "README-bundle.txt", bundle_root / "README-bundle.txt")

        # 10. Zip.
        output_dir.mkdir(parents=True, exist_ok=True)
        zip_path = output_dir / f"agent-controller-{profile}-win64.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in bundle_root.rglob("*"):
                if file.is_file():
                    zf.write(file, file.relative_to(bundle_root.parent))
        return zip_path
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build Agent-Controller bundle")
    parser.add_argument("--profile", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument("--skip-vision", action="store_true", help="GPU only: omit vision models")
    parser.add_argument(
        "--caption",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download Florence-2 caption weights (default: True)",
    )
    args = parser.parse_args(argv)

    if sys.platform != "win32":
        parser.error("This build script only supports Windows bundles")

    if args.skip_vision and args.profile != "gpu":
        parser.error("--skip-vision is only meaningful for the gpu profile")

    for tool in ("conda", "conda-pack"):
        if shutil.which(tool) is None:
            raise SystemExit(f"Required tool not found in PATH: {tool}")

    try:
        zip_path = build_bundle(args.profile, args.output, skip_vision=args.skip_vision, caption=args.caption)
    except (
        NodeDownloadError,
        NodeIntegrityError,
        NpmCacheError,
        VisionAssetError,
        BuildStepError,
        OSError,
        shutil.Error,
    ) as exc:
        raise SystemExit(f"Bundle build failed: {exc}") from exc
    print(f"Built {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
