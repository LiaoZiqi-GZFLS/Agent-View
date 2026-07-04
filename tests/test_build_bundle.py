import hashlib
import os
import shutil
import subprocess
import urllib.error
import zipfile
from pathlib import Path

import pytest

from scripts.build_bundle import (
    NODE_SHA256,
    NODE_VERSION,
    NPX_MCP_PACKAGES,
    SERVICE_EXTRAS,
    BuildStepError,
    NodeDownloadError,
    NodeIntegrityError,
    NpmCacheError,
    ShasumsFetchError,
    VisionAssetError,
    _download_file,
    _fetch_shasums,
    _parse_shasums,
    _sha256_of,
    build_bundle,
    copy_vision_assets,
    download_portable_node,
    download_weights,
    main,
    render_template,
    run,
    warm_npx_cache,
)
from agent_controller.mcp.manager import (
    FIRECRAWL_MCP_VERSION,
    OPEN_WEBSEARCH_VERSION,
)


def test_render_template_replaces_placeholders(tmp_path):
    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("hello {{NAME}} {{NUM}}", encoding="utf-8")
    render_template(src, dst, {"NAME": "world", "NUM": 42})
    assert dst.read_text(encoding="utf-8") == "hello world 42"


def test_copy_vision_assets_requires_env_vars(monkeypatch, tmp_path):
    monkeypatch.delenv("VISION_GROUNDING_GGUF", raising=False)
    with pytest.raises(VisionAssetError):
        copy_vision_assets(tmp_path)


def test_sha256_of_known_vector(tmp_path):
    data = b"hello world"
    f = tmp_path / "hello.txt"
    f.write_bytes(data)
    assert _sha256_of(f) == hashlib.sha256(data).hexdigest()


def test_parse_shasums_basic():
    text = "aabbcc  node-v24.0.0-win-x64.zip\n"
    assert _parse_shasums(text) == {"node-v24.0.0-win-x64.zip": "aabbcc"}


def test_parse_shasums_binary_marker():
    text = "aabbcc  *node-v24.0.0-win-x64.zip\n"
    assert _parse_shasums(text) == {"node-v24.0.0-win-x64.zip": "aabbcc"}


def test_parse_shasums_ignores_blank_and_malformed():
    text = "\n  \naabbcc  good.zip\nmalformed\n"
    assert _parse_shasums(text) == {"good.zip": "aabbcc"}


def test_cli_no_caption_flag(monkeypatch):
    called = {}

    def fake_build_bundle(profile, output_dir, skip_vision=False, caption=True):
        called.update(
            {"profile": profile, "caption": caption, "skip_vision": skip_vision}
        )
        return output_dir / "agent-controller-cpu-win64.zip"

    monkeypatch.setattr("scripts.build_bundle.build_bundle", fake_build_bundle)
    monkeypatch.setattr("scripts.build_bundle.shutil.which", lambda tool: "/usr/bin/" + tool)
    monkeypatch.setattr("scripts.build_bundle.sys.platform", "win32")

    main(["--profile", "cpu", "--output", "/tmp/out", "--no-caption"])
    assert called["caption"] is False


def test_cli_skip_vision_rejected_for_cpu(monkeypatch):
    monkeypatch.setattr(
        "scripts.build_bundle.shutil.which", lambda tool: "/usr/bin/" + tool
    )
    monkeypatch.setattr("scripts.build_bundle.sys.platform", "win32")
    with pytest.raises(SystemExit):
        main(["--profile", "cpu", "--skip-vision"])


def test_cli_rejects_non_windows(monkeypatch):
    monkeypatch.setattr("scripts.build_bundle.sys.platform", "linux")
    with pytest.raises(SystemExit):
        main(["--profile", "cpu"])


def test_main_catches_os_error(monkeypatch):
    def fake_build_bundle(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr("scripts.build_bundle.build_bundle", fake_build_bundle)
    monkeypatch.setattr(
        "scripts.build_bundle.shutil.which", lambda tool: "/usr/bin/" + tool
    )
    monkeypatch.setattr("scripts.build_bundle.sys.platform", "win32")
    with pytest.raises(SystemExit, match="Bundle build failed"):
        main(["--profile", "cpu", "--output", "/tmp/out"])


def test_warm_npx_cache_warms_both_packages(tmp_path, monkeypatch):
    npm = tmp_path / "node" / "npm.cmd"
    npm.parent.mkdir(parents=True)
    npm.write_text("")
    calls = []

    def fake_run(cmd, env=None, cwd=None, **kwargs):
        calls.append((cmd, env, cwd))
        class _R:
            returncode = 0
            stderr = ""
        return _R()

    monkeypatch.setattr("scripts.build_bundle.subprocess.run", fake_run)
    warm_npx_cache(tmp_path)
    install_calls = [c for c in calls if "install" in c[0]]
    dry_calls = [c for c in calls if "exec" in c[0]]
    pkg_args = [c[0][-1] for c in install_calls]
    assert f"open-websearch@{OPEN_WEBSEARCH_VERSION}" in pkg_args
    assert f"firecrawl-mcp@{FIRECRAWL_MCP_VERSION}" in pkg_args
    assert len(dry_calls) == len(NPX_MCP_PACKAGES)
    for cmd, env, cwd in install_calls:
        assert cmd[0].endswith("npm.cmd")
        assert "install" in cmd
        assert "--no-save" in cmd
        assert "--no-package-lock" in cmd
        assert "--prefer-offline" not in cmd
        assert "--ignore-scripts" not in cmd
        assert env["npm_config_cache"] == str(tmp_path / "npm-cache")
        assert cwd is not None
        assert Path(cwd) != tmp_path
    for cmd, env, cwd in dry_calls:
        assert cmd[0].endswith("npm.cmd")
        assert "exec" in cmd
        assert "--prefer-offline" in cmd
        assert env["npm_config_cache"] == str(tmp_path / "npm-cache")


def test_warm_npx_cache_timeout_is_fatal(tmp_path, monkeypatch):
    npm = tmp_path / "node" / "npm.cmd"
    npm.parent.mkdir(parents=True)
    npm.write_text("")

    def fake_run(cmd, env=None, cwd=None, **kwargs):
        raise subprocess.TimeoutExpired(cmd, timeout=600)

    monkeypatch.setattr("scripts.build_bundle.subprocess.run", fake_run)
    with pytest.raises(NpmCacheError, match="timed out"):
        warm_npx_cache(tmp_path)


def test_warm_npx_cache_long_stderr_truncated(tmp_path, monkeypatch):
    npm = tmp_path / "node" / "npm.cmd"
    npm.parent.mkdir(parents=True)
    npm.write_text("")

    def fake_run(cmd, env=None, cwd=None, **kwargs):
        class _R:
            returncode = 1
            stderr = "x" * 5000
        return _R()

    monkeypatch.setattr("scripts.build_bundle.subprocess.run", fake_run)
    with pytest.raises(NpmCacheError) as excinfo:
        warm_npx_cache(tmp_path)
    msg = str(excinfo.value)
    assert "Failed to warm npm cache" in msg
    assert len(msg) < 2500


def test_copy_vision_assets_copies_files(tmp_path, monkeypatch):
    files = {
        "VISION_GROUNDING_GGUF": "grounding.gguf",
        "VISION_GROUNDING_MMPROJ": "grounding.mmproj",
        "VISION_LOOK_GGUF": "look.gguf",
        "VISION_LOOK_MMPROJ": "look.mmproj",
        "LLAMA_SERVER_BIN": "llama-server.exe",
    }
    expected = {}
    for env_name, filename in files.items():
        src = tmp_path / filename
        src.write_text(filename)
        monkeypatch.setenv(env_name, str(src))
        expected[env_name] = filename

    result = copy_vision_assets(tmp_path)
    assert result == expected
    for env_name, filename in files.items():
        if "LLAMA" in env_name:
            assert (tmp_path / "llama" / filename).read_text() == filename
        else:
            assert (tmp_path / "vision-models" / filename).read_text() == filename


def test_download_file_streams_and_renames_part(tmp_path, monkeypatch):
    class FakeResponse:
        _data = [b"hello ", b"world"]
        def read(self, size):
            return self._data.pop(0) if self._data else b""
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    def fake_urlopen(url, timeout=None):
        return FakeResponse()
    monkeypatch.setattr("scripts.build_bundle.urllib.request.urlopen", fake_urlopen)
    from scripts.build_bundle import _download_file
    dest = tmp_path / "node.zip"
    _download_file("https://example.com/node.zip", dest)
    assert dest.read_text() == "hello world"
    assert not (tmp_path / "node.zip.part").exists()


def test_build_bundle_cpu_zip_contains_expected_members(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.build_bundle.run", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.shutil.unpack_archive", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_portable_node", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.warm_npx_cache", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_weights", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.copy_vision_assets", lambda *a, **k: {})

    # Let build_bundle render launchers and copy real files for .env.example and README
    zip_path = build_bundle("cpu", tmp_path)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    assert any("agent-controller.cmd" in n for n in names)
    assert any(".env.example" in n for n in names)
    assert any("README-bundle.txt" in n for n in names)
    # No absolute paths leaked into the archive
    assert not any(n.startswith("/") or "\\" in n for n in names)


def test_warm_npx_cache_failure_is_fatal(tmp_path, monkeypatch):
    npm = tmp_path / "node" / "npm.cmd"
    npm.parent.mkdir(parents=True)
    npm.write_text("")

    def fake_run(cmd, env=None, cwd=None, **kwargs):
        class _R:
            returncode = 1
            stderr = "network error"
        return _R()

    monkeypatch.setattr("scripts.build_bundle.subprocess.run", fake_run)
    with pytest.raises(NpmCacheError, match="network error"):
        warm_npx_cache(tmp_path)


def test_warm_npx_cache_dry_run_failure_is_warning(tmp_path, monkeypatch, capsys):
    npm = tmp_path / "node" / "npm.cmd"
    npm.parent.mkdir(parents=True)
    npm.write_text("")
    calls = []

    # First call is install; make it succeed, subsequent are dry runs.
    def selective_run(cmd, env=None, cwd=None, **kwargs):
        calls.append((cmd, env, cwd))
        if "install" in cmd:
            class _R:
                returncode = 0
                stderr = ""
            return _R()
        class _Bad:
            returncode = 1
            stderr = "not versionable"
        return _Bad()

    monkeypatch.setattr("scripts.build_bundle.subprocess.run", selective_run)
    warm_npx_cache(tmp_path)  # should not raise
    assert any("exec" in c[0] for c in calls)
    assert "Warning: npx dry-run" in capsys.readouterr().err


def test_warm_npx_cache_missing_npm_is_fatal(tmp_path, monkeypatch):
    with pytest.raises(NpmCacheError, match="npm not found"):
        warm_npx_cache(tmp_path)


def test_download_weights_cpu_passes_no_detect(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("scripts.build_bundle.run", lambda cmd, **kwargs: calls.append(cmd))
    download_weights(tmp_path, "cpu", caption=True)
    assert any("--no-detect" in c for c in calls)


def test_download_weights_gpu_does_not_pass_no_detect(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("scripts.build_bundle.run", lambda cmd, **kwargs: calls.append(cmd))
    download_weights(tmp_path, "gpu", caption=True)
    assert not any("--no-detect" in c for c in calls)


def test_download_weights_rejects_invalid_profile(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Invalid profile"):
        download_weights(tmp_path, "foo", caption=True)


def test_build_bundle_gpu_env_example_sets_localhost_vision_urls(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.build_bundle.run", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.shutil.unpack_archive", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_portable_node", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.warm_npx_cache", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_weights", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.copy_vision_assets", lambda *a, **k: {})

    zip_path = build_bundle("gpu", tmp_path)
    with zipfile.ZipFile(zip_path) as zf:
        env_example = zf.read("agent-controller-gpu-win64/.env.example").decode("utf-8")
    assert "VISION_BASE_URL=http://localhost:8001/v1" in env_example
    assert "GROUNDING_UITARS_BASE_URL=http://localhost:8000/v1" in env_example


def test_build_bundle_cpu_env_example_does_not_set_localhost_vision_urls(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.build_bundle.run", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.shutil.unpack_archive", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_portable_node", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.warm_npx_cache", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_weights", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.copy_vision_assets", lambda *a, **k: {})

    zip_path = build_bundle("cpu", tmp_path)
    with zipfile.ZipFile(zip_path) as zf:
        env_example = zf.read("agent-controller-cpu-win64/.env.example").decode("utf-8")
    assert "VISION_BASE_URL=http://localhost:8001/v1" not in env_example
    assert "GROUNDING_UITARS_BASE_URL=http://localhost:8000/v1" not in env_example


def test_inject_gpu_env_example_handles_comments_and_blanks(tmp_path):
    from scripts.build_bundle import _inject_gpu_env_example

    bundle_root = tmp_path / "bundle"
    bundle_root.mkdir()
    env_path = bundle_root / ".env.example"
    env_path.write_text(
        "\n"
        "# Vision endpoints\n"
        " VISION_BASE_URL=https://example.com/v1\n"
        "\n"
        "  GROUNDING_UITARS_BASE_URL=https://example.com/v1\n"
        "OTHER=value\n",
        encoding="utf-8",
    )
    _inject_gpu_env_example(bundle_root)
    text = env_path.read_text(encoding="utf-8")
    assert "VISION_BASE_URL=http://localhost:8001/v1" in text
    assert "GROUNDING_UITARS_BASE_URL=http://localhost:8000/v1" in text
    assert "https://example.com" not in text
    assert "OTHER=value" in text


def test_download_file_wraps_network_error(tmp_path, monkeypatch):
    def fake_urlopen(url, timeout=None):
        raise urllib.error.URLError("no network")
    monkeypatch.setattr("scripts.build_bundle.urllib.request.urlopen", fake_urlopen)
    with pytest.raises(NodeDownloadError, match="no network"):
        _download_file("https://example.com/node.zip", tmp_path / "node.zip")
    assert not (tmp_path / "node.zip.part").exists()


def _make_dummy_zip(path: Path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"node-v{NODE_VERSION}-win-x64/README.txt", "node")


def _dummy_zip_hash(zip_path: Path) -> str:
    return hashlib.sha256(zip_path.read_bytes()).hexdigest()


@pytest.fixture
def dummy_node_zip(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    zip_path = src / "node.zip"
    _make_dummy_zip(zip_path)
    real_hash = _dummy_zip_hash(zip_path)

    def fake_download(url, dest, timeout=300):
        shutil.copy(zip_path, dest)

    return zip_path, real_hash, fake_download


def test_download_portable_node_hash_mismatch(tmp_path, monkeypatch, dummy_node_zip):
    zip_path, real_hash, fake_download = dummy_node_zip
    monkeypatch.setattr("scripts.build_bundle._download_file", fake_download)
    monkeypatch.setattr("scripts.build_bundle.NODE_SHA256", real_hash)
    monkeypatch.setattr(
        "scripts.build_bundle._fetch_shasums",
        lambda v: {f"node-v{NODE_VERSION}-win-x64.zip": "deadbeef"},
    )
    with pytest.raises(NodeIntegrityError):
        download_portable_node(tmp_path)


def test_download_portable_node_missing_hash(tmp_path, monkeypatch, dummy_node_zip, capsys):
    zip_path, real_hash, fake_download = dummy_node_zip
    monkeypatch.setattr("scripts.build_bundle._download_file", fake_download)
    monkeypatch.setattr("scripts.build_bundle.NODE_SHA256", real_hash)
    monkeypatch.setattr(
        "scripts.build_bundle._fetch_shasums",
        lambda v: {"some-other-file.zip": "aabbcc"},
    )
    download_portable_node(tmp_path)
    assert (tmp_path / "node").is_dir()
    assert (tmp_path / "node" / "README.txt").read_text() == "node"
    assert "proceeding with pinned constant only" in capsys.readouterr().err


def test_download_portable_node_happy_path(tmp_path, monkeypatch, dummy_node_zip):
    zip_path, real_hash, fake_download = dummy_node_zip
    monkeypatch.setattr("scripts.build_bundle._download_file", fake_download)
    monkeypatch.setattr("scripts.build_bundle.NODE_SHA256", real_hash)
    monkeypatch.setattr(
        "scripts.build_bundle._fetch_shasums",
        lambda v: {f"node-v{NODE_VERSION}-win-x64.zip": real_hash},
    )
    download_portable_node(tmp_path)
    assert (tmp_path / "node").is_dir()
    assert (tmp_path / "node" / "README.txt").read_text() == "node"


def test_download_portable_node_constant_mismatch(tmp_path, monkeypatch, dummy_node_zip):
    zip_path, real_hash, fake_download = dummy_node_zip
    monkeypatch.setattr("scripts.build_bundle._download_file", fake_download)
    monkeypatch.setattr("scripts.build_bundle.NODE_SHA256", "deadbeef")
    monkeypatch.setattr(
        "scripts.build_bundle._fetch_shasums",
        lambda v: {f"node-v{NODE_VERSION}-win-x64.zip": real_hash},
    )
    with pytest.raises(NodeIntegrityError):
        download_portable_node(tmp_path)


def test_download_portable_node_shasums_fetch_failure(tmp_path, monkeypatch, dummy_node_zip, capsys):
    zip_path, real_hash, fake_download = dummy_node_zip
    monkeypatch.setattr("scripts.build_bundle._download_file", fake_download)
    monkeypatch.setattr("scripts.build_bundle.NODE_SHA256", real_hash)
    monkeypatch.setattr(
        "scripts.build_bundle._fetch_shasums",
        lambda v: (_ for _ in ()).throw(ShasumsFetchError("network down")),
    )
    download_portable_node(tmp_path)
    assert (tmp_path / "node" / "README.txt").read_text() == "node"
    assert "proceeding with pinned constant only" in capsys.readouterr().err


def test_download_portable_node_cleans_zip_on_error(tmp_path, monkeypatch, dummy_node_zip):
    zip_path, real_hash, fake_download = dummy_node_zip
    monkeypatch.setattr("scripts.build_bundle._download_file", fake_download)
    monkeypatch.setattr("scripts.build_bundle.NODE_SHA256", "deadbeef")
    monkeypatch.setattr(
        "scripts.build_bundle._fetch_shasums",
        lambda v: {f"node-v{NODE_VERSION}-win-x64.zip": real_hash},
    )
    with pytest.raises(NodeIntegrityError):
        download_portable_node(tmp_path)
    assert not (tmp_path / "node.zip").exists()


def test_copy_vision_assets_rejects_duplicate_basenames(tmp_path, monkeypatch):
    a = tmp_path / "a" / "model.gguf"
    b = tmp_path / "b" / "model.gguf"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text("a")
    b.write_text("b")
    for key in ("VISION_GROUNDING_MMPROJ", "VISION_LOOK_MMPROJ", "LLAMA_SERVER_BIN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VISION_GROUNDING_GGUF", str(a))
    monkeypatch.setenv("VISION_LOOK_GGUF", str(b))
    with pytest.raises(VisionAssetError):
        copy_vision_assets(tmp_path)


def test_run_translates_called_process_error(monkeypatch):
    def fake_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr("scripts.build_bundle.subprocess.run", fake_run)
    with pytest.raises(BuildStepError):
        run(["false"])


def test_npx_cache_versions_match_manager_launch_specs():
    from agent_controller.mcp.manager import (
        FIRECRAWL_MCP_VERSION,
        OPEN_WEBSEARCH_VERSION,
    )
    from scripts.build_bundle import NPX_MCP_PACKAGES

    expected = {
        f"open-websearch@{OPEN_WEBSEARCH_VERSION}",
        f"firecrawl-mcp@{FIRECRAWL_MCP_VERSION}",
    }
    assert set(NPX_MCP_PACKAGES) == expected


def test_fetch_shasums_wraps_urlopen_error(monkeypatch):
    def fake_urlopen(url, timeout=None):
        raise urllib.error.URLError("down")
    monkeypatch.setattr("scripts.build_bundle.urllib.request.urlopen", fake_urlopen)
    with pytest.raises(ShasumsFetchError, match="down"):
        _fetch_shasums("24.0.0")


def test_build_bundle_propagates_vision_asset_error(tmp_path, monkeypatch):
    from scripts.build_bundle import VisionAssetError

    rm_calls = []
    real_rmtree = shutil.rmtree

    def tracked_rmtree(path, **kwargs):
        rm_calls.append(Path(path))
        kwargs.setdefault("ignore_errors", True)
        return real_rmtree(path, **kwargs)

    # Patch heavy steps to no-ops
    monkeypatch.setattr("scripts.build_bundle.run", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.shutil.unpack_archive", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_portable_node", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.warm_npx_cache", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_weights", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.render_launchers", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.shutil.copy", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.shutil.rmtree", tracked_rmtree)
    monkeypatch.setattr(
        "scripts.build_bundle.copy_vision_assets",
        lambda *a, **k: (_ for _ in ()).throw(VisionAssetError("missing asset")),
    )

    with pytest.raises(VisionAssetError, match="missing asset"):
        build_bundle("gpu", tmp_path)
    # The temp work dir should be removed in finally even when the build errors.
    assert any("bundle-gpu-" in p.name for p in rm_calls)


def test_build_bundle_cpu_service_venv_layout_and_extras(tmp_path, monkeypatch):
    calls = []

    def capture_run(cmd, **kwargs):
        calls.append(cmd)

    monkeypatch.setattr("scripts.build_bundle.run", capture_run)
    monkeypatch.setattr("scripts.build_bundle.shutil.unpack_archive", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_portable_node", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.warm_npx_cache", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_weights", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.copy_vision_assets", lambda *a, **k: {})
    monkeypatch.setattr("scripts.build_bundle.render_launchers", lambda *a, **k: None)

    build_bundle("cpu", tmp_path)
    venv_calls = [c for c in calls if "-m" in c and "venv" in c]
    install_calls = [c for c in calls if "install" in c and "-e" in c]

    service_venv_calls = [
        c for c in venv_calls
        if any(os.path.join("services", f"env-{name}") in " ".join(str(arg) for arg in c) for name in SERVICE_EXTRAS)
    ]
    assert len(service_venv_calls) == len(SERVICE_EXTRAS)
    for name in SERVICE_EXTRAS:
        expected = os.path.join("services", f"env-{name}")
        assert any(expected in " ".join(str(arg) for arg in c) for c in service_venv_calls)

    install_targets = " ".join(str(arg) for c in install_calls for arg in c)
    assert "[ocr-cpu]" in install_targets
    assert "[detect]" in install_targets
    assert "[vision]" in install_targets
    assert "[ocr-gpu]" not in install_targets


def test_build_bundle_gpu_service_venv_uses_ocr_gpu(tmp_path, monkeypatch):
    calls = []

    def capture_run(cmd, **kwargs):
        calls.append(cmd)

    monkeypatch.setattr("scripts.build_bundle.run", capture_run)
    monkeypatch.setattr("scripts.build_bundle.shutil.unpack_archive", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_portable_node", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.warm_npx_cache", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_weights", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.copy_vision_assets", lambda *a, **k: {})
    monkeypatch.setattr("scripts.build_bundle.render_launchers", lambda *a, **k: None)

    build_bundle("gpu", tmp_path)
    install_calls = [c for c in calls if "install" in c and "-e" in c]
    install_targets = " ".join(str(arg) for c in install_calls for arg in c)
    assert "[ocr-gpu]" in install_targets
    assert "[ocr-cpu]" not in install_targets
    assert "[detect]" in install_targets
    assert "[vision]" in install_targets


def test_build_bundle_service_extras_iterated_not_hardcoded(monkeypatch, tmp_path):
    """The build should iterate SERVICE_EXTRAS so new services are automatic."""
    calls = []

    def capture_run(cmd, **kwargs):
        calls.append(cmd)

    monkeypatch.setattr("scripts.build_bundle.run", capture_run)
    monkeypatch.setattr("scripts.build_bundle.shutil.unpack_archive", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_portable_node", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.warm_npx_cache", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_weights", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.copy_vision_assets", lambda *a, **k: {})
    monkeypatch.setattr("scripts.build_bundle.render_launchers", lambda *a, **k: None)

    build_bundle("cpu", tmp_path)
    service_venv_calls = [
        c for c in calls
        if "-m" in c and "venv" in c
        and any(os.path.join("services", f"env-{name}") in " ".join(str(arg) for arg in c) for name in SERVICE_EXTRAS)
    ]
    assert len(service_venv_calls) == len(SERVICE_EXTRAS)


def test_build_bundle_cpu_skips_vision_assets(tmp_path, monkeypatch):
    calls = {}
    rm_calls = []
    real_rmtree = shutil.rmtree

    def track(name, fn):
        def wrapper(*a, **k):
            calls[name] = True
            return fn(*a, **k)
        return wrapper

    def tracked_rmtree(path, **kwargs):
        rm_calls.append(Path(path))
        return real_rmtree(path, **kwargs)

    monkeypatch.setattr("scripts.build_bundle.run", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.shutil.unpack_archive", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_portable_node", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.warm_npx_cache", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.download_weights", lambda *a, **k: None)
    monkeypatch.setattr(
        "scripts.build_bundle.copy_vision_assets",
        track("copy_vision_assets", lambda *a, **k: {}),
    )
    monkeypatch.setattr("scripts.build_bundle.render_launchers", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.shutil.copy", lambda *a, **k: None)
    monkeypatch.setattr("scripts.build_bundle.shutil.rmtree", tracked_rmtree)

    zip_path = build_bundle("cpu", tmp_path)
    assert zip_path.exists()
    assert "copy_vision_assets" not in calls
    # The temp work dir should be removed in finally.
    assert any("bundle-cpu-" in p.name for p in rm_calls)
