import asyncio
import sys
from unittest.mock import AsyncMock, patch

import pytest

from agent_controller.mcp.manager import McpManager, OPEN_WEBSEARCH_VERSION


def _fake_settings(**overrides):
    defaults = {
        "mcp_playwright_enabled": False,
        "mcp_uia_enabled": False,
        "mcp_context7_enabled": False,
        "mcp_duckduckgo_enabled": False,
        "mcp_firecrawl_enabled": False,
        "mcp_open_websearch_enabled": False,
        "mcp_perception_ocr_enabled": False,
        "mcp_perception_detect_enabled": False,
        "mcp_vision_enabled": False,
        "services_perception_ocr_enabled": False,
        "services_perception_ocr_mode": "mcp",
        "services_perception_ocr_url": "",
        "services_perception_ocr_python": "",
        "services_perception_ocr_timeout": 120,
        "services_perception_detect_enabled": False,
        "services_perception_detect_python": "",
        "services_vision_enabled": False,
        "services_vision_python": "",
        "open_websearch_default_engine": "bing",
        "open_websearch_allowed_engines": "",
        "open_websearch_use_proxy": False,
        "open_websearch_proxy_url": "",
        "firecrawl_api_key": "",
        "firecrawl_api_url": "",
    }
    defaults.update(overrides)
    return type("S", (), defaults)()


@pytest.mark.asyncio
async def test_manager_starts_playwright_client(monkeypatch):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(mcp_playwright_enabled=True),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        await manager.start()
    assert "playwright" in manager._servers
    assert "uia" not in manager._servers
    assert "open_websearch" not in manager._servers
    await manager.stop()
    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_manager_skips_uia_on_non_windows(monkeypatch):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(mcp_uia_enabled=True),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        with patch("agent_controller.mcp.manager.sys.platform", "linux"):
            await manager.start()
    assert "uia" not in manager._servers
    await manager.stop()


@pytest.mark.asyncio
async def test_manager_starts_context7_client(monkeypatch):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(mcp_context7_enabled=True),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        await manager.start()
    assert "context7" in manager._servers
    assert "playwright" not in manager._servers
    assert "open_websearch" not in manager._servers
    await manager.stop()
    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_manager_starts_duckduckgo_client(monkeypatch):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(mcp_duckduckgo_enabled=True),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        await manager.start()
    assert "duckduckgo" in manager._servers
    cmd = mock_client.connect.await_args.args[0]
    assert cmd[-1].endswith("duckduckgo_server")
    assert "open_websearch" not in manager._servers
    assert "perception_ocr" not in manager._servers
    await manager.stop()
    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_manager_starts_perception_ocr_client(monkeypatch):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(mcp_perception_ocr_enabled=True),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        await manager.start()
    assert "perception_ocr" in manager._servers
    cmd = mock_client.connect.await_args.args[0]
    assert cmd[-1].endswith("perception_ocr_server")
    await manager.stop()
    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_manager_starts_perception_ocr_client_via_services_config(monkeypatch):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(services_perception_ocr_enabled=True),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        await manager.start()
    assert "perception_ocr" in manager._servers
    cmd = mock_client.connect.await_args.args[0]
    assert cmd[-1].endswith("perception_ocr_server")
    await manager.stop()
    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_manager_uses_configured_service_python(monkeypatch):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(
            services_perception_ocr_enabled=True,
            services_perception_ocr_python="C:\\services\\env-ocr\\Scripts\\python.exe",
        ),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        await manager.start()
    cmd = mock_client.connect.await_args.args[0]
    assert cmd[0] == "C:\\services\\env-ocr\\Scripts\\python.exe"
    await manager.stop()
    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_manager_discovers_service_python_from_bundle_venv(monkeypatch, tmp_path):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()

    venv_python = tmp_path / "services" / "env-perception_ocr" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("")

    monkeypatch.setenv("AGENT_CONTROLLER_HOME", str(tmp_path))
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(services_perception_ocr_enabled=True),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        await manager.start()
    cmd = mock_client.connect.await_args.args[0]
    assert cmd[0] == str(venv_python.resolve())
    await manager.stop()
    mock_client.close.assert_called_once()


@pytest.mark.asyncio
async def test_manager_skips_perception_ocr_when_disabled(monkeypatch):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        await manager.start()
    assert "perception_ocr" not in manager._servers
    await manager.stop()


def test_open_websearch_config_defaults(monkeypatch):
    from agent_controller.config import Settings

    monkeypatch.delenv("MCP_OPEN_WEBSEARCH_ENABLED", raising=False)
    monkeypatch.delenv("OPEN_WEBSEARCH_DEFAULT_ENGINE", raising=False)
    monkeypatch.delenv("OPEN_WEBSEARCH_ALLOWED_ENGINES", raising=False)
    monkeypatch.delenv("OPEN_WEBSEARCH_USE_PROXY", raising=False)
    monkeypatch.delenv("OPEN_WEBSEARCH_PROXY_URL", raising=False)
    s = Settings(_env_file=None)
    assert s.mcp_open_websearch_enabled is False
    assert s.open_websearch_default_engine == "bing"
    assert s.open_websearch_allowed_engines == ""
    assert s.open_websearch_use_proxy is False
    assert s.open_websearch_proxy_url == ""


@pytest.mark.asyncio
async def test_manager_skips_open_websearch_when_disabled(monkeypatch):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        await manager.start()
    assert "open_websearch" not in manager._servers
    await manager.stop()


@pytest.mark.asyncio
async def test_manager_starts_open_websearch_with_engine_and_proxy_env(monkeypatch):
    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(
            mcp_open_websearch_enabled=True,
            open_websearch_default_engine="baidu",
            open_websearch_allowed_engines="bing,baidu",
            open_websearch_use_proxy=True,
            open_websearch_proxy_url="http://127.0.0.1:7890",
        ),
    )
    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        await manager.start()
    assert "open_websearch" in manager._servers
    cmd, env = mock_client.connect.await_args.args
    assert f"open-websearch@{OPEN_WEBSEARCH_VERSION}" in cmd
    assert "--prefer-offline" in cmd
    assert env["MODE"] == "stdio"
    assert env["DEFAULT_SEARCH_ENGINE"] == "baidu"
    assert env["ALLOWED_SEARCH_ENGINES"] == "bing,baidu"
    assert env["USE_PROXY"] == "true"
    assert env["PROXY_URL"] == "http://127.0.0.1:7890"
    await manager.stop()
    mock_client.close.assert_called_once()


def test_manager_sets_bundled_npm_cache(monkeypatch, tmp_path):
    home = tmp_path / "bundle"
    home.mkdir()
    cache_dir = home / "npm-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("AGENT_CONTROLLER_HOME", str(home))

    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(mcp_open_websearch_enabled=True),
    )

    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        asyncio.run(manager.start())

    cmd, env = mock_client.connect.await_args.args
    cache_keys = [k for k in env if k.lower() == "npm_config_cache"]
    assert len(cache_keys) == 1
    assert env[cache_keys[0]] == str(cache_dir)


def test_manager_respects_existing_npm_config_cache(monkeypatch, tmp_path):
    home = tmp_path / "bundle"
    home.mkdir()
    cache_dir = home / "npm-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("AGENT_CONTROLLER_HOME", str(home))
    monkeypatch.setenv("npm_config_cache", "/custom/cache")

    manager = McpManager()
    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.close = AsyncMock()
    monkeypatch.setattr(
        "agent_controller.mcp.manager.settings",
        _fake_settings(mcp_open_websearch_enabled=True),
    )

    with patch("agent_controller.mcp.manager.McpClient", return_value=mock_client):
        asyncio.run(manager.start())

    cmd, env = mock_client.connect.await_args.args
    cache_keys = [k for k in env if k.lower() == "npm_config_cache"]
    assert len(cache_keys) == 1
    assert env[cache_keys[0]] == "/custom/cache"
