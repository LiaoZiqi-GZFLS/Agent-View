def test_batch5_tool_settings_defaults():
    from agent_controller.config import settings
    assert settings.filesystem_tool_enabled is True
    assert settings.scrape_tool_enabled is True
    assert settings.powershell_tool_enabled is False


import agent_controller.action.scrape as scrape


def test_block_loopback():
    assert scrape.is_blocked_url("http://127.0.0.1/x") is True
    assert scrape.is_blocked_url("http://localhost/x") is True


def test_block_private_and_linklocal():
    assert scrape.is_blocked_url("http://10.0.0.5/") is True
    assert scrape.is_blocked_url("http://192.168.1.1/") is True
    assert scrape.is_blocked_url("http://169.254.1.1/") is True


def test_block_non_http_and_credentials():
    assert scrape.is_blocked_url("file:///etc/passwd") is True
    assert scrape.is_blocked_url("ftp://host/x") is True
    assert scrape.is_blocked_url("http://user:pass@example.com/") is True


def test_allow_public_host():
    assert scrape.is_blocked_url("https://example.com/page") is False


def test_fetch_returns_text(monkeypatch):
    class _Resp:
        text = "<html><body>Hi there</body></html>"
        def raise_for_status(self): pass
    monkeypatch.setattr(scrape.httpx, "get", lambda url, timeout, follow_redirects: _Resp())
    out = scrape.fetch("https://example.com")
    assert "Hi there" in out


def test_block_ipv6_unspecified_and_loopback():
    # `::` (IPv6 0.0.0.0) and `::1` must both be blocked.
    assert scrape.is_blocked_url("http://[::]/") is True
    assert scrape.is_blocked_url("http://[::1]/") is True


def test_block_numeric_ip_literals():
    # Decimal/octal/hex encodings of 127.0.0.1 must resolve+block even if DNS
    # never runs (inet_aton normalisation).
    assert scrape.is_blocked_url("http://2130706433/") is True   # decimal
    assert scrape.is_blocked_url("http://0x7f000001/") is True   # hex
    assert scrape.is_blocked_url("http://127.1/") is True        # short form


def test_fetch_blocks_redirect_into_private_host(monkeypatch):
    # A public first hop that 302-redirects to loopback must be blocked at the
    # redirect hop, not followed.
    class _Redirect:
        is_redirect = True
        headers = {"location": "http://127.0.0.1/admin"}
        def raise_for_status(self): pass

    monkeypatch.setattr(
        scrape.httpx, "get",
        lambda url, timeout, follow_redirects: _Redirect(),
    )
    out = scrape.fetch("http://public-host.example/start")
    assert "blocked" in out.lower()
    assert "127.0.0.1" in out


from unittest.mock import MagicMock
import agent_controller.agent.tools as tools


def test_filesystem_delete_recursive_blocked_when_confirm_denies(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "require_confirm", lambda desc: False)
    cf = MagicMock()
    monkeypatch.setattr(tools, "_CODE_FILES", cf)
    out = tools.FileSystemTool().forward(mode="delete", path="d", recursive=True)
    cf.delete_path.assert_not_called()
    assert "cancel" in out.lower()


def test_filesystem_read_no_confirm(monkeypatch):
    cf = MagicMock()
    cf.read_file.return_value = "content"
    monkeypatch.setattr(tools, "_CODE_FILES", cf)
    out = tools.FileSystemTool().forward(mode="read", path="a.txt")
    assert "content" in out


def test_scrape_tool_delegates(monkeypatch):
    monkeypatch.setattr(tools.scrape, "fetch", lambda url, query="": f"got:{url}")
    out = tools.ScrapeTool().forward(url="https://example.com")
    assert "got:https://example.com" in out


def test_powershell_blocked_when_confirm_denies(monkeypatch):
    monkeypatch.setattr(tools, "require_confirm", lambda desc: False)
    ran = {"v": False}
    monkeypatch.setattr(tools, "run_powershell",
                        lambda cmd, timeout=30: ran.update(v=True) or (0, "", ""))
    out = tools.PowerShellTool().forward(command="Get-Date")
    assert ran["v"] is False
    assert "cancel" in out.lower()


def test_powershell_runs_when_confirm_allows(monkeypatch):
    monkeypatch.setattr(tools, "require_confirm", lambda desc: True)
    monkeypatch.setattr(tools, "run_powershell",
                        lambda cmd, timeout=30: (0, "2026", ""))
    out = tools.PowerShellTool().forward(command="Get-Date")
    assert "2026" in out
