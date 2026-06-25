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
