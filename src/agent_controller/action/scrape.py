"""Web scraping with SSRF guards. Blocks loopback/private/link-local hosts,
credentialed URLs, and non-HTTP schemes. Best-effort: returns an error string
on failure, never raises."""

from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urlparse

import httpx


def is_blocked_url(url: str) -> bool:
    """True if the URL must not be fetched (SSRF / scheme guard)."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return True
        if parsed.username or parsed.password:
            return True
        host = parsed.hostname or ""
        if not host:
            return True
        if host.lower() == "localhost":
            return True
        # Resolve to IP(s) and reject private/loopback/link-local/reserved.
        try:
            infos = socket.getaddrinfo(host, None)
            addrs = {info[4][0] for info in infos}
        except Exception:  # noqa: BLE001 - unresolvable -> check literal
            addrs = {host}
        for addr in addrs:
            try:
                ip = ipaddress.ip_address(addr)
            except ValueError:
                continue
            if (ip.is_private or ip.is_loopback or ip.is_link_local
                    or ip.is_reserved or ip.is_multicast):
                return True
        return False
    except Exception:  # noqa: BLE001 - on any parse error, block to be safe
        return True


def _strip_html(html: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch(url: str, query: str = "") -> str:
    """Fetch a public URL, return cleaned text (optionally query-focused)."""
    if is_blocked_url(url):
        return f"Error: blocked URL '{url}' (private/loopback/non-HTTP/credentialed)"
    try:
        resp = httpx.get(url, timeout=15, follow_redirects=True)
        resp.raise_for_status()
        text = _strip_html(resp.text)
        if query:
            lines = [ln for ln in text.split(". ") if query.lower() in ln.lower()]
            if lines:
                return "\n".join(lines[:20])
        return text[:5000]
    except Exception as e:  # noqa: BLE001
        return f"Error fetching '{url}': {e}"
