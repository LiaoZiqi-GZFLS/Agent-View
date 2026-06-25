"""Web scraping with SSRF guards. Blocks loopback/private/link-local hosts,
credentialed URLs, and non-HTTP schemes. Best-effort: returns an error string
on failure, never raises."""

from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import httpx

# Cap the bytes we run the HTML stripper over, so a multi-GB page can't blow up
# memory/CPU before we slice to 5000 chars anyway.
_MAX_BYTES = 2_000_000
_MAX_REDIRECTS = 10


def _ip_blocked(ip: "ipaddress._BaseAddress") -> bool:
    """True for any non-public address class we must not reach."""
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _candidate_ips(host: str) -> set:
    """Best-effort set of IPs a host may map to.

    Covers three evasion vectors the naive ``ip_address(host)`` path misses:
    - IPv6 zone indices (``fe80::1%eth0``) — stripped before parsing;
    - numeric IPv4 literals (decimal ``2130706433`` / octal / hex / short
      ``127.1``) — normalised via ``inet_aton``, so they no longer slip through
      when DNS resolution fails;
    - normal DNS names — resolved via ``getaddrinfo``.
    """
    ips: set = set()
    bare = host.split("%", 1)[0]  # drop IPv6 zone index
    try:
        ips.add(ipaddress.ip_address(bare))
    except ValueError:
        pass
    # Numeric IPv4 forms (decimal/octal/hex/short) — DNS-independent.
    try:
        ips.add(ipaddress.ip_address(socket.inet_ntoa(socket.inet_aton(bare))))
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(host, None):
            addr = info[4][0].split("%", 1)[0]
            try:
                ips.add(ipaddress.ip_address(addr))
            except ValueError:
                pass
    except Exception:  # noqa: BLE001 - unresolvable name: rely on literals above
        pass
    return ips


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
        if host.lower().rstrip(".") == "localhost":
            return True
        for ip in _candidate_ips(host):
            if _ip_blocked(ip):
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
    """Fetch a public URL, return cleaned text (optionally query-focused).

    Redirects are followed manually so the SSRF guard runs on *every* hop —
    a public URL that 30x-redirects into a private/loopback host is blocked at
    the hop, not just on the initial URL.
    """
    try:
        current = url
        resp = None
        for _ in range(_MAX_REDIRECTS):
            if is_blocked_url(current):
                return (
                    f"Error: blocked URL '{current}' "
                    "(private/loopback/non-HTTP/credentialed)"
                )
            resp = httpx.get(current, timeout=15, follow_redirects=False)
            if getattr(resp, "is_redirect", False):
                loc = resp.headers.get("location")
                if not loc:
                    break
                current = urljoin(current, loc)
                continue
            break
        else:
            return f"Error fetching '{url}': too many redirects"
        resp.raise_for_status()
        text = _strip_html((resp.text or "")[:_MAX_BYTES])
        if query:
            lines = [ln for ln in text.split(". ") if query.lower() in ln.lower()]
            if lines:
                return "\n".join(lines[:20])
        return text[:5000]
    except Exception as e:  # noqa: BLE001
        return f"Error fetching '{url}': {e}"
