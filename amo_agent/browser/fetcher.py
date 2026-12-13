"""Lightweight HTTP page fetching with article extraction.

Uses httpx + BeautifulSoup whenever possible (fast, low memory) and never
bypasses authentication, CAPTCHAs or access restrictions. Private/loopback
addresses are blocked to avoid SSRF, including through redirects.
"""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from amo_agent.core.config import SearchConfig
from amo_agent.core.errors import AmoError
from amo_agent.core.utils import normalize_whitespace, truncate

_STRIP_TAGS = ("script", "style", "noscript", "iframe", "svg", "canvas", "form", "button", "input", "template")
_BLOCKED_HOSTS = ("localhost", "localhost.localdomain")


@dataclass
class Link:
    text: str
    url: str


@dataclass
class PageContent:
    url: str
    title: str
    text: str
    links: list[Link] = field(default_factory=list)
    status: int = 200
    content_type: str = "text/html"

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "title": self.title,
            "text": self.text,
            "links": [link.__dict__ for link in self.links],
            "status": self.status,
            "content_type": self.content_type,
        }


def _validate_url_shape(url: str) -> tuple[str, str]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise AmoError("Only public http:// and https:// URLs are allowed")
    host = parsed.hostname
    if not host:
        raise AmoError("URL has no hostname")
    if host.lower() in _BLOCKED_HOSTS or host.lower().endswith((".local", ".internal", ".localhost")):
        raise AmoError("Private or local network addresses are not allowed")
    return parsed.scheme, host


async def ensure_public_url(url: str) -> None:
    """Reject non-public hosts (DNS-resolved) unless they are clearly public."""
    _scheme, host = _validate_url_shape(url)
    try:
        ipaddress.ip_address(host)
        addresses = [host]
    except ValueError:
        try:
            infos = await asyncio.to_thread(socket.getaddrinfo, host, None)
        except socket.gaierror as exc:
            raise AmoError(f"Could not resolve host {host!r}: {exc}") from exc
        addresses = sorted({info[4][0] for info in infos})
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise AmoError(f"Refusing to connect to non-public address {address}")


def extract_page(html: str, url: str, *, status: int = 200, content_type: str = "text/html") -> PageContent:
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = normalize_whitespace(soup.title.string)
    og_title = soup.find("meta", property="og:title")
    if not title and og_title and og_title.get("content"):
        title = normalize_whitespace(str(og_title["content"]))
    for tag in soup(_STRIP_TAGS):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    raw_lines = main.get_text("\n").splitlines()
    lines: list[str] = []
    for line in raw_lines:
        cleaned = normalize_whitespace(line)
        if not cleaned:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        lines.append(cleaned)
    text = "\n".join(lines).strip()
    links: list[Link] = []
    seen: set[str] = set()
    for anchor in main.find_all("a", href=True):
        absolute = urljoin(url, str(anchor["href"]))
        if not absolute.startswith(("http://", "https://")) or absolute in seen:
            continue
        seen.add(absolute)
        links.append(Link(text=normalize_whitespace(anchor.get_text(" "))[:120], url=absolute))
    return PageContent(
        url=url,
        title=title,
        text=text,
        links=links[:100],
        status=status,
        content_type=content_type,
    )


class WebFetcher:
    def __init__(
        self,
        config: SearchConfig | None = None,
        *,
        http: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        block_private: bool = True,
    ) -> None:
        self.config = config or SearchConfig()
        self._http = http
        self._transport = transport
        self._owns_http = http is None
        self.block_private = block_private

    def http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=self.config.timeout,
                transport=self._transport,
                follow_redirects=False,
                headers={"User-Agent": self.config.user_agent},
            )
        return self._http

    async def aclose(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    async def fetch(self, url: str, *, max_bytes: int | None = None) -> PageContent:
        url = (url or "").strip()
        limit = max_bytes or self.config.max_page_bytes
        current = url
        final_url = url
        status = 200
        content_type = "text/html"
        encoding = "utf-8"
        body = b""
        for _ in range(6):
            if self.block_private:
                await ensure_public_url(current)
            else:
                _validate_url_shape(current)
            async with self.http().stream("GET", current) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("location")
                    if not location:
                        raise AmoError(f"Redirect without Location from {current}")
                    current = urljoin(current, location)
                    continue
                if response.status_code >= 400:
                    raise AmoError(f"HTTP {response.status_code} fetching {current}")
                status = response.status_code
                final_url = str(response.url)
                content_type = response.headers.get("content-type", "text/html").split(";")[0].strip().lower()
                encoding = response.charset_encoding or "utf-8"
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > limit:
                        raise AmoError(f"Page exceeds the {limit} byte limit")
                    chunks.append(chunk)
                body = b"".join(chunks)
                break
        else:
            raise AmoError("Too many redirects")

        if content_type not in ("text/html", "application/xhtml+xml", "text/plain", "text/markdown", "application/xml", "text/xml"):
            raise AmoError(f"Unsupported content type {content_type!r}; only public text pages can be read")
        try:
            decoded = body.decode(encoding, errors="replace")
        except LookupError:
            decoded = body.decode("utf-8", errors="replace")
        if content_type == "text/plain":
            return PageContent(
                url=final_url,
                title=final_url,
                text=truncate(decoded, 200_000, "...[truncated]"),
                status=status,
                content_type=content_type,
            )
        return extract_page(decoded, final_url, status=status, content_type=content_type)
