"""Optional Playwright browser automation with graceful fallbacks.

Playwright is not a hard dependency. On Termux, browser binaries frequently
do not work; callers should fall back to the lightweight ``WebFetcher``.
"""

from __future__ import annotations

import re
from typing import Any

from amo_agent.browser.fetcher import Link, PageContent, ensure_public_url
from amo_agent.core.errors import BrowserUnavailable
from amo_agent.core.paths import is_termux
from amo_agent.core.utils import normalize_whitespace, truncate

FALLBACK_MESSAGE = (
    "Browser automation is unavailable. Install it with `pip install playwright` and "
    "`playwright install chromium`, or use the web_reader tool (HTTP fetching) instead."
)


class BrowserAutomation:
    def __init__(self, *, headless: bool = True, timeout: float = 30.0) -> None:
        self.headless = headless
        self.timeout = timeout
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None

    @property
    def available(self) -> bool:
        try:
            import playwright  # noqa: F401
        except ImportError:
            return False
        return True

    async def start(self) -> None:
        if self._browser is not None:
            return
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise BrowserUnavailable(FALLBACK_MESSAGE) from exc
        try:
            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(headless=self.headless)
            self._context = await self._browser.new_context(
                user_agent="amo-agent-gr/0.1 (+https://github.com/OMIDPYTHON3/amo-agent-gr)"
            )
        except Exception as exc:  # noqa: BLE001 - environment dependent
            await self.stop()
            hint = " Termux often cannot run Chromium binaries; prefer web_reader." if is_termux() else ""
            raise BrowserUnavailable(f"Could not start Chromium: {exc}.{hint} {FALLBACK_MESSAGE}") from exc

    async def stop(self) -> None:
        for closer in (self._context, self._browser):
            try:
                if closer is not None:
                    await closer.close()
            except Exception:  # noqa: BLE001
                pass
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:  # noqa: BLE001
                pass
        self._playwright = self._browser = self._context = None

    async def __aenter__(self) -> "BrowserAutomation":
        await self.start()
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.stop()

    async def read(self, url: str, *, timeout: float | None = None) -> PageContent:
        await ensure_public_url(url)
        owns_session = self._browser is None
        if owns_session:
            await self.start()
        try:
            page = await self._context.new_page()
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=int((timeout or self.timeout) * 1000))
                title = normalize_whitespace(await page.title())
                text = await page.inner_text("body")
                raw_links = await page.eval_on_selector_all(
                    "a[href]",
                    "els => els.map(e => ({text: (e.innerText || '').trim(), url: e.href}))",
                )
            finally:
                await page.close()
        finally:
            if owns_session:
                await self.stop()
        links: list[Link] = []
        seen: set[str] = set()
        for item in raw_links or []:
            target = str(item.get("url") or "")
            if not target.startswith(("http://", "https://")) or target in seen:
                continue
            seen.add(target)
            links.append(Link(text=normalize_whitespace(str(item.get("text") or ""))[:120], url=target))
        cleaned = re.sub(r"\n{3,}", "\n\n", text or "").strip()
        return PageContent(
            url=url,
            title=title,
            text=truncate(cleaned, 200_000, "...[truncated]"),
            links=links[:100],
            content_type="text/html",
        )
