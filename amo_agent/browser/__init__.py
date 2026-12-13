"""Web search, page fetching and optional browser automation."""

from amo_agent.browser.fetcher import Link, PageContent, WebFetcher, ensure_public_url, extract_page
from amo_agent.browser.playwright_backend import BrowserAutomation
from amo_agent.browser.search import (
    BraveSearch,
    CustomSearch,
    SearchManager,
    SearchProvider,
    SearchResult,
    TavilySearch,
)

__all__ = [
    "BraveSearch",
    "BrowserAutomation",
    "CustomSearch",
    "Link",
    "PageContent",
    "SearchManager",
    "SearchProvider",
    "SearchResult",
    "TavilySearch",
    "WebFetcher",
    "ensure_public_url",
    "extract_page",
]
