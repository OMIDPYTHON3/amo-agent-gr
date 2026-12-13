"""Pluggable web search providers: Brave, Tavily and a generic JSON API."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote_plus
import httpx

from amo_agent.core.config import SearchConfig, resolve_secret
from amo_agent.core.errors import AmoError
from amo_agent.core.utils import deep_get, json_dumps, new_id, utcnow_iso
from amo_agent.storage.db import Database


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "url": self.url, "snippet": self.snippet, "source": self.source}


class SearchProvider:
    name = "base"

    def __init__(self, config: SearchConfig, *, http: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._http = http

    def http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=self.config.timeout, follow_redirects=True)
        return self._http

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        raise NotImplementedError

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None


class BraveSearch(SearchProvider):
    name = "brave"
    endpoint = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, config: SearchConfig, *, http: httpx.AsyncClient | None = None) -> None:
        super().__init__(config, http=http)
        self.api_key = resolve_secret(config.api_key) or os.environ.get("BRAVE_SEARCH_API_KEY")

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        if not self.api_key:
            raise AmoError("Brave Search needs an API key (provider config or BRAVE_SEARCH_API_KEY)")
        response = await self.http().get(
            self.endpoint,
            params={"q": query, "count": max_results, "text_decorations": "false"},
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": self.api_key,
                "User-Agent": self.config.user_agent,
            },
        )
        if response.status_code >= 400:
            raise AmoError(f"Brave Search HTTP {response.status_code}")
        data = response.json()
        results = []
        for item in deep_get(data, "web.results", []) or []:
            if item.get("url"):
                results.append(
                    SearchResult(
                        title=str(item.get("title") or item["url"]),
                        url=str(item["url"]),
                        snippet=str(item.get("description") or ""),
                        source=self.name,
                    )
                )
        return results[:max_results]


class TavilySearch(SearchProvider):
    name = "tavily"
    endpoint = "https://api.tavily.com/search"

    def __init__(self, config: SearchConfig, *, http: httpx.AsyncClient | None = None) -> None:
        super().__init__(config, http=http)
        self.api_key = resolve_secret(config.api_key) or os.environ.get("TAVILY_API_KEY")

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        if not self.api_key:
            raise AmoError("Tavily Search needs an API key (provider config or TAVILY_API_KEY)")
        response = await self.http().post(
            self.endpoint,
            json={"api_key": self.api_key, "query": query, "max_results": max_results, "search_depth": "basic"},
            headers={"Content-Type": "application/json", "User-Agent": self.config.user_agent},
        )
        if response.status_code >= 400:
            raise AmoError(f"Tavily Search HTTP {response.status_code}")
        data = response.json()
        results = []
        for item in data.get("results") or []:
            if item.get("url"):
                results.append(
                    SearchResult(
                        title=str(item.get("title") or item["url"]),
                        url=str(item["url"]),
                        snippet=str(item.get("content") or ""),
                        source=self.name,
                    )
                )
        return results[:max_results]


class CustomSearch(SearchProvider):
    name = "custom"

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        cfg = self.config.custom or {}
        url = cfg.get("url")
        if not url:
            raise AmoError("Custom search provider needs search.custom.url")
        method = str(cfg.get("method") or "GET").upper()
        headers = dict(cfg.get("headers") or {})
        key = resolve_secret(self.config.api_key)
        if key:
            headers.setdefault("Authorization", f"Bearer {key}")
        params = dict(cfg.get("params") or {})
        if "{query}" in url:
            url = url.replace("{query}", quote_plus(query))
        else:
            params[str(cfg.get("query_param") or "q")] = query
        params.setdefault(str(cfg.get("limit_param") or "limit"), max_results)
        if method == "POST":
            response = await self.http().post(url, headers=headers, params=params, json=cfg.get("body") or {})
        else:
            response = await self.http().get(url, headers=headers, params=params)
        if response.status_code >= 400:
            raise AmoError(f"Custom search HTTP {response.status_code}")
        data = response.json()
        items = deep_get(data, str(cfg.get("results_path") or "results"), []) or []
        results = []
        for item in items:
            if isinstance(item, str):
                results.append(SearchResult(title=item, url=item, source=self.name))
                continue
            if not isinstance(item, dict):
                continue
            result_url = deep_get(item, str(cfg.get("url_path") or "url"))
            if not result_url:
                continue
            results.append(
                SearchResult(
                    title=str(deep_get(item, str(cfg.get("title_path") or "title"), result_url)),
                    url=str(result_url),
                    snippet=str(deep_get(item, str(cfg.get("snippet_path") or "snippet"), "")),
                    source=self.name,
                )
            )
        return results[:max_results]


PROVIDERS = {"brave": BraveSearch, "tavily": TavilySearch, "custom": CustomSearch}


class SearchManager:
    def __init__(
        self,
        config: SearchConfig,
        *,
        http: httpx.AsyncClient | None = None,
        db: Database | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self._http = http
        self.provider: SearchProvider | None = None
        if config.provider and config.provider in PROVIDERS:
            self.provider = PROVIDERS[config.provider](config, http=http)

    @property
    def configured(self) -> bool:
        return self.provider is not None

    async def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        character_id: str | None = None,
    ) -> list[SearchResult]:
        if self.provider is None:
            raise AmoError(
                "No web search provider configured. Set search.provider to brave/tavily/custom in config.json."
            )
        results = await self.provider.search(query, max_results or self.config.max_results)
        if self.db is not None:
            self.db.execute(
                "INSERT INTO research_history(id, character_id, query, provider, results, created_at) VALUES(?,?,?,?,?,?)",
                (
                    new_id("research"),
                    character_id,
                    query,
                    self.provider.name,
                    json_dumps([item.to_dict() for item in results]),
                    utcnow_iso(),
                ),
            )
        return results

    async def aclose(self) -> None:
        if self.provider:
            await self.provider.aclose()
