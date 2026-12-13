"""Memory extraction and summarisation.

Rule-based extraction always works offline. An optional LLM path can extract
richer structured memories when a provider is configured.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable

from amo_agent.core.params import ModelParams
from amo_agent.core.utils import normalize_whitespace, truncate
from amo_agent.memory.store import score_importance

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_PREFERENCE = re.compile(
    r"\b(i (?:really )?(?:like|love|prefer|enjoy|hate|dislike)|my favou?rite)\b", re.IGNORECASE
)
_IDENTITY = re.compile(
    r"\b(my name is|i am|i'm|i live|i work|i study|i have|my birthday|i use|i speak|i'm from)\b",
    re.IGNORECASE,
)
_INTEREST = re.compile(r"\b(i(?:'m| am)? interested in|i want to learn|i enjoy learning|i've been reading)\b", re.IGNORECASE)
_EVENT = re.compile(r"\b(today|yesterday|tomorrow|remember when|last (?:week|month|year)|happened)\b", re.IGNORECASE)
_SHARED = re.compile(r"\b(we |our |us |together)\b", re.IGNORECASE)
_IMPORTANT = re.compile(r"\b(remember|important|always|never|don't forget)\b", re.IGNORECASE)


@dataclass
class ExtractedMemory:
    category: str
    content: str
    importance: float


def _clean(sentence: str) -> str:
    return normalize_whitespace(sentence).strip(" -")


def extract_memories(text: str, *, max_items: int = 5) -> list[ExtractedMemory]:
    """Extract durable facts/preferences from a user message."""
    found: list[ExtractedMemory] = []
    seen: set[str] = set()
    for sentence in _SENTENCE.split(text or ""):
        sentence = _clean(sentence)
        if len(sentence) < 8 or sentence.endswith("?"):
            continue
        lowered = sentence.lower()
        if lowered in seen:
            continue
        category: str | None = None
        if _IMPORTANT.search(sentence):
            category = "event"
        elif _PREFERENCE.search(sentence):
            category = "preference"
        elif _IDENTITY.search(sentence):
            category = "user"
        elif _INTEREST.search(sentence):
            category = "interest"
        elif _SHARED.search(sentence):
            category = "shared"
        elif _EVENT.search(sentence):
            category = "event"
        if not category:
            continue
        seen.add(lowered)
        importance = score_importance(sentence, category)
        if _IMPORTANT.search(sentence):
            importance = min(1.0, importance + 0.1)
        found.append(
            ExtractedMemory(
                category=category,
                content=truncate(sentence, 500, "..."),
                importance=round(importance, 3),
            )
        )
        if len(found) >= max_items:
            break
    return found


def extract_from_messages(messages: Iterable[Any]) -> list[ExtractedMemory]:
    """Extract from user-authored messages only (never assistant or tool text)."""
    results: list[ExtractedMemory] = []
    for message in messages:
        role = getattr(message, "role", None) or (message.get("role") if isinstance(message, dict) else None)
        content = getattr(message, "content", None) or (message.get("content") if isinstance(message, dict) else None)
        if role == "user" and content:
            results.extend(extract_memories(str(content)))
    return results


def summarize_messages(messages: Iterable[Any], *, max_chars: int = 800) -> str:
    """Deterministic conversation summary fallback (no model required)."""
    parts: list[str] = []
    for message in messages:
        role = getattr(message, "role", None) or (message.get("role") if isinstance(message, dict) else "user")
        content = getattr(message, "content", None) or (message.get("content") if isinstance(message, dict) else "")
        if role not in ("user", "assistant") or not content:
            continue
        parts.append(f"{role}: {normalize_whitespace(str(content))[:200]}")
    if not parts:
        return ""
    joined = " | ".join(parts)
    if len(joined) <= max_chars:
        return joined
    head = joined[: max_chars // 2]
    tail = joined[-max_chars // 2 :]
    return f"{head} ... {tail}"


async def extract_with_llm(
    provider: Any,
    model: str,
    text: str,
    *,
    character_name: str = "companion",
    params: Any = None,
) -> list[ExtractedMemory]:
    """Optional LLM extraction. Falls back to rules on any parse failure."""
    fallback = extract_memories(text)
    try:
        from amo_agent.providers.base import ChatMessage, CompletionRequest

        prompt = (
            "Extract durable memories from this user message. Return a JSON array of objects with "
            'keys "category" (user|preference|interest|event|shared|relationship|episodic), '
            '"content" (short standalone fact) and "importance" (0-1). Only include facts worth '
            f"remembering long-term about the user or the relationship with {character_name}. "
            "Never invent facts. Return [] if nothing is durable.\n\n"
            f"User message:\n{text}"
        )
        request = CompletionRequest(
            messages=[ChatMessage(role="user", content=prompt)],
            model=model,
            params=params or ModelParams(),
        )
        result = await provider.complete(request)
        data = json.loads(result.content)
        if not isinstance(data, list):
            return fallback
        parsed = []
        for item in data[:8]:
            if isinstance(item, dict) and item.get("content"):
                parsed.append(
                    ExtractedMemory(
                        category=str(item.get("category") or "episodic"),
                        content=normalize_whitespace(str(item["content"]))[:500],
                        importance=max(0.0, min(1.0, float(item.get("importance") or 0.5))),
                    )
                )
        return parsed or fallback
    except Exception:
        return fallback
