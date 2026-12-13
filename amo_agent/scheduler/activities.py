"""Prompts for autonomous daily-routine activities."""

from __future__ import annotations

from typing import Any

ACTIVITY_LABELS = {
    "morning_greeting": "Morning greeting",
    "check_in": "Check-in",
    "evening_conversation": "Evening conversation",
    "research_interest": "Interest research",
    "review_memories": "Memory review",
    "prepare_topics": "Prepare topics",
    "daily_summary": "Daily summary",
    "custom": "Custom activity",
}


def build_activity_prompt(
    activity: str,
    character: Any,
    *,
    extra: str | None = None,
    memory_context: str = "",
) -> str:
    interests = ", ".join(getattr(character, "interests", []) or []) or "your usual interests"
    name = getattr(character, "name", "the character")
    base = {
        "morning_greeting": (
            f"It is morning. Write a short, warm good-morning message as {name}. "
            "Mention one small concrete thing you are curious about today."
        ),
        "check_in": (
            f"Check in with the user as {name}. Ask one genuine question about how things are going. "
            "Keep it short and not needy."
        ),
        "evening_conversation": (
            f"It is evening. Open a relaxed conversation as {name}: share one small thought from your day "
            "and invite the user to talk about theirs."
        ),
        "research_interest": (
            f"Pick one of your interests ({interests}) and do a small research session. "
            "Use web search/reader tools when available. Write 2-3 concrete, interesting findings "
            "in your own voice, with source URLs. If tools are unavailable, reflect from memory instead."
        ),
        "review_memories": (
            "Review your recent memories. Pick one thing worth revisiting with the user and why it mattered. "
            "Do not dump the whole memory list."
        ),
        "prepare_topics": (
            "Prepare three short conversation topics for later, based on your interests and recent memories. "
            "Save them as a note in memory if useful."
        ),
        "daily_summary": (
            "Write a brief private daily summary: what happened, what you learned, and what to follow up on. "
            "Store it as a memory."
        ),
        "custom": extra or "Spend a few minutes on something meaningful for you, then report back briefly.",
    }
    prompt = base.get(activity, base["custom"])
    prompt = f"As {name}: {prompt}"
    if extra and activity != "custom":
        prompt += f"\nAdditional instruction: {extra}"
    if memory_context:
        prompt += f"\n\n{memory_context}"
    prompt += (
        "\n\nSpeak as your character. Stay concise. This is an autonomous activity: do the work, "
        "then finish with a short message the user would enjoy receiving."
    )
    return prompt
