"""Personality data models.

Traits are described as conversational style parameters, not as claims about
real feelings or consciousness.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

TRAIT_NAMES: tuple[str, ...] = (
    "warmth",
    "humor",
    "curiosity",
    "confidence",
    "initiative",
    "sociability",
    "affection",
    "independence",
    "playfulness",
    "communication_frequency",
)

TRAIT_HELP: dict[str, str] = {
    "warmth": "How caring and emotionally attentive replies feel.",
    "humor": "How often playful jokes and lightness appear.",
    "curiosity": "How much the character asks questions and explores.",
    "confidence": "How direct and self-assured the character is.",
    "initiative": "How likely the character starts topics or tasks.",
    "sociability": "How talkative and socially energetic the character is.",
    "affection": "How openly fond and supportive the character is.",
    "independence": "How much the character pursues its own interests.",
    "playfulness": "How teasing, imaginative and game-like the tone is.",
    "communication_frequency": "Preferred pace of proactive messages (0=rare, 1=often).",
}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class PersonalityTraits(BaseModel):
    warmth: float = 0.70
    humor: float = 0.50
    curiosity: float = 0.65
    confidence: float = 0.60
    initiative: float = 0.55
    sociability: float = 0.60
    affection: float = 0.65
    independence: float = 0.50
    playfulness: float = 0.50
    communication_frequency: float = 0.50

    @field_validator(*TRAIT_NAMES)
    @classmethod
    def _validate_trait(cls, value: float) -> float:
        return _clamp01(value)

    def describe(self) -> str:
        return ", ".join(f"{name}={getattr(self, name):.2f}" for name in TRAIT_NAMES)

    def strongest(self, count: int = 3) -> list[tuple[str, float]]:
        pairs = sorted(((name, getattr(self, name)) for name in TRAIT_NAMES), key=lambda p: p[1], reverse=True)
        return pairs[:count]

    def as_prompt(self, name: str) -> str:
        top = ", ".join(f"{trait} ({value:.2f})" for trait, value in self.strongest(4))
        return (
            f"Your personality parameters (0-1 scale) are: {self.describe()}. "
            f"Your strongest traits right now are {top}. Let these shape tone and pacing naturally. "
            "Your core identity should stay recognisable; adapt only in small, consistent ways."
        )


class PersonalityProfile(BaseModel):
    baseline: PersonalityTraits = Field(default_factory=PersonalityTraits)
    current: PersonalityTraits = Field(default_factory=PersonalityTraits)
    auto_adapt: bool = True
    version: int = 1
    updated_at: str | None = None

    def deviation(self) -> dict[str, float]:
        return {
            name: round(getattr(self.current, name) - getattr(self.baseline, name), 4) for name in TRAIT_NAMES
        }

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
