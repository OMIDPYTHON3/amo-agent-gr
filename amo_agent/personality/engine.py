"""Adaptive personality engine.

Adaptation is deliberately slow and bounded: traits can drift at most 0.25
from the character's baseline, so the core personality stays consistent while
small experience-based adjustments accumulate. Every change is versioned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from amo_agent.core.utils import clamp, json_dumps, new_id, utcnow_iso
from amo_agent.personality.models import (
    TRAIT_NAMES,
    PersonalityProfile,
    PersonalityTraits,
)
from amo_agent.storage.db import Database

MAX_DEVIATION = 0.25
ADAPTATION_RATE = 0.04
FLOOR, CEILING = 0.05, 0.95

_POSITIVE = re.compile(
    r"\b(thanks?|thank you|love|great|awesome|nice|perfect|funny|hilarious|interesting|amazing|good job|well done)\b",
    re.IGNORECASE,
)
_NEGATIVE = re.compile(r"\b(boring|stupid|annoying|hate|bad|wrong|stop|useless|too much)\b", re.IGNORECASE)
_HUMOR = re.compile(r"(\b(haha|lol|lmao|joke|funny)\b|😂|😄|😊)", re.IGNORECASE)
_CURIOSITY = re.compile(r"\b(why|how|what if|tell me more|interesting|curious)\b", re.IGNORECASE)
_PREFERENCE = re.compile(
    r"\b(?:i (?:like|love|prefer)|please be|be more|be less|can you be)\b(?P<what>[^.!\n]{3,120})",
    re.IGNORECASE,
)

TRAIT_ALIASES: dict[str, tuple[str, ...]] = {
    "warmth": ("warm", "warmth", "caring", "kind", "gentle"),
    "humor": ("humor", "humour", "funny", "joke", "witty"),
    "curiosity": ("curious", "curiosity", "ask questions", "questioning"),
    "confidence": ("confident", "confidence", "assertive", "direct"),
    "initiative": ("initiative", "proactive", "take the lead"),
    "sociability": ("social", "sociable", "talkative", "chatty"),
    "affection": ("affection", "affectionate", "loving", "sweet"),
    "independence": ("independent", "independence", "your own space"),
    "playfulness": ("playful", "playfulness", "silly"),
    "communication_frequency": ("frequency", "message me", "talk more", "talk less"),
}


@dataclass
class AdaptationSignals:
    positivity: float = 0.0
    humor: float = 0.0
    curiosity: float = 0.0
    affection: float = 0.0
    explicit: dict[str, float] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not any(
            (self.positivity, self.humor, self.curiosity, self.affection)
        ) and not self.explicit


@dataclass
class EmotionalState:
    label: str
    valence: float
    energy: float
    note: str = "Fictional conversational state - not consciousness or real feeling."

    def as_prompt(self) -> str:
        return (
            f"Current conversational state (fictional): {self.label} "
            f"(valence {self.valence:+.2f}, energy {self.energy:.2f}). {self.note}"
        )


@dataclass
class AdaptationResult:
    profile: PersonalityProfile
    changes: dict[str, float]
    version: int | None = None


def infer_signals(user_text: str) -> AdaptationSignals:
    signals = AdaptationSignals()
    if not user_text:
        return signals
    positive_hits = len(_POSITIVE.findall(user_text))
    negative_hits = len(_NEGATIVE.findall(user_text))
    signals.positivity = clamp((positive_hits - negative_hits) / 3.0, -1.0, 1.0)
    signals.humor = clamp(len(_HUMOR.findall(user_text)) / 2.0, 0.0, 1.0)
    signals.curiosity = clamp(len(_CURIOSITY.findall(user_text)) / 3.0, 0.0, 1.0)
    if signals.positivity > 0:
        signals.affection = signals.positivity * 0.5
    for match in _PREFERENCE.finditer(user_text):
        phrase = match.group("what").lower()
        for trait in TRAIT_NAMES:
            aliases = (trait.replace("_", " "),) + TRAIT_ALIASES.get(trait, ())
            if any(re.search(rf"\b{re.escape(alias)}\b", phrase) for alias in aliases):
                value = -0.5 if re.search(r"\b(less|not|stop|no)\b", phrase) else 0.5
                signals.explicit[trait] = clamp(signals.explicit.get(trait, 0) + value, -1, 1)
    return signals


def infer_emotional_state(user_text: str, *, hour: int | None = None) -> EmotionalState:
    text = (user_text or "").lower()
    valence = 0.1
    energy = 0.5
    if _HUMOR.search(text):
        valence, energy = 0.6, 0.7
    if _POSITIVE.search(text):
        valence += 0.3
    if _NEGATIVE.search(text):
        valence -= 0.5
    if "?" in text:
        energy += 0.1
    if hour is not None:
        energy += 0.1 if 8 <= hour < 22 else -0.2
    valence, energy = clamp(valence, -1, 1), clamp(energy, 0, 1)
    if valence > 0.35:
        label = "warm and energised" if energy > 0.55 else "content and calm"
    elif valence < -0.2:
        label = "concerned and attentive"
    else:
        label = "curious and steady"
    return EmotionalState(label=label, valence=valence, energy=energy)


class PersonalityEngine:
    def __init__(self, db: Database) -> None:
        self.db = db

    # -- versions ------------------------------------------------------
    def history(self, character_id: str, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.query(
            "SELECT * FROM personality_versions WHERE character_id=? ORDER BY version DESC LIMIT ?",
            (character_id, limit),
        )
        return [dict(row) for row in rows]

    def _next_version(self, character_id: str) -> int:
        return int(
            self.db.scalar(
                "SELECT coalesce(max(version), 0) + 1 FROM personality_versions WHERE character_id=?",
                (character_id,),
                default=1,
            )
        )

    def record(self, character_id: str, before: PersonalityProfile, after: PersonalityProfile, reason: str) -> int:
        version = self._next_version(character_id)
        self.db.execute(
            "INSERT INTO personality_versions(id, character_id, version, before_traits, after_traits, reason, created_at)"
            " VALUES(?,?,?,?,?,?,?)",
            (
                new_id("pv"),
                character_id,
                version,
                json_dumps(before.current.model_dump(mode="json")),
                json_dumps(after.current.model_dump(mode="json")),
                reason,
                utcnow_iso(),
            ),
        )
        return version

    # -- adaptation ----------------------------------------------------
    def adapt(
        self,
        character_id: str,
        profile: PersonalityProfile,
        signals: AdaptationSignals,
        *,
        reason: str = "conversation experience",
        record: bool = True,
    ) -> AdaptationResult:
        if not profile.auto_adapt or signals.is_empty():
            return AdaptationResult(profile=profile, changes={})
        before = profile.model_copy(deep=True)
        current = profile.current.model_copy()
        baseline = profile.baseline
        deltas = {
            "warmth": signals.positivity + signals.explicit.get("warmth", 0),
            "humor": signals.humor + signals.explicit.get("humor", 0),
            "curiosity": signals.curiosity + signals.explicit.get("curiosity", 0),
            "affection": signals.affection + signals.explicit.get("affection", 0),
            "playfulness": (signals.humor * 0.6) + signals.explicit.get("playfulness", 0),
            "initiative": signals.curiosity * 0.3 + signals.explicit.get("initiative", 0),
            "sociability": signals.positivity * 0.3 + signals.explicit.get("sociability", 0),
            "confidence": signals.explicit.get("confidence", 0),
            "independence": signals.explicit.get("independence", 0),
            "communication_frequency": signals.explicit.get("communication_frequency", 0),
        }
        changes: dict[str, float] = {}
        for name, delta in deltas.items():
            if not delta:
                # Gentle homeostasis toward the baseline.
                value = getattr(current, name)
                base = getattr(baseline, name)
                value += (base - value) * 0.02
                setattr(current, name, clamp(value, FLOOR, CEILING))
                continue
            new_value = getattr(current, name) + delta * ADAPTATION_RATE
            bounded = clamp(new_value, getattr(baseline, name) - MAX_DEVIATION, getattr(baseline, name) + MAX_DEVIATION)
            bounded = clamp(bounded, FLOOR, CEILING)
            if abs(bounded - getattr(current, name)) > 1e-4:
                changes[name] = round(bounded - getattr(current, name), 4)
            setattr(current, name, bounded)
        profile.current = current
        profile.updated_at = utcnow_iso()
        version = None
        if changes:
            profile.version += 1
            if record:
                version = self.record(character_id, before, profile, reason)
        return AdaptationResult(profile=profile, changes=changes, version=version)

    def set_trait(self, profile: PersonalityProfile, trait: str, value: float) -> PersonalityProfile:
        if trait not in TRAIT_NAMES:
            raise ValueError(f"Unknown trait {trait!r}")
        setattr(profile.current, trait, clamp(value, 0.0, 1.0))
        profile.updated_at = utcnow_iso()
        return profile

    def set_baseline(self, profile: PersonalityProfile, traits: PersonalityTraits) -> PersonalityProfile:
        profile.baseline = traits
        profile.updated_at = utcnow_iso()
        return profile

    def reset(self, character_id: str, profile: PersonalityProfile, *, reason: str = "manual reset") -> AdaptationResult:
        before = profile.model_copy(deep=True)
        profile.current = profile.baseline.model_copy()
        profile.version += 1
        profile.updated_at = utcnow_iso()
        version = self.record(character_id, before, profile, reason)
        return AdaptationResult(profile=profile, changes=before.deviation(), version=version)
