from __future__ import annotations

from amo_agent.personality.engine import (
    MAX_DEVIATION,
    AdaptationSignals,
    PersonalityEngine,
    infer_emotional_state,
    infer_signals,
)
from amo_agent.personality.models import PersonalityProfile, PersonalityTraits


def test_adaptation_is_small_and_versioned(personality, character):
    profile = character.personality
    before_warmth = profile.current.warmth
    signals = AdaptationSignals(positivity=1.0, humor=1.0, explicit={"warmth": 1.0})
    result = personality.adapt(character.id, profile, signals, reason="test experience")
    assert result.changes
    assert result.profile.current.warmth > before_warmth
    assert result.version == 1
    history = personality.history(character.id)
    assert len(history) == 1
    assert history[0]["reason"] == "test experience"
    assert result.profile.version == 2


def test_adaptation_stays_near_baseline(personality, character):
    profile = character.personality
    for _ in range(100):
        personality.adapt(
            character.id,
            profile,
            AdaptationSignals(positivity=1.0, humor=1.0, curiosity=1.0, affection=1.0),
            record=False,
        )
    for name, deviation in profile.deviation().items():
        assert abs(deviation) <= MAX_DEVIATION + 1e-6, name
        value = getattr(profile.current, name)
        assert 0.05 <= value <= 0.95


def test_disabled_adaptation_does_nothing(personality, character):
    profile = character.personality
    profile.auto_adapt = False
    before = profile.current.model_dump()
    result = personality.adapt(character.id, profile, AdaptationSignals(positivity=1.0))
    assert result.changes == {}
    assert profile.current.model_dump() == before
    assert personality.history(character.id) == []


def test_manual_trait_edit_and_reset(personality, character):
    profile = character.personality
    personality.adapt(character.id, profile, AdaptationSignals(positivity=1.0))
    assert profile.deviation()
    edited = personality.set_trait(profile, "humor", 0.93)
    assert edited.current.humor == 0.93
    reset = personality.reset(character.id, edited, reason="fresh start")
    assert reset.profile.current == reset.profile.baseline
    assert reset.version is not None
    history = personality.history(character.id)
    assert any(item["reason"] == "fresh start" for item in history)


def test_baseline_change_and_profile_serialisation():
    profile = PersonalityProfile()
    traits = PersonalityTraits(warmth=0.2, humor=0.9)
    engine = PersonalityEngine.__new__(PersonalityEngine)  # method does not need db
    updated = engine.set_baseline(profile, traits)
    assert updated.baseline.humor == 0.9
    payload = updated.model_dump(mode="json")
    restored = PersonalityProfile.model_validate(payload)
    assert restored.baseline.warmth == 0.2


def test_signal_inference():
    positive = infer_signals("Thank you, that was really funny and interesting! Haha")
    assert positive.positivity > 0
    assert positive.humor > 0
    preference = infer_signals("Please be more warm with me")
    assert preference.explicit.get("warmth", 0) > 0
    negative = infer_signals("This is boring and annoying")
    assert negative.positivity < 0


def test_emotional_state_is_labelled_fictional():
    state = infer_emotional_state("haha that was great!", hour=14)
    assert state.label
    assert "fiction" in state.as_prompt().lower()
    assert "consciousness" in state.note.lower()
