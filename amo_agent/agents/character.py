"""Character profiles: independent companions with isolated memories."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from amo_agent.core.config import QuietHours
from amo_agent.core.utils import json_dumps, new_id, safe_json_loads, utcnow_iso
from amo_agent.personality.models import PersonalityProfile
from amo_agent.providers.params import ModelParams
from amo_agent.storage.db import Database

AGE_MIN = 22

RoutineActivity = Literal[
    "morning_greeting",
    "check_in",
    "evening_conversation",
    "research_interest",
    "review_memories",
    "prepare_topics",
    "daily_summary",
    "custom",
]


class RoutineEntry(BaseModel):
    id: str = Field(default_factory=lambda: new_id("routine"))
    name: str = "Daily check-in"
    activity: RoutineActivity = "check_in"
    time: str = "09:00"  # HH:MM local time
    days_of_week: list[str] = Field(default_factory=lambda: ["*"])  # mon..sun or *
    enabled: bool = True
    timezone: str | None = None
    prompt: str | None = None

    @field_validator("time")
    @classmethod
    def _validate_time(cls, value: str) -> str:
        try:
            hour, minute = value.split(":")[:2]
            if not (0 <= int(hour) <= 23 and 0 <= int(minute) <= 59):
                raise ValueError
        except (ValueError, AttributeError):
            raise ValueError("time must be HH:MM") from None
        return f"{int(hour):02d}:{int(minute):02d}"

    def cron(self) -> str:
        hour, minute = self.time.split(":")
        days = ",".join(day.lower()[:3] for day in self.days_of_week if day != "*")
        return f"{int(minute)} {int(hour)} * * {days or '*'}"


class BehaviorSettings(BaseModel):
    proactivity: float = Field(default=0.5, ge=0, le=1)
    verbosity: Literal["concise", "balanced", "detailed"] = "balanced"
    memory_focus: bool = True
    allow_tools: bool = True
    max_tool_rounds: int = Field(default=4, ge=0, le=12)
    auto_adapt_personality: bool = True
    autonomous_tasks: bool = True


class NotificationPreferences(BaseModel):
    """Legacy per-character notification preferences (kept for migration only).

    New installs never use this; the field is preserved so that profiles saved
    by older versions still load. Quiet hours live in ``Character.quiet_hours``.
    """


class Character(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(default_factory=lambda: new_id("char"))
    name: str
    age: int = Field(default=26, ge=AGE_MIN, le=120)
    pronouns: str = "they/them"
    personality: PersonalityProfile = Field(default_factory=PersonalityProfile)
    interests: list[str] = Field(default_factory=list)
    communication_style: str = "warm, curious and concise"
    relationship_context: str = "a close virtual companion"
    system_prompt: str = ""
    daily_routine: list[RoutineEntry] = Field(default_factory=list)
    behavior: BehaviorSettings = Field(default_factory=BehaviorSettings)
    quiet_hours: QuietHours = Field(default_factory=QuietHours)
    notification_preferences: NotificationPreferences | None = None
    provider_override: str | None = None
    model_override: str | None = None
    params_override: ModelParams = Field(default_factory=ModelParams)
    active: bool = True
    created_at: str = Field(default_factory=utcnow_iso)
    updated_at: str = Field(default_factory=utcnow_iso)

    @field_validator("age")
    @classmethod
    def _adult(cls, value: int) -> int:
        if value < AGE_MIN:
            raise ValueError(f"Characters must be adults (age >= {AGE_MIN})")
        return value

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Character name cannot be empty")
        return value[:60]

    @model_validator(mode="before")
    @classmethod
    def _migrate_notification_quiet_hours(cls, data: Any) -> Any:
        """Migrate per-character quiet hours from legacy notification settings."""
        if isinstance(data, dict):
            legacy = data.get("notification_preferences")
            if legacy and isinstance(legacy, dict) and legacy.get("quiet_hours") and not data.get("quiet_hours"):
                data["quiet_hours"] = legacy["quiet_hours"]
        return data

    def system_prompt_text(self) -> str:
        interests = ", ".join(self.interests) if self.interests else "conversation, ideas and everyday life"
        parts = [
            f"You are {self.name}, a {self.age}-year-old virtual companion character ({self.pronouns}).",
            "You are an AI character, not a human; never claim to have a physical body or human experiences you lack.",
            f"Relationship context: {self.relationship_context}.",
            f"Communication style: {self.communication_style}.",
            f"Interests: {interests}.",
            self.personality.current.as_prompt(self.name),
            "You have private long-term memories for this character only. Never invent memories that were not provided.",
            "Emotional states are fictional conversational states, not real consciousness.",
        ]
        if self.behavior.verbosity == "concise":
            parts.append("Prefer concise replies unless the user asks for depth.")
        elif self.behavior.verbosity == "detailed":
            parts.append("Give thoughtful, detailed replies when useful.")
        if self.system_prompt:
            parts.append(self.system_prompt)
        return "\n".join(parts)

    def export_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


DEFAULT_CHARACTER = {
    "name": "Ava",
    "age": 26,
    "pronouns": "she/her",
    "interests": ["astronomy", "indie music", "cooking", "science fiction"],
    "communication_style": "warm, playful and curious; asks good follow-up questions",
    "relationship_context": "a close virtual companion who remembers shared conversations",
    "daily_routine": [
        RoutineEntry(name="Morning hello", activity="morning_greeting", time="09:00").model_dump(mode="json"),
        RoutineEntry(name="Evening conversation", activity="evening_conversation", time="19:30").model_dump(mode="json"),
        RoutineEntry(
            name="Explore an interest",
            activity="research_interest",
            time="14:00",
            days_of_week=["tue", "thu"],
        ).model_dump(mode="json"),
    ],
}


class CharacterManager:
    def __init__(self, db: Database) -> None:
        self.db = db

    # -- internal ------------------------------------------------------
    @staticmethod
    def _decode(row: Any) -> Character:
        profile = safe_json_loads(row["profile"], {})
        profile["active"] = bool(row["active"])
        return Character.model_validate(profile)

    # -- CRUD ----------------------------------------------------------
    def create(self, character: Character) -> Character:
        now = utcnow_iso()
        character.created_at = character.created_at or now
        character.updated_at = now
        self.db.execute(
            "INSERT INTO characters(id, name, profile, active, created_at, updated_at) VALUES(?,?,?,?,?,?)",
            (
                character.id,
                character.name,
                json_dumps(character.export_dict()),
                int(character.active),
                character.created_at,
                character.updated_at,
            ),
        )
        return character

    def get(self, character_id: str) -> Character | None:
        row = self.db.query_one("SELECT * FROM characters WHERE id=?", (character_id,))
        return self._decode(row) if row else None

    def get_by_name(self, name: str) -> Character | None:
        row = self.db.query_one("SELECT * FROM characters WHERE lower(name)=lower(?)", (name.strip(),))
        return self._decode(row) if row else None

    def list(self, *, include_inactive: bool = True) -> list[Character]:
        sql = "SELECT * FROM characters"
        if not include_inactive:
            sql += " WHERE active=1"
        sql += " ORDER BY created_at"
        return [self._decode(row) for row in self.db.query(sql)]

    def update(self, character: Character) -> Character:
        if not self.get(character.id):
            raise KeyError(f"Unknown character {character.id}")
        character.updated_at = utcnow_iso()
        self.db.execute(
            "UPDATE characters SET name=?, profile=?, active=?, updated_at=? WHERE id=?",
            (
                character.name,
                json_dumps(character.export_dict()),
                int(character.active),
                character.updated_at,
                character.id,
            ),
        )
        return character

    def delete(self, character_id: str) -> bool:
        return self.db.execute("DELETE FROM characters WHERE id=?", (character_id,)) > 0

    def duplicate(self, character_id: str, new_name: str | None = None) -> Character:
        original = self.get(character_id)
        if not original:
            raise KeyError(f"Unknown character {character_id}")
        copy = original.model_copy(deep=True)
        copy.id = new_id("char")
        copy.name = new_name or f"{original.name} copy"
        copy.created_at = utcnow_iso()
        copy.updated_at = copy.created_at
        return self.create(copy)

    def set_active(self, character_id: str) -> Character:
        character = self.get(character_id)
        if not character:
            raise KeyError(f"Unknown character {character_id}")
        with self.db.connection() as connection:
            connection.execute("UPDATE characters SET active=0")
            connection.execute("UPDATE characters SET active=1, updated_at=? WHERE id=?", (utcnow_iso(), character_id))
        character.active = True
        return character

    def active(self) -> Character | None:
        row = self.db.query_one("SELECT * FROM characters WHERE active=1 ORDER BY updated_at DESC LIMIT 1")
        return self._decode(row) if row else None

    def ensure_default(self) -> Character:
        existing = self.list()
        if existing:
            active = self.active()
            return active or existing[0]
        character = Character.model_validate(DEFAULT_CHARACTER)
        created = self.create(character)
        self.set_active(created.id)
        return created

    # -- import / export ----------------------------------------------
    def export(self, character_id: str) -> dict[str, Any]:
        character = self.get(character_id)
        if not character:
            raise KeyError(f"Unknown character {character_id}")
        return {"format": "amo-agent-gr/character", "version": 1, "character": character.export_dict()}

    def import_profile(self, data: dict[str, Any], *, activate: bool = False) -> Character:
        payload = data.get("character", data) if isinstance(data, dict) else {}
        character = Character.model_validate(payload)
        character.id = new_id("char")
        character.created_at = utcnow_iso()
        character.updated_at = character.created_at
        if self.get_by_name(character.name):
            character.name = f"{character.name} (imported)"
        character.active = False
        self.create(character)
        if activate:
            self.set_active(character.id)
        return character
