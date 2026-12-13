"""Advanced, provider-agnostic model parameters.

Every parameter is optional. Unknown parameters are kept (Pydantic
``extra="allow"``) so custom providers can receive arbitrary JSON fields
without silently losing them.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

PARAM_HELP: dict[str, str] = {
    "temperature": "Sampling randomness (0-2).",
    "top_p": "Nucleus sampling probability (0-1).",
    "top_k": "Keep only the K most likely tokens.",
    "max_tokens": "Maximum generated tokens.",
    "max_completion_tokens": "Maximum completion tokens (newer OpenAI models).",
    "frequency_penalty": "Penalize repeated tokens by frequency (-2..2).",
    "presence_penalty": "Penalize tokens already present (-2..2).",
    "repetition_penalty": "Multiplicative repetition penalty.",
    "seed": "Best-effort deterministic sampling seed.",
    "stop": "Stop sequence(s).",
    "min_p": "Minimum token probability relative to the best token.",
    "typical_p": "Typical sampling mass.",
    "reasoning_effort": "Reasoning budget hint (e.g. low/medium/high).",
    "response_format": "Structured output request, e.g. {\"type\": \"json_object\"}.",
}


class ModelParams(BaseModel):
    """Canonical parameter set plus arbitrary provider-specific extras."""

    model_config = ConfigDict(extra="allow")

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    repetition_penalty: float | None = Field(default=None, ge=0, le=3)
    seed: int | None = None
    stop: list[str] | None = None
    min_p: float | None = Field(default=None, ge=0, le=1)
    typical_p: float | None = Field(default=None, ge=0, le=1)
    reasoning_effort: str | None = None
    response_format: dict[str, Any] | None = None

    @field_validator("stop")
    @classmethod
    def _normalize_stop(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [value]
        return value

    def to_payload(self) -> dict[str, Any]:
        """Return only explicitly set values, including custom extras."""
        payload = self.model_dump(exclude_none=True)
        # Pydantic keeps extras in model_dump() too; normalise stop just in case.
        if isinstance(payload.get("stop"), str):
            payload["stop"] = [payload["stop"]]
        return payload

    def merged(self, other: "ModelParams | None") -> "ModelParams":
        if other is None:
            return self
        data = self.to_payload()
        for key, value in other.to_payload().items():
            if isinstance(value, dict) and isinstance(data.get(key), dict):
                data[key] = {**data[key], **value}
            else:
                data[key] = value
        return ModelParams.model_validate(data)

    @classmethod
    def from_payload(cls, data: dict[str, Any] | None) -> "ModelParams":
        return cls.model_validate(data or {})

    def describe(self) -> list[str]:
        lines = []
        for key, value in self.to_payload().items():
            help_text = PARAM_HELP.get(key, "custom parameter")
            lines.append(f"{key}={value!r}  ({help_text})")
        return lines
