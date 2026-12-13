"""Typed exceptions used across amo-agent-gr."""

from __future__ import annotations


class AmoError(Exception):
    """Base class for application errors."""


class ConfigError(AmoError):
    """Invalid or missing configuration."""


class ProviderError(AmoError):
    """A model provider returned an error or an invalid response."""

    def __init__(self, message: str, *, status_code: int | None = None, provider: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.provider = provider


class AuthenticationError(ProviderError):
    """The provider rejected the credentials."""


class RateLimitError(ProviderError):
    """The provider asked us to slow down."""


class MemoryError_(AmoError):
    """Memory storage or retrieval failed."""


class ToolError(AmoError):
    """A tool failed to execute."""


class UnknownTool(ToolError):
    """The requested tool is not registered."""


class PermissionDenied(ToolError):
    """A tool was blocked by the permission manager."""

    def __init__(self, permission: str, tool: str | None = None):
        detail = f" for tool {tool!r}" if tool else ""
        super().__init__(f"Permission {permission!r} denied{detail}")
        self.permission = permission
        self.tool = tool


class TaskCancelled(AmoError):
    """An agent task was cancelled."""


class BudgetExceeded(AmoError):
    """An agent task ran out of iterations, tokens or time."""


class BrowserUnavailable(AmoError):
    """Browser automation is not available in this environment."""


class NotificationError(AmoError):
    """A notification channel failed."""
