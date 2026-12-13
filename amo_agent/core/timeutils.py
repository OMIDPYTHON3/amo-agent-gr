"""Time and quiet-hours helpers shared by scheduler and notifications."""

from __future__ import annotations

from datetime import datetime, time, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from amo_agent.core.config import QuietHours


def parse_hhmm(value: str) -> time:
    hour, minute = value.split(":")[:2]
    return time(int(hour), int(minute))


def timezone_for(name: str | None) -> tzinfo:
    if name:
        try:
            return ZoneInfo(name)
        except ZoneInfoNotFoundError:
            pass
    return datetime.now().astimezone().tzinfo or ZoneInfo("UTC")


def in_quiet_hours(quiet: QuietHours, now: datetime | None = None) -> bool:
    if not quiet or not quiet.enabled:
        return False
    try:
        start = parse_hhmm(quiet.start)
        end = parse_hhmm(quiet.end)
    except (ValueError, TypeError):
        return False
    current = (now or datetime.now(timezone_for(quiet.timezone))).astimezone(timezone_for(quiet.timezone))
    moment = current.timetz().replace(tzinfo=None)
    if start == end:
        return True
    if start < end:
        return start <= moment < end
    return moment >= start or moment < end
