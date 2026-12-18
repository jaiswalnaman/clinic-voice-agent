"""Business rules for booking. Pure functions, no I/O, easy to test.

Rules:
- Slots sit on a 30-minute grid (09:00, 09:30, ...).
- The OPD is closed on Sundays and on clinic holidays.
- Same-day bookings need a lead time (default 120 minutes from now).
- No booking in the past, and no booking more than N days ahead.
- The slot must be inside one of the doctor's sessions on a day they work.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta


@dataclass(frozen=True)
class RuleConfig:
    slot_minutes: int = 30
    same_day_lead_minutes: int = 120
    max_days_ahead: int = 30
    closed_weekdays: tuple[int, ...] = (6,)  # Monday=0 ... Sunday=6


class RuleError(ValueError):
    """A booking request broke a business rule. `code` is machine-readable."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value.strip())
    except (ValueError, AttributeError):
        raise RuleError("bad_date", f"Date '{value}' is not in YYYY-MM-DD format.")


def parse_time(value: str) -> time:
    try:
        hh, mm = value.strip().split(":")
        return time(int(hh), int(mm))
    except (ValueError, AttributeError):
        raise RuleError("bad_time", f"Time '{value}' is not in 24-hour HH:MM format.")


def is_on_grid(t: time, cfg: RuleConfig) -> bool:
    return t.second == 0 and (t.hour * 60 + t.minute) % cfg.slot_minutes == 0


def closed_reason(d: date, holidays: dict[str, str], cfg: RuleConfig) -> str | None:
    """Return why the OPD is closed on `d`, or None if it is open."""
    if d.weekday() in cfg.closed_weekdays:
        return "The OPD is closed on Sundays."
    if d.isoformat() in holidays:
        return f"The OPD is closed on {d.isoformat()} for {holidays[d.isoformat()]}."
    return None


def _minutes(t: time) -> int:
    return t.hour * 60 + t.minute


def in_sessions(t: time, sessions: list[tuple[str, str]], cfg: RuleConfig) -> bool:
    """True if a slot starting at `t` fits fully inside one session."""
    start = _minutes(t)
    for s, e in sessions:
        if _minutes(parse_time(s)) <= start and start + cfg.slot_minutes <= _minutes(parse_time(e)):
            return True
    return False


def grid_slots(sessions: list[tuple[str, str]], cfg: RuleConfig) -> list[str]:
    """All slot start times for a doctor's sessions, in order."""
    out: list[str] = []
    for s, e in sessions:
        cur, end = _minutes(parse_time(s)), _minutes(parse_time(e))
        # round the session start up to the grid
        cur += (-cur) % cfg.slot_minutes
        while cur + cfg.slot_minutes <= end:
            out.append(f"{cur // 60:02d}:{cur % 60:02d}")
            cur += cfg.slot_minutes
    return out


def check_lead_time(d: date, t: time, now: datetime, cfg: RuleConfig) -> None:
    slot = datetime.combine(d, t)
    if slot <= now:
        raise RuleError("in_past", "That time has already passed.")
    if d == now.date() and slot < now + timedelta(minutes=cfg.same_day_lead_minutes):
        raise RuleError(
            "lead_time",
            f"Same-day bookings need at least {cfg.same_day_lead_minutes} minutes notice.",
        )
    if d > now.date() + timedelta(days=cfg.max_days_ahead):
        raise RuleError("too_far", f"Bookings open only {cfg.max_days_ahead} days ahead.")


def validate_slot(
    d: date,
    t: time,
    *,
    doctor_days: list[int],
    doctor_sessions: list[tuple[str, str]],
    holidays: dict[str, str],
    now: datetime,
    cfg: RuleConfig,
) -> None:
    """Raise RuleError if (d, t) cannot be booked for this doctor. Order matters:
    the first broken rule is the one the caller hears about."""
    if not is_on_grid(t, cfg):
        raise RuleError(
            "off_grid", f"Appointments start every {cfg.slot_minutes} minutes, e.g. 10:00 or 10:30."
        )
    reason = closed_reason(d, holidays, cfg)
    if reason:
        raise RuleError("closed", reason)
    check_lead_time(d, t, now, cfg)
    if d.weekday() not in doctor_days:
        raise RuleError("doctor_off", "The doctor does not see patients on that day.")
    if not in_sessions(t, doctor_sessions, cfg):
        raise RuleError("outside_hours", "That time is outside the doctor's OPD hours.")
