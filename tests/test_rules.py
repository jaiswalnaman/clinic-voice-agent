"""Business rules, tested as pure functions and through the clinic."""
from datetime import date, datetime, time

import pytest

from clinic_agent import rules
from clinic_agent.rules import RuleConfig, RuleError

CFG = RuleConfig()
NOW = datetime(2027, 1, 4, 9, 0)  # Monday
HOLIDAYS = {"2027-01-26": "Republic Day"}
MON_SAT = [0, 1, 2, 3, 4, 5]
SESSIONS = [("09:00", "13:00"), ("17:00", "20:00")]


def check(d, t, days=MON_SAT, sessions=SESSIONS):
    rules.validate_slot(
        d, t, doctor_days=days, doctor_sessions=sessions, holidays=HOLIDAYS, now=NOW, cfg=CFG
    )


def code_of(d, t, **kw):
    with pytest.raises(RuleError) as e:
        check(d, t, **kw)
    return e.value.code


def test_30_minute_grid():
    assert rules.is_on_grid(time(10, 0), CFG)
    assert rules.is_on_grid(time(10, 30), CFG)
    assert not rules.is_on_grid(time(10, 15), CFG)
    assert code_of(date(2027, 1, 5), time(10, 15)) == "off_grid"


def test_grid_slots_fit_inside_sessions():
    assert rules.grid_slots([("10:00", "13:00")], CFG) == ["10:00", "10:30", "11:00", "11:30", "12:00", "12:30"]
    # a session starting off-grid rounds up; a slot must end by session end
    assert rules.grid_slots([("09:15", "10:30")], CFG) == ["09:30", "10:00"]


def test_sunday_is_closed():
    assert code_of(date(2027, 1, 10), time(10, 0)) == "closed"


def test_holiday_is_closed():
    with pytest.raises(RuleError) as e:
        check(date(2027, 1, 26), time(10, 0))
    assert e.value.code == "closed" and "Republic Day" in e.value.message


def test_same_day_lead_time():
    today = NOW.date()
    assert code_of(today, time(10, 0)) == "lead_time"  # only 60 min away
    assert code_of(today, time(10, 30)) == "lead_time"
    check(today, time(11, 0))  # exactly 120 min away is allowed


def test_past_slot_rejected():
    assert code_of(NOW.date(), time(9, 0)) == "in_past"


def test_booking_window():
    check(date(2027, 2, 3), time(10, 0))  # 30 days ahead, Wednesday
    assert code_of(date(2027, 2, 5), time(10, 0)) == "too_far"


def test_doctor_day_off_and_hours():
    assert code_of(date(2027, 1, 5), time(10, 0), days=[0, 2, 4]) == "doctor_off"  # Tuesday
    assert code_of(date(2027, 1, 6), time(14, 0)) == "outside_hours"
    assert code_of(date(2027, 1, 6), time(12, 45)) == "off_grid"
    check(date(2027, 1, 6), time(12, 30))  # last slot, ends 13:00
    assert code_of(date(2027, 1, 6), time(13, 0)) == "outside_hours"


def test_bad_formats():
    with pytest.raises(RuleError) as e:
        rules.parse_date("06/01/2027")
    assert e.value.code == "bad_date"
    with pytest.raises(RuleError) as e:
        rules.parse_time("10am")
    assert e.value.code == "bad_time"
