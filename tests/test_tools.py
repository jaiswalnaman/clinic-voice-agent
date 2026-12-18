"""The tool functions the agent calls, against the fake clinic and SQLite."""
import sqlite3

import pytest

from clinic_agent.tools import TOOL_SCHEMAS, run_tool

from .conftest import PHONE

WED = "2027-01-06"  # Dr. Vikram Sethi (D02, Cardiology) works Mon/Wed/Fri 10:00-13:00


def book(clinic, time="10:00", date=WED, doctor="D02", phone=PHONE, name="Test Patient"):
    return clinic.book_appointment(doctor, date, time, name, phone, confirmed=True)


def test_nine_tools_exposed():
    names = [t["function"]["name"] for t in TOOL_SCHEMAS]
    assert names == [
        "list_branches", "suggest_doctor", "check_availability", "book_appointment",
        "find_appointments", "cancel_appointment", "reschedule_appointment",
        "get_fee_quote", "handoff_to_reception",
    ]


def test_list_branches(clinic):
    r = clinic.list_branches()
    assert r["ok"] and {b["branch_id"] for b in r["branches"]} == {"lakeview", "hilltop"}


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I have chest pain since morning", "Cardiology"),
        ("seene mein dard ho raha hai", "Cardiology"),
        ("నాకు ఛాతి నొప్పి గా ఉంది", "Cardiology"),
        ("mere bete ko bukhar hai", "Pediatrics"),
        ("my knee hurts when I climb stairs", "Orthopedics"),
        ("చెవి నొప్పి", "ENT"),
        ("skin pe khujli ho rahi hai", "Dermatology"),
        ("bahut sir dard aur chakkar", "Neurology"),
        ("రెండు రోజులుగా జ్వరం", "General Medicine"),
        ("I want a checkup this year", "General Medicine"),  # fallback; "year" must not match "ear"
    ],
)
def test_symptom_routing(clinic, text, expected):
    assert clinic.suggest_doctor(symptoms=text)["specialty"] == expected


def test_unclear_symptom_asks_to_clarify(clinic):
    r = clinic.suggest_doctor(symptoms="I am not feeling right")
    assert r["matched_by"] == "fallback" and "clarifying" in r["note"]


def test_named_specialty_and_branch_filter(clinic):
    r = clinic.suggest_doctor(specialty="general medicine", branch_id="hilltop")
    assert [d["doctor_id"] for d in r["doctors"]] == ["D09"]


def test_availability_and_booking_reduces_slots(clinic):
    before = clinic.check_availability("D02", WED)["free_slots"]
    assert before == ["10:00", "10:30", "11:00", "11:30", "12:00", "12:30"]
    assert book(clinic)["ok"]
    assert "10:00" not in clinic.check_availability("D02", WED)["free_slots"]


def test_availability_part_of_day(clinic):
    evening = clinic.check_availability("D01", "2027-01-05", part_of_day="evening")["free_slots"]
    assert evening and all(s >= "17:00" for s in evening)


def test_sunday_availability_offers_next_day(clinic):
    r = clinic.check_availability("D02", "2027-01-10")
    assert r["free_slots"] == [] and "Sunday" in r["closed_reason"]
    assert r["next_available"]["date"] == "2027-01-11"


def test_booking_needs_read_back_first(clinic):
    r = clinic.book_appointment("D02", WED, "10:00", "Test Patient", PHONE, confirmed=False)
    assert r["error"] == "needs_confirmation"
    assert "Dr. Vikram Sethi" in r["read_back"] and "Rs 900" in r["read_back"]
    assert clinic.find_appointments(PHONE)["appointments"] == []  # nothing saved yet


def test_book_returns_id(clinic):
    r = book(clinic)
    assert r == {"ok": True, "appointment_id": "APT-1001", "summary": r["summary"]}


def test_no_double_booking(clinic):
    assert book(clinic)["ok"]
    again = book(clinic, phone="9000000001", name="Someone Else")
    assert again["error"] == "slot_taken"


def test_database_also_blocks_double_booking(clinic):
    book(clinic)
    with pytest.raises(sqlite3.IntegrityError):
        clinic.db.execute(
            "INSERT INTO appointments (doctor_id, date, time, patient_name, phone, created_at) "
            "VALUES ('D02', ?, '10:00', 'X', '9000000002', 'now')", (WED,)
        )


def test_booking_validates_input(clinic):
    assert clinic.book_appointment("D99", WED, "10:00", "A", PHONE, True)["error"] == "unknown_doctor"
    assert clinic.book_appointment("D02", WED, "10:00", "", PHONE, True)["error"] == "missing_name"
    assert clinic.book_appointment("D02", WED, "10:00", "A", "12345", True)["error"] == "bad_phone"
    assert clinic.book_appointment("D02", "2027-01-10", "10:00", "A", PHONE, True)["error"] == "closed"
    assert clinic.book_appointment("D02", "2027-01-04", "10:00", "A", PHONE, True)["error"] == "lead_time"


def test_find_appointments(clinic):
    book(clinic, time="11:00")
    appts = clinic.find_appointments("+91 98480-12345")["appointments"]  # any phone format works
    assert len(appts) == 1 and appts[0]["time"] == "11:00" and appts[0]["specialty"] == "Cardiology"


def test_cancel_frees_the_slot(clinic):
    aid = book(clinic)["appointment_id"]
    assert clinic.cancel_appointment(aid, PHONE)["error"] == "needs_confirmation"
    assert clinic.cancel_appointment(aid, PHONE, confirmed=True) == {"ok": True, "cancelled": aid}
    assert clinic.cancel_appointment(aid, PHONE, confirmed=True)["error"] == "not_active"
    assert "10:00" in clinic.check_availability("D02", WED)["free_slots"]
    assert book(clinic, phone="9000000001")["ok"]  # slot can be booked again


def test_cancel_needs_matching_phone(clinic):
    aid = book(clinic)["appointment_id"]
    assert clinic.cancel_appointment(aid, "9000000009", confirmed=True)["error"] == "not_found"


def test_reschedule(clinic):
    aid = book(clinic)["appointment_id"]
    r = clinic.reschedule_appointment(aid, PHONE, "2027-01-08", "11:30", confirmed=True)
    assert r == {"ok": True, "appointment_id": aid, "date": "2027-01-08", "time": "11:30"}
    assert "10:00" in clinic.check_availability("D02", WED)["free_slots"]
    assert "11:30" not in clinic.check_availability("D02", "2027-01-08")["free_slots"]


def test_reschedule_respects_rules(clinic):
    aid = book(clinic)["appointment_id"]
    book(clinic, time="12:00", phone="9000000001")
    assert clinic.reschedule_appointment(aid, PHONE, "2027-01-10", "10:00", True)["error"] == "closed"
    assert clinic.reschedule_appointment(aid, PHONE, WED, "12:00", True)["error"] == "slot_taken"
    assert clinic.reschedule_appointment(aid, PHONE, WED, "12:15", True)["error"] == "off_grid"
    assert clinic.reschedule_appointment(aid, PHONE, "2027-01-08", "10:00")["error"] == "needs_confirmation"


def test_fee_quote(clinic):
    assert clinic.get_fee_quote("D02")["fee_inr"] == 900
    assert clinic.get_fee_quote("D02", "followup")["fee_inr"] == 500


def test_handoff_creates_ticket(clinic):
    r = clinic.handoff_to_reception("billing question", "caller asks about a refund")
    assert r["ticket"] == "H-001" and clinic.handoffs[0]["reason"] == "billing question"


def test_run_tool_is_safe(clinic):
    assert run_tool(clinic, "drop_tables", "{}")["error"] == "unknown_tool"
    assert run_tool(clinic, "get_fee_quote", "{not json")["error"] == "bad_arguments"
    assert run_tool(clinic, "get_fee_quote", '{"wrong": 1}')["error"] == "bad_arguments"
    assert run_tool(clinic, "get_fee_quote", '{"doctor_id": "d02"}')["fee_inr"] == 900
