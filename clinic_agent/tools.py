"""Tool schemas (OpenAI function-calling format) and the dispatcher that runs them."""
from __future__ import annotations

import json
from typing import Any

from .clinic import Clinic

_DATE = {"type": "string", "description": "Date in YYYY-MM-DD"}
_TIME = {"type": "string", "description": "Start time in 24-hour HH:MM, on the 30-minute grid"}
_PHONE = {"type": "string", "description": "Caller's 10-digit mobile number"}
_CONFIRMED = {
    "type": "boolean",
    "description": "true only after you read the details back and the caller clearly said yes",
}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _fn("list_branches", "List clinic branches, addresses and OPD hours.", {}, []),
    _fn(
        "suggest_doctor",
        "Map symptoms or a named specialty to a specialty and its doctors. Pass the caller's "
        "symptom words as they said them (any language).",
        {
            "symptoms": {"type": "string"},
            "specialty": {"type": "string", "description": "e.g. Cardiology, ENT, Pediatrics"},
            "branch_id": {"type": "string", "enum": ["lakeview", "hilltop"]},
        },
        [],
    ),
    _fn(
        "check_availability",
        "Free 30-minute slots for a doctor on a date. If none, returns the next available day.",
        {
            "doctor_id": {"type": "string"},
            "date": _DATE,
            "part_of_day": {"type": "string", "enum": ["morning", "evening", ""]},
        },
        ["doctor_id", "date"],
    ),
    _fn(
        "book_appointment",
        "Book a slot. First call with confirmed=false to get the read-back text.",
        {
            "doctor_id": {"type": "string"},
            "date": _DATE,
            "time": _TIME,
            "patient_name": {"type": "string"},
            "phone": _PHONE,
            "confirmed": _CONFIRMED,
        },
        ["doctor_id", "date", "time", "patient_name", "phone", "confirmed"],
    ),
    _fn("find_appointments", "Upcoming appointments for a phone number.", {"phone": _PHONE}, ["phone"]),
    _fn(
        "cancel_appointment",
        "Cancel an appointment. First call with confirmed=false to get the read-back text.",
        {"appointment_id": {"type": "string"}, "phone": _PHONE, "confirmed": _CONFIRMED},
        ["appointment_id", "phone", "confirmed"],
    ),
    _fn(
        "reschedule_appointment",
        "Move an appointment to a new slot with the same doctor. First call with confirmed=false.",
        {
            "appointment_id": {"type": "string"},
            "phone": _PHONE,
            "new_date": _DATE,
            "new_time": _TIME,
            "confirmed": _CONFIRMED,
        },
        ["appointment_id", "phone", "new_date", "new_time", "confirmed"],
    ),
    _fn(
        "get_fee_quote",
        "Consultation fee for a doctor.",
        {"doctor_id": {"type": "string"}, "visit_type": {"type": "string", "enum": ["new", "followup"]}},
        ["doctor_id"],
    ),
    _fn(
        "handoff_to_reception",
        "Transfer to a human at reception: emergencies, complaints, billing, reports, or when the "
        "caller asks for a person or you cannot help.",
        {"reason": {"type": "string"}, "summary": {"type": "string"}},
        ["reason"],
    ),
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}


def run_tool(clinic: Clinic, name: str, arguments: str | dict | None) -> dict:
    """Run one tool call safely. Bad JSON or bad arguments come back as an error dict,
    so the model can correct itself instead of the call crashing."""
    if name not in TOOL_NAMES:
        return {"ok": False, "error": "unknown_tool", "message": f"No tool named {name}."}
    try:
        args: dict[str, Any] = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
    except json.JSONDecodeError:
        return {"ok": False, "error": "bad_arguments", "message": "Arguments were not valid JSON."}
    try:
        return getattr(clinic, name)(**args)
    except TypeError as e:
        return {"ok": False, "error": "bad_arguments", "message": str(e)}
