"""The fake clinic: seed data + an SQLite appointment book + the tool functions.

Every function the agent can call lives here as a method that returns a plain
dict. The agent never invents doctors, slots or fees: it only repeats what these
methods return.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

from . import rules
from .rules import RuleConfig, RuleError

SEED_PATH = Path(__file__).parent / "data" / "clinic_seed.json"


def _err(code: str, message: str, **extra) -> dict:
    return {"ok": False, "error": code, "message": message, **extra}


def normalize_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone or "")
    return digits[-10:]


class Clinic:
    def __init__(
        self,
        seed_path: Path | str = SEED_PATH,
        db_path: str = ":memory:",
        now_fn: Callable[[], datetime] | None = None,
    ):
        seed = json.loads(Path(seed_path).read_text(encoding="utf-8"))
        info = seed["clinic"]
        self.name: str = info["name"]
        self.tz = ZoneInfo(info["timezone"])
        self.reception_phone: str = info["reception_phone"]
        r = info["rules"]
        self.cfg = RuleConfig(
            slot_minutes=r["slot_minutes"],
            same_day_lead_minutes=r["same_day_lead_minutes"],
            max_days_ahead=r["max_days_ahead"],
            closed_weekdays=tuple(r["closed_weekdays"]),
        )
        self.holidays: dict[str, str] = {h["date"]: h["name"] for h in info["holidays"]}
        self.branches: dict[str, dict] = {b["id"]: b for b in seed["branches"]}
        self.specialties: dict[str, dict] = seed["specialties"]
        self.doctors: dict[str, dict] = {d["id"]: d for d in seed["doctors"]}
        self._now_fn = now_fn or (lambda: datetime.now(self.tz).replace(tzinfo=None))
        self.handoffs: list[dict] = []

        self._lock = threading.Lock()
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS appointments (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                doctor_id    TEXT NOT NULL,
                date         TEXT NOT NULL,
                time         TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                phone        TEXT NOT NULL,
                status       TEXT NOT NULL DEFAULT 'booked',
                created_at   TEXT NOT NULL
            );
            -- The database itself refuses a second live booking in the same slot.
            CREATE UNIQUE INDEX IF NOT EXISTS one_booking_per_slot
                ON appointments (doctor_id, date, time) WHERE status = 'booked';
            """
        )
        # Appointment ids look like APT-1001.
        self.db.execute(
            "INSERT OR IGNORE INTO sqlite_sequence (name, seq) "
            "SELECT 'appointments', 1000 WHERE NOT EXISTS "
            "(SELECT 1 FROM sqlite_sequence WHERE name = 'appointments')"
        )
        self.db.commit()

    # ------------------------------------------------------------------ helpers
    def now(self) -> datetime:
        return self._now_fn()

    def _doctor(self, doctor_id: str) -> dict | None:
        return self.doctors.get((doctor_id or "").strip().upper())

    def _public_doctor(self, d: dict) -> dict:
        return {
            "doctor_id": d["id"],
            "name": d["name"],
            "specialty": self.specialties[d["specialty"]]["label"],
            "branch": self.branches[d["branch_id"]]["name"],
            "languages": d["languages"],
        }

    def _validate(self, doctor: dict, d: date, t) -> None:
        rules.validate_slot(
            d,
            t,
            doctor_days=doctor["days"],
            doctor_sessions=[tuple(s) for s in doctor["sessions"]],
            holidays=self.holidays,
            now=self.now(),
            cfg=self.cfg,
        )

    def _taken(self, doctor_id: str, day: str) -> set[str]:
        rows = self.db.execute(
            "SELECT time FROM appointments WHERE doctor_id=? AND date=? AND status='booked'",
            (doctor_id, day),
        ).fetchall()
        return {r["time"] for r in rows}

    def _free_slots(self, doctor: dict, d: date) -> list[str]:
        taken = self._taken(doctor["id"], d.isoformat())
        free = []
        for s in rules.grid_slots([tuple(x) for x in doctor["sessions"]], self.cfg):
            if s in taken:
                continue
            try:
                self._validate(doctor, d, rules.parse_time(s))
            except RuleError:
                continue
            free.append(s)
        return free

    def _appt_row(self, appointment_id: str, phone: str):
        m = re.fullmatch(r"(?:APT-)?(\d+)", (appointment_id or "").strip().upper())
        if not m:
            return None, _err("bad_id", "Appointment ids look like APT-1001.")
        row = self.db.execute("SELECT * FROM appointments WHERE id=?", (int(m.group(1)),)).fetchone()
        if row is None or row["phone"] != normalize_phone(phone):
            # Same message for both cases, so ids cannot be probed with a wrong phone.
            return None, _err("not_found", "No appointment with that id for this phone number.")
        if row["status"] != "booked":
            return None, _err("not_active", f"That appointment is already {row['status']}.")
        return row, None

    def _appt_public(self, row) -> dict:
        doc = self.doctors[row["doctor_id"]]
        return {
            "appointment_id": f"APT-{row['id']}",
            "doctor": doc["name"],
            "specialty": self.specialties[doc["specialty"]]["label"],
            "branch": self.branches[doc["branch_id"]]["name"],
            "date": row["date"],
            "time": row["time"],
            "patient_name": row["patient_name"],
            "status": row["status"],
        }

    # -------------------------------------------------------------------- tools
    def list_branches(self) -> dict:
        return {
            "ok": True,
            "clinic": self.name,
            "branches": [
                {"branch_id": b["id"], "name": b["name"], "address": b["address"], "opd_hours": b["opd_hours"]}
                for b in self.branches.values()
            ],
            "closed": "Sundays and clinic holidays",
        }

    def match_specialty(self, text: str) -> str | None:
        """Keyword match of symptoms (English, Hindi, Telugu, romanised) to a specialty."""
        low = (text or "").lower()
        hits: dict[str, int] = {}
        for key, spec in self.specialties.items():
            for kw in spec["keywords"]:
                kw = kw.lower()
                # Latin words need word boundaries ("ear" must not match "year").
                # Indian scripts use plain substring match: \b is unreliable around vowel signs.
                found = re.search(rf"\b{re.escape(kw)}\b", low) if kw.isascii() else kw in low
                if found:
                    hits[key] = max(hits.get(key, 0), len(kw))
        if not hits:
            return None
        # A child patient goes to Pediatrics whatever the symptom ("bete ko bukhar hai").
        if "pediatrics" in hits:
            return "pediatrics"
        return max(hits, key=hits.get)  # longest (most specific) keyword wins

    def suggest_doctor(self, symptoms: str = "", specialty: str = "", branch_id: str = "") -> dict:
        key = None
        matched_by = None
        if specialty:
            wanted = specialty.strip().lower().replace(" ", "_")
            for k, spec in self.specialties.items():
                if wanted in (k, spec["label"].lower().replace(" ", "_")):
                    key, matched_by = k, "specialty"
        if key is None and symptoms:
            key = self.match_specialty(symptoms)
            matched_by = "symptoms" if key else None
        if key is None:
            key, matched_by = "general_medicine", "fallback"
        docs = [d for d in self.doctors.values() if d["specialty"] == key]
        if branch_id:
            in_branch = [d for d in docs if d["branch_id"] == branch_id]
            docs = in_branch or docs
        out = {
            "ok": True,
            "specialty": self.specialties[key]["label"],
            "matched_by": matched_by,
            "doctors": [self._public_doctor(d) for d in docs],
        }
        if matched_by == "fallback":
            out["note"] = (
                "No clear match. Ask one clarifying question about the symptoms, "
                "or offer General Medicine."
            )
        return out

    def check_availability(self, doctor_id: str, date: str, part_of_day: str = "", limit: int = 6) -> dict:
        doctor = self._doctor(doctor_id)
        if not doctor:
            return _err("unknown_doctor", f"No doctor with id '{doctor_id}'.")
        try:
            d = rules.parse_date(date)
        except RuleError as e:
            return _err(e.code, e.message)
        reason = rules.closed_reason(d, self.holidays, self.cfg)
        free = [] if reason else self._free_slots(doctor, d)
        if part_of_day in ("morning", "evening"):
            free = [s for s in free if (s < "14:00") == (part_of_day == "morning")]
        result = {
            "ok": True,
            "doctor": doctor["name"],
            "date": d.isoformat(),
            "free_slots": free[: max(1, int(limit))],
        }
        if reason:
            result["closed_reason"] = reason
        if not free:
            # Look ahead a week so the agent can offer the next real option.
            for i in range(1, 8):
                nd = d + timedelta(days=i)
                nfree = self._free_slots(doctor, nd)
                if nfree:
                    result["next_available"] = {"date": nd.isoformat(), "free_slots": nfree[:3]}
                    break
        return result

    def book_appointment(
        self, doctor_id: str, date: str, time: str, patient_name: str, phone: str, confirmed: bool = False
    ) -> dict:
        doctor = self._doctor(doctor_id)
        if not doctor:
            return _err("unknown_doctor", f"No doctor with id '{doctor_id}'.")
        if not (patient_name or "").strip():
            return _err("missing_name", "Ask for the patient's name.")
        if len(normalize_phone(phone)) != 10:
            return _err("bad_phone", "Ask for a 10-digit mobile number.")
        try:
            d, t = rules.parse_date(date), rules.parse_time(time)
            self._validate(doctor, d, t)
        except RuleError as e:
            return _err(e.code, e.message)
        slot = f"{t.hour:02d}:{t.minute:02d}"
        if slot in self._taken(doctor["id"], d.isoformat()):
            return _err("slot_taken", "That slot was just taken. Offer another free slot.")
        fee = doctor["fee_inr"]
        read_back = (
            f"{patient_name.strip()}, {doctor['name']} ({self.specialties[doctor['specialty']]['label']}), "
            f"{self.branches[doctor['branch_id']]['name']}, {d.isoformat()} at {slot}, "
            f"consultation fee Rs {fee}, phone ending {normalize_phone(phone)[-4:]}"
        )
        if not confirmed:
            return _err(
                "needs_confirmation",
                "Read this back to the caller and call again with confirmed=true only after a clear yes.",
                read_back=read_back,
            )
        with self._lock:
            try:
                cur = self.db.execute(
                    "INSERT INTO appointments (doctor_id, date, time, patient_name, phone, created_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (doctor["id"], d.isoformat(), slot, patient_name.strip(), normalize_phone(phone),
                     self.now().isoformat(timespec="seconds")),
                )
                self.db.commit()
            except sqlite3.IntegrityError:
                return _err("slot_taken", "That slot was just taken. Offer another free slot.")
        return {"ok": True, "appointment_id": f"APT-{cur.lastrowid}", "summary": read_back}

    def find_appointments(self, phone: str) -> dict:
        p = normalize_phone(phone)
        if len(p) != 10:
            return _err("bad_phone", "Ask for a 10-digit mobile number.")
        rows = self.db.execute(
            "SELECT * FROM appointments WHERE phone=? AND status='booked' AND date>=? ORDER BY date, time",
            (p, self.now().date().isoformat()),
        ).fetchall()
        return {"ok": True, "appointments": [self._appt_public(r) for r in rows]}

    def cancel_appointment(self, appointment_id: str, phone: str, confirmed: bool = False) -> dict:
        row, err = self._appt_row(appointment_id, phone)
        if err:
            return err
        if not confirmed:
            return _err(
                "needs_confirmation",
                "Read this back and call again with confirmed=true after a clear yes.",
                read_back=f"Cancel {self._appt_public(row)}",
            )
        with self._lock:
            self.db.execute("UPDATE appointments SET status='cancelled' WHERE id=?", (row["id"],))
            self.db.commit()
        return {"ok": True, "cancelled": f"APT-{row['id']}"}

    def reschedule_appointment(
        self, appointment_id: str, phone: str, new_date: str, new_time: str, confirmed: bool = False
    ) -> dict:
        row, err = self._appt_row(appointment_id, phone)
        if err:
            return err
        doctor = self.doctors[row["doctor_id"]]
        try:
            d, t = rules.parse_date(new_date), rules.parse_time(new_time)
            self._validate(doctor, d, t)
        except RuleError as e:
            return _err(e.code, e.message)
        slot = f"{t.hour:02d}:{t.minute:02d}"
        if slot in self._taken(doctor["id"], d.isoformat()):
            return _err("slot_taken", "That slot is taken. Offer another free slot.")
        if not confirmed:
            return _err(
                "needs_confirmation",
                "Read this back and call again with confirmed=true after a clear yes.",
                read_back=f"Move APT-{row['id']} with {doctor['name']} from {row['date']} {row['time']} "
                f"to {d.isoformat()} {slot}",
            )
        with self._lock:
            try:
                self.db.execute(
                    "UPDATE appointments SET date=?, time=? WHERE id=?", (d.isoformat(), slot, row["id"])
                )
                self.db.commit()
            except sqlite3.IntegrityError:
                self.db.rollback()
                return _err("slot_taken", "That slot is taken. Offer another free slot.")
        return {"ok": True, "appointment_id": f"APT-{row['id']}", "date": d.isoformat(), "time": slot}

    def get_fee_quote(self, doctor_id: str, visit_type: str = "new") -> dict:
        doctor = self._doctor(doctor_id)
        if not doctor:
            return _err("unknown_doctor", f"No doctor with id '{doctor_id}'.")
        followup = visit_type == "followup"
        return {
            "ok": True,
            "doctor": doctor["name"],
            "visit_type": "followup" if followup else "new",
            "fee_inr": doctor["followup_fee_inr"] if followup else doctor["fee_inr"],
            "note": "Fee is paid at the reception desk. Tests and medicines are extra.",
        }

    def handoff_to_reception(self, reason: str, summary: str = "") -> dict:
        ticket = {"ticket": f"H-{len(self.handoffs) + 1:03d}", "reason": reason, "summary": summary,
                  "at": self.now().isoformat(timespec="seconds")}
        self.handoffs.append(ticket)
        return {
            "ok": True,
            "ticket": ticket["ticket"],
            "message": f"Transferring to reception. If the line drops, call {self.reception_phone}.",
        }
