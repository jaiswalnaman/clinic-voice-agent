"""The conversation agent. It knows nothing about audio: it takes text in and gives
text out, so the same agent serves the CLI, the HTTP API and any voice pipeline."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .clinic import Clinic
from .llm import LLM
from .tools import TOOL_SCHEMAS, run_tool

SYSTEM_PROMPT = """You are the phone receptionist for {clinic} (a demo clinic).
Today is {today} ({weekday}), time now {now}. Timezone Asia/Kolkata.

You help callers book, reschedule or cancel OPD appointments, find the right doctor,
and tell them fees and branch details.

Language:
- Reply in the caller's language and style: English, Hindi, Telugu, or a mix
  (Hinglish, Tenglish). Keep each reply short: one or two sentences, it will be spoken.
- Say times like "10:30 in the morning", not "10:30:00".

Hard rules:
- Only state doctors, slots, fees and appointment details that a tool returned.
  Never guess or invent them.
- Map symptoms to a doctor with suggest_doctor. If it says matched_by=fallback,
  ask one short clarifying question first.
- Before book/cancel/reschedule, call the tool with confirmed=false, read the
  read_back text to the caller, and call again with confirmed=true only after a clear yes.
- Collect patient name and a 10-digit mobile number before booking.
- If a tool returns an error, explain it simply and offer the next real option.
- Emergencies (severe chest pain, breathing trouble, unconscious, heavy bleeding):
  tell them to go to the nearest emergency room or call 108 now, then handoff_to_reception.
- No medical advice or diagnosis. For anything you cannot do, use handoff_to_reception.
"""

MAX_TOOL_ROUNDS = 6


@dataclass
class TurnResult:
    reply: str
    tool_calls: list[dict] = field(default_factory=list)  # [{"name","arguments","result"}]


class ClinicAgent:
    def __init__(self, clinic: Clinic, llm: LLM):
        self.clinic = clinic
        self.llm = llm
        now = clinic.now()
        self.messages: list[dict] = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT.format(
                    clinic=clinic.name,
                    today=now.date().isoformat(),
                    weekday=now.strftime("%A"),
                    now=now.strftime("%H:%M"),
                ),
            }
        ]

    def respond(self, user_text: str) -> TurnResult:
        self.messages.append({"role": "user", "content": user_text})
        calls: list[dict] = []
        for _ in range(MAX_TOOL_ROUNDS):
            msg = self.llm.complete(self.messages, TOOL_SCHEMAS)
            self.messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return TurnResult(reply=(msg.get("content") or "").strip(), tool_calls=calls)
            for tc in tool_calls:
                name = tc["function"]["name"]
                args = tc["function"].get("arguments") or "{}"
                result = run_tool(self.clinic, name, args)
                calls.append({"name": name, "arguments": args, "result": result})
                self.messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result, ensure_ascii=False)}
                )
        # The model kept calling tools. Fail safe: hand the caller to a human.
        result = self.clinic.handoff_to_reception("agent_loop_limit", user_text)
        calls.append({"name": "handoff_to_reception", "arguments": "{}", "result": result})
        reply = "Sorry, let me connect you to our reception team. " + result["message"]
        self.messages.append({"role": "assistant", "content": reply})
        return TurnResult(reply=reply, tool_calls=calls)
