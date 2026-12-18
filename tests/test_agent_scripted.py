"""Scripted conversations with a fake LLM. They check the agent loop, tool wiring,
the HTTP API and the voice seam, with no API key and no network."""
import json

from fastapi.testclient import TestClient

from clinic_agent.agent import MAX_TOOL_ROUNDS, ClinicAgent
from clinic_agent.api import create_app
from clinic_agent.llm import ScriptedLLM, say, tool_call
from clinic_agent.voice import Transcript, VoiceSession

from .conftest import PHONE

BOOK_ARGS = {"doctor_id": "D02", "date": "2027-01-06", "time": "10:30",
             "patient_name": "Ravi Kumar", "phone": PHONE}


def test_hinglish_booking_conversation(clinic):
    llm = ScriptedLLM([
        # turn 1: symptoms -> doctor -> slots -> offer
        tool_call("suggest_doctor", json.dumps({"symptoms": "seene mein dard"})),
        tool_call("check_availability", json.dumps({"doctor_id": "D02", "date": "2027-01-06"})),
        say("Dr. Vikram Sethi, Cardiology, Wednesday ko 10:00 ya 10:30 free hai. Kaunsa time?"),
        # turn 2: caller gives slot, name, phone -> read-back
        tool_call("book_appointment", json.dumps({**BOOK_ARGS, "confirmed": False})),
        say("Confirm karein: Ravi Kumar, Dr. Vikram Sethi, 6 Jan 10:30, fee Rs 900. Sahi hai?"),
        # turn 3: caller says yes -> book
        tool_call("book_appointment", json.dumps({**BOOK_ARGS, "confirmed": True})),
        say("Ho gaya! Aapka appointment ID APT-1001 hai."),
    ])
    agent = ClinicAgent(clinic, llm)

    t1 = agent.respond("Mujhe seene mein dard hai, Wednesday ko doctor chahiye")
    assert [c["name"] for c in t1.tool_calls] == ["suggest_doctor", "check_availability"]
    assert t1.tool_calls[0]["result"]["specialty"] == "Cardiology"
    assert "10:30" in t1.tool_calls[1]["result"]["free_slots"]

    t2 = agent.respond("10:30 theek hai. Naam Ravi Kumar, number 98480 12345")
    assert t2.tool_calls[0]["result"]["error"] == "needs_confirmation"
    assert clinic.find_appointments(PHONE)["appointments"] == []  # not booked before the yes

    t3 = agent.respond("haan sahi hai")
    assert t3.tool_calls[0]["result"]["appointment_id"] == "APT-1001"
    assert "APT-1001" in t3.reply
    assert clinic.find_appointments(PHONE)["appointments"][0]["time"] == "10:30"

    # The model saw the tool results as tool messages and the date in the system prompt.
    last_seen = llm.seen[-1]
    assert "2027-01-04" in last_seen[0]["content"]
    assert any(m["role"] == "tool" and "APT-1001" in m["content"] for m in agent.messages)


def test_sunday_request_gets_real_alternative(clinic):
    llm = ScriptedLLM([
        tool_call("check_availability", json.dumps({"doctor_id": "D06", "date": "2027-01-10"})),
        say("ఆదివారం OPD మూసి ఉంటుంది. సోమవారం 9:00 కి ఖాళీ ఉంది."),
    ])
    turn = ClinicAgent(clinic, llm).respond("ఆదివారం ENT డాక్టర్ దగ్గర అపాయింట్మెంట్ కావాలి")
    result = turn.tool_calls[0]["result"]
    assert "Sunday" in result["closed_reason"]
    assert result["next_available"]["date"] == "2027-01-11"


def test_bad_tool_arguments_do_not_crash(clinic):
    llm = ScriptedLLM([tool_call("get_fee_quote", "{oops"), say("Sorry, which doctor?")])
    turn = ClinicAgent(clinic, llm).respond("fees kitni hai?")
    assert turn.tool_calls[0]["result"]["error"] == "bad_arguments"
    assert turn.reply == "Sorry, which doctor?"


def test_tool_loop_limit_hands_off_to_human(clinic):
    llm = ScriptedLLM([tool_call("list_branches", "{}", f"c{i}") for i in range(MAX_TOOL_ROUNDS)])
    turn = ClinicAgent(clinic, llm).respond("hello")
    assert turn.tool_calls[-1]["name"] == "handoff_to_reception"
    assert "reception" in turn.reply and clinic.handoffs[0]["reason"] == "agent_loop_limit"


def test_http_turn_endpoint_keeps_session(clinic):
    replies = [
        tool_call("get_fee_quote", json.dumps({"doctor_id": "D08"})),
        say("Dr. Arjun Mehta's fee is Rs 1000."),
        say("You're welcome."),
    ]
    llm = ScriptedLLM(replies)
    client = TestClient(create_app(clinic=clinic, llm_factory=lambda: llm))
    assert client.get("/health").json()["ok"]
    r1 = client.post("/turn", json={"text": "Neurologist fee?"}).json()
    assert r1["tools_used"] == ["get_fee_quote"] and "1000" in r1["reply"]
    r2 = client.post("/turn", json={"text": "thanks", "session_id": r1["session_id"]}).json()
    assert r2["session_id"] == r1["session_id"] and r2["reply"] == "You're welcome."
    assert client.post("/turn", json={"text": ""}).status_code == 422


def test_http_without_llm_key_returns_503(clinic):
    def no_key():
        raise RuntimeError("LLM_API_KEY is not set.")

    client = TestClient(create_app(clinic=clinic, llm_factory=no_key))
    r = client.post("/turn", json={"text": "hello"})
    assert r.status_code == 503 and "LLM_API_KEY" in r.json()["detail"]


class FakeSTT:
    def __init__(self, transcripts):
        self.transcripts = list(transcripts)

    def transcribe(self, audio, language_hint=None):
        return self.transcripts.pop(0)


class FakeTTS:
    def __init__(self):
        self.spoken = []

    def synthesize(self, text, language):
        self.spoken.append((language, text))
        return text.encode("utf-8")


def test_voice_session_uses_caller_language(clinic):
    llm = ScriptedLLM([say("నమస్కారం! ఎలా సహాయం చేయగలను?")])
    tts = FakeTTS()
    session = VoiceSession(ClinicAgent(clinic, llm), FakeSTT([Transcript("హలో", "te-IN"), Transcript("", "")]), tts)
    reply, audio = session.handle_audio(b"\x00fake-audio")
    assert audio == reply.encode("utf-8") and tts.spoken[0][0] == "te-IN"
    reply2, _ = session.handle_audio(b"\x00silence")
    assert "could not hear" in reply2 and tts.spoken[1][0] == "te-IN"
