# Clinic Voice Agent (demo)

A phone receptionist for a clinic that speaks **English, Hindi, Telugu and mixed
speech** (Hinglish, Tenglish). It books, reschedules and cancels OPD appointments,
maps symptoms to the right doctor, quotes fees, and hands the call to a human when
it should.

The clinic is **fake**: "Demo Multi-Specialty Clinic", 2 branches, 9 invented
doctors, invented fees. No real patient, clinic or hospital data is in this repo.
It is a public version of the kind of hospital voice agent I build at work.

Author: Naman Jaiswal. Licence: MIT.

## What it does

- **Books, reschedules, cancels, looks up** appointments.
- **Symptoms to doctor**: "seene mein dard", "ఛాతి నొప్పి" and "chest pain" all route to Cardiology.
  A child patient always goes to Pediatrics. Unclear symptoms get one clarifying question.
- **Only speaks verified data.** Doctors, slots, fees and bookings come from tool calls, never from the model's memory.
- **Read-back before any change.** Book, cancel and reschedule tools refuse to act until
  they are called once with `confirmed=false` (which returns the read-back text) and then with
  `confirmed=true` after the caller says yes.
- **Human handoff** for emergencies, billing, reports, complaints, or when the agent gets stuck.
- **Text mode** for testing with no audio keys, an **HTTP API**, and a **pluggable voice layer**.

## Architecture

```mermaid
flowchart LR
    caller([Caller]) -->|audio| STT[Speech-to-text<br/>Sarvam / Deepgram / Google / Whisper]
    STT -->|text + language| AG
    typed([Text mode / HTTP /turn]) -->|text| AG
    subgraph core [Core - no audio code]
        AG[ClinicAgent<br/>LLM tool-calling loop] -->|tool calls| T[9 tools]
        T --> R[Business rules<br/>30-min grid, Sunday/holiday closed,<br/>same-day lead time, booking window]
        T --> DB[(SQLite<br/>appointments<br/>unique slot index)]
        T --> SEED[[Fake clinic seed JSON<br/>branches, doctors, fees, holidays]]
    end
    AG <-->|OpenAI-compatible API| LLM[LLM<br/>OpenAI / OpenRouter / Groq / Ollama]
    AG -->|reply text| TTS[Text-to-speech<br/>Sarvam / Google / Azure]
    TTS -->|audio| caller
```

| File | Job |
|---|---|
| `clinic_agent/data/clinic_seed.json` | Fake clinic: branches, doctors, sessions, fees, holidays, symptom keywords |
| `clinic_agent/rules.py` | Pure business-rule functions |
| `clinic_agent/clinic.py` | SQLite appointment book + the tool functions |
| `clinic_agent/tools.py` | Tool JSON schemas + safe dispatcher |
| `clinic_agent/agent.py` | System prompt + tool-calling loop (text in, text out) |
| `clinic_agent/llm.py` | OpenAI-compatible client, and a scripted fake LLM for tests |
| `clinic_agent/api.py` | FastAPI: `GET /health`, `POST /turn` |
| `clinic_agent/voice/adapter.py` | STT/TTS interfaces + `VoiceSession` |
| `evals/` | 30 synthetic routing test utterances + eval script |

### The 9 tools

`list_branches`, `suggest_doctor`, `check_availability`, `book_appointment`,
`find_appointments`, `cancel_appointment`, `reschedule_appointment`, `get_fee_quote`,
`handoff_to_reception`.

## Business rules

| Rule | Value (in `clinic_seed.json`) |
|---|---|
| Slot grid | 30 minutes (10:00, 10:30, ...). A slot must end inside the doctor's session. |
| Closed days | Sundays and the clinic holiday list. The agent offers the next open day. |
| Same-day lead time | Same-day bookings need at least 120 minutes notice |
| Booking window | Up to 30 days ahead, never in the past |
| Doctor schedule | Each doctor has working weekdays and sessions (for example 10:00-13:00) |
| No double booking | Checked in code, and enforced again by a unique SQLite index on live bookings |
| Cancel / reschedule | Needs the appointment id and the same phone number used to book |

## Run it

Needs Python 3.10+. Four runtime packages (FastAPI, Uvicorn, OpenAI client, Pydantic), no GPU.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

### Tests (no API key needed)

```bash
python -m pytest -q
```

Real output on my laptop (Windows 11, Python 3.13):

```
..............................................                           [100%]
46 passed in 2.11s
```

What they cover: every business rule, every tool (book, double booking, cancel frees the slot,
reschedule rules, wrong phone, bad arguments), symptom routing in four scripts/styles,
a full Hinglish booking conversation with a scripted fake LLM, the Sunday fallback in Telugu,
the tool-loop safety limit, the HTTP API, and the voice seam with fake STT/TTS.

### Text mode (needs an LLM key)

```bash
copy .env.example .env          # then put your key, base URL and model in .env
python -m clinic_agent chat --debug
```

`--debug` prints each tool call and its result, which is useful for the demo video.
Any OpenAI-compatible endpoint with tool calling works: OpenAI, OpenRouter, Groq, a local
Ollama server (`LLM_BASE_URL=http://localhost:11434/v1`), and others. Small local models
handle tool calls less reliably than hosted ones.

### HTTP API

```bash
python -m clinic_agent serve --port 3311
```

```bash
curl -X POST http://127.0.0.1:3311/turn -H "Content-Type: application/json" \
     -d "{\"text\": \"Mujhe seene mein dard hai, kal ka appointment chahiye\"}"
# -> {"session_id": "...", "reply": "...", "tools_used": ["suggest_doctor", "check_availability"]}
```

Send the returned `session_id` with the next turn to continue the same call.
Without a key, `/turn` answers 503 with a clear message.

## Plug in voice

The agent never touches audio. There are three ways to add speech, from simplest to fastest.

**1. Turn-based (built in).** Implement two methods and use `VoiceSession`:

```python
from clinic_agent import Clinic, ClinicAgent
from clinic_agent.llm import OpenAICompatibleLLM
from clinic_agent.voice import VoiceSession, Transcript

class MySTT:
    def transcribe(self, audio: bytes, language_hint=None) -> Transcript: ...  # call your STT API

class MyTTS:
    def synthesize(self, text: str, language: str) -> bytes: ...               # call your TTS API

session = VoiceSession(ClinicAgent(Clinic(), OpenAICompatibleLLM()), MySTT(), MyTTS())
reply_text, reply_audio = session.handle_audio(recorded_wav_bytes)
```

The session replies in the language the STT detected (`hi-IN`, `te-IN`, `en-IN`).

**2. Telephony webhook.** A phone provider or any voice stack does STT, POSTs the transcript
to `/turn`, and speaks `reply` with its TTS.

**3. Real-time pipeline (Pipecat or LiveKit Agents)** for streaming, barge-in and low latency.
Keep `clinic.py`, `rules.py` and `tools.py` as they are and register the tools with the
framework's LLM:

- *Pipecat*: build a pipeline `transport.input() -> STT service -> context aggregator ->
  LLM service -> TTS service -> transport.output()`. Pass `TOOL_SCHEMAS` as the tools in the
  LLM context, use `SYSTEM_PROMPT` as the system message, and register one handler per tool
  name that calls `run_tool(clinic, name, arguments)` and returns the dict.
- *LiveKit Agents*: create an agent session with STT, LLM and TTS plugins, and expose each
  clinic method as a function tool that calls the same `Clinic` method.

These are outlines: check the framework's current docs for exact class names, as both
projects change quickly. Neither framework is a dependency of this repo.

**STT/TTS options for Indian languages** (check each provider's current language list and pricing):

| Provider | Speech-to-text | Text-to-speech | Notes |
|---|---|---|---|
| Sarvam AI | Yes (Hindi, Telugu, code-mixed) | Yes | Built for Indian languages |
| Google Cloud | Yes (`hi-IN`, `te-IN`) | Yes | Wide language coverage |
| Azure Speech | Yes (`hi-IN`, `te-IN`) | Yes | Neural Indian voices |
| Deepgram | Yes (Hindi; check Telugu) | Limited | Fast streaming STT |
| Whisper (local) | Yes (`hi`, `te`) | No | Free, slow on CPU |

## Routing eval

`evals/utterances.jsonl` has 30 **synthetic** utterances I wrote for this demo
(8 English, 8 Hindi, 7 Telugu, 7 Hinglish/Tenglish), each labelled with the intent
(`book`, `reschedule`, `cancel`, `lookup`, `fee`, `branch_info`, `handoff`) and specialty.

```bash
python evals/run_eval.py --baseline   # no key: keyword matcher, specialty only
python evals/run_eval.py              # needs LLM_API_KEY: LLM intent + specialty, latency, tokens
```

| Run | Result |
|---|---|
| Keyword baseline (no LLM), specialty | **15/17 = 88.2%** (English 4/4, Hindi 5/5, Telugu 4/4, Hinglish 1/2, Tenglish 1/2) |
| LLM routing, intent + specialty | **Not run yet** |

Be careful with the baseline number: I wrote both the keyword list and the test sentences,
so it is optimistic. Its two misses are both code-mixed ("back mein pain" and
"gontu noppi", romanised Telugu for sore throat), which is exactly where an LLM should help.
The LLM run makes 30 calls; check your provider's pricing first.

## Limits (honest list)

- Synthetic data and a synthetic eval set. Not tested with real callers.
- One process, in-memory SQLite by default; restarting clears bookings.
- No auth on the HTTP API: it is a local demo, not a production service.
- No medical advice by design; emergencies are sent to 108 and a human.
