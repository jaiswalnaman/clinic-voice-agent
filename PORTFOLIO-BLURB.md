# Portfolio blurb

**Clinic Voice Agent (open-source demo).** A multilingual (English, Hindi, Telugu,
code-mixed) appointment agent for a fake clinic. It books, reschedules and cancels
appointments through 9 tool calls, so it only speaks verified data, and it is tested
without any API key.

- LLM tool-calling agent over a fake clinic (2 branches, 9 invented doctors) with a SQLite appointment book.
- Business rules in code: 30-minute slot grid, Sunday and holiday closures, same-day lead time, 30-day window, no double booking (also enforced by a unique DB index).
- Read-back before any booking, cancel or reschedule; the tool refuses to act without explicit confirmation.
- Symptoms to specialty in four styles of input (English, Hindi, Telugu script, romanised code-mix); child patients always go to Pediatrics.
- Human handoff for emergencies, billing and complaints, plus a safety limit on tool loops.
- Agent logic is separate from audio: text mode, an HTTP `/turn` API, and a pluggable STT/TTS layer (Sarvam, Google, Azure, Deepgram; Pipecat or LiveKit for real-time).
- 46 pytest tests, no key needed, including a scripted Hinglish conversation with a fake LLM.
- Eval set of 30 synthetic utterances; keyword baseline 15/17 on specialty routing (LLM run pending).

**Stack:** Python, FastAPI, OpenAI-compatible API (works with OpenAI, OpenRouter, Groq, Ollama), SQLite, pytest.

**Honest note:** synthetic data and synthetic eval set; a demo, not a production system.
It mirrors the design of a hospital voice agent I built at work, with no client data or code.
