# Demo video script (60-90 seconds)

Goal: show one agent handling English, Hindi, Telugu and mixed speech, using real tool
calls, with a read-back before booking and a human handoff.

## Setup before recording

1. Put an LLM key in `.env` (see `.env.example`). Use a model with good tool calling.
2. Terminal font large (18-20 pt), dark theme, window full screen.
3. Run `python -m clinic_agent chat --debug` so viewers see the tool calls under each reply.
4. Do one full practice run, then restart (bookings reset on restart).
5. Pick dates that work: a weekday this week for booking, and the coming Sunday for the
   "closed" moment. Dr. Vikram Sethi (Cardiology) works Mon/Wed/Fri mornings.
6. If you add voice later, record the same lines spoken; the script does not change.

Use a fake phone number such as 98480 12345. Never show a real one.

## Shots

| Time | On screen | What to type or say |
|---|---|---|
| 0-8 s | README title + the "fake clinic" line | Voice-over: "This is a multilingual clinic receptionist agent. The clinic is fake; the engineering is real." |
| 8-30 s | Chat, Hinglish booking | `Mujhe seene mein dard hai, Wednesday ko doctor chahiye` -> agent suggests Cardiology and lists free slots. Then: `10:30 theek hai. Naam Ravi Kumar, number 98480 12345` -> agent reads back doctor, date, time, fee. Then: `haan sahi hai` -> appointment id. |
| 30-45 s | Chat, Telugu | `ఆదివారం చెవి డాక్టర్ దగ్గర అపాయింట్మెంట్ కావాలి` ("I need an ear doctor appointment on Sunday") -> agent says the OPD is closed on Sunday and offers Monday's real slots. |
| 45-58 s | Chat, English | `Actually move my Wednesday appointment to Friday morning, phone 98480 12345` -> agent looks it up, reads back the change, you say `yes`. |
| 58-68 s | Chat, Hindi | `मुझे किसी इंसान से बात करनी है, बिल के बारे में` ("I want to talk to a person about the bill") -> handoff to reception with a ticket. |
| 68-80 s | Second terminal | `python -m pytest -q` -> "46 passed". Voice-over: "Every business rule is tested without an API key: 30-minute slots, Sunday closed, same-day lead time, no double booking." |
| 80-90 s | README architecture diagram | Voice-over: "Agent logic is separate from voice, so any STT and TTS can plug in. Code on GitHub." |

## Lines to say (voice-over)

- English: "Every doctor, slot and fee comes from a tool call. The model never makes them up."
- Hindi (optional): "Yeh agent Hindi, Telugu aur English teeno mein baat karta hai."
- Telugu (optional): "ఈ ఏజెంట్ తెలుగు, హిందీ, ఇంగ్లీష్ లో మాట్లాడుతుంది."

## If something goes wrong on camera

- The model answers in the wrong language: keep the take only if the tools were right; or
  re-record. A stronger model fixes most of this.
- The model skips the read-back: the tool still refuses to book without `confirmed=true`,
  which is itself worth showing.
