"""The seam between audio and the agent.

The agent works on text. A voice provider only has to implement two small
interfaces: STT (audio -> text + language) and TTS (text + language -> audio).
VoiceSession glues one caller's turns together:

    audio in -> STT -> ClinicAgent.respond(text) -> TTS -> audio out

Swap providers (Sarvam, Deepgram, Google, Azure, local Whisper) by writing a
class with the same method. Real-time frameworks like Pipecat or LiveKit Agents
replace this loop with their own pipeline and call the agent the same way
(see README, "Plug in voice").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..agent import ClinicAgent


@dataclass
class Transcript:
    text: str
    language: str  # BCP-47 code such as "en-IN", "hi-IN", "te-IN"


class STT(Protocol):
    def transcribe(self, audio: bytes, language_hint: str | None = None) -> Transcript: ...


class TTS(Protocol):
    def synthesize(self, text: str, language: str) -> bytes: ...


class VoiceSession:
    """One phone call. Holds the agent (and so the conversation memory)."""

    def __init__(self, agent: ClinicAgent, stt: STT, tts: TTS, default_language: str = "en-IN"):
        self.agent, self.stt, self.tts = agent, stt, tts
        self.language = default_language

    def handle_audio(self, audio: bytes) -> tuple[str, bytes]:
        heard = self.stt.transcribe(audio, language_hint=self.language)
        if not heard.text.strip():
            reply = "Sorry, I could not hear you. Could you say that again?"
            return reply, self.tts.synthesize(reply, self.language)
        # Answer in the language the caller just used (code-mixed speech is
        # usually tagged with its main language by the STT provider).
        self.language = heard.language or self.language
        result = self.agent.respond(heard.text)
        return result.reply, self.tts.synthesize(result.reply, self.language)
