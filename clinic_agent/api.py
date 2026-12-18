"""HTTP API. One endpoint takes a text turn and returns the agent's text reply.

Any voice stack (Pipecat, LiveKit Agents, a telephony webhook) can do
speech-to-text, POST the transcript here, and speak the reply with text-to-speech.
"""
from __future__ import annotations

import uuid
from typing import Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import ClinicAgent
from .clinic import Clinic
from .llm import LLM, OpenAICompatibleLLM


class TurnIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


class TurnOut(BaseModel):
    session_id: str
    reply: str
    tools_used: list[str]


def create_app(clinic: Clinic | None = None, llm_factory: Callable[[], LLM] | None = None) -> FastAPI:
    clinic = clinic or Clinic()
    llm_factory = llm_factory or OpenAICompatibleLLM
    sessions: dict[str, ClinicAgent] = {}
    app = FastAPI(title="Demo clinic voice agent", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "clinic": clinic.name}

    @app.post("/turn", response_model=TurnOut)
    def turn(body: TurnIn) -> TurnOut:
        sid = body.session_id or uuid.uuid4().hex[:12]
        try:
            agent = sessions.get(sid)
            if agent is None:
                if len(sessions) > 500:  # demo server: keep memory bounded
                    sessions.pop(next(iter(sessions)))
                agent = sessions[sid] = ClinicAgent(clinic, llm_factory())
            result = agent.respond(body.text)
        except RuntimeError as e:  # missing key and similar setup errors
            raise HTTPException(status_code=503, detail=str(e))
        return TurnOut(session_id=sid, reply=result.reply, tools_used=[c["name"] for c in result.tool_calls])

    return app
