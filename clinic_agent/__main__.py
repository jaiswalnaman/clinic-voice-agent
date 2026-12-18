"""Command line.

    python -m clinic_agent chat            # talk to the agent in the terminal (text mode)
    python -m clinic_agent chat --debug    # also print every tool call and result
    python -m clinic_agent serve           # HTTP API on 127.0.0.1:3311
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def load_dotenv(path: Path = Path(".env")) -> None:
    """Tiny .env reader so we need no extra dependency. Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def chat(debug: bool) -> None:
    from .agent import ClinicAgent
    from .clinic import Clinic
    from .llm import OpenAICompatibleLLM

    try:
        llm = OpenAICompatibleLLM()
    except RuntimeError as e:
        sys.exit(str(e))
    clinic = Clinic()
    agent = ClinicAgent(clinic, llm)
    print(f"{clinic.name} - text mode. Type in English, Hindi, Telugu or a mix. 'quit' to exit.\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"quit", "exit", "bye"}:
            break
        if not text:
            continue
        result = agent.respond(text)
        if debug:
            for c in result.tool_calls:
                print(f"  [tool] {c['name']}({c['arguments']})")
                print(f"         -> {json.dumps(c['result'], ensure_ascii=False)[:300]}")
        print(f"agent> {result.reply}\n")


def serve(host: str, port: int) -> None:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(), host=host, port=port)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Hindi/Telugu text on Windows consoles
    load_dotenv()
    p = argparse.ArgumentParser(prog="clinic_agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chat", help="talk to the agent in text mode")
    c.add_argument("--debug", action="store_true", help="print tool calls")
    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=3311)
    args = p.parse_args(argv)
    if args.cmd == "chat":
        chat(args.debug)
    else:
        serve(args.host, args.port)


if __name__ == "__main__":
    main()
