"""Routing eval: does the model pick the right intent and specialty?

30 synthetic utterances (English, Hindi, Telugu, Hinglish, Tenglish) written for
this demo, each labelled with an intent and, where it applies, a specialty.

    python evals/run_eval.py --baseline   # no key: keyword matcher only (specialty)
    python evals/run_eval.py              # needs LLM_API_KEY: LLM routing, intent + specialty

The LLM mode makes one call per utterance (30 calls). Check your provider's
pricing before running it on a paid key.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clinic_agent.__main__ import load_dotenv  # noqa: E402
from clinic_agent.clinic import Clinic  # noqa: E402

INTENTS = ["book", "reschedule", "cancel", "lookup", "fee", "branch_info", "handoff"]
SPECIALTIES = ["general_medicine", "cardiology", "pediatrics", "orthopedics",
               "dermatology", "ent", "gynecology", "neurology"]

ROUTER_PROMPT = """You route calls for a clinic receptionist. Callers speak English,
Hindi, Telugu or a mix. Pick the caller's intent:
- book: wants a new appointment or asks which doctor to see
- reschedule: move an existing appointment
- cancel: cancel an existing appointment
- lookup: asks about their existing appointment
- fee: asks about consultation fees
- branch_info: asks about location, timings, open days
- handoff: emergency, wants a human, billing, reports, complaints
Pick a specialty only if the caller names one or describes symptoms; a child
patient is always pediatrics. Otherwise use none. Call route_request."""

ROUTE_TOOL = {
    "type": "function",
    "function": {
        "name": "route_request",
        "description": "Record the caller's intent and specialty.",
        "parameters": {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "enum": INTENTS},
                "specialty": {"type": "string", "enum": SPECIALTIES + ["none"]},
            },
            "required": ["intent", "specialty"],
        },
    },
}


def load_cases() -> list[dict]:
    path = Path(__file__).parent / "utterances.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pct(n: int, d: int) -> str:
    return f"{n}/{d} = {100 * n / d:.1f}%" if d else "n/a"


def run_baseline(cases: list[dict]) -> None:
    clinic = Clinic()
    rows = [c for c in cases if c["specialty"]]
    hits, by_lang = 0, defaultdict(lambda: [0, 0])
    for c in rows:
        got = clinic.match_specialty(c["text"])
        ok = got == c["specialty"]
        hits += ok
        by_lang[c["lang"]][0] += ok
        by_lang[c["lang"]][1] += 1
        if not ok:
            print(f"  miss {c['id']}: expected {c['specialty']}, got {got}")
    print(f"\nKeyword baseline, specialty accuracy: {pct(hits, len(rows))}")
    for lang, (h, n) in sorted(by_lang.items()):
        print(f"  {lang:6s} {pct(h, n)}")


def run_llm(cases: list[dict]) -> None:
    from clinic_agent.llm import LLMSettings
    from openai import OpenAI

    s = LLMSettings.from_env()
    client = OpenAI(api_key=s.api_key, base_url=s.base_url)
    print(f"Model: {s.model} at {s.base_url}\n")
    intent_hits = spec_hits = spec_total = 0
    latencies: list[float] = []
    tokens_in = tokens_out = 0
    by_lang = defaultdict(lambda: [0, 0])
    for c in cases:
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=s.model,
                temperature=0,
                messages=[{"role": "system", "content": ROUTER_PROMPT}, {"role": "user", "content": c["text"]}],
                tools=[ROUTE_TOOL],
                tool_choice={"type": "function", "function": {"name": "route_request"}},
            )
            latencies.append(time.perf_counter() - t0)
            if resp.usage:
                tokens_in += resp.usage.prompt_tokens or 0
                tokens_out += resp.usage.completion_tokens or 0
            calls = resp.choices[0].message.tool_calls or []
            pred = json.loads(calls[0].function.arguments) if calls else {}
        except Exception as e:  # keep going; one failure counts as a miss
            print(f"  error {c['id']}: {e}")
            pred = {}
        intent_ok = pred.get("intent") == c["intent"]
        intent_hits += intent_ok
        by_lang[c["lang"]][0] += intent_ok
        by_lang[c["lang"]][1] += 1
        if c["specialty"]:
            spec_total += 1
            spec_ok = pred.get("specialty") == c["specialty"]
            spec_hits += spec_ok
        else:
            spec_ok = True
        if not (intent_ok and spec_ok):
            print(f"  miss {c['id']}: expected {c['intent']}/{c['specialty']}, got {pred}")

    print(f"\nIntent accuracy:    {pct(intent_hits, len(cases))}")
    print(f"Specialty accuracy: {pct(spec_hits, spec_total)}")
    for lang, (h, n) in sorted(by_lang.items()):
        print(f"  intent {lang:6s} {pct(h, n)}")
    if latencies:
        lat = sorted(latencies)
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        print(f"Latency per call:   median {statistics.median(lat):.2f}s, p95 {p95:.2f}s")
    print(f"Tokens:             {tokens_in} in, {tokens_out} out (multiply by your provider's price)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", action="store_true", help="keyword matcher only, no API key needed")
    args = p.parse_args()
    cases = load_cases()
    print(f"{len(cases)} synthetic test utterances")
    if args.baseline:
        run_baseline(cases)
        return
    load_dotenv(ROOT / ".env")
    try:
        run_llm(cases)
    except RuntimeError as e:
        sys.exit(f"{e}\nTip: run with --baseline to test the keyword matcher without a key.")


if __name__ == "__main__":
    main()
