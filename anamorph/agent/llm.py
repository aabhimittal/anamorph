"""LLM driver for the agent ablation: Claude proposes knob dicts, the engine scores them.

Same contract as search.random_search: objective(Knobs) -> float (lower is better), a knob
space, a wall-clock budget. Every proposal goes through load_knobs (the schema boundary); an
inadmissible one scores inf and the model is told why. The loop stops at the wall-clock budget,
the token budget, or a refusal. Spend is accounted from response.usage.

shortcut: knobs only, no EVOLVE-BLOCK code edits (boundary.check_evolve_edit is ready for them);
the full history is resent each round, fine for tens of trials, compact past a few hundred.
"""
from __future__ import annotations

import json
import math
import time

import jsonschema

from anamorph.agent.boundary import SCHEMA, load_knobs

MODEL = "claude-opus-5-5"
PRICE_PER_MTOK = (4.0, 20.0)   # input, output USD for MODEL; cache reads/writes are not separated here


def _proposal_schema(space: dict) -> dict:
    props = {}
    for k in space:
        spec = SCHEMA["properties"][k]
        props[k] = {"enum": spec["enum"]} if "enum" in spec else {"type": spec.get("type", "number")}
    return {"type": "object", "additionalProperties": False, "required": ["reason", "knobs"],
            "properties": {"reason": {"type": "string"},
                           "knobs": {"type": "object", "additionalProperties": False,
                                     "required": list(space), "properties": props}}}


def _prompt(task: str, space: dict, trials: list) -> str:
    bounds = {k: (SCHEMA["properties"][k].get("enum") or list(v)) for k, v in space.items()}
    hist = "\n".join(f"{i}: score={s:.4g} knobs={json.dumps(d)}" + (f" ({note})" if note else "")
                     for i, (s, d, note) in enumerate(trials)) or "(none yet)"
    return (f"{task}\n\nYou tune these knobs (ranges or allowed values): {json.dumps(bounds)}\n"
            f"Lower score is better; inf means the run failed its check or the knobs were rejected.\n"
            f"Trials so far:\n{hist}\n\nPropose the next knob setting to try, with a one-sentence reason.")


def llm_search(objective, space: dict, budget_s: float, task: str, fixed: dict | None = None,
               client=None, model: str = MODEL, max_tokens_total: int = 200_000, effort: str = "medium"):
    """Returns (best, trials, spend). trials: (score, knobs, note). spend: tokens and USD."""
    if client is None:
        import anthropic   # optional dependency: pip install anthropic
        client = anthropic.Anthropic()
    schema = _proposal_schema(space)
    best, trials, t0 = (math.inf, None), [], time.time()
    spend = {"input_tokens": 0, "output_tokens": 0, "usd": 0.0, "calls": 0, "stop": "budget_s"}
    while time.time() - t0 < budget_s:
        if spend["input_tokens"] + spend["output_tokens"] >= max_tokens_total:
            spend["stop"] = "token_budget"
            break
        r = client.beta.messages.create(
            model=model, max_tokens=4096, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": _prompt(task, space, trials)}])
        spend["calls"] += 1
        spend["input_tokens"] += r.usage.input_tokens
        spend["output_tokens"] += r.usage.output_tokens
        spend["usd"] = (spend["input_tokens"] * PRICE_PER_MTOK[0] + spend["output_tokens"] * PRICE_PER_MTOK[1]) / 1e6
        if r.stop_reason in ("refusal", "max_tokens"):
            spend["stop"] = r.stop_reason
            break
        d = json.loads(next(b.text for b in r.content if b.type == "text"))["knobs"] | (fixed or {})
        try:
            knobs = load_knobs(d)
        except jsonschema.ValidationError as e:
            trials.append((math.inf, d, f"rejected: {e.message}"))
            continue
        score = objective(knobs)
        trials.append((score, d, ""))
        best = min(best, (score, d), key=lambda x: x[0])
    return best, trials, spend
