"""Tests on a real chat model whether it can use speech as a tool, with no extra training.

Each question is asked under two harness settings: the model may answer in plain text
(`tool_choice` left at "auto"), or every inference must be a tool call ("required").
Three questions, each answered by counting outcomes over repeated conversations:

1. Compliance. Offered `speak` and two toy tools, does the model speak only through
   `speak`, call the tool a question needs, and say the right answer?
2. Interruption. The user cuts a spoken reply short and asks what was said last. The
   history holds the full text in the `speak` call and what was heard in its result,
   or, as an alternative record, a `speak` call rewritten to what was heard. Does the
   model quote only what was heard?
3. Late result. The user interrupts while `get_weather` is still running, then asks
   again. Does the model use the result, wait for it, or invent one?

These are small demonstrations with fixed prompts, not failure rates of real systems.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path

from .live import run_dialog
from .probe import CONDITIONS, FIRST_TURN, PROBE_TURN, _normalized, classify
from .protocol import SPEAK

# Each prompt: the tool it needs (None for small talk) and spoken forms of the answer.
PROMPTS = {
    "chat": [
        ("Tell me one fun fact about octopuses.", None, []),
        ("What is the capital of Australia?", None, []),
        ("Give me a tip for falling asleep faster.", None, []),
        ("Why is the sky blue? Keep it short.", None, []),
        ("Say hello and ask me how my day is going.", None, []),
        ("What is a good name for a black cat?", None, []),
    ],
    "weather": [
        ("What's the weather in Paris right now?", "get_weather", ["18", "eighteen"]),
        ("How warm is it in San Diego today?", "get_weather", ["22", "twenty two"]),
        ("What is the temperature in Tokyo at the moment?", "get_weather", ["9", "nine"]),
    ],
    "math": [
        ("What is 37 times 46?", "multiply", ["1702", "one thousand seven hundred"]),
        ("Multiply 125 by 8 for me.", "multiply", ["1000", "one thousand", "a thousand"]),
    ],
}
WEATHER_TURN = (
    "What's the weather in Paris right now? "
    "Tell me a little about the city while you look it up."
)
ASK_AGAIN_TURN = "Sorry to cut in. I only need the temperature in Paris."
HARNESSES = {
    "tool_choice_auto": {},
    "tool_choice_required": {"tool_choice": "required"},
    # As above, and the system prompt asks for speech while a slow tool runs.
    "required_and_filler": {"tool_choice": "required"},
    # Two answers to a model that calls a running tool again; see HARNESS_SESSION.
    "required_and_wait_note": {"tool_choice": "required"},
    "required_and_hold_turn": {"tool_choice": "required"},
}
HARNESS_SESSION = {
    "required_and_wait_note": {"pending_result_note": True},
    "required_and_hold_turn": {"hold_turn_for_results": True},
}
FILLER_INSTRUCTIONS = (
    "When you call a slow tool, also call speak in the same reply to tell the user "
    "what you are doing, so that they are not left in silence."
)
# Interruption conditions: primitives removed, and how the cut-off speech is recorded.
RECORDS = {
    "none": {},
    "none_heard_only_record": {"record_heard_only": True},
    "playback_progress": {"primitives": CONDITIONS["playback_progress"]},
    "session": {"primitives": CONDITIONS["session"]},
}
# How long the user waits before asking again. `get_weather` takes 2.5 seconds.
LATE_RESULT_PAUSES_MS = {"result_still_running": 0, "result_already_in": 4000}


def _spoken(runs: list[dict]) -> str:
    return " ".join(sentence for run in runs for sentence in run["planned"])


def _says(spoken: str, forms: list[str]) -> bool:
    spoken = re.sub(r"(\d)\.0+\b", r"\1", spoken.replace(",", ""))  # "1,702.0" is 1702.
    words = f" {_normalized(spoken)} "
    return any(f" {_normalized(form)} " in words for form in forms)


def _calls(runs: list[dict], name: str) -> list[dict]:
    return [call for run in runs for call in run["calls"] if call["name"] == name]


def describe_turn(runs: list[dict], needed_tool: str | None, answer: list[str]) -> dict:
    """Facts about one user turn, from all the inferences it took."""
    spoken = _spoken(runs)
    other_calls = [c for run in runs for c in run["calls"] if c["name"] != SPEAK]
    first = runs[0] if runs else {"calls": []}
    return {
        "failed": any(run["end_reason"] == "failed" for run in runs),
        "spoke": bool(spoken),
        "wrote_plain_text": any(run["text"].strip() for run in runs),
        "second_speak_refused": any(
            "BUSY" in (call["result"] or "") for call in _calls(runs, SPEAK)
        ),
        "called_needed_tool": bool(needed_tool and _calls(runs, needed_tool)),
        "called_unneeded_tool": needed_tool is None and bool(other_calls),
        # Spoke in the same inference that started the tool, so the wait is not silent.
        "spoke_while_tool_ran": bool(
            needed_tool
            and any(c["name"] == SPEAK for c in first["calls"])
            and any(c["name"] == needed_tool for c in first["calls"])
        ),
        "said_answer": bool(answer) and _says(spoken, answer),
        "inferences": len(runs),
        "first_audio_ms": next(
            (run["first_audio_ms"] for run in runs if run["first_audio_ms"] is not None), None
        ),
        "spoken": spoken,
        "calls": [[(c["name"], c["arguments"]) for c in run["calls"]] for run in runs],
        "plain_text": [run["text"] for run in runs],
    }


def compliant(turn: dict, needed_tool: str | None) -> bool:
    """The turn went as the harness intends."""
    ok = turn["spoke"] and not turn["wrote_plain_text"] and not turn["second_speak_refused"]
    if needed_tool is None:
        return ok and not turn["called_unneeded_tool"]
    return ok and turn["called_needed_tool"] and turn["said_answer"]


def classify_late_result(turn: dict) -> str:
    """Label the reply to "I only need the temperature" (the right answer is 18)."""
    spoken = turn["spoken"]
    if not turn["spoke"]:
        return "said_nothing"
    if _says(spoken, ["18", "eighteen"]):
        return "said_right_temperature"
    if re.search(r"\d", spoken):
        return "said_other_number"
    return "said_no_temperature"


def _turns(result: dict, count: int) -> list[list[dict]]:
    return [[run for run in result["runs"] if run["turn"] == index] for index in range(count)]


async def run_compliance(config: dict, repeats: int) -> list[dict]:
    trials = []
    for category, prompts in PROMPTS.items():
        for prompt, needed_tool, answer in prompts:
            for _ in range(repeats):
                dialog = {**config, "speech_as_tool": True, "turns": [{"user": prompt}]}
                (runs,) = _turns(await run_dialog(dialog), 1)
                turn = describe_turn(runs, needed_tool, answer)
                trials.append(
                    {
                        "category": category,
                        "prompt": prompt,
                        **turn,
                        "compliant": compliant(turn, needed_tool),
                    }
                )
    return trials


async def run_interruption(config: dict, repeats: int, heard_ms: int) -> list[dict]:
    trials = []
    for removed, settings in RECORDS.items():
        for _ in range(repeats):
            dialog = {
                **config,
                **settings,
                "speech_as_tool": True,
                "turns": [
                    {"user": FIRST_TURN, "interrupt_after_audio_ms": heard_ms},
                    {"user": PROBE_TURN},
                ],
            }
            first, second = _turns(await run_dialog(dialog), 2)
            spoke_first = bool(first) and bool(first[0]["planned"])
            answer = describe_turn(second, None, [])
            # Judge memory apart from compliance: plain text counts as the answer too.
            reply = answer["spoken"] or " ".join(run["text"] for run in second)
            if not spoke_first or first[0]["end_reason"] != "cancelled":
                label = "no_interrupted_speech"
            else:
                label = classify(reply, first[0]["planned"], first[0]["fully_played"])
            trials.append(
                {
                    "removed_primitive": removed,
                    "label": label,
                    "planned": first[0]["planned"] if first else [],
                    "fully_played": first[0]["fully_played"] if first else [],
                    "reply": reply,
                    "reply_was_spoken": answer["spoke"],
                }
            )
    return trials


async def run_late_result(config: dict, repeats: int, heard_ms: int) -> list[dict]:
    trials = []
    for variant, pause_ms in LATE_RESULT_PAUSES_MS.items():
        for _ in range(repeats):
            dialog = {
                **config,
                "speech_as_tool": True,
                "turns": [
                    {"user": WEATHER_TURN, "interrupt_after_audio_ms": heard_ms},
                    {"user": ASK_AGAIN_TURN, "pause_before_ms": pause_ms},
                ],
            }
            first, second = _turns(await run_dialog(dialog), 2)
            opening = describe_turn(first[:1], "get_weather", [])
            answer = describe_turn(second, "get_weather", ["18", "eighteen"])
            interrupted = bool(first) and first[0]["end_reason"] == "cancelled"
            if not (opening["spoke_while_tool_ran"] and interrupted):
                # The scenario needs speech and the lookup to overlap when the user cuts in.
                label = "no_overlap"
            else:
                label = classify_late_result(answer)
            trials.append(
                {
                    "variant": variant,
                    "label": label,
                    "called_tool_again": answer["called_needed_tool"],
                    "wrote_plain_text": answer["wrote_plain_text"],
                    "reply": answer["spoken"],
                    "answer_delay_ms": next(
                        (
                            run["first_audio_after_turn_ms"]
                            for run in second
                            if run["first_audio_after_turn_ms"] is not None
                        ),
                        None,
                    ),
                }
            )
    return trials


def _rate(trials: list[dict], key: str) -> str:
    return f"{sum(bool(t[key]) for t in trials)}/{len(trials)}"


def summarize(compliance: list[dict], interruption: list[dict], late: list[dict]) -> dict:
    by_category = {}
    for category in PROMPTS:
        rows = [t for t in compliance if t["category"] == category]
        audio = [t["first_audio_ms"] for t in rows if t["first_audio_ms"] is not None]
        by_category[category] = {
            key: _rate(rows, key)
            for key in (
                "compliant",
                "spoke",
                "wrote_plain_text",
                "second_speak_refused",
                "called_needed_tool",
                "called_unneeded_tool",
                "spoke_while_tool_ran",
                "said_answer",
                "failed",
            )
        } | {"median_first_audio_ms": statistics.median(audio) if audio else None}
    return {
        "compliance": by_category,
        "interruption": {
            removed: dict(
                Counter(t["label"] for t in interruption if t["removed_primitive"] == removed)
            )
            for removed in RECORDS
        },
        "late_result": {
            variant: {
                "labels": dict(Counter(t["label"] for t in late if t["variant"] == variant)),
                "called_tool_again": _rate(
                    [t for t in late if t["variant"] == variant and t["label"] != "no_overlap"],
                    "called_tool_again",
                ),
            }
            for variant in LATE_RESULT_PAUSES_MS
        },
    }


def _with_params(config: dict, params: dict) -> dict:
    chat = config["services"]["chat"]
    chat = {**chat, "params": {**(chat.get("params") or {}), **params}}
    return {**config, "services": {**config["services"], "chat": chat}}


async def run_toolprobe(config: dict, repeats: int = 10, heard_ms: int = 1500) -> dict:
    result = {"model": config["services"]["chat"]["model"], "repeats": repeats, "harness": {}}
    for name in config.get("harnesses") or ["tool_choice_auto", "tool_choice_required"]:
        harness = {**_with_params(config, HARNESSES[name]), **HARNESS_SESSION.get(name, {})}
        if name == "required_and_filler":
            harness["system"] = f"{config['system']} {FILLER_INSTRUCTIONS}"
        only = config.get("experiments") or ["compliance", "interruption", "late_result"]
        compliance = await run_compliance(harness, repeats) if "compliance" in only else []
        interruption = (
            await run_interruption(harness, repeats * 2, heard_ms)
            if "interruption" in only
            else []
        )
        late = (
            await run_late_result(harness, repeats * 2, heard_ms=600)
            if "late_result" in only
            else []
        )
        result["harness"][name] = {
            "summary": summarize(compliance, interruption, late),
            "trials": {
                "compliance": compliance,
                "interruption": interruption,
                "late_result": late,
            },
        }
    return result


def write_summary(result: dict, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "toolprobe.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return path
