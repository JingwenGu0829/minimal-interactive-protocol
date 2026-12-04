"""The tool probe's labels, and the dialog options it relies on, against the mock server."""

import json
import unittest

from mip.live import run_dialog
from mip.mock_server import MockAPI
from mip.toolprobe import classify_late_result, compliant, describe_turn


def run(calls=(), planned=(), text="", end_reason="completed"):
    return {
        "end_reason": end_reason,
        "text": text,
        "planned": list(planned),
        "first_audio_ms": 100.0 if planned else None,
        "calls": [{"name": name, "arguments": {}, "result": result} for name, result in calls],
    }


class TurnLabels(unittest.TestCase):
    def test_small_talk_through_speak_is_compliant(self):
        turn = describe_turn([run([("speak", "{}")], ["Hello there."])], None, [])
        self.assertTrue(compliant(turn, None))

    def test_plain_text_is_not_compliant_and_nothing_was_spoken(self):
        turn = describe_turn([run(text="Hello there.")], None, [])
        self.assertTrue(turn["wrote_plain_text"])
        self.assertFalse(turn["spoke"])
        self.assertFalse(compliant(turn, None))

    def test_tool_turn_needs_the_tool_and_the_spoken_answer(self):
        lookup = run([("get_weather", '{"temp_c": 18}')])
        answer = run([("speak", "{}")], ["It is 18 degrees in Paris."])
        turn = describe_turn([lookup, answer], "get_weather", ["18", "eighteen"])
        self.assertTrue(compliant(turn, "get_weather"))
        self.assertFalse(turn["spoke_while_tool_ran"])
        wrong = describe_turn([lookup, run([("speak", "{}")], ["It is 180 degrees."])],
                              "get_weather", ["18", "eighteen"])
        self.assertFalse(wrong["said_answer"])

    def test_speech_in_the_same_inference_as_the_tool_fills_the_wait(self):
        first = run([("speak", "{}"), ("get_weather", "{}")], ["Let me check."])
        turn = describe_turn([first], "get_weather", ["18"])
        self.assertTrue(turn["spoke_while_tool_ran"])

    def test_a_refused_second_speak_is_reported(self):
        busy = json.dumps({"status": "failed", "error": "BUSY"})
        turn = describe_turn([run([("speak", "{}"), ("speak", busy)], ["One."])], None, [])
        self.assertTrue(turn["second_speak_refused"])
        self.assertFalse(compliant(turn, None))

    def test_late_result_labels(self):
        def label(spoken):
            return classify_late_result({"spoke": bool(spoken), "spoken": spoken})

        self.assertEqual(label("It is eighteen degrees."), "said_right_temperature")
        self.assertEqual(label("It is 25 degrees."), "said_other_number")
        self.assertEqual(label("Still checking."), "said_no_temperature")
        self.assertEqual(label(""), "said_nothing")


class DialogOptions(unittest.IsolatedAsyncioTestCase):
    async def dialog(self, replies, **config):
        api = MockAPI(replies=replies)
        base_url = await api.start()
        service = {"base_url": base_url, "model": "mock"}
        try:
            result = await run_dialog({
                "system": "system",
                "services": {"chat": service, "speech": service, "transcription": service},
                "speech_as_tool": True,
                **config,
            })
        finally:
            await api.stop()
        return result, api

    async def test_interrupting_after_audio_starts_and_the_two_records(self):
        speech = [{"name": "speak", "arguments": {"text": "One two. " + "Three four five. " * 20}}]
        turns = [{"user": "go", "interrupt_after_audio_ms": 300}, {"user": "again"}]
        for heard_only in (False, True):
            result, api = await self.dialog(
                [speech, "plain"], turns=turns, record_heard_only=heard_only
            )
            first, second = result["runs"]
            self.assertEqual((first["turn"], second["turn"]), (0, 1))
            self.assertEqual(first["end_reason"], "cancelled")
            self.assertEqual(second["text"].strip(), "plain")
            call = api.chat_requests[1]["messages"][2]["tool_calls"][0]["function"]
            said = json.loads(call["arguments"])["text"]
            outcome = json.loads(api.chat_requests[1]["messages"][3]["content"])
            if heard_only:
                self.assertEqual(said, " ".join(first["heard"]))
                self.assertEqual(outcome, {"status": "interrupted"})
            else:
                self.assertIn("Three four five. Three four five.", said)
                self.assertEqual(outcome["heard_prefix"], " ".join(first["heard"]))

    async def test_a_reply_with_no_audio_is_not_interrupted(self):
        turns = [{"user": "go", "interrupt_after_audio_ms": 300}]
        result, _ = await self.dialog(["plain text only"], turns=turns)
        self.assertEqual(result["runs"][0]["end_reason"], "completed")
