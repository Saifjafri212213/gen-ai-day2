"""Unit and integration tests for the Socratic Tutor backend and HTTP server."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from server import TutorHTTPServer  # noqa: E402
from tutor import DEFAULT_MODEL, DEMO_MODEL, TutorService, build_system_instruction  # noqa: E402


class _FakeInteractions:
    def __init__(self, turns):
        self.calls = []
        self._turns = list(turns)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self._turns.pop(0))


class _FakeClient:
    def __init__(self, interactions):
        self.interactions = interactions


def _make_sse_turn(interaction_id: str, text_parts: list[str], total_tokens: int = 42):
    events = [
        SimpleNamespace(
            event_type="interaction.created",
            interaction=SimpleNamespace(id=interaction_id),
        )
    ]
    for part in text_parts:
        events.append(
            SimpleNamespace(
                event_type="step.delta",
                delta=SimpleNamespace(type="text", text=part),
            )
        )
    events.append(
        SimpleNamespace(
            event_type="interaction.completed",
            interaction=SimpleNamespace(
                id=interaction_id,
                usage=SimpleNamespace(
                    total_input_tokens=12,
                    total_output_tokens=30,
                    total_tokens=total_tokens,
                ),
            ),
        )
    )
    return events


class TutorServiceTests(unittest.TestCase):
    def test_build_system_instruction_reflects_subject_level_and_mode(self) -> None:
        prompt = build_system_instruction(
            subject="Python Recursion",
            level="Intermediate",
            mode="practice",
        )
        self.assertIn("Python Recursion", prompt)
        self.assertIn("Intermediate", prompt)
        self.assertIn("practice coach", prompt)

    def test_missing_api_key_returns_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                service = TutorService(env_path=env_path)
                self.assertFalse(service.has_env_api_key())
                events = list(service.stream_reply("s1", "Explain loops"))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "error")
        self.assertIn("GEMINI_API_KEY", events[0]["message"])

    def test_multi_turn_chaining_and_reset(self) -> None:
        fake_interactions = _FakeInteractions(
            [
                _make_sse_turn("int_1", ["Think about ", "a base case."], total_tokens=25),
                _make_sse_turn("int_2", ["Exactly right!"], total_tokens=35),
                _make_sse_turn("int_3", ["Fresh start."], total_tokens=15),
            ]
        )
        seen_keys = []

        def factory(api_key: str):
            seen_keys.append(api_key)
            return _FakeClient(fake_interactions)

        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            service = TutorService(client_factory=factory, env_path=env_path)

            turn1 = list(
                service.stream_reply(
                    "sess-a",
                    "How does recursion stop?",
                    subject="Recursion",
                    level="Beginner",
                    mode="socratic",
                    api_key="test-key-123",
                )
            )
            self.assertEqual([e["type"] for e in turn1], ["meta", "delta", "delta", "done"])
            self.assertEqual(turn1[-1]["interaction_id"], "int_1")
            self.assertEqual(turn1[-1]["usage"]["total_tokens"], 25)
            self.assertNotIn("previous_interaction_id", fake_interactions.calls[0])
            self.assertEqual(fake_interactions.calls[0]["model"], DEFAULT_MODEL)
            self.assertIn("Recursion", fake_interactions.calls[0]["system_instruction"])

            turn2 = list(
                service.stream_reply(
                    "sess-a",
                    "When the condition hits 0?",
                    subject="Recursion",
                    level="Intermediate",
                    mode="explain_quiz",
                    api_key="test-key-123",
                )
            )
            self.assertEqual(turn2[-1]["interaction_id"], "int_2")
            self.assertEqual(fake_interactions.calls[1]["previous_interaction_id"], "int_1")
            self.assertIn("Intermediate", fake_interactions.calls[1]["system_instruction"])

            service.reset_session("sess-a")
            turn3 = list(
                service.stream_reply(
                    "sess-a",
                    "New question",
                    api_key="test-key-123",
                )
            )
            self.assertEqual(turn3[-1]["interaction_id"], "int_3")
            self.assertNotIn("previous_interaction_id", fake_interactions.calls[2])
            self.assertEqual(seen_keys, ["test-key-123", "test-key-123", "test-key-123"])

    def test_stream_error_event_propagates(self) -> None:
        fake_interactions = _FakeInteractions(
            [[SimpleNamespace(event_type="error", error=SimpleNamespace(message="Quota exceeded"))]]
        )
        with tempfile.TemporaryDirectory() as tmp:
            service = TutorService(
                client_factory=lambda _k: _FakeClient(fake_interactions),
                env_path=Path(tmp) / ".env",
            )
            events = list(service.stream_reply("s-err", "Hi", api_key="k"))
        self.assertEqual(events[-1], {"type": "error", "message": "Quota exceeded"})

    def test_demo_offline_mode_works_without_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {}, clear=True):
                service = TutorService(env_path=Path(tmp) / ".env")
                turn1 = list(
                    service.stream_reply(
                        "demo-sess",
                        "Teach me how Python dictionaries work, starting from the basics.",
                        subject="Python Basics",
                        level="Beginner",
                        mode="socratic",
                        model=DEMO_MODEL,
                    )
                )
                self.assertEqual(turn1[0]["type"], "meta")
                self.assertEqual(turn1[0]["model"], DEMO_MODEL)
                self.assertEqual(turn1[-1]["type"], "done")
                reply1 = "".join(e["text"] for e in turn1 if e["type"] == "delta")
                self.assertIn("key -> value", reply1)
                self.assertIn("Offline Demo Mode", reply1)

                turn2 = list(
                    service.stream_reply(
                        "demo-sess",
                        "It raises a KeyError!",
                        model=DEMO_MODEL,
                    )
                )
                reply2 = "".join(e["text"] for e in turn2 if e["type"] == "delta")
                self.assertIn(".get(", reply2)


class TutorServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._fake_interactions = _FakeInteractions(
            [_make_sse_turn("http_int_1", ["Hello learner!"])]
        )
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._env_file = Path(self._tmp.name) / ".env"
        self._env_file.write_text("GEMINI_API_KEY=env-test-key\n", encoding="utf-8")
        self._env_patch = patch.dict(os.environ, {}, clear=True)
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

        self.service = TutorService(
            client_factory=lambda _k: _FakeClient(self._fake_interactions),
            env_path=self._env_file,
        )
        self.server = TutorHTTPServer(("127.0.0.1", 0), tutor_service=self.service)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_health_and_static_routes(self) -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/health") as resp:
            self.assertEqual(resp.status, 200)
            payload = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["has_env_api_key"])
        self.assertEqual(payload["default_model"], DEFAULT_MODEL)

        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
        self.assertIn("Socratic Tutor", html)

        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/favicon.ico") as resp:
            self.assertEqual(resp.status, 204)

    def test_path_traversal_rejected(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/../tutor.py")
        self.assertEqual(ctx.exception.code, 404)

    def test_chat_sse_and_reset_endpoints(self) -> None:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/chat",
            data=json.dumps(
                {
                    "session_id": "http-sess",
                    "message": "Teach me variables",
                    "subject": "Python",
                    "level": "Beginner",
                    "mode": "socratic",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            raw = resp.read().decode("utf-8")

        parsed = [
            json.loads(line[6:])
            for line in raw.splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual([e["type"] for e in parsed], ["meta", "delta", "done"])
        self.assertEqual(parsed[1]["text"], "Hello learner!")

        reset_req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/reset",
            data=json.dumps({"session_id": "http-sess"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(reset_req) as resp:
            self.assertEqual(resp.status, 200)
            reset_data = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(reset_data["status"], "reset")


if __name__ == "__main__":
    unittest.main()
