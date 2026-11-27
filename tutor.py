"""Socratic tutor engine powered by the Gemini Interactions API."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional

from google import genai

from demo_tutor import generate_demo_reply, iter_demo_chunks

DEFAULT_MODEL = "gemini-4-hydrogen"
DEMO_MODEL = "demo-offline"
AVAILABLE_MODELS = (
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-3.5-flash-lite",
    DEMO_MODEL,
)

DEFAULT_SUBJECT = "Any Topic"
DEFAULT_LEVEL = "Beginner"
DEFAULT_MODE = "socratic"

LEVEL_GUIDANCE: Dict[str, str] = {
    "Beginner": (
        "Use plain language, everyday analogies, and small steps. "
        "Define jargon the first time it appears."
    ),
    "Intermediate": (
        "Assume foundational familiarity, connect concepts to practical use cases, "
        "and introduce accurate terminology."
    ),
    "Advanced": (
        "Go deep on edge cases, trade-offs, underlying mechanisms, and formal rigor "
        "while keeping explanations focused."
    ),
}

MODE_GUIDANCE: Dict[str, str] = {
    "socratic": (
        "Lead with guiding questions and hints rather than giving away full answers immediately. "
        "When the learner tries an answer, praise what is right, gently clarify misconceptions, "
        "and ask one clear next question or offer a mini-check."
    ),
    "explain_quiz": (
        "Give a clear, concise explanation with a concrete example, then end with one short "
        "check-for-understanding question before moving on."
    ),
    "practice": (
        "Act as a practice coach: give one bite-sized problem or exercise at a time, wait for "
        "the learner's attempt, give targeted feedback, and adapt difficulty."
    ),
}


def load_env_file(env_path: Optional[Path] = None) -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    target = env_path or (Path(__file__).resolve().parent / ".env")
    if not target.is_file():
        return

    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=target, override=False)
        return
    except ImportError:
        pass

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def build_system_instruction(
    subject: str = DEFAULT_SUBJECT,
    level: str = DEFAULT_LEVEL,
    mode: str = DEFAULT_MODE,
) -> str:
    """Build an interaction-scoped system prompt tailored to topic, level, and tutor mode."""
    clean_subject = (subject or DEFAULT_SUBJECT).strip() or DEFAULT_SUBJECT
    level_note = LEVEL_GUIDANCE.get(level, LEVEL_GUIDANCE[DEFAULT_LEVEL])
    mode_note = MODE_GUIDANCE.get(mode, MODE_GUIDANCE[DEFAULT_MODE])

    return (
        "You are a patient, encouraging, Socratic personal tutor.\n"
        f"- Focus subject/topic: {clean_subject}\n"
        f"- Learner level ({level}): {level_note}\n"
        f"- Tutoring approach: {mode_note}\n"
        "- Keep each reply focused and scannable (use short paragraphs, bullet points, or "
        "compact code/math examples when helpful).\n"
        "- Never invent facts; if something is ambiguous, ask one clarifying question."
    )


@dataclass
class TutorSession:
    """Stores per-session Gemini interaction state and chat transcript."""

    session_id: str
    subject: str = DEFAULT_SUBJECT
    level: str = DEFAULT_LEVEL
    mode: str = DEFAULT_MODE
    model: str = DEFAULT_MODEL
    previous_interaction_id: Optional[str] = None
    history: List[Dict[str, str]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _extract_usage(interaction: Any) -> Optional[Dict[str, int]]:
    """Extract normalized token counts from a completed Interaction object."""
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return None
    fields = ("total_input_tokens", "total_output_tokens", "total_tokens")
    result = {
        name: value
        for name in fields
        if isinstance((value := getattr(usage, name, None)), int)
    }
    return result or None


class TutorService:
    """Manages Socratic tutoring sessions backed by the Gemini Interactions API."""

    def __init__(
        self,
        client_factory: Optional[Callable[[str], Any]] = None,
        env_path: Optional[Path] = None,
    ) -> None:
        self._env_path = env_path
        load_env_file(self._env_path)
        self._client_factory = client_factory or (lambda key: genai.Client(api_key=key))
        self._sessions: Dict[str, TutorSession] = {}
        self._sessions_lock = threading.Lock()

    def has_env_api_key(self) -> bool:
        """Return True if a non-placeholder GEMINI_API_KEY is available in the environment."""
        key = self._resolve_api_key(None)
        return bool(key)

    def _resolve_api_key(self, override_key: Optional[str]) -> str:
        load_env_file(self._env_path)
        candidate = (override_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if candidate == "your_gemini_api_key_here":
            return ""
        return candidate

    def get_or_create_session(self, session_id: str) -> TutorSession:
        """Fetch an existing session or initialize a fresh one."""
        clean_id = (session_id or "default").strip() or "default"
        with self._sessions_lock:
            session = self._sessions.get(clean_id)
            if session is None:
                session = TutorSession(session_id=clean_id)
                self._sessions[clean_id] = session
            return session

    def reset_session(self, session_id: str) -> None:
        """Clear interaction chaining and transcript for the given session."""
        clean_id = (session_id or "default").strip() or "default"
        with self._sessions_lock:
            session = self._sessions.get(clean_id)
            if session is None:
                return
        with session.lock:
            session.previous_interaction_id = None
            session.history.clear()

    def stream_reply(
        self,
        session_id: str,
        message: str,
        *,
        subject: str = DEFAULT_SUBJECT,
        level: str = DEFAULT_LEVEL,
        mode: str = DEFAULT_MODE,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream tutor response events for a single learner turn."""
        prompt = (message or "").strip()
        if not prompt:
            yield {"type": "error", "message": "Please enter a question or message."}
            return

        selected_model = model if model in AVAILABLE_MODELS else DEFAULT_MODEL
        selected_level = level if level in LEVEL_GUIDANCE else DEFAULT_LEVEL
        selected_mode = mode if mode in MODE_GUIDANCE else DEFAULT_MODE
        selected_subject = (subject or DEFAULT_SUBJECT).strip() or DEFAULT_SUBJECT

        resolved_key = self._resolve_api_key(api_key)
        if not resolved_key and selected_model != DEMO_MODEL:
            yield {
                "type": "error",
                "message": (
                    "Missing GEMINI_API_KEY. Add it to DAY 2/.env, paste it in the Settings "
                    "panel on the left, or switch Gemini Model to `demo-offline`."
                ),
            }
            return

        session = self.get_or_create_session(session_id)
        with session.lock:
            session.subject = selected_subject
            session.level = selected_level
            session.mode = selected_mode
            session.model = selected_model

            yield {
                "type": "meta",
                "session_id": session.session_id,
                "model": selected_model,
            }

            if selected_model == DEMO_MODEL:
                demo_reply = generate_demo_reply(
                    prompt,
                    subject=selected_subject,
                    level=selected_level,
                    mode=selected_mode,
                    history=session.history,
                )
                for chunk in iter_demo_chunks(demo_reply):
                    yield {"type": "delta", "text": chunk}
                session.history.append({"role": "user", "text": prompt})
                session.history.append({"role": "tutor", "text": demo_reply})
                yield {"type": "done", "interaction_id": None, "usage": None}
                return

            system_instruction = build_system_instruction(
                subject=selected_subject,
                level=selected_level,
                mode=selected_mode,
            )

            request_kwargs: Dict[str, Any] = {
                "model": selected_model,
                "input": prompt,
                "system_instruction": system_instruction,
                "generation_config": {"temperature": 0.4},
                "stream": True,
            }
            if session.previous_interaction_id:
                request_kwargs["previous_interaction_id"] = session.previous_interaction_id

            client = self._client_factory(resolved_key)
            chunks: List[str] = []
            latest_interaction_id = session.previous_interaction_id
            usage_info: Optional[Dict[str, int]] = None

            try:
                stream = client.interactions.create(**request_kwargs)
                for event in stream:
                    event_type = getattr(event, "event_type", None)
                    if event_type == "interaction.created":
                        interaction = getattr(event, "interaction", None)
                        if getattr(interaction, "id", None):
                            latest_interaction_id = interaction.id
                    elif event_type == "step.delta":
                        delta = getattr(event, "delta", None)
                        if getattr(delta, "type", None) == "text":
                            text = getattr(delta, "text", "") or ""
                            if text:
                                chunks.append(text)
                                yield {"type": "delta", "text": text}
                    elif event_type == "interaction.completed":
                        interaction = getattr(event, "interaction", None)
                        if getattr(interaction, "id", None):
                            latest_interaction_id = interaction.id
                        usage_info = _extract_usage(interaction)
                    elif event_type == "error":
                        err = getattr(event, "error", None)
                        err_msg = getattr(err, "message", None) or str(err or "Gemini API error.")
                        yield {"type": "error", "message": err_msg}
                        return
            except Exception as exc:
                yield {"type": "error", "message": f"Gemini API request failed: {exc}"}
                return

            full_reply = "".join(chunks)
            if latest_interaction_id:
                session.previous_interaction_id = latest_interaction_id
            session.history.append({"role": "user", "text": prompt})
            session.history.append({"role": "tutor", "text": full_reply})

            yield {
                "type": "done",
                "interaction_id": latest_interaction_id,
                "usage": usage_info,
            }
