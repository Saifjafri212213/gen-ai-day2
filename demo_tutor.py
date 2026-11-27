"""Built-in offline Socratic demo tutor for running without a Gemini API key."""

from __future__ import annotations

import re
from typing import Dict, Iterator, List


def _detect_topic(text: str, subject: str, history: List[Dict[str, str]] | None = None) -> str:
    def match_text(blob: str) -> str:
        low = blob.lower()
        if any(k in low for k in ("sql", "join", "inner", "left join", "table")):
            return "sql"
        if any(k in low for k in ("transformer", "attention", "llm", "rag", "embedding", "softmax")):
            return "llm"
        if any(k in low for k in ("2x + 5", "2x = 12", "equation", "derivative", "calculus", "algebra", "math")):
            return "math"
        if any(k in low for k in ("dict", "python", "loop", "recursion", "list", "function", "keyerror")):
            return "python"
        return "general"

    topic = match_text(f"{subject} {text}")
    if topic != "general" or not history:
        return topic

    prior = " ".join(entry.get("text", "") for entry in history[-4:])
    return match_text(prior)


def _format_for_mode(core: str, prompt_question: str, mode: str) -> str:
    if mode == "explain_quiz":
        return f"{core}\n\n**Quick Check:** {prompt_question}"
    if mode == "practice":
        return f"{core}\n\n**Your Turn:** {prompt_question}"
    return f"{core}\n\n{prompt_question}"


def _python_reply(prompt: str, turn_index: int, mode: str) -> str:
    low = prompt.lower()
    if "keyerror" in low or ".get" in low or "error" in low or "ava" in low:
        return (
            "Nice catch! `user[\"name\"]` evaluates to `\"Ava\"`, while indexing a missing key "
            "raises a `KeyError`.\n\n"
            "To look up a key safely with a fallback, Python gives you `.get()`:\n"
            "```python\nuser = {\"name\": \"Ava\", \"score\": 10}\n"
            "print(user.get(\"rank\", \"unranked\"))  # \"unranked\"\n```\n\n"
            "**Next check:** How would you update `user[\"score\"]` from `10` to `15`?"
        )
    if "hint" in low:
        return (
            "Here is a small hint: think of a dictionary like a labeled locker—each **key** "
            "must be unique and immutable (like a string or number), and it points directly to a **value**.\n\n"
            "If `scores = {\"ali\": 92}`, what do you think `scores[\"ali\"]` returns?"
        )
    if "quiz" in low:
        return (
            "**Mini-Quiz (Python Dictionaries):**\n"
            "1. Which operator/method avoids a `KeyError` when a key might not exist?\n"
            "2. Can two keys in the same dictionary have the same name?\n\n"
            "Reply with your answers (e.g., `1: ..., 2: ...`) and I'll check them!"
        )
    if "example" in low or turn_index > 0:
        return _format_for_mode(
            "Here is a compact example of creating, reading, and updating a Python dictionary:\n"
            "```python\nstudent = {\"name\": \"Sara\", \"day\": 2}\n"
            "student[\"topic\"] = \"GenAI\"  # adds a new key\n"
            "print(student.get(\"grade\", \"N/A\"))\n```",
            "What happens if we run `student[\"day\"] = 3` next—does it add a second `\"day\"` key or overwrite it?",
            mode,
        )
    return _format_for_mode(
        "A Python **dictionary** (`dict`) stores data as **key -> value** pairs, much like a real-world "
        "dictionary maps a word (key) to its definition (value):\n"
        "```python\nuser = {\"name\": \"Ava\", \"score\": 10}\n```",
        "Before I show the safe lookup trick: what do you think happens if we ask for `user[\"name\"]` vs `user[\"email\"]`?",
        mode,
    )


def _llm_reply(prompt: str, turn_index: int, mode: str) -> str:
    low = prompt.lower()
    if "hint" in low:
        return (
            "**Hint:** Imagine searching a library. Your current word asks a **Query**, every word in the "
            "sentence advertises a **Key** label, and the actual meaning carried forward is the **Value**.\n\n"
            "Which two vectors are compared first to compute the attention weight?"
        )
    if "quiz" in low:
        return (
            "**Mini-Quiz (Transformers & Attention):**\n"
            "In scaled dot-product attention (`Q`, `K`, `V`), why do we apply `softmax` to the `Q · K^T` scores?\n"
            "A) To turn raw similarity scores into weights that sum to 1\n"
            "B) To delete old tokens from memory\n\n"
            "Which option makes sense to you, and why?"
        )
    if "example" in low or "simpler" in low or turn_index > 0:
        return _format_for_mode(
            "Think of the sentence: *\"The trophy didn't fit in the suitcase because **it** was too big.\"*\n"
            "- Self-attention lets the token **\"it\"** compare itself against every other word.\n"
            "- It assigns a high weight to **\"trophy\"** (and low weight to unrelated words) so the model "
            "knows what **\"it\"** refers to.",
            "In your own words, why is comparing every word to every other word helpful for ambiguous pronouns?",
            mode,
        )
    return _format_for_mode(
        "In a Transformer, **self-attention** helps each token decide which other tokens in the sequence "
        "matter most to its meaning right now using three projections: **Query (Q)**, **Key (K)**, and **Value (V)**.",
        "To build intuition step by step: if a word sends out a **Query** (*\"what context do I need?\"*), "
        "which vector from the other words do you think it compares against to find a match?",
        mode,
    )


def _math_reply(prompt: str, turn_index: int, mode: str) -> str:
    low = prompt.lower()
    if re.search(r"\bx\s*=\s*6\b", low) or low.strip() == "6":
        return (
            "Spot on — `x = 6`! Let's verify: `2(6) + 5 = 12 + 5 = 17`.\n\n"
            "**Next practice problem:** Try solving `3x - 4 = 11` using the same two-step balance idea!"
        )
    if re.search(r"2x\s*=\s*12", low) or "subtract 5" in low or "- 5" in low:
        return (
            "Exactly right! Subtracting `5` from both sides gives:\n"
            "`2x = 12`\n\n"
            "Now `x` is still multiplied by `2`. What operation isolates `x`?"
        )
    if "hint" in low or "2x + 5" in low:
        return (
            "Think of `2x + 5 = 17` as a balanced scale. To isolate `x`, we undo operations in reverse order.\n\n"
            "**First step:** What should we do to both sides to undo `+ 5`?"
        )
    return _format_for_mode(
        "Great math question! The key idea is keeping both sides of an equation balanced while isolating the unknown.",
        "Show me your first step (even a guess!), and we'll check it together.",
        mode,
    )


def _sql_reply(prompt: str, turn_index: int, mode: str) -> str:
    low = prompt.lower()
    if "left" in low and ("null" in low or "all" in low or "keep" in low):
        return (
            "Right! A `LEFT JOIN` keeps every row from the left table and fills unmatched right-table columns with `NULL`.\n\n"
            "**Follow-up:** How could you use a `LEFT JOIN` + `WHERE right.id IS NULL` to find students with *zero* enrollments?"
        )
    return _format_for_mode(
        "Suppose you have two tables: `students` (left) and `enrollments` (right):\n"
        "- `INNER JOIN` keeps **only** students who have a matching row in `enrollments`.\n"
        "- `LEFT JOIN` keeps **all** rows from `students`, even if they have no match in `enrollments`.",
        "If `student #4 (Maya)` hasn't enrolled in any course yet, what appears in the `enrollments` columns for Maya in a `LEFT JOIN`?",
        mode,
    )


def _general_reply(prompt: str, subject: str, level: str, mode: str, turn_index: int) -> str:
    low = prompt.lower()
    topic_label = subject if subject != "Any Topic" else "this topic"
    if "simpler" in low:
        return (
            f"Let's strip {topic_label} down to a one-sentence analogy: focus on **input -> core rule -> output**.\n\n"
            "Which part feels fuzziest right now: *why* we use it, or *how* a single step works?"
        )
    if "quiz" in low:
        return (
            f"**Quick {level} Check ({topic_label}):**\n"
            "Explain the main goal in one sentence without using buzzwords, and give one tiny example.\n\n"
            "Drop your attempt below and I'll give feedback!"
        )
    if "hint" in low:
        return (
            "Try breaking the problem into the smallest concrete case first (one item, one step, or one number).\n\n"
            "What happens in that simplest case?"
        )
    return _format_for_mode(
        f"You're running in **Offline Demo Tutor** mode (`{level}` level, `{topic_label}`). "
        "To unlock full live Gemini responses for any arbitrary question, add a `GEMINI_API_KEY` in the left sidebar or `DAY 2/.env`.\n\n"
        f"For your question (*\"{prompt[:80]}\"*), let's tackle the first building block together.",
        "What do you already know or suspect about this concept so far?",
        mode,
    )


def generate_demo_reply(
    prompt: str,
    *,
    subject: str,
    level: str,
    mode: str,
    history: List[Dict[str, str]],
) -> str:
    """Return a structured offline Socratic tutor response based on topic and turn count."""
    turn_index = len(history) // 2
    topic = _detect_topic(prompt, subject, history)
    if topic == "python":
        reply = _python_reply(prompt, turn_index, mode)
    elif topic == "llm":
        reply = _llm_reply(prompt, turn_index, mode)
    elif topic == "math":
        reply = _math_reply(prompt, turn_index, mode)
    elif topic == "sql":
        reply = _sql_reply(prompt, turn_index, mode)
    else:
        reply = _general_reply(prompt, subject, level, mode, turn_index)

    return f"{reply}\n\n---\n*Offline Demo Mode — add `GEMINI_API_KEY` in the sidebar or `DAY 2/.env` for live Gemini responses.*"


def iter_demo_chunks(text: str, chunk_size: int = 28) -> Iterator[str]:
    """Yield small text slices so the UI streams smoothly in demo mode."""
    for start in range(0, len(text), chunk_size):
        yield text[start : start + chunk_size]
