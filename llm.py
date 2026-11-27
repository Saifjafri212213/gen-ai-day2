"""LLM wrapper and grounded prompt builder for the DAY 1 RAG chatbot."""

from __future__ import annotations

from typing import Any

from langchain_ollama import ChatOllama

DEFAULT_LLM_MODEL = "llama3.2"


def get_llm(model: str = DEFAULT_LLM_MODEL, temperature: float = 0.0) -> ChatOllama:
    """Load the local Ollama chat model."""
    return ChatOllama(model=model, temperature=temperature)


def build_rag_prompt(context: str, question: str) -> str:
    """Create a strict context-grounded QA prompt."""
    return (
        "You are a helpful document assistant.\n\n"
        "Answer the question using ONLY the context below.\n"
        "If the answer is not available in the context, "
        'say: "Information not found in the PDF."\n\n'
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "ANSWER:\n"
    )


def generate_answer(llm: Any, context: str, question: str) -> str:
    """Invoke the LLM with the grounded RAG prompt and return text content."""
    prompt = build_rag_prompt(context=context, question=question)
    response = llm.invoke(prompt)
    return str(getattr(response, "content", response))
