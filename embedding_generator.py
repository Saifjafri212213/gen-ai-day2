"""Embedding model initialization for the DAY 1 RAG pipeline."""

from __future__ import annotations

from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    *,
    local_files_only: bool = False,
) -> HuggingFaceEmbeddings:
    """Create the local HuggingFace embedding model."""
    kwargs = {"local_files_only": True} if local_files_only else {}
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=kwargs,
    )
