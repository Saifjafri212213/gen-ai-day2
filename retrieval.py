"""Retrieval helpers returning top-K documents and their chunk IDs."""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple

from langchain_core.documents import Document


def retrieve_documents(
    vector_store: Any,
    query: str,
    *,
    k: int = 5,
) -> Tuple[List[Document], List[str]]:
    """Retrieve the top-k matching chunks and extract their chunk IDs."""
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    retrieved_docs = list(retriever.invoke(query))
    retrieved_ids = [
        str(getattr(doc, "id", None) or f"rank_{idx}")
        for idx, doc in enumerate(retrieved_docs, start=1)
    ]
    return retrieved_docs, retrieved_ids


def format_context(docs: Sequence[Document]) -> str:
    """Join retrieved chunk contents into a single prompt context block."""
    return "\n\n".join(doc.page_content for doc in docs)
