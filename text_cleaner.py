"""Text cleaning helpers for normalizing extracted PDF content."""

from __future__ import annotations

import re
from typing import List, Sequence

from langchain_core.documents import Document


def clean_text(text: str) -> str:
    """Normalize whitespace and replace PDF bullet glyphs with clean dashes."""
    if not text:
        return ""

    cleaned = text.replace("\x7f", "- ").replace("\u00a0", " ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def clean_documents(documents: Sequence[Document]) -> List[Document]:
    """Return cleaned copies of Document objects while preserving metadata."""
    cleaned_docs: List[Document] = []
    for doc in documents:
        content = clean_text(doc.page_content)
        if not content:
            continue
        cleaned_docs.append(
            Document(
                page_content=content,
                metadata=dict(doc.metadata),
            )
        )
    return cleaned_docs
