"""PDF loading utilities for the DAY 1 RAG pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_PDF_PATH = DATA_DIR / "novatech_employee_handbook_demo.pdf"


def load_pdf(pdf_path: str | Path = DEFAULT_PDF_PATH) -> List[Document]:
    """Load pages from a PDF file into LangChain Document objects."""
    target = Path(pdf_path)
    if not target.is_file():
        raise FileNotFoundError(f"PDF file not found: {target}")

    loader = PyPDFLoader(str(target))
    documents = loader.load()
    if not documents:
        raise ValueError(f"No pages extracted from PDF: {target}")
    return documents
