"""ChromaDB persistence and ingestion helpers for the DAY 1 RAG pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from embedding_generator import get_embeddings
from pdf_loader import DEFAULT_PDF_PATH, load_pdf
from text_chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_documents
from text_cleaner import clean_documents

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "chroma_db"
DEFAULT_COLLECTION_NAME = "company_data"


def get_vector_store(
    embeddings: Embeddings,
    *,
    persist_directory: str | Path = DEFAULT_DB_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Connect to an existing or new ChromaDB collection."""
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )


def build_vector_store(
    chunks: Sequence[Document],
    embeddings: Embeddings,
    *,
    persist_directory: str | Path = DEFAULT_DB_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    reset: bool = False,
) -> Chroma:
    """Store chunked documents in ChromaDB with deterministic chunk IDs."""
    db_path = Path(persist_directory)
    db_path.mkdir(parents=True, exist_ok=True)

    if reset:
        client = chromadb.PersistentClient(path=str(db_path))
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    vector_store = get_vector_store(
        embeddings,
        persist_directory=db_path,
        collection_name=collection_name,
    )

    chunk_list = list(chunks)
    ids = [f"doc_chunk_{i}" for i in range(len(chunk_list))]
    vector_store.add_documents(documents=chunk_list, ids=ids)
    return vector_store


def ingest_pdf(
    pdf_path: str | Path = DEFAULT_PDF_PATH,
    *,
    persist_directory: str | Path = DEFAULT_DB_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    reset: bool = True,
    embeddings: Optional[Embeddings] = None,
) -> Tuple[Chroma, List[Document]]:
    """Run full ingestion: load PDF -> clean text -> split chunks -> store in ChromaDB."""
    raw_docs = load_pdf(pdf_path)
    cleaned_docs = clean_documents(raw_docs)
    chunks = chunk_documents(
        cleaned_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    emb = embeddings or get_embeddings()
    vector_store = build_vector_store(
        chunks,
        emb,
        persist_directory=persist_directory,
        collection_name=collection_name,
        reset=reset,
    )
    return vector_store, chunks
