"""Modular RAG application entry point (Streamlit UI or CLI mode)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

from embedding_generator import get_embeddings
from llm import generate_answer, get_llm
from pdf_loader import DEFAULT_PDF_PATH
from retrieval import format_context, retrieve_documents
from vector_store import DEFAULT_COLLECTION_NAME, DEFAULT_DB_PATH, get_vector_store, ingest_pdf


def _is_streamlit_runtime() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def run_streamlit_app() -> None:
    """Render the interactive Streamlit PDF RAG interface."""
    import streamlit as st  # type: ignore[import-not-found]

    st.set_page_config(page_title="GenAI PDF RAG", page_icon="📚", layout="wide")
    st.title("📚 GenAI - PDF RAG Chatbot")
    st.write("Upload a PDF and ask questions using Generative AI.")

    @st.cache_resource
    def _cached_embeddings():
        return get_embeddings()

    @st.cache_resource
    def _cached_llm():
        return get_llm()

    uploaded_file = st.file_uploader("Upload your PDF document", type=["pdf"])
    if uploaded_file:
        st.success(f"Uploaded: {uploaded_file.name}")
        if st.button("Process PDF"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = Path(temp_file.name)
            try:
                with st.spinner("Loading, cleaning, chunking, and indexing PDF..."):
                    vector_store, chunks = ingest_pdf(
                        pdf_path=temp_path,
                        persist_directory=DEFAULT_DB_PATH,
                        collection_name=DEFAULT_COLLECTION_NAME,
                        reset=True,
                        embeddings=_cached_embeddings(),
                    )
                    st.session_state.vectorstore = vector_store
                    st.session_state.processed = True
                st.success(f"Indexed {len(chunks)} chunks into ChromaDB!")
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

    if st.session_state.get("processed", False):
        st.divider()
        st.subheader("💬 Chat with your PDF")
        question = st.chat_input("Ask a question about your PDF...")
        if question:
            with st.spinner("Searching and generating answer..."):
                docs, chunk_ids = retrieve_documents(
                    st.session_state.vectorstore,
                    question,
                    k=4,
                )
                if not docs:
                    st.warning("Information not found in the PDF.")
                else:
                    context = format_context(docs)
                    answer = generate_answer(_cached_llm(), context, question)
                    st.markdown("### 🤖 Answer")
                    st.write(answer)
                    with st.expander("View retrieved source chunks"):
                        for idx, (doc, cid) in enumerate(zip(docs, chunk_ids), start=1):
                            page = doc.metadata.get("page", "Unknown")
                            page_label = page + 1 if isinstance(page, int) else page
                            st.markdown(f"**Chunk {idx} (`{cid}`) | Page {page_label}**")
                            st.write(doc.page_content)
                            st.divider()


def run_cli_app(*, ingest: bool = False, k: int = 5) -> None:
    """Run PDF ingestion and/or interactive CLI Q&A."""
    embeddings = get_embeddings()
    if ingest:
        vector_store, chunks = ingest_pdf(
            pdf_path=DEFAULT_PDF_PATH,
            persist_directory=DEFAULT_DB_PATH,
            collection_name=DEFAULT_COLLECTION_NAME,
            reset=True,
            embeddings=embeddings,
        )
        print(f"Ingested {len(chunks)} chunks from {DEFAULT_PDF_PATH.name}.")
    else:
        vector_store = get_vector_store(
            embeddings,
            persist_directory=DEFAULT_DB_PATH,
            collection_name=DEFAULT_COLLECTION_NAME,
        )
        if vector_store._collection.count() == 0:
            vector_store, chunks = ingest_pdf(
                pdf_path=DEFAULT_PDF_PATH,
                persist_directory=DEFAULT_DB_PATH,
                collection_name=DEFAULT_COLLECTION_NAME,
                reset=False,
                embeddings=embeddings,
            )
            print(f"Auto-ingested {len(chunks)} chunks from {DEFAULT_PDF_PATH.name}.")

    llm = get_llm()
    print("\n================================")
    print("     COMPANY RAG CHATBOT")
    print("================================")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("You: ")
        if question.lower().strip() == "exit":
            print("Chatbot stopped.")
            break

        docs, chunk_ids = retrieve_documents(vector_store, question, k=k)
        if not docs:
            print("Bot: Information not found in the PDF.\n")
            continue

        context = format_context(docs)
        answer = generate_answer(llm, context, question)
        print("\nBot:", answer)
        print("\nSources:")
        for doc, cid in zip(docs, chunk_ids):
            page = doc.metadata.get("page", "Unknown")
            page_label = page + 1 if isinstance(page, int) else page
            print(f"- {cid} (PDF page: {page_label})")
        print("\n" + "-" * 40 + "\n")


def main() -> None:
    """Dispatch between Streamlit web UI and terminal CLI."""
    if _is_streamlit_runtime():
        run_streamlit_app()
        return

    parser = argparse.ArgumentParser(description="Run the DAY 1 modular RAG app.")
    parser.add_argument("--ingest", action="store_true", help="Re-ingest PDF before chatting")
    parser.add_argument("--k", type=int, default=5, help="Top-k chunks to retrieve (default: 5)")
    args = parser.parse_args()
    run_cli_app(ingest=args.ingest, k=args.k)


if __name__ == "__main__":
    main()
