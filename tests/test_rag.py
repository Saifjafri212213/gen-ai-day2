"""Unit tests for the modular RAG pipeline and Hit Rate@5 evaluator."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from langchain_core.documents import Document
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evaluation import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    compute_metrics,
    evaluate_query,
    hit_rate_at_k,
    is_chunk_hit,
    normalize_text,
)
from llm import build_rag_prompt, generate_answer  # noqa: E402
from pdf_loader import DEFAULT_PDF_PATH  # noqa: E402
from retrieval import format_context, retrieve_documents  # noqa: E402
from text_chunker import chunk_documents  # noqa: E402
from text_cleaner import clean_documents, clean_text  # noqa: E402


def _doc(page_zero_based: int, text: str, doc_id: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(id=doc_id, page_content=text, metadata={"page": page_zero_based})


class ModularRagTests(unittest.TestCase):
    def test_text_cleaner_and_chunker_pipeline(self) -> None:
        raw = "\x7f Standard\u00a0hours   are 9:30 AM.\n\n\n\n\x7f Lunch is 60 minutes."
        cleaned = clean_text(raw)
        self.assertNotIn("\x7f", cleaned)
        self.assertIn("- Standard hours are 9:30 AM.", cleaned)

        docs = clean_documents([Document(page_content=raw, metadata={"page": 1})])
        self.assertEqual(len(docs), 1)
        chunks = chunk_documents(docs, chunk_size=50, chunk_overlap=10)
        self.assertGreaterEqual(len(chunks), 2)

    def test_retrieve_documents_and_llm_prompt(self) -> None:
        sample_docs = [
            Document(id="doc_chunk_0", page_content="Notice period is 60 days.", metadata={"page": 3}),
            Document(id="doc_chunk_1", page_content="WFH limit is 8 days.", metadata={"page": 2}),
        ]

        class _FakeRetriever:
            def invoke(self, _query: str):
                return sample_docs

        class _FakeStore:
            def as_retriever(self, search_kwargs):
                self.kwargs = search_kwargs
                return _FakeRetriever()

        docs, ids = retrieve_documents(_FakeStore(), "What is the notice period?", k=5)
        self.assertEqual(ids, ["doc_chunk_0", "doc_chunk_1"])
        context = format_context(docs)
        self.assertIn("Notice period is 60 days.", context)

        prompt = build_rag_prompt(context, "What is the notice period?")
        self.assertIn("Information not found in the PDF.", prompt)

        fake_llm = SimpleNamespace(invoke=lambda p: SimpleNamespace(content=f"OK:{len(p)}"))
        self.assertTrue(generate_answer(fake_llm, context, "Notice?").startswith("OK:"))

    def test_hit_rate_at_k_and_id_mode(self) -> None:
        self.assertEqual(hit_rate_at_k(["c1", "c2", "c3", "c4", "c5", "c6"], ["c5"], k=5), 1)
        self.assertEqual(hit_rate_at_k(["c1", "c2", "c3", "c4", "c5", "c6"], ["c6"], k=5), 0)
        self.assertEqual(hit_rate_at_k(["c1"], ["c1"], k=0), 0)

        item = {"id": "id_q", "question": "Notice?", "relevant_ids": ["doc_chunk_13"]}
        docs = [
            _doc(0, "page 1", doc_id="doc_chunk_0"),
            _doc(3, "notice period 60 days", doc_id="doc_chunk_13"),
        ]
        res = evaluate_query(item, docs, retrieved_ids=["doc_chunk_0", "doc_chunk_13"], k=5, match_mode="id")
        self.assertEqual(res.hit_at_k, 1)
        self.assertEqual(res.first_hit_rank, 2)

    def test_page_and_snippet_matching_ignores_page_5(self) -> None:
        item = {
            "id": "q03",
            "question": "How many PL days are available?",
            "expected_page": 2,
            "expected_snippets": ["18 days"],
        }
        docs = [
            _doc(4, "Suggested test questions: How many PL days are available?", doc_id="doc_chunk_16"),
            _doc(1, "Privilege Leave (PL) 18 days", doc_id="doc_chunk_2"),
        ]
        self.assertIsNone(is_chunk_hit(docs[0], expected_page=2, expected_snippets=["18 days"]))
        res = evaluate_query(item, docs, k=5)
        self.assertTrue(res.hit)
        self.assertEqual(res.first_hit_rank, 2)

        metrics = compute_metrics([res], k=5)
        self.assertEqual(metrics["hits"], 1)
        self.assertAlmostEqual(metrics["hit_rate"], 1.0)

    def test_eval_dataset_matches_pdf_ground_truth(self) -> None:
        dataset = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
        reader = PdfReader(str(DEFAULT_PDF_PATH))
        for item in dataset:
            page_num = item["expected_page"]
            page_text = normalize_text(reader.pages[page_num - 1].extract_text() or "")
            for snippet in item["expected_snippets"]:
                self.assertIn(normalize_text(snippet), page_text)


if __name__ == "__main__":
    unittest.main()
