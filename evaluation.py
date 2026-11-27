"""Evaluate the modular DAY 1 RAG pipeline with Hit Rate@K and MRR@K."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from embedding_generator import get_embeddings
from pdf_loader import DATA_DIR, DEFAULT_PDF_PATH
from retrieval import retrieve_documents
from vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DB_PATH,
    get_vector_store,
    ingest_pdf,
)

DEFAULT_DATASET_PATH = DATA_DIR / "eval_dataset.json"


@dataclass
class QueryEvalResult:
    """Retrieval evaluation result for one benchmark query."""

    id: str
    question: str
    expected_page: int
    hit: bool
    hit_at_k: int
    first_hit_rank: Optional[int]
    retrieved_ids: List[str]
    retrieved_pages: List[Optional[int]]
    matched_snippet: Optional[str]


def hit_rate_at_k(
    retrieved_ids: Sequence[Any],
    relevant_ids: Iterable[Any],
    k: int = 5,
) -> int:
    """
    Checks whether at least one relevant document
    appears in the top K retrieved documents.
    """
    if k <= 0:
        return 0
    top_k = list(retrieved_ids)[:k]
    relevant_set = set(relevant_ids)
    return int(any(doc_id in relevant_set for doc_id in top_k))


def normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase text for resilient substring matching."""
    return " ".join((text or "").split()).lower()


def extract_page_number(doc: Any) -> Optional[int]:
    """Convert 0-based PyPDFLoader metadata['page'] to 1-based PDF page number."""
    metadata = getattr(doc, "metadata", None) or {}
    raw_page = metadata.get("page")
    if isinstance(raw_page, int):
        return raw_page + 1
    return None


def is_chunk_hit(
    doc: Any,
    *,
    expected_page: Optional[int],
    expected_snippets: Sequence[str],
    match_mode: str = "page_and_snippet",
) -> Optional[str]:
    """Return the matched snippet (or 'page-match') if doc satisfies the hit criteria."""
    doc_page = extract_page_number(doc)
    page_ok = expected_page is None or doc_page == expected_page

    if match_mode == "page_only":
        return "page-match" if page_ok else None

    norm_content = normalize_text(getattr(doc, "page_content", "") or "")
    matched = next(
        (s for s in expected_snippets if normalize_text(s) in norm_content),
        None,
    )
    if match_mode == "snippet_only":
        return matched
    return matched if (page_ok and matched is not None) else None


def evaluate_query(
    item: Dict[str, Any],
    retrieved_docs: Sequence[Any],
    retrieved_ids: Optional[Sequence[str]] = None,
    *,
    k: int = 5,
    match_mode: str = "page_and_snippet",
) -> QueryEvalResult:
    """Evaluate top-k retrieved chunks for a single query using hit_rate_at_k."""
    cutoff = max(k, 0)
    top_docs = list(retrieved_docs)[:cutoff]
    ids = (
        list(retrieved_ids)[:cutoff]
        if retrieved_ids is not None
        else [
            str(getattr(doc, "id", None) or f"rank_{idx}")
            for idx, doc in enumerate(top_docs, start=1)
        ]
    )
    retrieved_pages = [extract_page_number(doc) for doc in top_docs]

    expected_page = item.get("expected_page")
    expected_snippets = item.get("expected_snippets") or []
    explicit_relevant_ids = item.get("relevant_ids") or []

    relevant_ids: List[str] = []
    first_rank: Optional[int] = None
    matched_snippet: Optional[str] = None

    if match_mode == "id":
        relevant_set = set(str(rid) for rid in explicit_relevant_ids)
        relevant_ids = list(relevant_set)
        for idx, doc_id in enumerate(ids, start=1):
            if doc_id in relevant_set:
                first_rank = idx
                matched_snippet = doc_id
                break
    else:
        for idx, (doc_id, doc) in enumerate(zip(ids, top_docs), start=1):
            match = is_chunk_hit(
                doc,
                expected_page=expected_page,
                expected_snippets=expected_snippets,
                match_mode=match_mode,
            )
            if match is not None:
                relevant_ids.append(doc_id)
                if first_rank is None:
                    first_rank = idx
                    matched_snippet = match

    hit_flag = hit_rate_at_k(ids, relevant_ids, k=k)
    return QueryEvalResult(
        id=str(item.get("id", "")),
        question=str(item["question"]),
        expected_page=int(expected_page) if expected_page is not None else -1,
        hit=bool(hit_flag),
        hit_at_k=hit_flag,
        first_hit_rank=first_rank,
        retrieved_ids=ids,
        retrieved_pages=retrieved_pages,
        matched_snippet=matched_snippet,
    )


def compute_metrics(results: Iterable[QueryEvalResult], k: int = 5) -> Dict[str, Any]:
    """Compute overall Hit Rate@K and MRR@K across evaluated queries."""
    items = list(results)
    total = len(items)
    if total == 0:
        return {"k": k, "total_queries": 0, "hits": 0, "hit_rate": 0.0, "mrr": 0.0}

    hits = sum(r.hit_at_k for r in items)
    reciprocal_sum = sum(
        (1.0 / r.first_hit_rank) for r in items if r.first_hit_rank is not None
    )
    return {
        "k": k,
        "total_queries": total,
        "hits": hits,
        "hit_rate": hits / total,
        "mrr": reciprocal_sum / total,
    }


def inspect_retrieved_chunks(
    retrieved_docs: Sequence[Any],
    retrieved_ids: Sequence[str],
) -> None:
    """Print each retrieved chunk ID and content for manual inspection."""
    for i, doc in enumerate(retrieved_docs):
        chunk_id = retrieved_ids[i]
        print("\nChunk ID:", chunk_id)
        print("Content:")
        print(doc)
        print("-" * 70)


def ensure_vector_store(
    *,
    pdf_path: Path = DEFAULT_PDF_PATH,
    db_dir: Path = DEFAULT_DB_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    rebuild: bool = False,
) -> Any:
    """Return a populated Chroma vector store, ingesting the PDF if missing or rebuild=True."""
    embeddings = get_embeddings()
    if rebuild:
        vector_store, chunks = ingest_pdf(
            pdf_path=pdf_path,
            persist_directory=db_dir,
            collection_name=collection_name,
            reset=True,
            embeddings=embeddings,
        )
        print(
            f"Ingested {len(chunks)} chunks into '{collection_name}' at '{db_dir}'."
        )
        return vector_store

    vector_store = get_vector_store(
        embeddings,
        persist_directory=db_dir,
        collection_name=collection_name,
    )
    existing_count = vector_store._collection.count()
    if existing_count == 0:
        vector_store, chunks = ingest_pdf(
            pdf_path=pdf_path,
            persist_directory=db_dir,
            collection_name=collection_name,
            reset=False,
            embeddings=embeddings,
        )
        print(
            f"Ingested {len(chunks)} chunks into '{collection_name}' at '{db_dir}'."
        )
    else:
        print(
            f"Using existing Chroma collection '{collection_name}' "
            f"with {existing_count} chunks."
        )
    return vector_store


def run_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    pdf_path: Path = DEFAULT_PDF_PATH,
    db_dir: Path = DEFAULT_DB_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    k: int = 5,
    match_mode: str = "page_and_snippet",
    rebuild: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run Hit Rate@K evaluation across the dataset and return a structured report."""
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    vector_store = ensure_vector_store(
        pdf_path=pdf_path,
        db_dir=db_dir,
        collection_name=collection_name,
        rebuild=rebuild,
    )

    results: List[QueryEvalResult] = []
    for item in dataset:
        retrieved_docs, retrieved_ids = retrieve_documents(
            vector_store,
            item["question"],
            k=k,
        )
        if verbose:
            print(f"\nQuery [{item['id']}]: {item['question']}")
            inspect_retrieved_chunks(retrieved_docs, retrieved_ids)

        results.append(
            evaluate_query(
                item,
                retrieved_docs,
                retrieved_ids=retrieved_ids,
                k=k,
                match_mode=match_mode,
            )
        )

    summary = compute_metrics(results, k=k)
    return {
        "summary": summary,
        "match_mode": match_mode,
        "collection": collection_name,
        "results": [asdict(r) for r in results],
    }


def print_report(report: Dict[str, Any]) -> None:
    """Print a concise Hit Rate@K summary table."""
    summary = report["summary"]
    k = summary["k"]
    print(f"\n=== RAG Retrieval Evaluation (Hit Rate@{k}) ===")
    print(f"Collection : {report['collection']}")
    print(f"Match mode : {report['match_mode']}")
    print(f"Queries    : {summary['total_queries']}")
    print(f"Hits@{k}     : {summary['hits']} / {summary['total_queries']}")
    print(f"Hit Rate@{k} : {summary['hit_rate']:.2%}")
    print(f"MRR@{k}      : {summary['mrr']:.4f}\n")

    print(f"{'ID':<5} {'Status':<6} {'Rank':<5} {'ExpPg':<6} {'Top-K Pages':<20} Question")
    print("-" * 92)
    for row in report["results"]:
        status = "HIT" if row["hit"] else "MISS"
        rank = str(row["first_hit_rank"]) if row["first_hit_rank"] is not None else "-"
        pages = ",".join(str(p) if p is not None else "?" for p in row["retrieved_pages"])
        print(
            f"{row['id']:<5} {status:<6} {rank:<5} {row['expected_page']:<6} "
            f"{pages:<20} {row['question']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DAY 1 RAG with Hit Rate@K.")
    parser.add_argument("--k", type=int, default=5, help="Top-k chunks to retrieve (default: 5)")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF_PATH, help="Source PDF path")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Eval JSON path")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_PATH, help="ChromaDB directory")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME, help="Chroma collection name")
    parser.add_argument(
        "--match-mode",
        choices=("page_and_snippet", "page_only", "snippet_only", "id"),
        default="page_and_snippet",
        help="How a retrieved chunk counts as relevant",
    )
    parser.add_argument("--rebuild", action="store_true", help="Rebuild Chroma collection from PDF")
    parser.add_argument("--verbose", action="store_true", help="Print retrieved chunk IDs & content")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        pdf_path=args.pdf,
        db_dir=args.db_dir,
        collection_name=args.collection,
        k=args.k,
        match_mode=args.match_mode,
        rebuild=args.rebuild,
        verbose=args.verbose,
    )
    print_report(report)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
