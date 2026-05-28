"""
rag_pipeline.py
---------------
High-level pipeline that wires together pdf_processor, vector_store,
and llm into a single callable function.

Usage (programmatic):
    from rag_pipeline import process_and_answer
    answer = process_and_answer("report.pdf", "What are the key findings?")

Usage (CLI):
    python rag_pipeline.py report.pdf "What are the key findings?"
"""

import sys
import time
from typing import Optional

from pdf_processor import extract_text_from_pdf, split_into_chunks
from vector_store import build_faiss_index, retrieve_similar_chunks
from llm import get_gemini_response


def process_and_answer(
    pdf_path: str,
    question: str,
    top_k: int = 4,
    verbose: bool = False,
) -> str:
    """
    End-to-end RAG pipeline: PDF → chunks → FAISS index → Gemini answer.

    Args:
        pdf_path : Absolute or relative path to the PDF file.
        question : The natural-language question to answer.
        top_k    : Number of most-relevant chunks to pass to the LLM (default 4).
        verbose  : If True, prints progress steps to stdout.

    Returns:
        The answer string produced by Gemini, grounded in the PDF content.

    Raises:
        FileNotFoundError : If the PDF path does not exist.
        ValueError        : If the question is empty or the PDF has no extractable text.
        RuntimeError      : If the Gemini API call fails.
    """

    def log(msg: str) -> None:
        if verbose:
            print(f"[rag_pipeline] {msg}")

    # ── Step 1: Validate inputs ────────────────────────────────────────────────
    import os
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path!r}")
    if not question or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    # ── Step 2: Extract text from PDF ──────────────────────────────────────────
    log(f"Extracting text from '{pdf_path}' …")
    t0 = time.perf_counter()
    raw_text = extract_text_from_pdf(pdf_path)

    if not raw_text or not raw_text.strip():
        raise ValueError(
            "No extractable text found in the PDF. "
            "The file may be scanned or image-only."
        )
    log(f"Extracted {len(raw_text):,} characters  ({time.perf_counter()-t0:.2f}s)")

    # ── Step 3: Split into chunks ──────────────────────────────────────────────
    log("Splitting text into chunks …")
    t1 = time.perf_counter()
    chunks = split_into_chunks(raw_text)

    if not chunks:
        raise ValueError("Text splitting produced zero chunks. Check pdf_processor settings.")
    log(f"Created {len(chunks)} chunks  ({time.perf_counter()-t1:.2f}s)")

    # ── Step 4: Build FAISS index ──────────────────────────────────────────────
    log("Building FAISS vector index …")
    t2 = time.perf_counter()
    index = build_faiss_index(chunks)
    log(f"Index ready  ({time.perf_counter()-t2:.2f}s)")

    # ── Step 5: Retrieve relevant chunks ──────────────────────────────────────
    log(f"Retrieving top-{top_k} chunks for: {question!r} …")
    t3 = time.perf_counter()
    relevant_chunks = retrieve_similar_chunks(
        query=question,
        index=index,
        chunks=chunks,
        top_k=top_k,
    )
    log(f"Retrieved {len(relevant_chunks)} chunks  ({time.perf_counter()-t3:.2f}s)")

    # ── Step 6: Generate answer with Gemini ───────────────────────────────────
    log("Calling Gemini API …")
    t4 = time.perf_counter()
    answer = get_gemini_response(question=question, context_chunks=relevant_chunks)
    log(f"Answer received  ({time.perf_counter()-t4:.2f}s)")

    total = time.perf_counter() - t0
    log(f"Pipeline complete in {total:.2f}s total.")

    return answer


# ── CLI entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python rag_pipeline.py <pdf_path> <question>")
        print('Example: python rag_pipeline.py report.pdf "What are the main conclusions?"')
        sys.exit(1)

    pdf_path_arg = sys.argv[1]
    question_arg = " ".join(sys.argv[2:])  # handles multi-word questions without quotes

    try:
        result = process_and_answer(pdf_path_arg, question_arg, verbose=True)
        print("\n── Answer ─────────────────────────────────────────────")
        print(result)
        print("───────────────────────────────────────────────────────")
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        sys.exit(1)
