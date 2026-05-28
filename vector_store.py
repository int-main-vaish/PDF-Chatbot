"""
vector_store.py
----------------
Handles text embeddings and FAISS vector storage for the RAG pipeline.

Steps:
  1. Load the sentence-transformer model (all-MiniLM-L6-v2)
  2. Convert text chunks into numerical embeddings (vectors)
  3. Store embeddings in a FAISS index for fast similarity search
  4. Search the index with a query and return the top-k relevant chunks
  5. Save / Load the FAISS index to/from disk
"""

import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


# ── Constants ────────────────────────────────────────────────────────────────

# The model we use to convert text → vectors
# all-MiniLM-L6-v2 is lightweight (~80MB), fast, and great for semantic search
MODEL_NAME = "all-MiniLM-L6-v2"

# Dimension of the embeddings produced by this model (fixed at 384)
EMBEDDING_DIM = 384

# Default paths to save the FAISS index and chunk metadata
DEFAULT_INDEX_PATH  = "data/faiss_index/index.faiss"
DEFAULT_CHUNKS_PATH = "data/faiss_index/chunks.json"


# ── Cached model singleton ───────────────────────────────────────────────────
_cached_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Return the embedding model, loading it once and caching."""
    global _cached_model
    if _cached_model is None:
        _cached_model = load_embedding_model()
    return _cached_model


# ── Model Loader ─────────────────────────────────────────────────────────────

def load_embedding_model() -> SentenceTransformer:
    """
    Loads the sentence-transformer model.
    Downloads it automatically on first run (~80MB), cached after that.

    Returns:
        SentenceTransformer: The loaded embedding model.
    """
    print(f"[vector_store] Loading embedding model: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    print(f"[vector_store] Model loaded successfully.")
    return model


# ── Build Index ───────────────────────────────────────────────────────────────

def build_faiss_index(
    chunks: list[str],
    model: SentenceTransformer | None = None,
) -> faiss.IndexFlatL2:
    """
    Converts text chunks into embeddings and stores them in a FAISS index.

    Why FAISS?
    → FAISS (Facebook AI Similarity Search) lets us find the most
      semantically similar chunks to a query in milliseconds,
      even with thousands of chunks.

    Why IndexFlatL2?
    → L2 = Euclidean distance. Simple and accurate for small datasets.
      For 10,000+ chunks, switch to IndexIVFFlat for speed.

    Args:
        chunks (list[str])       : List of text chunks from pdf_processor.py
        model  (SentenceTransformer, optional): Loaded embedding model.
            If None the cached singleton is used.

    Returns:
        faiss.IndexFlatL2 : The FAISS index with all embeddings stored.

    Raises:
        ValueError: If chunks list is empty.
    """

    if not chunks:
        raise ValueError("Cannot build FAISS index — chunks list is empty.")

    if model is None:
        model = _get_model()

    print(f"[vector_store] Embedding {len(chunks)} chunks ...")

    # Convert all chunks to embeddings
    # Returns a 2D numpy array of shape (num_chunks, 384)
    # show_progress_bar=True prints a nice progress bar in terminal
    embeddings = model.encode(
        chunks,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # FAISS requires float32 specifically
    embeddings = embeddings.astype(np.float32)

    # Create a flat L2 FAISS index with the correct embedding dimension
    index = faiss.IndexFlatL2(EMBEDDING_DIM)

    # Add all embeddings to the index in one shot
    index.add(embeddings)

    print(f"[vector_store] FAISS index built with {index.ntotal} vectors.")

    return index


# ── Search ────────────────────────────────────────────────────────────────────

def retrieve_similar_chunks(
    query: str,
    index: faiss.IndexFlatL2,
    chunks: list[str],
    top_k: int = 3,
    model: SentenceTransformer | None = None,
) -> list[str]:
    """
    Finds the top-k most relevant chunks for a given query.

    How it works:
      1. Embed the query using the same model
      2. Search FAISS for the nearest vectors (lowest L2 distance)
      3. Return the original text chunks at those positions

    Args:
        query  (str)                : The user's question
        index  (faiss.IndexFlatL2) : The FAISS index
        chunks (list[str])          : Original text chunks (parallel to index)
        top_k  (int)                : Number of chunks to retrieve. Default: 3
        model  (SentenceTransformer, optional): Embedding model.
            If None the cached singleton is used.

    Returns:
        list[str]: Top-k most relevant text chunks.

    Raises:
        ValueError: If query is empty or index has no vectors.
    """

    if not query.strip():
        raise ValueError("Query string cannot be empty.")

    if index.ntotal == 0:
        raise ValueError("FAISS index is empty. Please build the index first.")

    if model is None:
        model = _get_model()

    # Make sure top_k doesn't exceed the number of stored chunks
    top_k = min(top_k, index.ntotal)

    # Embed the query — shape: (1, 384)
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    ).astype(np.float32)

    # Search the index
    # distances → L2 distances to each result (lower = more similar)
    # indices   → positions of the top-k chunks in the original list
    distances, indices = index.search(query_embedding, top_k)

    # Retrieve the actual text chunks using the returned indices
    results = []
    for i, idx in enumerate(indices[0]):
        if idx == -1:
            # FAISS returns -1 if fewer results than top_k exist
            continue
        results.append(chunks[idx])
        print(f"[vector_store] Match {i+1}: chunk #{idx} "
              f"(distance: {distances[0][i]:.4f})")

    return results


# backward-compatible alias
search_index = retrieve_similar_chunks


# ── Save ──────────────────────────────────────────────────────────────────────

def save_index(
    index: faiss.IndexFlatL2,
    chunks: list[str],
    index_path: str  = DEFAULT_INDEX_PATH,
    chunks_path: str = DEFAULT_CHUNKS_PATH
) -> None:
    """
    Saves the FAISS index and chunks list to disk.

    Why save?
    → So we don't re-embed the PDF every time the app restarts.
      Load once, reuse forever (until a new PDF is uploaded).

    Args:
        index       (faiss.IndexFlatL2): The FAISS index to save
        chunks      (list[str])         : The text chunks to save
        index_path  (str)               : Path for .faiss file
        chunks_path (str)               : Path for .json file

    Raises:
        IOError: If files cannot be written.
    """

    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(index_path), exist_ok=True)

    # Save the FAISS binary index
    faiss.write_index(index, index_path)
    print(f"[vector_store] FAISS index saved → {index_path}")

    # Save the chunks as JSON (we need these to map results back to text)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"[vector_store] Chunks saved       → {chunks_path}")


# ── Load ──────────────────────────────────────────────────────────────────────

def load_index(
    index_path: str  = DEFAULT_INDEX_PATH,
    chunks_path: str = DEFAULT_CHUNKS_PATH
) -> tuple[faiss.IndexFlatL2, list[str]]:
    """
    Loads a saved FAISS index and chunks list from disk.

    Args:
        index_path  (str): Path to the .faiss file
        chunks_path (str): Path to the .json file

    Returns:
        tuple:
            - faiss.IndexFlatL2 : Loaded FAISS index
            - list[str]         : Loaded text chunks

    Raises:
        FileNotFoundError: If either file doesn't exist.
    """

    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"FAISS index not found at '{index_path}'. "
            "Please process a PDF first."
        )

    if not os.path.exists(chunks_path):
        raise FileNotFoundError(
            f"Chunks file not found at '{chunks_path}'. "
            "Please process a PDF first."
        )

    # Load the FAISS index from binary file
    index = faiss.read_index(index_path)
    print(f"[vector_store] FAISS index loaded ← {index_path} "
          f"({index.ntotal} vectors)")

    # Load the chunks from JSON
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"[vector_store] Chunks loaded      ← {chunks_path} "
          f"({len(chunks)} chunks)")

    return index, chunks


# ── Index Exists Check ────────────────────────────────────────────────────────

def index_exists(
    index_path: str  = DEFAULT_INDEX_PATH,
    chunks_path: str = DEFAULT_CHUNKS_PATH
) -> bool:
    """
    Quick check — returns True if saved index files exist on disk.
    Used by rag_pipeline.py to skip re-processing if index already exists.

    Args:
        index_path  (str): Path to the .faiss file
        chunks_path (str): Path to the .json file

    Returns:
        bool: True if both files exist, False otherwise.
    """
    return os.path.exists(index_path) and os.path.exists(chunks_path)


# ── Quick Test ────────────────────────────────────────────────────────────────
# Run directly to test: python vector_store.py

if __name__ == "__main__":

    # Sample chunks to test with
    sample_chunks = [
        "Machine learning is a subset of artificial intelligence that enables computers to learn from data.",
        "Python is widely used in data science and machine learning due to its simple syntax and rich libraries.",
        "FAISS is a library developed by Facebook AI for efficient similarity search in high-dimensional spaces.",
        "Neural networks are inspired by the human brain and consist of layers of interconnected neurons.",
        "Natural language processing allows computers to understand and generate human language.",
        "Deep learning models require large amounts of data and significant computing power to train.",
    ]

    # Build index (model loaded automatically)
    index = build_faiss_index(sample_chunks)

    # Save to disk
    save_index(index, sample_chunks)

    # Load back from disk
    loaded_index, loaded_chunks = load_index()

    # Search test
    query = "What is FAISS used for?"
    print(f"\n[TEST] Query: '{query}'")
    results = retrieve_similar_chunks(query, loaded_index, loaded_chunks, top_k=3)

    print("\n── Top Matching Chunks ──")
    for i, chunk in enumerate(results, 1):
        print(f"\n[{i}] {chunk}")

    print("\n✅ vector_store.py test passed!")
