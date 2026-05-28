"""
pdf_processor.py
-----------------
Handles PDF reading and text chunking for the RAG pipeline.

Steps:
  1. Open the PDF using PyMuPDF (fitz)
  2. Extract text from every page
  3. Split the full text into overlapping chunks
  4. Return the list of chunks
"""

import fitz  # PyMuPDF


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Opens a PDF file and extracts all text from every page.

    Args:
        pdf_path (str): Path to the PDF file.

    Returns:
        str: Full extracted text from the PDF.

    Raises:
        FileNotFoundError: If the PDF file doesn't exist at the given path.
        ValueError: If the PDF has no extractable text (e.g. scanned image PDF).
        Exception: For any other PyMuPDF related errors.
    """

    try:
        # Open the PDF document
        doc = fitz.open(pdf_path)

    except FileNotFoundError:
        raise FileNotFoundError(f"PDF file not found at path: '{pdf_path}'")

    except Exception as e:
        raise Exception(f"Failed to open PDF: {e}")

    full_text = ""

    try:
        # Loop through every page and extract text
        for page_number in range(len(doc)):
            page = doc[page_number]

            # get_text() returns plain text from the page
            page_text = page.get_text()
            full_text += page_text + "\n"  # add newline between pages

    except Exception as e:
        raise Exception(f"Error reading page {page_number + 1}: {e}")

    finally:
        doc.close()  # Always close the document to free memory

    # Strip leading/trailing whitespace from the full text
    full_text = full_text.strip()

    # Check if any text was actually extracted
    if not full_text:
        raise ValueError(
            "No text could be extracted from this PDF. "
            "It might be a scanned/image-based PDF. "
            "Consider using an OCR tool like pytesseract."
        )

    return full_text


def split_text_into_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Splits a long string of text into overlapping word-based chunks.

    Why overlapping?
    → So that context at the boundary of two chunks isn't lost.
    → e.g. a sentence split across chunk 1 and chunk 2 is still
      fully captured in at least one chunk.

    Args:
        text       (str): The full text to split.
        chunk_size (int): Number of words per chunk. Default: 500.
        overlap    (int): Number of words to repeat from previous chunk. Default: 50.

    Returns:
        list[str]: A list of text chunks.

    Raises:
        ValueError: If chunk_size or overlap are invalid values.
    """

    # Validate inputs
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")

    if overlap < 0:
        raise ValueError(f"overlap cannot be negative, got {overlap}")

    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be smaller than chunk_size ({chunk_size})"
        )

    # Split the full text into individual words
    words = text.split()

    if not words:
        return []  # Return empty list if there's nothing to chunk

    chunks = []
    start = 0  # Starting word index for the current chunk

    while start < len(words):
        # End index of this chunk (won't exceed total word count)
        end = min(start + chunk_size, len(words))

        # Slice the words and join them back into a string
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        # If we've reached the end of the text, stop
        if end == len(words):
            break

        # Move start forward by (chunk_size - overlap)
        # This ensures the next chunk repeats the last `overlap` words
        start += chunk_size - overlap

    return chunks


# Alias used by app.py and rag_pipeline.py
split_into_chunks = split_text_into_chunks


def process_pdf(pdf_path: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Main function — full pipeline for a single PDF file.

    Combines extract_text_from_pdf() and split_text_into_chunks()
    into one easy call used by rag_pipeline.py.

    Args:
        pdf_path   (str): Path to the PDF file.
        chunk_size (int): Words per chunk. Default: 500.
        overlap    (int): Overlapping words between chunks. Default: 50.

    Returns:
        list[str]: List of text chunks ready for embedding.
    """

    print(f"[pdf_processor] Reading PDF: {pdf_path}")

    # Step 1: Extract all text from the PDF
    full_text = extract_text_from_pdf(pdf_path)
    print(f"[pdf_processor] Extracted {len(full_text.split())} words from PDF.")

    # Step 2: Split into overlapping chunks
    chunks = split_text_into_chunks(full_text, chunk_size, overlap)
    print(f"[pdf_processor] Created {len(chunks)} chunks "
          f"(size={chunk_size}, overlap={overlap}).")

    return chunks


# ── Quick test ──────────────────────────────────────────────────────────────
# Run this file directly to test it: python pdf_processor.py
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_processor.py <path_to_pdf>")
        sys.exit(1)

    pdf_file = sys.argv[1]

    try:
        chunks = process_pdf(pdf_file)
        print(f"\n✅ Success! Total chunks: {len(chunks)}")
        print("\n--- Preview of Chunk 1 ---")
        print(chunks[0])
        print("\n--- Preview of Chunk 2 ---")
        print(chunks[1] if len(chunks) > 1 else "(only one chunk)")

    except Exception as e:
        print(f"\n❌ Error: {e}")
