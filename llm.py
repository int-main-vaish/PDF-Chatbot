import os
import requests
import google.generativeai as genai
from typing import List, Tuple


# ── Ollama helpers ─────────────────────────────────────────────────────────────

def check_ollama_available() -> Tuple[bool, List[str]]:
    """
    Check if Ollama is running locally and return available model names.

    Returns:
        A tuple of (is_running, model_names).
        - is_running: True if the Ollama server responded on localhost:11434.
        - model_names: List of installed model name strings (e.g. ["llama3:latest"]).
    """
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            data = response.json()
            models = [m["name"] for m in data.get("models", [])]
            return True, models
        return False, []
    except Exception:
        return False, []


def get_ollama_response(
    question: str,
    context_chunks: List[str],
    model_name: str = "llama3",
) -> str:
    """
    Generate an answer to a question using a local Ollama model,
    grounded in the provided context chunks.

    Args:
        question: The user's question string.
        context_chunks: A list of relevant text chunks retrieved from the vector store.
        model_name: The Ollama model to use (e.g. "llama3:latest", "mistral:latest").

    Returns:
        The model's response as a string.

    Raises:
        ValueError: If inputs are invalid.
        RuntimeError: If the Ollama API call fails.
    """
    # --- Validate inputs ---
    if not question or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    if not context_chunks:
        raise ValueError("At least one context chunk must be provided.")

    # --- Build the prompt ---
    combined_context = "\n\n".join(
        f"[Chunk {i + 1}]:\n{chunk.strip()}"
        for i, chunk in enumerate(context_chunks)
        if chunk.strip()
    )

    prompt = (
        "Answer the question based only on the context below. "
        "If the answer cannot be found in the context, say: "
        "'I could not find an answer based on the provided document.'\n\n"
        f"Context:\n{combined_context}\n\n"
        f"Question: {question}"
    )

    # --- Call Ollama API ---
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
            },
            timeout=120,
        )
        if response.status_code == 500:
            try:
                err_data = response.json()
                err_msg = err_data.get("error", "")
                if "requires more system memory" in err_msg:
                    raise RuntimeError(f"OLLAMA_MEMORY_LIMIT: {err_msg}")
            except RuntimeError:
                raise
            except Exception:
                pass

        response.raise_for_status()

        result = response.json()
        answer = result.get("response", "").strip()

        if not answer:
            raise RuntimeError("Ollama returned an empty response.")

        return answer

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Could not connect to Ollama. Make sure Ollama is running "
            "(look for the 🦙 icon in your system tray)."
        )
    except requests.exceptions.Timeout:
        raise RuntimeError(
            "Ollama took too long to respond. The model may be loading "
            "for the first time — please try again in a moment."
        )
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(
            f"An error occurred while calling Ollama: {e}"
        ) from e


# ── Gemini ─────────────────────────────────────────────────────────────────────

def get_gemini_response(question: str, context_chunks: List[str], api_key: str = None) -> str:
    """
    Generate an answer to a question using Gemini, grounded in the provided context chunks.

    Args:
        question: The user's question string.
        context_chunks: A list of relevant text chunks retrieved from the vector store.
        api_key: User-provided Gemini API key (optional).

    Returns:
        Gemini's response as a string.

    Raises:
        ValueError: If the API key is missing or inputs are invalid.
        RuntimeError: If the Gemini API call fails.
    """
    # --- Validate inputs ---
    if not question or not question.strip():
        raise ValueError("Question must be a non-empty string.")
    if not context_chunks:
        raise ValueError("At least one context chunk must be provided.")

    # --- Configure Gemini API ---
    key_to_use = api_key or os.getenv("GEMINI_API_KEY")
    if not key_to_use:
        raise ValueError(
            "GEMINI_API_KEY environment variable is not set. "
            "Please set it before running the application."
        )
    genai.configure(api_key=key_to_use)

    # --- Build the prompt ---
    combined_context = "\n\n".join(
        f"[Chunk {i + 1}]:\n{chunk.strip()}"
        for i, chunk in enumerate(context_chunks)
        if chunk.strip()
    )

    prompt = (
        "Answer the question based only on the context below. "
        "If the answer cannot be found in the context, say: "
        "'I could not find an answer based on the provided document.'\n\n"
        f"Context:\n{combined_context}\n\n"
        f"Question: {question}"
    )

    # --- Call Gemini API ---
    try:
        model = genai.GenerativeModel(model_name="gemini-2.5-flash")
        response = model.generate_content(prompt)

        # Extract text safely
        if not response or not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.text.strip()

    except RuntimeError:
        raise  # re-raise our own RuntimeError above
    except Exception as e:
        raise RuntimeError(
            f"An error occurred while calling the Gemini API: {e}"
        ) from e


# ── Optional: quick smoke test ────────────────────────────────────────────────
if __name__ == "__main__":
    sample_chunks = [
        "The water cycle describes how water evaporates from the surface, rises into the atmosphere, "
        "condenses into clouds, and falls back as precipitation.",
        "Evaporation is the process by which liquid water becomes water vapor. "
        "It is driven primarily by solar energy.",
    ]
    sample_question = "What drives evaporation in the water cycle?"

    # Try Ollama first, fall back to Gemini
    is_running, models = check_ollama_available()
    if is_running and models:
        print(f"[Ollama] Detected models: {models}")
        try:
            answer = get_ollama_response(sample_question, sample_chunks, models[0])
            print(f"[Ollama] Answer: {answer}")
        except (ValueError, RuntimeError) as e:
            print(f"[Ollama] Error: {e}")
    else:
        print("[Ollama] Not available, testing Gemini...")
        try:
            answer = get_gemini_response(sample_question, sample_chunks)
            print(f"[Gemini] Answer: {answer}")
        except (ValueError, RuntimeError) as e:
            print(f"[Gemini] Error: {e}")
