# 📄 PDF Chatbot — RAG-Powered Document Q&A

Ask questions about any PDF and get precise, grounded answers — no hallucinations, no guesswork. Built on a **Retrieval-Augmented Generation (RAG)** architecture using FAISS vector search and Google Gemini.

---

## What It Does

Upload a PDF (research paper, contract, manual, report) and chat with it in plain English. The system finds the most relevant passages from your document and feeds them to Gemini, which generates an answer grounded strictly in that content.

**Key behaviour:** if the answer isn't in the PDF, the bot says so instead of making something up.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **PDF parsing** | `PyMuPDF` (fitz) |
| **Text chunking** | Custom sliding-window splitter (`pdf_processor.py`) |
| **Embeddings** | `sentence-transformers` — `all-MiniLM-L6-v2` |
| **Vector search** | `FAISS` (Facebook AI Similarity Search) |
| **LLM** | Google Gemini 1.5 Flash via `google-generativeai` |
| **Web UI** | `Streamlit` |
| **Language** | Python 3.9+ |

---

## Project Structure

```
pdf-chatbot/
├── app.py               # Streamlit web interface
├── rag_pipeline.py      # End-to-end pipeline (PDF → answer)
├── pdf_processor.py     # PDF text extraction & chunking
├── vector_store.py      # FAISS index: build & query
├── llm.py               # Gemini API integration
├── requirements.txt     # Python dependencies
└── README.md
```

---

## Installation

**1. Clone the repo and create a virtual environment:**
```bash
git clone https://github.com/yourname/pdf-chatbot.git
cd pdf-chatbot
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

**2. Install dependencies:**
```bash
pip install -r requirements.txt
```

**3. Set your Gemini API key:**
```bash
export GEMINI_API_KEY="your_api_key_here"
# Windows PowerShell:
# $env:GEMINI_API_KEY = "your_api_key_here"
```

Get a free key at [Google AI Studio](https://aistudio.google.com/app/apikey).

---

## How to Run

### Option A — Streamlit Web App (recommended)
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser. Upload a PDF from the sidebar and start chatting.

### Option B — Command Line (single question)
```bash
python rag_pipeline.py path/to/document.pdf "What are the main conclusions?"
```

### Option C — Python API (embed in your own code)
```python
from rag_pipeline import process_and_answer

answer = process_and_answer(
    pdf_path="report.pdf",
    question="What were the quarterly revenue figures?",
    top_k=4,       # chunks retrieved; increase for complex questions
    verbose=True,  # print progress steps
)
print(answer)
```

---

## Requirements

Create a `requirements.txt` with:
```
streamlit
pymupdf
sentence-transformers
faiss-cpu
google-generativeai
numpy
```

---

## Example Use Cases

**Research papers**
> *"What methodology did the authors use?"*
> *"Summarise the limitations section."*
> *"What datasets were used for evaluation?"*

**Legal contracts**
> *"What are the termination clauses?"*
> *"Is there a non-compete agreement?"*
> *"What are the payment terms?"*

**Financial reports**
> *"What was the net revenue in Q3?"*
> *"List the key risk factors mentioned."*
> *"What did the CEO say about growth strategy?"*

**Technical manuals**
> *"How do I reset the device to factory settings?"*
> *"What are the safety warnings for installation?"*

**Academic textbooks**
> *"Explain the concept introduced in chapter 3."*
> *"What are the key differences between X and Y?"*

---

## How It Works (Architecture)

```
PDF File
   │
   ▼
[pdf_processor.py]
   Extract raw text → split into overlapping chunks
   │
   ▼
[vector_store.py]
   Embed chunks with sentence-transformers
   Store in FAISS index
   │
   ▼  ◄── User question (also embedded)
[vector_store.py]
   Cosine similarity search → top-K relevant chunks
   │
   ▼
[llm.py]
   Build prompt: context chunks + question
   Call Gemini API
   │
   ▼
Answer (grounded in PDF content)
```

---

## Configuration

| Parameter | Location | Default | Description |
|---|---|---|---|
| `top_k` | `rag_pipeline.py`, `app.py` | `4` | Chunks retrieved per query |
| `model_name` | `llm.py` | `gemini-1.5-flash` | Swap for `gemini-1.5-pro` for harder tasks |
| Chunk size / overlap | `pdf_processor.py` | varies | Tune for document type |

---

## Limitations

- Scanned/image-only PDFs are not supported (no OCR). Use a tool like `ocrmypdf` to pre-process them.
- Very large PDFs (500+ pages) may take longer to index on first upload.
- Answers are limited to what is explicitly stated in the PDF — the model will not infer beyond the provided context.

---

## License

MIT License. See `LICENSE` for details.
