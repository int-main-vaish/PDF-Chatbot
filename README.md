# 📄 PDF Chatbot — Hybrid RAG-Powered Document Q&A

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pdf-chatbot-5actsvrxg9qubcjkvgt73p.streamlit.app/))

Ask questions about any PDF and get precise, grounded answers — no hallucinations, no guesswork. Built on a robust **Retrieval-Augmented Generation (RAG)** architecture with a smart **Hybrid AI Engine** allowing you to choose between cloud-based supercomputers or 100% private local execution.

---

## 🚀 Key Features

* **🧠 Hybrid AI Brains**:
  * **Google Gemini (Cloud)**: Lightning-fast, high-performance reasoning powered by the advanced `gemini-2.5-flash` model.
  * **Ollama (Local/Offline)**: 100% private, 100% free, and completely offline execution using open-source models (like `llama3.2:1b` or `gemma2:2b`).
* **🔒 Privacy Gate & Cloud Friendly**: Perfect for hosting! The host's private Gemini API keys are never exposed. When running in Gemini mode, users safely input their own keys in the sidebar password box (never saved or logged on the server).
* **🖥️ Hardware & Memory Aware**: Auto-detects your local Ollama connection on `localhost:11434` and dynamically tracks system RAM allocations. If a model is too heavy for your computer's RAM, it alerts you and guides you to pull a lighter model (like Meta's 1B Llama model).
* **📚 Grounded Context Verification**: The chatbot retrieves the exact matching segments from your PDF using **FAISS** vector search. If the answer cannot be found in the document, it will explicitly tell you rather than making up answers.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **PDF Parsing** | `PyMuPDF` (fitz) |
| **Text Chunking** | Custom sliding-window splitter (`pdf_processor.py`) |
| **Embeddings** | `sentence-transformers` — `all-MiniLM-L6-v2` (100% local, runs offline) |
| **Vector Search** | `FAISS` (Facebook AI Similarity Search) |
| **Cloud LLM** | Google Gemini 2.5 Flash via `google-generativeai` |
| **Local LLM** | Ollama API (`localhost:11434`) |
| **Web UI** | `Streamlit` with a custom-styled dark theme |
| **Language** | Python 3.9+ |

---

## 📁 Project Structure

```text
pdf-chatbot/
├── app.py               # Streamlit web interface with setup wizard
├── rag_pipeline.py      # End-to-end pipeline (PDF → answer)
├── pdf_processor.py     # PDF text extraction & sliding-window chunking
├── vector_store.py      # FAISS index builder & query retrieval
├── llm.py               # Gemini & Ollama integration layer
├── requirements.txt     # Python dependencies
├── .gitignore           # Git ignore list
└── README.md
```

---

## 📥 Installation

**1. Clone the repository and navigate to the project directory:**
```bash
git clone https://github.com/int-main-vaish/pdf-chatbot.git
cd pdf-chatbot
```

**2. Create and activate a Python virtual environment:**
```bash
python -m venv venv
# On Windows (PowerShell):
venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate
```

**3. Install the dependencies:**
```bash
pip install -r requirements.txt
```

---

## 🤖 Configuring Your AI Brain

When you first upload a document, the application will walk you through a setup wizard to choose your AI engine:

### Option A: Local Ollama (100% Free & Offline)
1. Download and install Ollama from [ollama.com](https://ollama.com).
2. Open your terminal and download a lightweight model optimized for your RAM (e.g., Llama 3.2 1B):
   ```bash
   ollama pull llama3.2:1b
   ```
3. Run the Streamlit app. The wizard will automatically detect Ollama and let you select `llama3.2:1b` from the dropdown.

### Option B: Google Gemini (Cloud Reasoning)
1. Get a free API Key from [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Start the Streamlit app, choose **Google Gemini** as your brain, and enter your copied key into the sidebar password field.

---

## 🚀 Running the App

### 1. Launch the Streamlit Web UI (Recommended)
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. Upload your PDF, complete the AI Brain wizard, and start chatting!

### 2. Run via Command Line (Single Query testing)
You can run a quick command line pipeline to query a local PDF:
```bash
python rag_pipeline.py path/to/document.pdf "What are the main conclusions?"
```

---

## 🧩 Architecture

```text
       PDF File
          │
          ▼
   [pdf_processor.py] ──> Extract raw text → split into overlapping chunks
          │
          ▼
   [vector_store.py]  ──> Embed chunks locally with sentence-transformers
          │               Store in FAISS vector database index
          ▼  
   [User Question]   ──> (Auto-Embedded) Cosine similarity search → top-K chunks
          │
          ▼
        [llm.py]     ──> Auto-route context chunks & prompt to chosen brain:
       /        \
      ▼          ▼
  [Ollama]    [Gemini]
 (Local AI)  (Cloud API)
      \          /
       ▼        ▼
   Grounded, Hallucination-Free Answer
```

---
## 🧠 What I Learned

Building this project gave me hands-on experience with concepts that 
go well beyond typical coursework:

- **RAG Architecture** — Understood how Retrieval-Augmented Generation 
  works end-to-end: from chunking documents to grounding LLM responses 
  in retrieved context, eliminating hallucinations.

- **Vector Embeddings & Semantic Search** — Learned how text is converted 
  into high-dimensional vectors using `sentence-transformers`, and how 
  FAISS performs millisecond-speed similarity search across thousands of chunks.

- **LLM API Integration** — Integrated Google Gemini API with structured 
  prompt engineering to ensure answers stay grounded strictly in document context.

- **Modular Python Design** — Structured the project into clean, 
  single-responsibility modules (`pdf_processor`, `vector_store`, `llm`, 
  `rag_pipeline`) following real-world software engineering practices.

- **Streamlit for AI Apps** — Built and deployed an interactive web UI 
  with file upload, chat history, and real-time streaming responses 
  without any frontend/JavaScript knowledge.

- **Prompt Engineering** — Designed prompts that instruct the LLM to 
  answer only from provided context and gracefully handle out-of-scope 
  questions instead of hallucinating.

## 🛡️ License

MIT License. See `LICENSE` for details.
