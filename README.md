# Fluent Python — Question Answering Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about
*Fluent Python* (2nd Edition) by Luciano Ramalho, grounded in the actual text
of the book. Built with LangGraph, ChromaDB, sentence-transformers, and
Google Gemini, with a Streamlit chat interface.

---

## 1. What This Project Does

You give it the *Fluent Python* PDF once. It:

1. Parses the PDF and splits it into semantically meaningful chunks.
2. Embeds those chunks into a local vector database.
3. At query time, retrieves the most relevant passages, reranks them for
   quality, and asks Gemini to generate an answer **grounded only in the
   retrieved book content** — with citations back to the chapter, section,
   and page range.
4. Serves all of this through a Streamlit chat UI with multi-conversation
   history, streaming-style responses, source citations, and an optional
   debug view of the raw retrieved context.

If a question isn't covered by the book, the assistant says so rather than
fabricating an answer, and either falls back to general Python knowledge
(flagged as such) or asks the user to refine the question.

---

## 2. Architecture

The project is split into three independent layers that only talk to each
other through a small, well-defined contract — each file can be modified
without the others needing to change.

```
┌─────────────────────────────────────────────────────────────────────┐
│                         chunking.py  (offline)                      │
│   PDF  ──►  Font-aware section extraction  ──►  Parent/Child chunks │
│   ──►  Embed (all-MiniLM-L6-v2)  ──►  ChromaDB (Vector_Store/)      │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                  retrieval_pipeline.py  (backend, stateless)                          │
│                                                                                       │
│   START                                                                               │
│     └─► preprocess           (query-rewrite guard, history window)                    │
│          └─► transform        (standalone query construction)                         │
│               └─► vector_search     (ChromaDB: child_chunks)                          │
│                    └─► parent_retrieval  (ChromaDB: parent_chunks)                    │
│                         └─► rerank        (cross-encoder)                             │
│                              └─► [relevance gate]                                     │
│                                   ├─ sufficient  ─► context_construction              │
│                                   │                  └─► prompt_assembly              │
│                                   │                       └─► llm_inference           │
│                                   │                            └─► postprocess ─► END │
│                                   └─ low confidence ─► fallback_response ─► END       │
│                                                                                       │
│   Public API:  get_pipeline().invoke(query, chat_history) -> RAGResponse              │
└───────────────────────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       ui.py  (Streamlit frontend)                   │
│   Session state (conversations, messages) ──► calls RAGPipeline     │
│   ──► renders answer, citations, debug chunks, feedback buttons     │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.1 Ingestion layer — `chunking.py`

- Extracts text from the PDF using **PyMuPDF**, using font signals
  (e.g. `Gilroy-SemiBold` for chapter titles, `UbuntuMono` for code blocks)
  to detect structure without relying on a fixed layout.
- Produces two chunk types, stored in two separate ChromaDB collections:
  - **`child_chunks`** (~800 chars): the unit that is semantically searched.
  - **`parent_chunks`** (~3,500 chars): larger context windows, never
    searched directly — fetched by ID once a child chunk matches, so the
    model gets more surrounding context than the small search unit alone.
- Embeds both with `sentence-transformers/all-MiniLM-L6-v2` and writes
  everything to a persistent ChromaDB store at `Vector_Store/`.
- Run once (or whenever the source PDF changes): `python chunking.py`.

### 2.2 Retrieval + generation layer — `retrieval_pipeline.py`

A **stateless** LangGraph `StateGraph` — it holds no per-user session data;
the caller passes `chat_history` in on every call. Pipeline stages:

| Stage | Purpose |
|---|---|
| `preprocess` | Decides whether the query needs rewriting (follow-up detection) to save LLM calls |
| `transform` | Builds a standalone search query from the raw question + history |
| `vector_search` | Semantic search over `child_chunks` (top-K similarity) |
| `parent_retrieval` | Fetches the corresponding `parent_chunks` by ID for richer context |
| `rerank` | Cross-encoder (`ms-marco-MiniLM-L-6-v2`) re-scores and filters results |
| relevance gate | If reranked results fall below `RELEVANCE_THRESHOLD`, routes to fallback instead of generating an ungrounded answer |
| `context_construction` | Assembles the final context string within a hard character budget |
| `prompt_assembly` | Builds the final prompt from the system prompt + context + history |
| `llm_inference` | Calls Gemini (primary model, with automatic fallback model on quota errors) |
| `postprocess` | Extracts citations, builds the final `RAGResponse` |
| `fallback_response` | Returns a polite "not found in the book" message |

Public contract exposed to any frontend:

```python
from retrieval_pipeline import get_pipeline

pipeline = get_pipeline()                 # cached singleton
response = pipeline.invoke(query, chat_history)

response.answer            # str
response.citations         # list[Citation]       -> chapter/section/page range
response.retrieved_chunks  # list[RetrievedChunk]  -> raw context + relevance score
response.is_fallback       # bool
response.model_used        # str
response.latency_ms        # int
```

`get_compiled_graph()` is a zero-argument factory used by `langgraph.json`
so the same pipeline can be run/inspected via the LangGraph CLI or Studio.

### 2.3 Presentation layer — `ui.py`

A Streamlit app that is **purely presentational** — it contains no
retrieval, embedding, or generation logic. It only imports
`get_pipeline`, `RAGResponse`, `Citation`, and `RetrievedChunk` from
`retrieval_pipeline.py`. Responsibilities:

- Multi-conversation sidebar (create / switch / delete / auto-title chats).
- Chat rendering with a simulated word-by-word streaming effect.
- Citation display and an optional "Show retrieved context" debug panel.
- Thumbs up/down feedback per answer.
- Dark mode toggle.

Conversations live only in `st.session_state` — they reset on a full page
reload or server restart (no external persistence layer is wired in).

---

## 3. Tech Stack

| Component | Technology |
|---|---|
| Orchestration | LangGraph (`StateGraph`) |
| LLM | Google Gemini via `langchain-google-genai` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`, local, CPU) |
| Reranking | Cross-encoder (`ms-marco-MiniLM-L-6-v2`, local, CPU) |
| Vector store | ChromaDB (persistent, local) |
| PDF parsing | PyMuPDF (`fitz`) |
| Frontend | Streamlit |
| Config | `python-dotenv` |

No OpenAI key or paid vector DB is required — only a free-tier
**Google AI Studio** API key for the generation step.

---

## 4. Project Structure

```
.
├── chunking.py                 # One-time PDF → ChromaDB ingestion
├── retrieval_pipeline.py       # Stateless RAG pipeline (LangGraph)
├── ui.py                       # Streamlit chat frontend
├── langgraph.json              # LangGraph CLI/Studio entry point
├── requirements.txt
├── .env                        # Your local secrets (not committed)
├── <fluent-python-book>.pdf    # Source PDF (place at project root)
└── Vector_Store/                # Generated by chunking.py (ChromaDB data)
```

---

## 5. Setup

### 5.1 Prerequisites

- Python 3.10 – 3.12
- A [Google AI Studio](https://aistudio.google.com/app/apikey) API key
- The *Fluent Python* (2nd Edition) PDF, placed at the project root

### 5.2 Create a virtual environment

**PowerShell (VS Code default on Windows):**
```powershell
python -m venv my_env
my_env\Scripts\Activate.ps1
```

**Command Prompt:**
```cmd
python -m venv my_env
my_env\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv my_env
source my_env/bin/activate
```

### 5.3 Install dependencies

```bash
pip install -r requirements.txt
```

### 5.4 Configure environment variables

Copy `.env` into the project root (same folder as `chunking.py`) and set
your key:

```env
GOOGLE_API_KEY=your_google_ai_studio_key_here
GEMINI_PRIMARY_MODEL=gemini-2.5-pro
GEMINI_FALLBACK_MODEL=gemini-2.5-flash-lite
MAX_OUTPUT_TOKENS=1024
ENABLE_PIPELINE_MONITORING=true
```

Only `GOOGLE_API_KEY` is required — the rest have working defaults.

### 5.5 Place the source PDF

Put the *Fluent Python* PDF in the project root. `chunking.py` expects the
filename it's hardcoded to look for (see `PDF_PATH` in `chunking.py`) —
rename your PDF to match, or edit that constant.

---

## 6. Running the Project

Run these **in order**, with the virtual environment activated.

### Step 1 — Build the vector store (one-time, or whenever the PDF changes)

```bash
python chunking.py
```

This reads the PDF and creates the `Vector_Store/` folder with the
`child_chunks` and `parent_chunks` ChromaDB collections. It must complete
successfully before step 2 will work.

### Step 2 — Launch the chatbot

```bash
streamlit run ui.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) —
open it in your browser to start chatting.

### Optional — Run/inspect the graph via LangGraph CLI or Studio

```bash
langgraph dev
```

This uses `langgraph.json`, which points at `retrieval_pipeline.py:get_compiled_graph`
and loads environment variables from `.env`.

### Optional — Quick CLI test (no UI)

```bash
python retrieval_pipeline.py
```

Runs an interactive terminal loop against the pipeline directly, useful for
debugging retrieval/generation without the Streamlit layer.

---

## 7. Troubleshooting

| Symptom | Likely Cause |
|---|---|
| `FileNotFoundError: Vector_Store not found` | Run `python chunking.py` before `streamlit run ui.py` |
| "Backend unavailable" in the UI | Check `.env` — missing/invalid `GOOGLE_API_KEY`, or `Vector_Store/` doesn't exist |
| Empty/low-quality answers | Re-check `chunking.py` logs — font-detection heuristics are tuned to this specific PDF's fonts; a different PDF edition may need `CHAPTER_FONTS` / `SECTION_FONTS` adjusted |
| Slow first response | The embedding and reranker models are downloaded and loaded into memory on first run |
| Hitting Gemini quota errors | The pipeline automatically falls back to `GEMINI_FALLBACK_MODEL` after a cooldown; consider lowering `MAX_OUTPUT_TOKENS` |

---

## 8. Design Notes

- **Stateless backend, stateful UI**: `retrieval_pipeline.py` never stores
  conversation history itself — this makes it reusable from any frontend
  (CLI, Streamlit, LangGraph Studio) without modification.
- **Parent/child chunking**: small chunks give precise semantic search;
  large parent chunks give the LLM enough surrounding context to avoid
  hallucination from an isolated sentence.
- **Relevance gate**: if reranked results don't clear a confidence
  threshold, the pipeline deliberately returns a fallback message instead
  of generating an answer not grounded in the book.
- **Quota-aware**: query rewriting only runs when a question looks like a
  follow-up, and a fallback Gemini model absorbs primary-model quota
  errors — both aimed at staying within the Google AI Studio free tier.