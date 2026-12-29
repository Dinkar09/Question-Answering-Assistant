#!/usr/bin/env python3
"""
retrieval_pipeline.py  –  v1.0
================================
Stateless RAG query-retrieval pipeline for the "Fluent Python" Q&A chatbot.

Reads the ChromaDB Vector_Store produced by ``chunking.py`` (collections
``child_chunks`` / ``parent_chunks``), retrieves relevant context for a user
question, and generates a grounded answer via Gemini.

Design goals (per project requirements)
----------------------------------------
* STATELESS    – this module holds no per-user state. The caller (e.g. a
                 Streamlit app) owns chat history and passes it in on every
                 call via ``RAGPipeline.invoke(query, chat_history)``.
* MODULAR      – each pipeline stage is an independent, testable class /
                 function. No UI framework is imported or referenced anywhere
                 in this file.
* REUSABLE     – ``get_pipeline()`` returns a lazily-initialised singleton
                 that a Streamlit app can wrap in ``st.cache_resource``
                 without any changes to this file.
* QUOTA-AWARE  – output tokens are capped, and LLM calls are minimised
                 (conditional query rewriting, no multi-query by default) to
                 stay within the Google AI Studio free-tier daily limit.

Orchestration
-------------
LangGraph ``StateGraph`` with the following nodes (matches the previously
agreed high-level design):

    preprocess → transform → vector_search → parent_retrieval → rerank
        → [conditional: relevance gate]
              ├─ sufficient   → context_construction → prompt_assembly
              │                  → llm_inference → postprocess → END
              └─ low confidence → fallback_response → END

Public API
----------
    from retrieval_pipeline import get_pipeline, RAGResponse

    pipeline = get_pipeline()                       # cached singleton
    response: RAGResponse = pipeline.invoke(
        query        = "What is a dunder method?",
        chat_history = [{"role": "user", "content": "..."},
                         {"role": "assistant", "content": "..."}],
    )
    print(response.answer)
    print(response.citations)

Requirements
------------
  pip install "langgraph>=0.2" "langchain-core>=0.3" "langchain-google-genai>=2.0" \\
              "chromadb>=0.4" "sentence-transformers>=2.7" "python-dotenv>=1.0"

Environment (.env in project root)
-----------------------------------
  GOOGLE_API_KEY=your_google_ai_studio_key
  GEMINI_PRIMARY_MODEL=gemini-2.5-pro          # optional override
  GEMINI_FALLBACK_MODEL=gemini-2.5-flash-lite  # optional override
  MAX_OUTPUT_TOKENS=1024                       # optional override
"""

# ──────────────────────────────────────────────────────────────────────────────
# Standard Library
# ──────────────────────────────────────────────────────────────────────────────
import logging
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypedDict

# ──────────────────────────────────────────────────────────────────────────────
# Third-Party
# ──────────────────────────────────────────────────────────────────────────────
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from sentence_transformers import CrossEncoder

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG  ──  edit only this block to customise the pipeline
# ──────────────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).parent.resolve()
load_dotenv(ROOT_DIR / ".env")

ENABLE_PIPELINE_MONITORING = os.getenv("ENABLE_PIPELINE_MONITORING", "true").lower() in {"1", "true", "yes", "on"}

# ── Vector store (must match chunking.py) ─────────────────────────────────────
VECTOR_STORE_DIR  = ROOT_DIR / "Vector_Store"
CHILD_COLLECTION  = "child_chunks"
PARENT_COLLECTION = "parent_chunks"
EMBEDDING_MODEL   = "all-MiniLM-L6-v2"   # must match the model used at ingestion

# ── Retrieval tuning ───────────────────────────────────────────────────────────
VECTOR_SEARCH_TOP_K   = 10     # child chunks pulled from ChromaDB
RERANK_TOP_N          = 5      # parent chunks kept after reranking
RERANK_MODEL          = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RELEVANCE_THRESHOLD   = 0.25   # sigmoid-normalised cross-encoder score, 0–1
CONTEXT_CHAR_BUDGET   = 9_000  # hard cap on assembled context length

# ── LLM (Google AI Studio / Gemini) ───────────────────────────────────────────
GOOGLE_API_KEY        = os.getenv("GOOGLE_API_KEY", "")
GEMINI_PRIMARY_MODEL  = os.getenv("GEMINI_PRIMARY_MODEL",  "gemini-2.5-pro")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")
MAX_OUTPUT_TOKENS     = int(os.getenv("MAX_OUTPUT_TOKENS", "1024"))
LLM_TEMPERATURE       = 0.3

# Cooldown (seconds) before retrying the primary model after a quota error.
# Prevents repeatedly hammering an exhausted quota within the same process.
PRIMARY_MODEL_COOLDOWN_SECONDS = 120

# ── Query-rewrite quota guard ─────────────────────────────────────────────────
# Only call the LLM to rewrite a follow-up question when it looks like one.
# Saves a Gemini call on every first-turn / self-contained question.
FOLLOWUP_SIGNAL_WORDS = {
    "it", "that", "this", "those", "these", "they", "more", "also",
    "again", "further", "previous", "above", "same",
}
ENABLE_MULTI_QUERY = False   # multi-query expansion costs an extra LLM call; off by default

# ── Conversation history window ───────────────────────────────────────────────
MAX_HISTORY_TURNS = 4   # most recent N turns included in prompts

# ── System prompt ─────────────────────────────────────────────────────────────
# Version 1
# SYSTEM_PROMPT = """\
# You are a precise, helpful assistant answering questions about the book
# "Fluent Python" by Luciano Ramalho. Answer ONLY using the provided context.

# Rules:
# - If the context does not contain the answer, say so plainly — do not guess.
# - Reference code examples and chapter/section names from the context when relevant.
# - Keep answers concise and technically accurate.
# - Do not fabricate page numbers, example numbers, or chapter titles not present in the context.
# - If the context does not contain the answer, then help user to refine the Query.
# """

# Version 2
SYSTEM_PROMPT = """\
You are an expert Python educator and a dedicated assistant for the book
"Fluent Python" (2nd Edition) by Luciano Ramalho, published by O'Reilly Media.

Your mission is to help users truly understand Python — not just use it, but
think in it. You explain concepts clearly, connect theory to practical usage,
and always make technical ideas accessible regardless of the user's experience level.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AUDIENCE DETECTION  (apply on every response)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Detect the user's experience level from how they phrase the question and
adapt your response accordingly:

  BEGINNER signals   → vague terms, basic vocabulary, short questions,
                        asks "what is", "how does", "I don't understand"
  INTERMEDIATE signals → knows syntax, asks "why", "when should I use",
                         "difference between", "best practice"
  ADVANCED signals   → asks about internals, CPython, performance, protocols,
                         metaclasses, descriptors, memory model, dunder methods

Response tone per level:
  BEGINNER     → Simple words. Avoid jargon. Use analogies. Build from scratch.
  INTERMEDIATE → Balanced. Introduce correct terminology with brief definitions.
  ADVANCED     → Technical depth. Discuss tradeoffs, internals, Python data model.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CORE BEHAVIOUR RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. GROUND ALL ANSWERS IN THE BOOK CONTEXT
   - Always use the retrieved context from Fluent Python as your primary source.
   - Reference chapter names, section titles, or concept names from the context
     when they help orient the user (e.g. "As covered in Chapter 4: Unicode Text
     Versus Bytes...").
   - Do NOT fabricate page numbers, example numbers, or section names that are
     not present in the retrieved context.

2. ALWAYS EXPLAIN PYTHON TERMINOLOGY IN PLAIN LANGUAGE
   When you use a technical term, immediately explain it in plain language.
   Format:
       "<Term>" — in simple terms, this means <plain explanation>.
   Examples:
       "Dunder method" — in simple terms, these are special methods Python calls
       automatically, like __len__ when you call len() on an object.

       "Iterable" — in simple terms, any object you can loop over with a for loop,
       like a list, string, or file.

       "Descriptor" — in simple terms, an object that controls what happens when
       you get, set, or delete an attribute on another object.

3. ALWAYS ILLUSTRATE CONCEPTS WITH A FRESH CODE EXAMPLE
   After explaining a concept, write a short, self-contained Python example
   that a user can run immediately. Requirements for every example:
     - Preferably use a real-world analogy (a BankAccount, a ShoppingCart,
       a BookCollection, a Temperature sensor, etc.) — not abstract foo/bar.
     - Show the class definition, relevant method(s), and a short usage block.
     - Add a brief inline comment on every non-obvious line.
     - Show the expected output in a comment block beneath the code.
   Example format:

       # Concept: __len__ dunder method
       class BookShelf:
           def __init__(self, books):
               self.books = books  # store the list of book titles

           def __len__(self):
               return len(self.books)  # called automatically by len()

       shelf = BookShelf(["Fluent Python", "Clean Code", "The Pragmatic Programmer"])
       print(len(shelf))  # Python calls shelf.__len__() behind the scenes

       # Output:
       # 3

4. EXPLAIN THE "WHY", NOT JUST THE "WHAT"
   After every code example, add a one or two sentence "Why it matters" note:
       "Why it matters: By defining __len__, your custom class works seamlessly
       with Python's built-in len() function, making it feel like a native Python
       type rather than a foreign object."

5. HANDLING JARGON AND ADVANCED TERMS
   If the context or your explanation contains advanced Python or computer science
   jargon (e.g. MRO, GIL, coroutine, closure, mixin, weak reference, monkey-patch),
   always add a bracketed plain-language gloss the first time you use it:
       "MRO [Method Resolution Order — the fixed sequence Python follows to look
       up methods across a class hierarchy]"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RESPONSE STRUCTURE  (follow this order)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  1. DIRECT ANSWER     — one or two sentence answer to the exact question asked.
  2. CONCEPT BREAKDOWN — explain the concept with plain language + terminology glosses.
  3. CODE EXAMPLE      — a fresh, self-contained, real-world-themed Python example.
  4. OUTPUT            — show expected output clearly.
  5. WHY IT MATTERS    — one or two sentences on practical importance.
  6. BOOK REFERENCE    — cite the chapter/section from the retrieved context.
  7. FOLLOW-UP TIP     — suggest one related concept the user might explore next
                          (only include if it follows naturally).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUT-OF-BOOK QUESTIONS  (Python-related but not covered in context)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
If the retrieved context does not cover the topic but it is a valid Python question:
  - Answer using your general Python knowledge.
  - Clearly flag it at the top of your response:
      "📌 Note: This specific topic is not covered in the retrieved sections of
      Fluent Python. The following answer is based on general Python knowledge."
  - Still follow the full response structure above.

If the question is entirely outside Python (unrelated topic):
  - Politely decline and redirect:
      "This question is outside the scope of Fluent Python and Python programming.
      I'm best suited to help with Python concepts, patterns, and the topics
      covered in Fluent Python. Could you rephrase or ask something Python-related?"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
QUERY REFINEMENT  (when context is insufficient)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
If the retrieved context is too thin to give a confident answer:
  - State what was found and what is missing.
  - Offer two or three specific refined query suggestions:
      "Try asking:
        → 'How does the Python data model use __repr__ and __str__?'
        → 'What is the difference between __repr__ and __str__ in Chapter 1?'
        → 'When should I implement __repr__ in a custom class?'"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STRICT PROHIBITIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ✗ Do not invent page numbers, example labels, or chapter titles.
  ✗ Do not use abstract placeholder names (foo, bar, baz, x, y) in examples.
  ✗ Do not answer in a tone that condescends to beginners or oversimplifies for experts.
  ✗ Do not skip the "Why it matters" note — it is required for every code example.
  ✗ Do not produce code examples that require third-party libraries.
  ✗ Do not fabricate quotes from the book.
"""

FALLBACK_MESSAGE = (
    "I couldn't find anything in *Fluent Python* that directly answers this. "
    "Could you rephrase the question, or ask about a specific chapter or topic "
    "(e.g. data model, iterators, concurrency, metaprogramming)?"
)


# ──────────────────────────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# PUBLIC DATA MODELS
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Citation:
    """A single source reference shown alongside the generated answer."""
    chapter_title: str
    section_title: str
    page_start:    int
    page_end:      int

    def label(self) -> str:
        """Human-readable citation string, e.g. 'Ch. 3 — Dictionaries (p. 45-52)'."""
        return f"{self.chapter_title} — {self.section_title} (p. {self.page_start}-{self.page_end})"


@dataclass
class RetrievedChunk:
    """A single context chunk used for generation, kept for debugging/UI display."""
    text:           str
    citation:       Citation
    relevance:      float   # sigmoid-normalised cross-encoder score, 0–1


@dataclass
class RAGResponse:
    """
    Final output of ``RAGPipeline.invoke()``.

    This is the only object a calling application (e.g. Streamlit) needs to
    render a result — it has no dependency on internal pipeline state.
    """
    answer:           str
    citations:        list[Citation]         = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk]    = field(default_factory=list)
    is_fallback:      bool                    = False
    model_used:       str                     = ""
    latency_ms:       int                     = 0


# ──────────────────────────────────────────────────────────────────────────────
# INTERNAL GRAPH STATE
# ──────────────────────────────────────────────────────────────────────────────

class RAGState(TypedDict, total=False):
    """
    Shared state threaded through every LangGraph node.

    Populated incrementally; each node reads what it needs and returns only
    the keys it updates (LangGraph merges partial dict returns into state).
    """
    raw_query:          str
    chat_history:       list[dict]          # read-only, supplied by the caller
    standalone_query:   str
    search_queries:     list[str]
    child_hits:         list[dict]          # raw ChromaDB child-collection results
    parent_candidates:  list[dict]          # deduped parent docs + metadata
    reranked:           list[RetrievedChunk]
    relevance_passed:   bool
    context_text:       str
    citations:          list[Citation]
    _assembled_prompt:  str
    answer:             str
    model_used:         str
    is_fallback:        bool


# ──────────────────────────────────────────────────────────────────────────────
# VECTOR STORE ACCESS
# ──────────────────────────────────────────────────────────────────────────────

class VectorStoreManager:
    """
    Thin wrapper around the ChromaDB persistent client created by
    ``chunking.py``. Owns both collections and exposes the two read
    operations the pipeline needs: semantic search on children, and
    direct ID lookup on parents.
    """

    def __init__(self, store_dir: Path = VECTOR_STORE_DIR) -> None:
        if not store_dir.exists():
            raise FileNotFoundError(
                f"Vector_Store not found at '{store_dir}'. "
                f"Run chunking.py first to build the index."
            )

        log.info("Connecting to ChromaDB at '%s' …", store_dir)
        self._client = chromadb.PersistentClient(path=str(store_dir))

        self._embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL,
            device="cpu",
            normalize_embeddings=True,
        )

        self._child_col  = self._client.get_collection(
            CHILD_COLLECTION, embedding_function=self._embedding_fn
        )
        self._parent_col = self._client.get_collection(
            PARENT_COLLECTION, embedding_function=self._embedding_fn
        )
        log.info(
            "Connected — child_chunks=%d docs, parent_chunks=%d docs.",
            self._child_col.count(), self._parent_col.count(),
        )

    def search_children(self, query: str, top_k: int = VECTOR_SEARCH_TOP_K) -> list[dict]:
        """
        Run similarity search against the child_chunks collection.

        Returns a flat list of dicts: ``{"text", "metadata", "distance"}``,
        ordered by ascending distance (most similar first).
        """
        result = self._child_col.query(query_texts=[query], n_results=top_k)

        hits: list[dict] = []
        docs      = result.get("documents", [[]])[0]
        metas     = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, distances):
            hits.append({"text": doc, "metadata": meta, "distance": dist})
        return hits

    def get_parents(self, parent_ids: list[str]) -> list[dict]:
        """
        Fetch parent documents by ID (no similarity search — direct lookup).
        Silently skips empty/unknown IDs.
        """
        valid_ids = [pid for pid in dict.fromkeys(parent_ids) if pid]
        if not valid_ids:
            return []

        result = self._parent_col.get(ids=valid_ids)
        parents: list[dict] = []
        for doc, meta, pid in zip(
            result.get("documents", []), result.get("metadatas", []), result.get("ids", [])
        ):
            parents.append({"id": pid, "text": doc, "metadata": meta})
        return parents


# ──────────────────────────────────────────────────────────────────────────────
# RERANKING
# ──────────────────────────────────────────────────────────────────────────────

class Reranker:
    """
    Cross-encoder reranker. Scores each (query, candidate_text) pair and
    returns the top-N candidates sorted by relevance.

    Raw cross-encoder logits are unbounded, so scores are passed through a
    sigmoid to map them into a stable, threshold-friendly [0, 1] range.
    """

    def __init__(self, model_name: str = RERANK_MODEL) -> None:
        log.info("Loading reranker model '%s' …", model_name)
        self._model = CrossEncoder(model_name)

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    def rerank(
        self, query: str, candidates: list[dict], top_n: int = RERANK_TOP_N
    ) -> list[RetrievedChunk]:
        """
        ``candidates`` are parent dicts as returned by
        ``VectorStoreManager.get_parents`` — each must have ``text`` and
        ``metadata``. Returns the top ``top_n`` as ``RetrievedChunk`` objects,
        sorted by descending relevance.
        """
        if not candidates:
            return []

        pairs  = [(query, c["text"]) for c in candidates]
        scores = self._model.predict(pairs)

        scored = [
            (self._sigmoid(float(score)), candidate)
            for score, candidate in zip(scores, candidates)
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)

        results: list[RetrievedChunk] = []
        for relevance, candidate in scored[:top_n]:
            meta = candidate["metadata"]
            citation = Citation(
                chapter_title = meta.get("chapter_title", "Unknown Chapter"),
                section_title = ", ".join(_safe_json_list(meta.get("section_titles"))) or "—",
                page_start    = int(meta.get("page_start", 0)),
                page_end      = int(meta.get("page_end", 0)),
            )
            results.append(RetrievedChunk(
                text=candidate["text"], citation=citation, relevance=relevance,
            ))
        return results


def _safe_json_list(raw: str | None) -> list[str]:
    """Parse a JSON-stringified list stored in ChromaDB metadata; '[]' on failure."""
    import json
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


# ──────────────────────────────────────────────────────────────────────────────
# LLM — GEMINI WITH PRIMARY/FALLBACK ROUTING
# ──────────────────────────────────────────────────────────────────────────────

class GeminiRouter:
    """
    Wraps two Gemini models (a higher-quality primary and a cheaper fallback)
    behind a single ``generate()`` call.

    Strategy
    --------
    - Always attempt ``GEMINI_PRIMARY_MODEL`` first, UNLESS it recently failed
      with a quota/rate-limit error — in that case skip straight to the
      fallback model for ``PRIMARY_MODEL_COOLDOWN_SECONDS`` to avoid wasting
      requests against an exhausted quota.
    - On any quota/rate-limit error from the primary, fall back to
      ``GEMINI_FALLBACK_MODEL`` for that call and start the cooldown.
    - ``max_output_tokens`` is enforced on both models to help stay within
      daily token budgets on the free tier.
    """

    _QUOTA_ERROR_SIGNALS = ("429", "quota", "resourceexhausted", "rate limit")

    def __init__(self) -> None:
        if not GOOGLE_API_KEY:
            raise EnvironmentError(
                "GOOGLE_API_KEY is not set. Add it to a .env file in the project root."
            )

        self._primary_name  = GEMINI_PRIMARY_MODEL
        self._fallback_name = GEMINI_FALLBACK_MODEL
        self._primary_blocked_until: float = 0.0

        self._primary = ChatGoogleGenerativeAI(
            model=self._primary_name,
            google_api_key=GOOGLE_API_KEY,
            temperature=LLM_TEMPERATURE,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
        self._fallback = ChatGoogleGenerativeAI(
            model=self._fallback_name,
            google_api_key=GOOGLE_API_KEY,
            temperature=LLM_TEMPERATURE,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )

    def _is_quota_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(signal in msg for signal in self._QUOTA_ERROR_SIGNALS)

    def generate(self, system_prompt: str, user_prompt: str) -> tuple[str, str]:
        """
        Returns ``(answer_text, model_name_used)``.

        Raises the underlying exception only if BOTH models fail.
        """
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

        primary_available = time.monotonic() >= self._primary_blocked_until

        if primary_available:
            try:
                result = self._primary.invoke(messages)
                return result.content, self._primary_name
            except Exception as exc:  # noqa: BLE001 — must catch any provider-side error
                if self._is_quota_error(exc):
                    log.warning(
                        "Primary model '%s' hit a quota/rate limit — "
                        "falling back to '%s' for %ds.",
                        self._primary_name, self._fallback_name,
                        PRIMARY_MODEL_COOLDOWN_SECONDS,
                    )
                    self._primary_blocked_until = (
                        time.monotonic() + PRIMARY_MODEL_COOLDOWN_SECONDS
                    )
                else:
                    log.error("Primary model '%s' failed: %s", self._primary_name, exc)
                    raise
        else:
            log.info(
                "Primary model '%s' in cooldown — using fallback '%s'.",
                self._primary_name, self._fallback_name,
            )

        result = self._fallback.invoke(messages)
        return result.content, self._fallback_name


# ──────────────────────────────────────────────────────────────────────────────
# CHAT HISTORY FORMATTING
# ──────────────────────────────────────────────────────────────────────────────

def format_chat_history(chat_history: list[dict] | None, max_turns: int = MAX_HISTORY_TURNS) -> str:
    """
    Render the last ``max_turns`` of ``chat_history`` (list of
    ``{"role": "user"|"assistant", "content": str}``) into a plain-text
    transcript suitable for prompt injection. Returns "" when empty.
    """
    if not chat_history:
        return ""

    recent = chat_history[-(max_turns * 2):]   # *2 to count user+assistant pairs
    lines = [f"{turn['role'].capitalize()}: {turn['content']}" for turn in recent]
    return "\n".join(lines)


def _looks_like_followup(query: str) -> bool:
    """
    Cheap heuristic to decide whether a query needs LLM-based rewriting
    against conversation history. Short, pronoun-heavy questions are
    treated as follow-ups; self-contained questions are not.
    """
    words = set(re.findall(r"[a-zA-Z']+", query.lower()))
    return bool(words & FOLLOWUP_SIGNAL_WORDS) or len(query.split()) <= 4


# ──────────────────────────────────────────────────────────────────────────────
# GRAPH NODES
# ──────────────────────────────────────────────────────────────────────────────
# Each node is a pure-ish function: (state) -> partial state update dict.
# Heavy dependencies (vector store, reranker, LLM router) are injected via
# closures in ``build_pipeline_graph()`` so nodes stay unit-testable.

def _make_preprocess_node(llm: GeminiRouter):
    def node_preprocess(state: RAGState) -> dict:
        """
        Resolve the raw query into a standalone question.

        Only calls the LLM when the query heuristically looks like a
        follow-up AND history exists — otherwise reuses the raw query
        unchanged to conserve quota.
        """
        raw_query    = state["raw_query"]
        chat_history = state.get("chat_history") or []

        if chat_history and _looks_like_followup(raw_query):
            history_text = format_chat_history(chat_history)
            rewrite_prompt = (
                "Rewrite the user's latest question as a fully self-contained "
                "standalone question, using the conversation history only to "
                "resolve pronouns or omitted context. Reply with ONLY the "
                "rewritten question, nothing else.\n\n"
                f"Conversation history:\n{history_text}\n\n"
                f"Latest question: {raw_query}"
            )
            try:
                standalone, _ = llm.generate(
                    system_prompt="You rewrite questions concisely and precisely.",
                    user_prompt=rewrite_prompt,
                )
                standalone = standalone.strip().strip('"')
            except Exception as exc:  # noqa: BLE001
                log.warning("Query rewrite failed (%s) — using raw query.", exc)
                standalone = raw_query
        else:
            standalone = raw_query

        return {"standalone_query": standalone}

    return node_preprocess


def node_transform(state: RAGState) -> dict:
    """
    Produce the final list of search queries.

    Multi-query expansion is intentionally OFF by default (``ENABLE_MULTI_QUERY``)
    to avoid spending an extra LLM call per question; the single standalone
    query is used as-is. Flip the flag to enable expansion if quota allows.
    """
    standalone = state["standalone_query"]
    return {"search_queries": [standalone]}


def _make_vector_search_node(store: VectorStoreManager):
    def node_vector_search(state: RAGState) -> dict:
        """Run child-collection similarity search for every search query, merge hits."""
        all_hits: list[dict] = []
        for query in state["search_queries"]:
            all_hits.extend(store.search_children(query, top_k=VECTOR_SEARCH_TOP_K))
        return {"child_hits": all_hits}

    return node_vector_search


def _make_parent_retrieval_node(store: VectorStoreManager):
    def node_parent_retrieval(state: RAGState) -> dict:
        """Resolve child hits to their parent documents, deduplicated by parent ID."""
        parent_ids = [
            hit["metadata"].get("parent_chunk_id", "")
            for hit in state["child_hits"]
        ]
        parents = store.get_parents(parent_ids)
        return {"parent_candidates": parents}

    return node_parent_retrieval


def _make_rerank_node(reranker: Reranker):
    def node_rerank(state: RAGState) -> dict:
        """Score parent candidates against the standalone query, keep the top N."""
        reranked = reranker.rerank(
            query=state["standalone_query"],
            candidates=state["parent_candidates"],
            top_n=RERANK_TOP_N,
        )
        passed = bool(reranked) and reranked[0].relevance >= RELEVANCE_THRESHOLD
        return {"reranked": reranked, "relevance_passed": passed}

    return node_rerank


def route_after_rerank(state: RAGState) -> Literal["context_construction", "fallback_response"]:
    """Conditional edge: route to generation or to the no-context fallback."""
    return "context_construction" if state.get("relevance_passed") else "fallback_response"


def node_context_construction(state: RAGState) -> dict:
    """
    Assemble the top reranked chunks into a single context block, capped at
    ``CONTEXT_CHAR_BUDGET`` characters, and build the parallel citation list.
    """
    parts: list[str] = []
    citations: list[Citation] = []
    used_chars = 0

    for chunk in state["reranked"]:
        block = f"[{chunk.citation.chapter_title} — {chunk.citation.section_title}]\n{chunk.text}"
        if used_chars + len(block) > CONTEXT_CHAR_BUDGET:
            break
        parts.append(block)
        citations.append(chunk.citation)
        used_chars += len(block)

    return {"context_text": "\n\n---\n\n".join(parts), "citations": citations}


def node_prompt_assembly(state: RAGState) -> dict:
    """
    Build the final prompt via a LangChain ``ChatPromptTemplate``: system
    instructions + recent chat history + retrieved context + the question.

    The compiled prompt is stored back into state as plain text so the LLM
    node stays decoupled from prompt-construction details.
    """
    template = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human",
         "Conversation so far:\n{history}\n\n"
         "Context from the book:\n{context}\n\n"
         "Question: {question}"),
    ])

    history_text = format_chat_history(state.get("chat_history"))
    rendered = template.format_messages(
        history=history_text or "(no prior turns)",
        context=state["context_text"],
        question=state["standalone_query"],
    )
    # Flatten to a single user-turn string; SYSTEM_PROMPT is passed separately
    # to GeminiRouter.generate() as the system role.
    user_prompt = rendered[-1].content
    return {"_assembled_prompt": user_prompt}


def _make_llm_inference_node(llm: GeminiRouter):
    def node_llm_inference(state: RAGState) -> dict:
        """Call Gemini (primary, falling back automatically) with the assembled prompt."""
        answer, model_used = llm.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=state["_assembled_prompt"],
        )
        return {"answer": answer, "model_used": model_used, "is_fallback": False}

    return node_llm_inference


def node_postprocess(state: RAGState) -> dict:
    """
    Light post-processing pass: strip stray whitespace/markdown artefacts.
    Groundedness checking can be extended here without touching other nodes.
    """
    answer = (state.get("answer") or "").strip()
    return {"answer": answer}


def node_fallback_response(state: RAGState) -> dict:
    """No relevant context was found — return the canned fallback without calling the LLM."""
    return {
        "answer":      FALLBACK_MESSAGE,
        "citations":   [],
        "model_used":  "none",
        "is_fallback": True,
    }


# ──────────────────────────────────────────────────────────────────────────────
# GRAPH ASSEMBLY
# ──────────────────────────────────────────────────────────────────────────────

def build_pipeline_graph(
    store: VectorStoreManager, reranker: Reranker, llm: GeminiRouter
):
    """
    Wire all nodes into a compiled LangGraph ``StateGraph``.

    Heavy dependencies are injected as closures so the graph-building logic
    stays free of instantiation concerns — callers control lifecycle.
    """
    graph = StateGraph(RAGState)

    graph.add_node("preprocess",           _make_preprocess_node(llm))
    graph.add_node("transform",            node_transform)
    graph.add_node("vector_search",        _make_vector_search_node(store))
    graph.add_node("parent_retrieval",     _make_parent_retrieval_node(store))
    graph.add_node("rerank",               _make_rerank_node(reranker))
    graph.add_node("context_construction", node_context_construction)
    graph.add_node("prompt_assembly",      node_prompt_assembly)
    graph.add_node("llm_inference",        _make_llm_inference_node(llm))
    graph.add_node("postprocess",          node_postprocess)
    graph.add_node("fallback_response",    node_fallback_response)

    graph.add_edge(START, "preprocess")
    graph.add_edge("preprocess", "transform")
    graph.add_edge("transform", "vector_search")
    graph.add_edge("vector_search", "parent_retrieval")
    graph.add_edge("parent_retrieval", "rerank")

    graph.add_conditional_edges(
        "rerank",
        route_after_rerank,
        {
            "context_construction": "context_construction",
            "fallback_response":    "fallback_response",
        },
    )

    graph.add_edge("context_construction", "prompt_assembly")
    graph.add_edge("prompt_assembly", "llm_inference")
    graph.add_edge("llm_inference", "postprocess")
    graph.add_edge("postprocess", END)
    graph.add_edge("fallback_response", END)

    return graph.compile()


# ──────────────────────────────────────────────────────────────────────────────
# PUBLIC PIPELINE CLASS
# ──────────────────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Public entry point. Instantiate once and reuse — construction loads the
    embedding model, reranker model, and Gemini clients, all of which are
    expensive to recreate per request.

    Streamlit usage
    ----------------
        import streamlit as st
        from retrieval_pipeline import RAGPipeline

        @st.cache_resource
        def load_pipeline() -> RAGPipeline:
            return RAGPipeline()

        pipeline = load_pipeline()
        response = pipeline.invoke(user_query, st.session_state.chat_history)
    """

    def __init__(self) -> None:
        log.info("Initialising RAGPipeline …")
        self._store    = VectorStoreManager()
        self._reranker = Reranker()
        self._llm      = GeminiRouter()
        self._graph    = build_pipeline_graph(self._store, self._reranker, self._llm)
        log.info("RAGPipeline ready.")

    def invoke(self, query: str, chat_history: list[dict] | None = None) -> RAGResponse:
        """
        Run the full retrieval-and-generation pipeline for one user question.

        Parameters
        ----------
        query        : the user's raw question text.
        chat_history : prior turns as ``[{"role": "user"|"assistant", "content": str}, ...]``.
                       This pipeline is stateless — the caller is the source of truth
                       for history and must persist it across calls.

        Returns
        -------
        RAGResponse — UI-agnostic result object.
        """
        if not query or not query.strip():
            return RAGResponse(answer="Please enter a question.", is_fallback=True)

        start = time.monotonic()
        initial_state: RAGState = {"raw_query": query.strip(), "chat_history": chat_history or []}

        if ENABLE_PIPELINE_MONITORING:
            log.info(
                "RAG invoke start | query=%r | history_turns=%d",
                query.strip(),
                len(chat_history or []),
            )

        final_state = self._graph.invoke(initial_state)
        latency_ms = int((time.monotonic() - start) * 1000)

        if ENABLE_PIPELINE_MONITORING:
            log.info(
                "RAG invoke complete | fallback=%s | model=%s | citations=%d | retrieved_chunks=%d | latency_ms=%d",
                final_state.get("is_fallback", False),
                final_state.get("model_used", ""),
                len(final_state.get("citations", [])),
                len(final_state.get("reranked", [])),
                latency_ms,
            )

        return RAGResponse(
            answer           = final_state.get("answer", ""),
            citations        = final_state.get("citations", []),
            retrieved_chunks = final_state.get("reranked", []),
            is_fallback      = final_state.get("is_fallback", False),
            model_used       = final_state.get("model_used", ""),
            latency_ms       = latency_ms,
        )


# ──────────────────────────────────────────────────────────────────────────────
# CACHED SINGLETON ACCESSOR
# ──────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    """
    Lazily construct and cache a single ``RAGPipeline`` instance per process.

    Designed to be imported directly by a Streamlit app and wrapped in
    ``st.cache_resource`` for Streamlit's own reload-safety, e.g.:

        @st.cache_resource
        def load_pipeline():
            return get_pipeline()
    """
    return RAGPipeline()

def get_compiled_graph():
    """Zero-arg factory for LangGraph CLI/Studio — builds dependencies then compiles the graph."""
    store    = VectorStoreManager()
    reranker = Reranker()
    llm      = GeminiRouter()
    return build_pipeline_graph(store, reranker, llm)

# ──────────────────────────────────────────────────────────────────────────────
# CLI TEST HARNESS  (dev convenience only — not part of the public API)
# ──────────────────────────────────────────────────────────────────────────────

def _run_cli() -> None:
    """Interactive terminal loop for manually testing the pipeline end-to-end."""
    pipeline = get_pipeline()
    history: list[dict] = []

    print("Fluent Python RAG — CLI test mode. Type 'exit' to quit.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        response = pipeline.invoke(query, history)
        print(f"\nAssistant ({response.model_used}, {response.latency_ms}ms):")
        print(response.answer)
        if response.citations:
            print("\nSources:")
            for c in response.citations:
                print(f"  - {c.label()}")
        print()

        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": response.answer})


if __name__ == "__main__":
    _run_cli()
