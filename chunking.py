#!/usr/bin/env python3
"""
chunking.py  –  v1.0
=====================
Production ingestion pipeline: "Fluent Python" (2nd Ed.) PDF → ChromaDB Vector Store.

Chunking Strategy
-----------------
CHILD chunks  : section-level splits  (~800 chars, ≤ 256 tokens for all-MiniLM-L6-v2).
                Each fragment has a breadcrumb header prepended so it is self-contained.
                Embedded with all-MiniLM-L6-v2 and indexed for semantic similarity search.

PARENT chunks : chapter-block groupings (~3,500 chars).
                Stored for context injection after a child-chunk search hit;
                fetched by ``parent_chunk_id`` stored in child metadata.
                Never queried by similarity — only retrieved by ID.

Code atoms    : code blocks (UbuntuMono font) stay with surrounding prose
                within each split. After splitting, ``has_code`` is re-derived
                via Python syntax-pattern heuristics (font info is gone at that stage).

Metadata per child chunk
------------------------
  parent_chunk_id  part_id          part_title     chapter_id
  chapter_title    section_title    page_start     page_end
  has_code         chunk_type       example_ids    cross_refs

  chunk_type values:
    concept | code_example | chapter_summary | further_reading |
    whats_new | tip | note | warning | soapbox

Metadata per parent chunk
--------------------------
  part_id  part_title  chapter_id  chapter_title
  page_start  page_end  section_titles  chunk_type="parent"

ChromaDB Collections
--------------------
  child_chunks    → semantic retrieval   (primary query target)
  parent_chunks   → context injection    (GET by id, never .query())

Embedding Model : sentence-transformers / all-MiniLM-L6-v2
                  dim = 384,  max_seq_length = 256 tokens

Font Signals (verified via `pdffonts` against the actual PDF)
-------------------------------------------------------------
  Gilroy-SemiBold / Gilroy-Medium       → chapter / part headings
  MyriadPro-SemiboldCond                → section headings
  GuardianSansNarrow-Regular            → section sub-headings
  UbuntuMono-{Regular,Bold,Italic}      → code blocks
  MinionPro-Regular / MinionPro-It      → body prose

Requirements
------------
  pip install "pymupdf>=1.23" "chromadb>=0.4" "sentence-transformers>=2.7" "tqdm>=4.66"

Usage
-----
  python chunking.py
"""

# ──────────────────────────────────────────────────────────────────────────────
# Standard Library
# ──────────────────────────────────────────────────────────────────────────────
import json
import logging
import re
import shutil
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator

# ──────────────────────────────────────────────────────────────────────────────
# Third-Party
# ──────────────────────────────────────────────────────────────────────────────
import fitz  # PyMuPDF ≥ 1.23
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG  ──  edit only this block to customise the pipeline
# ──────────────────────────────────────────────────────────────────────────────

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.resolve()
PDF_PATH = ROOT_DIR / (
    "luciano-ramalho-fluent-python_-clear-concise-and-effective-"
    "programming-oreilly-media-2022.pdf"
)
VECTOR_STORE_DIR = ROOT_DIR / "Vector_Store"

# ── ChromaDB collection names ─────────────────────────────────────────────────
CHILD_COLLECTION  = "child_chunks"
PARENT_COLLECTION = "parent_chunks"

# ── Embedding model ───────────────────────────────────────────────────────────
# all-MiniLM-L6-v2: dim=384, max_seq_length=256 tokens ≈ 1,000 chars (English prose).
# Child chunks are capped at 800 chars so code-heavy text (which tokenises
# ~30 % denser than prose) safely stays within the 256-token window.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ── Chunking sizes (characters) ───────────────────────────────────────────────
CHILD_CHUNK_SIZE     = 800
CHILD_CHUNK_OVERLAP  = 100
PARENT_CHUNK_SIZE    = 3_500   # retrieved by ID only; model truncation is acceptable
PARENT_CHUNK_OVERLAP = 200

# ── ChromaDB upsert batch size ────────────────────────────────────────────────
INGEST_BATCH_SIZE = 64

# ── PDF page range (0-indexed) ────────────────────────────────────────────────
# PDF_START_PAGE : skips cover / copyright pages; starts at the TOC / preface.
#                 Short TOC lines are filtered by MIN_SECTION_CHARS below.
# PDF_END_PAGE   : stops before the back-matter index (~page 970 of 1,011).
PDF_START_PAGE = 5
PDF_END_PAGE   = 970

# ── Minimum section content length ────────────────────────────────────────────
# Sections shorter than this are discarded as TOC artefacts or empty headings.
MIN_SECTION_CHARS = 80

# ── Font detection signals ────────────────────────────────────────────────────
# PDF producers prepend a 6-char subset tag to font names (e.g. "CDXSHI+Gilroy-
# SemiBold"). _base_font() strips that prefix before matching.
CHAPTER_FONTS = {"Gilroy-SemiBold", "Gilroy-Medium"}
SECTION_FONTS = {"MyriadPro-SemiboldCond", "GuardianSansNarrow-Regular"}
CODE_FONT_TAG = "UbuntuMono"   # substring present in all three mono variants

# Minimum font sizes (pt) to prevent captions / footnotes from false-triggering.
CHAPTER_FONT_SIZE_MIN = 12.0
SECTION_FONT_SIZE_MIN =  9.5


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
# DATA MODELS
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Section:
    """
    One logical section of the book, bounded by its heading and the next heading
    of equal or higher rank.  This is the natural retrieval atom *before* splitting.

    Produced by: extract_sections()
    Consumed by: create_parent_chunks(), create_child_chunks()
    """
    title:         str
    content:       str
    part_id:       int
    part_title:    str
    chapter_id:    int
    chapter_title: str
    page_start:    int               # 1-indexed human-readable page number
    page_end:      int
    has_code:      bool              = False
    chunk_type:    str               = "concept"
    example_ids:   list[str]         = field(default_factory=list)
    cross_refs:    list[str]         = field(default_factory=list)


@dataclass
class ParentChunk:
    """
    A ~3,500-char context window grouping several consecutive sections from the
    same chapter.  Never searched by similarity; fetched by ID after a child hit.

    Produced by: create_parent_chunks()
    Stored in:   parent_chunks ChromaDB collection
    """
    chunk_id:       str
    text:           str
    part_id:        int
    part_title:     str
    chapter_id:     int
    chapter_title:  str
    page_start:     int
    page_end:       int
    section_titles: list[str]    = field(default_factory=list)


@dataclass
class ChildChunk:
    """
    A ~800-char retrieval unit split from a Section, embedded and indexed for
    semantic search.  Always linked to its ParentChunk via parent_chunk_id.

    Produced by: create_child_chunks()
    Stored in:   child_chunks ChromaDB collection
    """
    chunk_id:        str
    text:            str
    parent_chunk_id: str
    part_id:         int
    part_title:      str
    chapter_id:      int
    chapter_title:   str
    section_title:   str
    page_start:      int
    page_end:        int
    has_code:        bool
    chunk_type:      str
    example_ids:     list[str]
    cross_refs:      list[str]


# ──────────────────────────────────────────────────────────────────────────────
# PDF UTILITIES
# ──────────────────────────────────────────────────────────────────────────────

def _base_font(font_name: str) -> str:
    """
    Strip the 6-char PDF subset prefix inserted by PDF producers.

    Examples
    --------
    'CDXSHI+Gilroy-SemiBold'  →  'Gilroy-SemiBold'
    'MinionPro-Regular'       →  'MinionPro-Regular'   (no prefix; unchanged)
    """
    return font_name.split("+", 1)[-1] if "+" in font_name else font_name


def _classify_line(spans: list[dict]) -> tuple[str, str]:
    """
    Inspect every span in one PDF text-line and return ``(combined_text, label)``.

    Label priority (highest wins for mixed lines):
        chapter_heading  ›  section_heading  ›  code  ›  body

    Rationale: a section heading span must never be silenced by a body span
    appearing on the same line (e.g. an inline code snippet inside a heading).
    """
    texts:   list[str] = []
    classes: set[str]  = set()

    for span in spans:
        raw  = span.get("text", "").strip()
        if not raw:
            continue

        font  = span.get("font", "")
        size  = float(span.get("size", 0.0))
        base  = _base_font(font)

        if base in CHAPTER_FONTS and size >= CHAPTER_FONT_SIZE_MIN:
            classes.add("chapter_heading")
        elif base in SECTION_FONTS and size >= SECTION_FONT_SIZE_MIN:
            classes.add("section_heading")
        elif CODE_FONT_TAG in font:
            classes.add("code")
        else:
            classes.add("body")

        texts.append(raw)

    combined = " ".join(texts)

    for label in ("chapter_heading", "section_heading", "code", "body"):
        if label in classes:
            return combined, label

    return combined, "body"


# ──────────────────────────────────────────────────────────────────────────────
# METADATA ENRICHMENT
# ──────────────────────────────────────────────────────────────────────────────

# Pre-compiled regexes for performance across ~1,000 pages.
_RE_EXAMPLE  = re.compile(r"Example\s+(\d+-\d+)", re.IGNORECASE)
_RE_XREF     = re.compile(r"\bChapter\s+(\d+)\b", re.IGNORECASE)
_RE_PART     = re.compile(r"^Part\s+([IVXLCivxlc]+)\.?\s*(.*)", re.IGNORECASE)
_RE_CH_TITLE = re.compile(r"^(\d+)\.\s+(.+)")

# Maps chunk_type label → list of trigger phrases (matched against lowercase title).
_CHUNK_TYPE_SIGNALS: dict[str, list[str]] = {
    "chapter_summary":  ["chapter summary"],
    "further_reading":  ["further reading"],
    "whats_new":        ["what's new in this chapter", "what's new in chapter"],
    "tip":              ["tip", "suggestion"],
    "note":             ["note"],
    "warning":          ["warning", "caution"],
    "soapbox":          ["soapbox"],
}

def _detect_chunk_type(section_title: str, has_code: bool) -> str:
    """
    Return the semantic type label for a section.

    Falls back to ``'code_example'`` when the section contains code and no
    other signal matches, otherwise defaults to ``'concept'``.
    """
    title_lower = section_title.lower()
    for ctype, signals in _CHUNK_TYPE_SIGNALS.items():
        if any(sig in title_lower for sig in signals):
            return ctype
    return "code_example" if has_code else "concept"


def _extract_example_ids(text: str) -> list[str]:
    """Return a deduplicated, order-preserving list of 'Example X-Y' labels."""
    return list(dict.fromkeys(_RE_EXAMPLE.findall(text)))


def _extract_cross_refs(text: str) -> list[str]:
    """Return deduplicated chapter numbers cross-referenced in the text."""
    return list(dict.fromkeys(_RE_XREF.findall(text)))


# ──────────────────────────────────────────────────────────────────────────────
# PDF EXTRACTOR  →  List[Section]
# ──────────────────────────────────────────────────────────────────────────────

def extract_sections(pdf_path: Path) -> list[Section]:
    """
    Walk ``pdf_path`` page-by-page using PyMuPDF's block/span model.
    Font signals drive structural boundary detection at **line** level
    (all spans in a line are combined before classifying, so multi-span
    headings are handled automatically).

    Algorithm
    ---------
    For each text line in each block:

    * ``chapter_heading``
        - Matches ``_RE_PART``  → flush pending section; update part context.
        - Matches ``_RE_CH_TITLE`` → flush pending section; update chapter context.
        - Otherwise (multi-line chapter title continuation) → append to chapter title.

    * ``section_heading``
        - Flush pending section; start a new one with this heading.
        - Lines ≤ 2 chars are treated as noise and skipped.

    * ``code``
        - Append to current section; set ``section_has_code = True``.

    * ``body``
        - Append to current section.

    Sections shorter than ``MIN_SECTION_CHARS`` are discarded (removes TOC
    line artefacts that leak through the page range).

    Returns
    -------
    list[Section]  in document order.
    """
    doc = fitz.open(str(pdf_path))

    # ── Running structural state ───────────────────────────────────────────────
    current_part_id    = 0
    current_part_title = "Front Matter"
    current_ch_id      = 0
    current_ch_title   = "Preface"

    # ── Current-section accumulator ────────────────────────────────────────────
    sec_title      = "Introduction"
    sec_lines:     list[str] = []
    sec_has_code   = False
    sec_page_start = PDF_START_PAGE + 1    # 1-indexed

    sections: list[Section] = []

    # ── Closure: commit the pending section ────────────────────────────────────
    def _flush(page_1idx: int) -> None:
        """
        Persist the accumulated section to ``sections``, then reset the
        accumulator.  Short or empty sections are silently discarded.
        """
        nonlocal sec_title, sec_lines, sec_has_code, sec_page_start

        content = " ".join(sec_lines).strip()
        if len(content) >= MIN_SECTION_CHARS:
            sections.append(Section(
                title         = sec_title,
                content       = content,
                part_id       = current_part_id,
                part_title    = current_part_title,
                chapter_id    = current_ch_id,
                chapter_title = current_ch_title,
                page_start    = sec_page_start,
                page_end      = page_1idx,
                has_code      = sec_has_code,
                chunk_type    = _detect_chunk_type(sec_title, sec_has_code),
                example_ids   = _extract_example_ids(content),
                cross_refs    = _extract_cross_refs(content),
            ))

        sec_lines    = []
        sec_has_code = False

    end_page = min(PDF_END_PAGE, len(doc))
    log.info("Scanning pages %d – %d …", PDF_START_PAGE + 1, end_page)

    for pg_idx in tqdm(range(PDF_START_PAGE, end_page), desc="Extracting PDF", unit="page"):
        page   = doc[pg_idx]
        pg_num = pg_idx + 1   # 1-indexed; stored in metadata for human readability

        # TEXT_PRESERVE_WHITESPACE keeps indentation inside code blocks intact.
        blocks = page.get_text(
            "dict",
            flags=fitz.TEXT_PRESERVE_WHITESPACE,
        )["blocks"]

        for block in blocks:
            if block.get("type") != 0:   # skip image / drawing blocks
                continue

            for line in block.get("lines", []):
                line_text, line_cls = _classify_line(line.get("spans", []))
                if not line_text:
                    continue

                # ── Chapter / Part heading ─────────────────────────────────────
                if line_cls == "chapter_heading":

                    # 1. Part heading: "Part I. Data Structures"
                    m_part = _RE_PART.match(line_text)
                    if m_part:
                        _flush(pg_num)
                        current_part_id   += 1
                        current_part_title = m_part.group(2).strip() or line_text
                        sec_title          = f"Part {current_part_id} Opening"
                        sec_page_start     = pg_num
                        continue

                    # 2. Chapter heading: "1. The Python Data Model"
                    m_ch = _RE_CH_TITLE.match(line_text)
                    if m_ch:
                        _flush(pg_num)
                        current_ch_id    = int(m_ch.group(1))
                        current_ch_title = m_ch.group(2).strip()
                        sec_title        = f"Chapter {current_ch_id} Introduction"
                        sec_page_start   = pg_num
                        continue

                    # 3. Multi-span / multi-line chapter-title continuation
                    #    (the chapter number appeared on the previous line)
                    if current_ch_title and not current_ch_title.endswith(line_text):
                        current_ch_title += " " + line_text

                # ── Section heading ────────────────────────────────────────────
                elif line_cls == "section_heading":
                    if len(line_text.strip()) <= 2:   # noise guard (page numbers, etc.)
                        continue
                    _flush(pg_num)
                    sec_title      = line_text.strip()
                    sec_page_start = pg_num

                # ── Code line ──────────────────────────────────────────────────
                elif line_cls == "code":
                    sec_has_code = True
                    sec_lines.append(line_text)

                # ── Body prose ─────────────────────────────────────────────────
                else:
                    sec_lines.append(line_text)

    _flush(end_page)   # flush the final pending section
    doc.close()

    log.info("Extracted %d sections.", len(sections))
    return sections


# ──────────────────────────────────────────────────────────────────────────────
# TEXT SPLITTER
# ──────────────────────────────────────────────────────────────────────────────

def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Iteratively split ``text`` into fragments ≤ ``chunk_size`` characters,
    carrying ``overlap`` chars of context into each successive fragment.

    Separator priority (mirrors LangChain's RecursiveCharacterTextSplitter):
        \\n\\n  ›  \\n  ›  '. '  ›  ' '  ›  '' (hard cut, last resort)

    The separator hierarchy respects both paragraph boundaries and sentence
    ends before resorting to a hard character-level cut, which means code
    blocks — whose lines end with '\\n' — are split at line boundaries
    rather than mid-token.

    Fragments shorter than 40 characters are discarded as noise.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]
    chunks:  list[str] = []
    current: str       = text.strip()

    while len(current) > chunk_size:
        split_pos = -1
        for sep in separators:
            idx = current.rfind(sep, overlap, chunk_size)
            if idx != -1:
                split_pos = idx + len(sep)
                break

        if split_pos == -1:
            split_pos = chunk_size   # hard cut as absolute last resort

        head = current[:split_pos].strip()
        if len(head) >= 40:
            chunks.append(head)

        current = current[max(0, split_pos - overlap):].strip()

    if len(current) >= 40:
        chunks.append(current)

    return chunks


# ──────────────────────────────────────────────────────────────────────────────
# CODE HEURISTIC  (post-split, font info is gone)
# ──────────────────────────────────────────────────────────────────────────────

_CODE_PATTERNS = re.compile(
    r"(>>>|"              # interactive REPL prompt
    r"def\s+\w+\s*\(|"   # function definition
    r"class\s+\w+[\s:(]|"  # class definition
    r"import\s+\w+|"      # import statement
    r"from\s+\w+\s+import|"  # from-import
    r"self\.\w+|"         # instance attribute access
    r"__\w+__|"           # dunder name
    r":\s*\n\s)",         # block-opening colon followed by indented line
    re.MULTILINE,
)


def _is_code_like(text: str) -> bool:
    """
    Return ``True`` when the text fragment appears to contain Python source.
    Used *after* splitting, when font metadata is no longer available.
    """
    return bool(_CODE_PATTERNS.search(text))


# ──────────────────────────────────────────────────────────────────────────────
# PARENT CHUNK BUILDER
# ──────────────────────────────────────────────────────────────────────────────

def create_parent_chunks(sections: list[Section]) -> list[ParentChunk]:
    """
    Group consecutive sections from the same chapter into ParentChunks of
    approximately ``PARENT_CHUNK_SIZE`` characters.

    A new parent chunk is opened when:
    - the chapter changes, OR
    - the accumulated text would exceed ``PARENT_CHUNK_SIZE``

    A breadcrumb header ``[Chapter Title › Section Title]`` is prepended to
    each section block inside the parent text so the context remains readable
    when injected into an LLM prompt.
    """
    parents:  list[ParentChunk] = []
    buf_text: list[str]         = []
    buf_secs: list[Section]     = []

    def _flush_parent() -> None:
        if not buf_secs:
            return
        s0, sN = buf_secs[0], buf_secs[-1]
        parents.append(ParentChunk(
            chunk_id       = str(uuid.uuid4()),
            text           = "\n\n".join(buf_text),
            part_id        = s0.part_id,
            part_title     = s0.part_title,
            chapter_id     = s0.chapter_id,
            chapter_title  = s0.chapter_title,
            page_start     = s0.page_start,
            page_end       = sN.page_end,
            section_titles = [s.title for s in buf_secs],
        ))
        buf_text.clear()
        buf_secs.clear()

    for sec in sections:
        chapter_changed = (
            bool(buf_secs) and buf_secs[-1].chapter_id != sec.chapter_id
        )
        buffer_full = sum(len(t) for t in buf_text) >= PARENT_CHUNK_SIZE

        if chapter_changed or buffer_full:
            _flush_parent()

        header = f"[{sec.chapter_title} › {sec.title}]"
        buf_text.append(f"{header}\n{sec.content}")
        buf_secs.append(sec)

    _flush_parent()

    log.info("Created %d parent chunks.", len(parents))
    return parents


# ──────────────────────────────────────────────────────────────────────────────
# PARENT → SECTION LOOKUP MAP
# ──────────────────────────────────────────────────────────────────────────────

def build_parent_map(parents: list[ParentChunk]) -> dict[str, str]:
    """
    Build a mapping  ``"<chapter_id>::<section_title>"`` → ``parent_chunk_id``.

    Used by ``create_child_chunks`` to attach the correct parent reference to
    every child fragment, enabling context injection at query time.
    """
    mapping: dict[str, str] = {}
    for parent in parents:
        for title in parent.section_titles:
            key = f"{parent.chapter_id}::{title}"
            mapping[key] = parent.chunk_id
    return mapping


# ──────────────────────────────────────────────────────────────────────────────
# CHILD CHUNK BUILDER
# ──────────────────────────────────────────────────────────────────────────────

def create_child_chunks(
    sections:   list[Section],
    parent_map: dict[str, str],
) -> list[ChildChunk]:
    """
    Split each Section into ChildChunks using ``_split_text()``.

    Each fragment receives:
    - A breadcrumb header  ``[Chapter Title › Section Title]``  prepended to
      its text, so it is fully self-contained when retrieved in isolation.
    - ``has_code``    re-derived via ``_is_code_like()`` (font info is gone).
    - ``example_ids`` / ``cross_refs`` re-extracted from the fragment text
      (a cross-reference that spans a split boundary will appear in both
      adjacent fragments — harmless duplication that improves recall).
    - ``parent_chunk_id`` pointing to the enclosing ParentChunk.
    """
    children: list[ChildChunk] = []

    for sec in sections:
        # Build full text with breadcrumb so every split fragment is contextual.
        full_text = f"[{sec.chapter_title} › {sec.title}]\n{sec.content}"
        fragments = _split_text(full_text, CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP)

        parent_id = parent_map.get(f"{sec.chapter_id}::{sec.title}", "")

        for fragment in fragments:
            has_code    = _is_code_like(fragment)
            example_ids = _extract_example_ids(fragment)
            cross_refs  = _extract_cross_refs(fragment)
            ctype       = _detect_chunk_type(sec.title, has_code)

            children.append(ChildChunk(
                chunk_id        = str(uuid.uuid4()),
                text            = fragment,
                parent_chunk_id = parent_id,
                part_id         = sec.part_id,
                part_title      = sec.part_title,
                chapter_id      = sec.chapter_id,
                chapter_title   = sec.chapter_title,
                section_title   = sec.title,
                page_start      = sec.page_start,
                page_end        = sec.page_end,
                has_code        = has_code,
                chunk_type      = ctype,
                example_ids     = example_ids,
                cross_refs      = cross_refs,
            ))

    log.info("Created %d child chunks.", len(children))
    return children


# ──────────────────────────────────────────────────────────────────────────────
# VECTOR STORE  —  ChromaDB
# ──────────────────────────────────────────────────────────────────────────────

def setup_vector_store(
    store_dir: Path,
) -> tuple[chromadb.Collection, chromadb.Collection]:
    """
    Delete any pre-existing store, then create a fresh PersistentClient with
    two collections and return ``(child_collection, parent_collection)``.

    Both collections use the same ``SentenceTransformerEmbeddingFunction``
    (all-MiniLM-L6-v2, L2-normalised → cosine similarity = dot product).

    Notes
    -----
    Parent chunks are embedded as well (ChromaDB requires an embedding per
    document), but they are truncated at 256 tokens by the model.  This is
    acceptable because parent chunks are *only ever retrieved by ID* via
    ``collection.get(ids=[...])``; they are never similarity-queried.
    """
    if store_dir.exists():
        log.info("Removing existing Vector_Store at '%s' …", store_dir)
        shutil.rmtree(store_dir)

    store_dir.mkdir(parents=True, exist_ok=True)
    log.info("Initialising ChromaDB PersistentClient at '%s' …", store_dir)

    client = chromadb.PersistentClient(path=str(store_dir))

    # SentenceTransformerEmbeddingFunction downloads the model on first run.
    # Subsequent runs load it from the local HuggingFace cache.
    log.info("Loading embedding model '%s' …", EMBEDDING_MODEL)
    ef = SentenceTransformerEmbeddingFunction(
        model_name           = EMBEDDING_MODEL,
        device               = "cpu",   # change to "cuda" if a GPU is available
        normalize_embeddings = True,    # L2-norm → cosine similarity = dot product
    )

    child_col = client.create_collection(
        name               = CHILD_COLLECTION,
        embedding_function = ef,
        metadata={
            "description":     "Child chunks (~800 chars) – primary semantic retrieval target",
            "embedding_model": EMBEDDING_MODEL,
            "hnsw:space":      "cosine",
        },
    )
    parent_col = client.create_collection(
        name               = PARENT_COLLECTION,
        embedding_function = ef,
        metadata={
            "description": (
                "Parent chunks (~3,500 chars) – context injection; "
                "retrieve via collection.get(ids=[parent_chunk_id])"
            ),
            "embedding_model": EMBEDDING_MODEL,
            "hnsw:space":      "cosine",
        },
    )

    log.info("Collections created: '%s', '%s'.", CHILD_COLLECTION, PARENT_COLLECTION)
    return child_col, parent_col


def _batched(items: list, n: int) -> Generator:
    """Yield successive non-overlapping batches of size ``n`` from ``items``."""
    for i in range(0, len(items), n):
        yield items[i : i + n]


def ingest_parents(col: chromadb.Collection, parents: list[ParentChunk]) -> None:
    """
    Embed and insert all ParentChunks into ``col``.

    Metadata notes
    --------------
    ``section_titles`` is stored as a JSON string because ChromaDB metadata
    values must be scalar types (str, int, float, bool).
    """
    log.info(
        "Ingesting %d parent chunks (batch_size=%d) …",
        len(parents), INGEST_BATCH_SIZE,
    )
    for batch in tqdm(_batched(parents, INGEST_BATCH_SIZE), desc="Parent chunks", unit="batch"):
        col.add(
            ids       = [p.chunk_id for p in batch],
            documents = [p.text     for p in batch],
            metadatas = [
                {
                    "part_id":        p.part_id,
                    "part_title":     p.part_title,
                    "chapter_id":     p.chapter_id,
                    "chapter_title":  p.chapter_title,
                    "page_start":     p.page_start,
                    "page_end":       p.page_end,
                    "section_titles": json.dumps(p.section_titles),
                    "chunk_type":     "parent",
                }
                for p in batch
            ],
        )
    log.info("Parent chunk ingestion complete.")


def ingest_children(col: chromadb.Collection, children: list[ChildChunk]) -> None:
    """
    Embed and insert all ChildChunks into ``col``.

    Metadata notes
    --------------
    ``example_ids`` and ``cross_refs`` are JSON strings (list → str) for the
    same ChromaDB scalar-type constraint as in ``ingest_parents``.
    """
    log.info(
        "Ingesting %d child chunks (batch_size=%d) …",
        len(children), INGEST_BATCH_SIZE,
    )
    for batch in tqdm(_batched(children, INGEST_BATCH_SIZE), desc="Child chunks ", unit="batch"):
        col.add(
            ids       = [c.chunk_id for c in batch],
            documents = [c.text     for c in batch],
            metadatas = [
                {
                    "parent_chunk_id": c.parent_chunk_id,
                    "part_id":         c.part_id,
                    "part_title":      c.part_title,
                    "chapter_id":      c.chapter_id,
                    "chapter_title":   c.chapter_title,
                    "section_title":   c.section_title,
                    "page_start":      c.page_start,
                    "page_end":        c.page_end,
                    "has_code":        c.has_code,
                    "chunk_type":      c.chunk_type,
                    "example_ids":     json.dumps(c.example_ids),
                    "cross_refs":      json.dumps(c.cross_refs),
                }
                for c in batch
            ],
        )
    log.info("Child chunk ingestion complete.")


# ──────────────────────────────────────────────────────────────────────────────
# VERIFICATION
# ──────────────────────────────────────────────────────────────────────────────

def verify_ingestion(
    child_col:  chromadb.Collection,
    parent_col: chromadb.Collection,
) -> None:
    """
    Query the actual document counts from ChromaDB after ingestion and log
    a sanity-check summary.  Warns if either collection is unexpectedly empty.
    """
    n_children = child_col.count()
    n_parents  = parent_col.count()

    log.info(
        "Verification — '%s': %d docs  |  '%s': %d docs",
        CHILD_COLLECTION, n_children,
        PARENT_COLLECTION, n_parents,
    )
    if n_children == 0 or n_parents == 0:
        log.warning(
            "One or both collections are empty. "
            "Review extraction logs for font/page-range issues."
        )


# ──────────────────────────────────────────────────────────────────────────────
# PIPELINE ORCHESTRATOR
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline() -> None:
    """
    End-to-end pipeline:

        PDF  ──►  Sections  ──►  Parent Chunks  ──►  Child Chunks  ──►  ChromaDB

    Stages
    ------
    1. Validate inputs (PDF must exist).
    2. ``extract_sections``     : PyMuPDF font-aware extraction → list[Section].
    3. ``create_parent_chunks`` : group sections by chapter    → list[ParentChunk].
    4. ``build_parent_map``     : section key → parent_chunk_id mapping.
    5. ``create_child_chunks``  : split sections               → list[ChildChunk].
    6. ``setup_vector_store``   : delete old store, create fresh ChromaDB.
    7. ``ingest_parents``       : embed + upsert parent chunks.
    8. ``ingest_children``      : embed + upsert child chunks.
    9. ``verify_ingestion``     : sanity-check document counts.
    """
    # ── Guard ─────────────────────────────────────────────────────────────────
    if not PDF_PATH.exists():
        log.error("PDF not found: %s", PDF_PATH)
        sys.exit(1)

    log.info("═" * 60)
    log.info("Fluent Python Chunking Pipeline")
    log.info("  PDF   : %s", PDF_PATH.name)
    log.info("  Store : %s", VECTOR_STORE_DIR)
    log.info("  Model : %s", EMBEDDING_MODEL)
    log.info("═" * 60)

    # ── Stage 1 + 2: PDF extraction ───────────────────────────────────────────
    sections = extract_sections(PDF_PATH)
    if not sections:
        log.error("No sections extracted. Aborting.")
        sys.exit(1)

    # ── Stage 3: Parent chunks ────────────────────────────────────────────────
    parents = create_parent_chunks(sections)

    # ── Stage 4: Parent map ───────────────────────────────────────────────────
    parent_map = build_parent_map(parents)

    # ── Stage 5: Child chunks ─────────────────────────────────────────────────
    children = create_child_chunks(sections, parent_map)

    # ── Stage 6: ChromaDB setup ───────────────────────────────────────────────
    child_col, parent_col = setup_vector_store(VECTOR_STORE_DIR)

    # ── Stage 7 + 8: Ingestion ────────────────────────────────────────────────
    ingest_parents(parent_col, parents)
    ingest_children(child_col, children)

    # ── Stage 9: Verify + summarise ───────────────────────────────────────────
    verify_ingestion(child_col, parent_col)

    log.info("═" * 60)
    log.info("Pipeline complete.")
    log.info("  Sections     : %d", len(sections))
    log.info("  Parent chunks: %d  →  '%s'", len(parents),  PARENT_COLLECTION)
    log.info("  Child chunks : %d  →  '%s'", len(children), CHILD_COLLECTION)
    log.info("  Vector Store : %s", VECTOR_STORE_DIR)
    log.info("═" * 60)


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_pipeline()