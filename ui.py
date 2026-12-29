#!/usr/bin/env python3
"""
ui.py  –  v1.0
===============
Streamlit frontend for the "Fluent Python — Question Answering Assistant".

This file is PRESENTATION LAYER ONLY. It owns no retrieval, embedding, or
generation logic — every answer is produced by calling
``retrieval_pipeline.get_pipeline().invoke(query, chat_history)``. If the
backend changes internally (different LLM, different vector store, etc.),
this file does not need to change, as long as ``RAGPipeline.invoke()``'s
signature and ``RAGResponse`` shape stay the same.

Architecture
------------
  CONFIG          → page/theme constants, no business logic
  CSS             → injected stylesheet (mockup-matched, light/dark variants)
  DATA MODELS     → ChatMessage / Conversation (UI-side state containers)
  SESSION STATE   → init + conversation CRUD helpers, all backed by st.session_state
  BACKEND BRIDGE  → cached pipeline loader, the ONLY place that imports retrieval_pipeline
  COMPONENTS      → small render_* functions, each renders one UI region
  CONTROLLER      → main() wires everything together; the single entry point

Persistence note
-----------------
Conversations live in ``st.session_state`` only — they reset on full page
reload / server restart. Swapping in cross-session persistence (a database,
``window.storage`` via a custom component, etc.) only requires changing the
functions in the SESSION STATE section; no other section needs to know.

Integration point
------------------
The backend contract this file relies on (see retrieval_pipeline.py):

    get_pipeline() -> RAGPipeline
    RAGPipeline.invoke(query: str, chat_history: list[dict]) -> RAGResponse

    RAGResponse:
        answer:           str
        citations:        list[Citation]        # citation.label(), .chapter_title, .page_start, .page_end
        retrieved_chunks: list[RetrievedChunk]   # chunk.text, chunk.relevance, chunk.citation
        is_fallback:      bool
        model_used:       str
        latency_ms:       int

Run
---
    streamlit run ui.py
"""

# ──────────────────────────────────────────────────────────────────────────────
# Standard Library
# ──────────────────────────────────────────────────────────────────────────────
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

# ──────────────────────────────────────────────────────────────────────────────
# Third-Party
# ──────────────────────────────────────────────────────────────────────────────
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# Backend (the ONLY business-logic import in this file)
# ──────────────────────────────────────────────────────────────────────────────
from retrieval_pipeline import get_pipeline, RAGResponse, Citation, RetrievedChunk


# ════════════════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════════════════

APP_TITLE        = "Fluent Python – Question Answering Assistant"
APP_TAGLINE      = "Your AI study companion"
BRAND_NAME       = "Fluent Python\nQA Assistant"
PAGE_ICON        = "📘"
INPUT_PLACEHOLDER = "Ask a question about the book..."

USER_AVATAR  = "🧑"
BOT_AVATAR   = "🤖"

# Simulated typing effect (RAGPipeline.invoke() is non-streaming; the UI
# reveals the returned text progressively for a better perceived experience).
STREAM_WORD_DELAY_SECONDS = 0.018

MAX_SIDEBAR_TITLE_CHARS = 42
NEW_CONVERSATION_TITLE  = "New Chat"

# Conversation history sent to the backend per call (UI sends everything it
# has; RAGPipeline internally windows this down — see retrieval_pipeline.MAX_HISTORY_TURNS).


# ════════════════════════════════════════════════════════════════════════════
# DATA MODELS  (UI-side only — distinct from backend's RAGResponse/Citation)
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class ChatMessage:
    """One turn in a conversation, as stored and rendered by the UI."""
    role:        Literal["user", "assistant"]
    content:     str
    timestamp:   str = field(default_factory=lambda: datetime.now().strftime("%I:%M %p"))
    citations:   list[Citation]        = field(default_factory=list)
    chunks:      list[RetrievedChunk]  = field(default_factory=list)
    model_used:  str  = ""
    is_fallback: bool = False
    feedback:    Literal["up", "down", None] = None


@dataclass
class Conversation:
    """A single saved chat thread, shown as one row in the sidebar."""
    id:         str
    title:      str
    created_at: datetime = field(default_factory=datetime.now)
    messages:   list[ChatMessage] = field(default_factory=list)

    def to_backend_history(self) -> list[dict]:
        """Convert to the plain ``[{"role", "content"}, ...]`` shape RAGPipeline expects."""
        return [{"role": m.role, "content": m.content} for m in self.messages]


# ════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ════════════════════════════════════════════════════════════════════════════

def init_session_state() -> None:
    """Idempotent session-state bootstrap. Safe to call on every rerun."""
    if "conversations" not in st.session_state:
        st.session_state.conversations: dict[str, Conversation] = {}
    if "active_id" not in st.session_state:
        st.session_state.active_id: str | None = None
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
    if "show_debug" not in st.session_state:
        st.session_state.show_debug = False

    # Guarantee at least one conversation exists on first load.
    if not st.session_state.conversations:
        create_conversation()


def create_conversation() -> str:
    """Create a new empty conversation, make it active, and return its ID."""
    conv_id = str(uuid.uuid4())
    st.session_state.conversations[conv_id] = Conversation(id=conv_id, title=NEW_CONVERSATION_TITLE)
    st.session_state.active_id = conv_id
    return conv_id


def get_active_conversation() -> Conversation:
    """Return the active Conversation, creating one if the active ID is stale/missing."""
    active_id = st.session_state.active_id
    if active_id not in st.session_state.conversations:
        active_id = create_conversation()
    return st.session_state.conversations[active_id]


def switch_conversation(conv_id: str) -> None:
    """Make ``conv_id`` the active conversation."""
    if conv_id in st.session_state.conversations:
        st.session_state.active_id = conv_id


def delete_conversation(conv_id: str) -> None:
    """Remove a conversation. Ensures at least one conversation always remains."""
    st.session_state.conversations.pop(conv_id, None)
    if not st.session_state.conversations:
        create_conversation()
    elif st.session_state.active_id == conv_id:
        st.session_state.active_id = next(iter(st.session_state.conversations))


def clear_active_conversation_messages() -> None:
    """Wipe messages in the active conversation but keep the conversation itself."""
    conv = get_active_conversation()
    conv.messages.clear()
    conv.title = NEW_CONVERSATION_TITLE


def maybe_autotitle_conversation(conv: Conversation, first_query: str) -> None:
    """Set the sidebar title from the first user message, once."""
    if conv.title == NEW_CONVERSATION_TITLE:
        trimmed = first_query.strip().replace("\n", " ")
        conv.title = (
            trimmed[:MAX_SIDEBAR_TITLE_CHARS] + "…"
            if len(trimmed) > MAX_SIDEBAR_TITLE_CHARS else trimmed
        )


# ════════════════════════════════════════════════════════════════════════════
# BACKEND BRIDGE
# ════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_pipeline():
    """
    Construct the RAGPipeline once per server process and cache it.

    Returns ``(pipeline, error_message)`` — exactly one will be non-None.
    Keeping the error as a return value (rather than raising) lets the
    caller decide how to present it instead of crashing the whole app.
    """
    try:
        return get_pipeline(), None
    except Exception as exc:  # noqa: BLE001 — surfaced to the user, not swallowed
        return None, str(exc)


def ask_backend(query: str, conv: Conversation) -> RAGResponse:
    """
    The single call site for backend invocation. Isolated here so error
    handling, retries, or request shaping only ever need to change in one place.
    """
    pipeline, error = load_pipeline()
    if pipeline is None:
        raise RuntimeError(f"Pipeline unavailable: {error}")
    return pipeline.invoke(query=query, chat_history=conv.to_backend_history())


# ════════════════════════════════════════════════════════════════════════════
# CSS
# ════════════════════════════════════════════════════════════════════════════

def _theme_vars(dark: bool) -> str:
    """Return the CSS custom-property block for the active theme."""
    if dark:
        return """
        --bg:#0F1117; --panel:#161924; --sidebar-bg:#13151D; --border:#262A38;
        --ink:#EDEEF3; --ink-soft:#B8BBC9; --ink-mute:#7A7E91;
        --purple:#8B6CF5; --purple-dark:#7C4DF5; --purple-light:#2A2147; --purple-pale:#211C38;
        --teal-bg:#16302D; --teal-ink:#4FD8C4; --code-bg:#1B1E29; --output-bg:#191C26;
        """
    return """
        --bg:#FFFFFF; --panel:#FFFFFF; --sidebar-bg:#F8F8FB; --border:#ECECF1;
        --ink:#1C1E29; --ink-soft:#4A4D5C; --ink-mute:#8A8D9B;
        --purple:#6D3CF2; --purple-dark:#5B2FE0; --purple-light:#EDE7FE; --purple-pale:#F3EFFE;
        --teal-bg:#D9F2EF; --teal-ink:#1B9C8E; --code-bg:#F8F8FA; --output-bg:#F6F6F8;
        """


def inject_css() -> None:
    """Inject the mockup-matched stylesheet, restyling Streamlit's default chrome."""
    dark = st.session_state.dark_mode
    st.markdown(f"""
    <style>
    :root {{ {_theme_vars(dark)} }}

    .stApp {{ background: var(--bg); }}
    #MainMenu, footer, header {{ visibility: hidden; }}

    /* ── Sidebar ─────────────────────────────────────────────────────── */
    [data-testid="stSidebar"] {{
        background: var(--sidebar-bg);
        border-right: 1px solid var(--border);
    }}
    [data-testid="stSidebar"] .block-container {{ padding-top: 1.6rem; }}

    .brand-row {{ display:flex; gap:12px; align-items:center; margin-bottom:4px; }}
    .brand-icon {{
        width:42px; height:42px; border-radius:11px; flex-shrink:0;
        background:linear-gradient(135deg,#8B5CF6,var(--purple));
        display:flex; align-items:center; justify-content:center; font-size:20px;
    }}
    .brand-name {{ font-weight:700; font-size:15px; color:var(--ink); line-height:1.25; white-space:pre-line; }}
    .brand-tag  {{ font-size:11.5px; color:var(--ink-mute); margin-top:10px; }}

    .sidebar-section-label {{
        font-size:10.5px; font-weight:700; letter-spacing:.06em; color:var(--ink-mute);
        text-transform:uppercase; margin:18px 0 6px 2px;
    }}

    /* Sidebar buttons (New Chat, conversation rows, footer items) */
    [data-testid="stSidebar"] .stButton button {{
        width:100%; text-align:left; border-radius:9px; font-size:12.8px;
        border:1px solid transparent; padding:8px 10px;
    }}
    [data-testid="stSidebar"] .stButton button[kind="primary"] {{
        background:var(--purple); color:#fff; font-weight:600; border:none;
    }}
    [data-testid="stSidebar"] .stButton button[kind="secondary"] {{
        background:transparent; color:var(--ink-soft);
    }}
    [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {{
        background:var(--purple-pale); color:var(--purple-dark);
    }}

    .conv-time {{ font-size:10.3px; color:var(--ink-mute); margin:-6px 0 4px 12px; }}

    /* ── Top bar ──────────────────────────────────────────────────────── */
    .topbar {{
        display:flex; justify-content:space-between; align-items:center;
        padding-bottom:14px; margin-bottom:6px; border-bottom:1px solid var(--border);
    }}
    .topbar h1 {{ font-size:19px; font-weight:700; color:var(--ink); margin:0; }}
    .status-row {{ display:flex; align-items:center; gap:6px; margin-top:5px; }}
    .status-dot {{ width:7px; height:7px; border-radius:50%; background:#22C55E; box-shadow:0 0 0 3px rgba(34,197,94,.18); }}
    .status-dot.error {{ background:#EF4444; box-shadow:0 0 0 3px rgba(239,68,68,.18); }}
    .status-row span {{ font-size:11.5px; color:var(--ink-mute); font-weight:500; }}

    /* ── Chat bubbles (restyle Streamlit's chat_message container) ─────── */
    [data-testid="stChatMessage"] {{
        background:transparent; border:none; padding:4px 0;
    }}
    .assistant-card {{
        background:var(--panel); border:1px solid var(--border); border-radius:4px 14px 14px 14px;
        padding:16px 18px; color:var(--ink-soft); font-size:13.6px; line-height:1.65;
    }}
    .user-card {{
        background:var(--purple-pale); border:1px solid var(--purple-light);
        border-radius:14px 14px 4px 14px; padding:12px 16px; color:var(--ink); font-weight:600;
        font-size:13.8px; display:inline-block;
    }}
    .msg-time {{ font-size:10.3px; color:var(--ink-mute); margin-top:6px; }}

    .citation-pill {{
        display:inline-block; background:var(--purple-light); color:var(--purple-dark);
        font-size:10.3px; font-weight:600; padding:2px 9px; border-radius:20px; margin-left:6px;
    }}
    .citation-row {{ font-size:12px; color:var(--ink-soft); margin:4px 0; }}
    .fallback-banner {{
        background:#FEF3C7; border:1px solid #FDE68A; color:#92400E;
        border-radius:8px; padding:8px 12px; font-size:12px; margin-bottom:10px;
    }}

    /* ── Input bar ───────────────────────────────────────────────────── */
    [data-testid="stChatInput"] textarea {{
        border-radius:14px !important; border:1px solid var(--border) !important;
    }}

    .footnote {{ text-align:center; font-size:10.5px; color:var(--ink-mute); padding:10px 0 2px; }}
    </style>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# COMPONENTS
# ════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> None:
    """Brand header, new-chat action, conversation list, and footer utilities."""
    with st.sidebar:
        st.markdown(f"""
        <div class="brand-row">
            <div class="brand-icon">{PAGE_ICON}</div>
            <div><div class="brand-name">{BRAND_NAME}</div></div>
        </div>
        <div class="brand-tag">{APP_TAGLINE}</div>
        """, unsafe_allow_html=True)

        st.write("")
        if st.button("➕  New Chat", type="primary", use_container_width=True, key="new_chat_btn"):
            create_conversation()
            st.rerun()

        st.markdown('<div class="sidebar-section-label">Chats</div>', unsafe_allow_html=True)
        _render_conversation_list()

        st.markdown("<div style='flex:1'></div>", unsafe_allow_html=True)
        st.divider()
        _render_sidebar_footer()


def _render_conversation_list() -> None:
    """One row per saved conversation: switch button + delete icon."""
    conversations = sorted(
        st.session_state.conversations.values(), key=lambda c: c.created_at, reverse=True
    )
    for conv in conversations:
        is_active = conv.id == st.session_state.active_id
        row_label = f"{'🟢' if is_active else '💬'}  {conv.title}"

        col_main, col_del = st.columns([5, 1])
        with col_main:
            if st.button(
                row_label, key=f"switch_{conv.id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                switch_conversation(conv.id)
                st.rerun()
        with col_del:
            if st.button("🗑️", key=f"delete_{conv.id}", help="Delete conversation"):
                delete_conversation(conv.id)
                st.rerun()

        if conv.messages:
            st.markdown(
                f'<div class="conv-time">{conv.messages[0].timestamp}</div>',
                unsafe_allow_html=True,
            )


def _render_sidebar_footer() -> None:
    """Book info, settings, clear-conversation, and dark-mode controls."""
    with st.expander("ℹ️  Book Information"):
        st.markdown(
            "**Fluent Python** (2nd Edition)\nLuciano Ramalho · O'Reilly, 2022\n\n"
            "Indexed via section-aware chunking into a Chroma vector store."
        )

    with st.expander("⚙️  Settings"):
        st.session_state.show_debug = st.toggle(
            "Show retrieved context", value=st.session_state.show_debug,
            help="Display the raw chunks used to generate each answer.",
        )

    if st.button("🗑️  Clear Conversation", use_container_width=True, key="clear_conv_btn"):
        clear_active_conversation_messages()
        st.rerun()

    dark = st.toggle("🌙  Dark Mode", value=st.session_state.dark_mode, key="dark_mode_toggle")
    if dark != st.session_state.dark_mode:
        st.session_state.dark_mode = dark
        st.rerun()


def render_topbar(backend_ready: bool) -> None:
    """App title + live backend status indicator."""
    status_text = "Knowledge base ready" if backend_ready else "Backend unavailable"
    status_class = "" if backend_ready else "error"
    st.markdown(f"""
    <div class="topbar">
        <div>
            <h1>{APP_TITLE}</h1>
            <div class="status-row">
                <div class="status-dot {status_class}"></div><span>{status_text}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_user_message(message: ChatMessage) -> None:
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(f"""
        <div class="user-card">{message.content}</div>
        <div class="msg-time">{message.timestamp}</div>
        """, unsafe_allow_html=True)


def render_citations(citations: list[Citation]) -> None:
    if not citations:
        return
    st.markdown('<div class="sidebar-section-label">Sources from Fluent Python</div>', unsafe_allow_html=True)
    for c in citations:
        st.markdown(
            f'<div class="citation-row">📄 {c.chapter_title} — {c.section_title} '
            f'<span class="citation-pill">p. {c.page_start}-{c.page_end}</span></div>',
            unsafe_allow_html=True,
        )


def render_debug_chunks(chunks: list[RetrievedChunk]) -> None:
    """Optional transparency panel — only shown when 'Show retrieved context' is on."""
    if not chunks or not st.session_state.show_debug:
        return
    with st.expander(f"🔍 Retrieved context ({len(chunks)} chunks)"):
        for i, chunk in enumerate(chunks, start=1):
            st.markdown(f"**{i}. {chunk.citation.label()}**  ·  relevance `{chunk.relevance:.2f}`")
            st.text(chunk.text[:400] + ("…" if len(chunk.text) > 400 else ""))


def render_feedback_row(message: ChatMessage, conv_id: str, msg_index: int) -> None:
    cols = st.columns([5, 0.6, 0.6, 4])
    cols[0].markdown(
        "<span style='font-size:11.8px;color:var(--ink-mute);'>Was this answer helpful?</span>",
        unsafe_allow_html=True,
    )
    if cols[1].button("👍", key=f"fb_up_{conv_id}_{msg_index}"):
        message.feedback = "up"
    if cols[2].button("👎", key=f"fb_down_{conv_id}_{msg_index}"):
        message.feedback = "down"
    if message.feedback:
        cols[3].caption(f"Marked as {'helpful' if message.feedback == 'up' else 'not helpful'} ✓")


def render_assistant_message(message: ChatMessage, conv_id: str, msg_index: int, animate: bool = False) -> None:
    """Render one assistant turn. ``animate=True`` plays the typing effect (newest reply only)."""
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        if message.is_fallback:
            st.markdown(f'<div class="fallback-banner">{message.content}</div>', unsafe_allow_html=True)
        else:
            placeholder = st.empty()
            if animate:
                stream_text(placeholder, message.content)
            else:
                placeholder.markdown(f'<div class="assistant-card">{message.content}</div>', unsafe_allow_html=True)

            render_citations(message.citations)
            render_debug_chunks(message.chunks)
            render_feedback_row(message, conv_id, msg_index)

        if message.model_used:
            st.caption(f"Generated by `{message.model_used}`")


def stream_text(placeholder, full_text: str, delay: float = STREAM_WORD_DELAY_SECONDS) -> None:
    """Reveal ``full_text`` word-by-word inside ``placeholder`` to simulate streaming."""
    words = full_text.split(" ")
    shown = ""
    for word in words:
        shown += (" " if shown else "") + word
        placeholder.markdown(f'<div class="assistant-card">{shown}▌</div>', unsafe_allow_html=True)
        time.sleep(delay)
    placeholder.markdown(f'<div class="assistant-card">{shown}</div>', unsafe_allow_html=True)


def render_chat_feed(conv: Conversation, animate_last: bool) -> None:
    """Replay every message in the active conversation."""
    last_index = len(conv.messages) - 1
    for i, message in enumerate(conv.messages):
        if message.role == "user":
            render_user_message(message)
        else:
            should_animate = animate_last and i == last_index
            render_assistant_message(message, conv.id, i, animate=should_animate)


# ════════════════════════════════════════════════════════════════════════════
# CONTROLLER
# ════════════════════════════════════════════════════════════════════════════

def handle_new_query(query: str, conv: Conversation) -> None:
    """
    Append the user's message, call the backend, append the assistant's
    reply, and auto-title the conversation on its first turn.
    """
    conv.messages.append(ChatMessage(role="user", content=query))
    maybe_autotitle_conversation(conv, query)
    render_user_message(conv.messages[-1])

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        with st.spinner("Searching the book…"):
            try:
                response: RAGResponse = ask_backend(query, conv)
            except Exception as exc:  # noqa: BLE001 — converted into a user-facing message
                error_message = ChatMessage(
                    role="assistant",
                    content=f"Something went wrong while generating an answer: {exc}",
                    is_fallback=True,
                )
                conv.messages.append(error_message)
                st.markdown(f'<div class="fallback-banner">{error_message.content}</div>', unsafe_allow_html=True)
                return

        assistant_message = ChatMessage(
            role        = "assistant",
            content     = response.answer,
            citations   = response.citations,
            chunks      = response.retrieved_chunks,
            model_used  = response.model_used,
            is_fallback = response.is_fallback,
        )
        conv.messages.append(assistant_message)

        if assistant_message.is_fallback:
            st.markdown(f'<div class="fallback-banner">{assistant_message.content}</div>', unsafe_allow_html=True)
        else:
            placeholder = st.empty()
            stream_text(placeholder, assistant_message.content)
            render_citations(assistant_message.citations)
            render_debug_chunks(assistant_message.chunks)
            render_feedback_row(assistant_message, conv.id, len(conv.messages) - 1)

        if assistant_message.model_used:
            st.caption(f"Generated by `{assistant_message.model_used}` · {response.latency_ms}ms")


def main() -> None:
    """Application entry point — page config, state init, layout, and the input loop."""
    st.set_page_config(page_title=APP_TITLE, page_icon=PAGE_ICON, layout="wide")

    init_session_state()
    inject_css()

    pipeline, backend_error = load_pipeline()
    render_sidebar()

    render_topbar(backend_ready=pipeline is not None)
    if backend_error:
        st.error(
            f"The Q&A backend could not be initialised: {backend_error}\n\n"
            "Check your .env file and that Vector_Store/ exists (run chunking.py first)."
        )
        st.stop()

    conv = get_active_conversation()

    chat_container = st.container()
    with chat_container:
        render_chat_feed(conv, animate_last=False)

    if query := st.chat_input(INPUT_PLACEHOLDER):
        with chat_container:
            handle_new_query(query, conv)

    st.markdown(
        '<div class="footnote">📘 Powered by RAG · Built with Streamlit</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
