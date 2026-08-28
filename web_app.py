import html
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
load_dotenv()
from werkzeug.utils import secure_filename

from pdf_to_text_extraction import extract_text_from_pdf
from rag_pipeline import PineconeConfigError, index_document, run_rag_query
from summarization import summarize_text


st.set_page_config(page_title="DocMind — AI Document Chat", layout="wide", page_icon="✦")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* --- Hide Streamlit chrome: Deploy button, toolbar, hamburger, footer --- */
    [data-testid="stAppDeployButton"] { display: none !important; }
    [data-testid="stToolbar"] { display: none !important; }
    #MainMenu { visibility: hidden; }
    header[data-testid="stHeader"] { background: transparent; }
    footer { visibility: hidden; }

    /* Deep-blue canvas with soft blue / green / warm-amber glows */
    .stApp {
        background:
            radial-gradient(circle at 14% -8%, rgba(37, 99, 235, 0.24), transparent 45%),
            radial-gradient(circle at 86% 4%, rgba(16, 185, 129, 0.16), transparent 42%),
            radial-gradient(circle at 62% 108%, rgba(234, 122, 59, 0.14), transparent 46%),
            #060a14;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
    }

    .gradient-title {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 2.8rem;
        text-align: center;
        background: linear-gradient(90deg, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.15rem;
    }
    .gradient-title.small {
        font-size: 1.55rem;
        text-align: left;
    }
    .gradient-subtitle {
        color: #93a4bd;
        font-size: 1.05rem;
        text-align: center;
        margin-top: 0.1rem;
        margin-bottom: 2.4rem;
    }

    /* --- Upload dropzone: centered, squarish, dashed --- */
    [data-testid="stFileUploaderDropzone"] {
        min-height: 260px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        gap: 0.6rem;
        background: rgba(96, 165, 250, 0.04) !important;
        border: 2px dashed rgba(96, 165, 250, 0.5) !important;
        border-radius: 22px !important;
        padding: 2rem !important;
        transition: border-color 0.2s ease, background 0.2s ease, transform 0.2s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(52, 211, 153, 0.7) !important;
        background: rgba(96, 165, 250, 0.07) !important;
        transform: translateY(-2px);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #2563eb, #0ea5e9);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 1.2rem;
        font-weight: 600;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 18px rgba(37, 99, 235, 0.45);
    }

    /* Chat input box */
    [data-testid="stChatInput"] {
        border: 1px solid rgba(96, 165, 250, 0.32) !important;
        border-radius: 14px !important;
        background: rgba(255, 255, 255, 0.04) !important;
    }

    /* --- Summary card (shown immediately, no dropdown) --- */
    .summary-heading {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.15rem;
        color: #34d399;
        margin: 0.4rem 0 0.6rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .summary-card {
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid rgba(96, 165, 250, 0.18);
        border-left: 4px solid #ea7a3b;
        border-radius: 16px;
        padding: 1.3rem 1.6rem;
        margin-bottom: 1.8rem;
        color: #e6ecf5;
        line-height: 1.65;
    }

    /* Chat message layout */
    .chat-container {
        max-width: 900px;
        margin: 0 auto;
    }
    .chat-row {
        display: flex;
        margin-bottom: 1.1rem;
    }
    .chat-row.user { justify-content: flex-end; }

    .chat-bubble.user {
        background: linear-gradient(135deg, #2563eb, #0ea5e9);
        color: white;
        padding: 0.65rem 1rem;
        border-radius: 1.1rem;
        border-bottom-right-radius: 0.25rem;
        max-width: 75%;
        line-height: 1.45;
        white-space: pre-wrap;
        word-wrap: break-word;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.3);
    }

    /* Assistant text is rendered by st.markdown, not raw HTML */
    .assistant-block {
        max-width: 900px;
        margin: 0 auto 1.1rem auto;
        line-height: 1.6;
        color: #e8edf5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Cached wrappers.
#
# The api_key parameter is named with a leading underscore so Streamlit
# skips hashing it -- otherwise your API key becomes part of the cache key.
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_extract_text(pdf_bytes, _api_key, _on_retry=None):
    """Keyed on the raw PDF bytes, so re-uploading the same file is free."""
    return extract_text_from_pdf(pdf_bytes, _api_key, on_retry=_on_retry)


@st.cache_data(show_spinner=False)
def cached_summarize_text(extracted_text, _api_key, _on_retry=None):
    """Keyed on the extracted text, so identical text isn't re-summarized."""
    return summarize_text(extracted_text, _api_key, on_retry=_on_retry)


def render_user_message(content):
    """Renders a user bubble. content is escaped -- it is untrusted input."""
    st.markdown(
        f'<div class="chat-container">'
        f'<div class="chat-row user">'
        f'<div class="chat-bubble user">{html.escape(content)}</div>'
        f"</div></div>",
        unsafe_allow_html=True,
    )


def render_assistant_message(content):
    """Renders an assistant answer as markdown, so lists and bold work."""
    st.markdown('<div class="assistant-block">', unsafe_allow_html=True)
    st.markdown(content)
    st.markdown("</div>", unsafe_allow_html=True)


def make_retry_notifier(placeholder):
    """
    Returns an on_retry(attempt, total) callback that writes a subtle
    'high traffic, retrying' message into the given st.empty() placeholder.
    """
    def on_retry(attempt, _total):
        placeholder.caption(
            f"⏳ Model is currently experiencing high traffic, retrying {attempt}…"
        )
    return on_retry


def process_pdf(pdf_bytes, api_key, doc_id, on_retry=None):
    """
    Extract -> index -> summarize, entirely in memory.

    Returns (extracted_text, summary), or (None, None) after showing the real
    error. Every failure mode gets its own message; none are swallowed.
    """
    try:
        extracted_text = cached_extract_text(pdf_bytes, api_key, on_retry)
    except Exception as e:
        st.error(f"**Text extraction failed** — `{type(e).__name__}`: {e}")
        return None, None

    try:
        index_document(extracted_text, doc_id=doc_id)
    except PineconeConfigError as e:
        st.error(f"**Pinecone is not configured** — {e}")
        return None, None
    except Exception as e:
        st.error(f"**Indexing failed** — `{type(e).__name__}`: {e}")
        return None, None

    try:
        summary = cached_summarize_text(extracted_text, api_key, on_retry)
    except Exception as e:
        st.error(f"**Summarization failed** — `{type(e).__name__}`: {e}")
        return None, None

    return extracted_text, summary


def reset_session():
    """Clears everything so the app returns to the upload landing screen."""
    st.session_state.summary = None
    st.session_state.pdf_filename = None
    st.session_state.doc_id = None
    st.session_state.conversation_history = []
    st.session_state.processed_filename = None


# --- API key comes from the environment only, no user input ---
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    st.error(
        "GOOGLE_API_KEY not found. Set it in your .env file locally "
        "(GOOGLE_API_KEY=your_key_here), or under App settings → Secrets "
        "if this is deployed on Streamlit Cloud."
    )
    st.stop()

# --- Initialize session state ---
for key, default in {
    "summary": None,
    "pdf_filename": None,
    "doc_id": None,
    "conversation_history": [],
    "processed_filename": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ==================================================================
# Landing screen
# ==================================================================
if not st.session_state.summary:
    st.markdown('<div class="gradient-title">DocMind</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="gradient-subtitle">Upload a document. Get an instant summary. '
        "Ask it anything.</div>",
        unsafe_allow_html=True,
    )

    # Center + narrow the uploader so it reads as a square-ish drop card.
    _, center, _ = st.columns([1, 1.6, 1])
    with center:
        uploaded_file = st.file_uploader("Drop a PDF here or click to browse", type="pdf")

    if uploaded_file is not None and uploaded_file.name != st.session_state.processed_filename:
        safe_name = secure_filename(uploaded_file.name)
        doc_id = Path(safe_name).stem or "document"

        retry_placeholder = st.empty()
        with st.spinner("Reading and understanding your document..."):
            extracted_text, summary = process_pdf(
                uploaded_file.getvalue(),
                api_key,
                doc_id=doc_id,
                on_retry=make_retry_notifier(retry_placeholder),
            )
        retry_placeholder.empty()

        if extracted_text and summary:
            st.session_state.summary = summary
            st.session_state.pdf_filename = uploaded_file.name
            st.session_state.doc_id = doc_id
            st.session_state.processed_filename = uploaded_file.name
            st.session_state.conversation_history = []
            st.rerun()

# ==================================================================
# Chat screen
# ==================================================================
else:
    header_col, action_col = st.columns([6, 1])
    with header_col:
        st.markdown(
            f'<div class="gradient-title small">'
            f"{html.escape(st.session_state.pdf_filename)}</div>",
            unsafe_allow_html=True,
        )
    with action_col:
        if st.button("New doc"):
            reset_session()
            st.rerun()

    # Summary is shown immediately, in a styled card -- no dropdown to open.
    st.markdown('<div class="summary-heading">📄 Document summary</div>', unsafe_allow_html=True)
    st.markdown('<div class="summary-card">', unsafe_allow_html=True)
    st.markdown(st.session_state.summary)
    st.markdown("</div>", unsafe_allow_html=True)

    for msg in st.session_state.conversation_history:
        if msg["role"] == "user":
            render_user_message(msg["content"])
        else:
            render_assistant_message(msg["content"])

    question = st.chat_input("Ask a question about the document...")

    if question:
        history_so_far = list(st.session_state.conversation_history)
        st.session_state.conversation_history.append({"role": "user", "content": question})

        retry_placeholder = st.empty()
        try:
            with st.spinner("Thinking..."):
                answer = run_rag_query(
                    question,
                    doc_id=st.session_state.doc_id,
                    api_key=api_key,
                    history=history_so_far,
                    on_retry=make_retry_notifier(retry_placeholder),
                )
        except PineconeConfigError as e:
            st.error(f"**Pinecone is not configured** — {e}")
            st.session_state.conversation_history.pop()
            st.stop()
        except Exception as e:
            st.error(f"**Query failed** — `{type(e).__name__}`: {e}")
            # Don't persist a failed turn as if the assistant had answered it.
            st.session_state.conversation_history.pop()
            st.stop()

        st.session_state.conversation_history.append({"role": "assistant", "content": answer})
        st.rerun()
