"""Pinecone-backed RAG: chunk -> upsert -> retrieve -> answer with Gemini.

Key difference from the original: Pinecone is NOT initialized at import time.
The original ran `pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))` and
`index = pc.Index("data")` as module-level side effects, so a missing key or an
unreachable index killed the whole app on import with an opaque traceback --
before Streamlit could render a single thing. Now it's lazy, cached, and fails
with a message that tells you what to fix.
"""

import functools
import os

from google import genai
from pinecone import Pinecone

from pdf_to_text_extraction import (
    MODEL_NAME,
    build_config,
    generate_with_retry,
    response_text_or_raise,
)

PINECONE_API_KEY_ENV_VAR = "PINECONE_API_KEY"
INDEX_NAME = "data"
NAMESPACE = "pdf-vault"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_K = 5
MAX_HISTORY_TURNS = 6

ANSWER_MAX_OUTPUT_TOKENS = 4096
REWRITE_MAX_OUTPUT_TOKENS = 256


class PineconeConfigError(RuntimeError):
    """Raised when Pinecone can't be reached or isn't configured."""


@functools.lru_cache(maxsize=1)
def get_index():
    """
    Lazily creates the Pinecone client and index handle, once per process.

    Raises:
        PineconeConfigError: key missing, or the index can't be opened.
    """
    api_key = os.getenv(PINECONE_API_KEY_ENV_VAR)
    if not api_key:
        raise PineconeConfigError(
            f"{PINECONE_API_KEY_ENV_VAR} is not set. Add it to your .env file "
            "(local) or to Streamlit secrets (deployed)."
        )

    try:
        pc = Pinecone(api_key=api_key)
        return pc.Index(INDEX_NAME)
    except Exception as e:
        raise PineconeConfigError(
            f"Could not open Pinecone index '{INDEX_NAME}': {e}. "
            "Check that the index exists and was created with integrated "
            "embedding (it must support upsert_records / search)."
        ) from e


def chunk_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Splits text into overlapping chunks by character count."""
    if not text:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - chunk_overlap

    return chunks


def index_document(text, doc_id, batch_size=96):
    """
    Upserts raw text chunks; Pinecone embeds them server-side (integrated
    inference). Batched, because a large document can otherwise exceed the
    per-request payload limit.

    Returns the number of chunks indexed.
    """
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No text to index -- extraction may have failed.")

    index = get_index()

    records = [
        {"id": f"{doc_id}_chunk_{i}", "text": chunk, "doc_id": doc_id}
        for i, chunk in enumerate(chunks)
    ]

    for start in range(0, len(records), batch_size):
        index.upsert_records(namespace=NAMESPACE, records=records[start:start + batch_size])

    return len(chunks)


def extract_hits(response):
    """
    Pinecone's search response nests hits under `result`:
        {"result": {"hits": [...]}, "usage": {...}}
    Handles both dict-like and object-like SDK returns.
    """
    if isinstance(response, dict):
        result = response.get("result", {})
        hits = result.get("hits", []) if isinstance(result, dict) else getattr(result, "hits", [])
    else:
        result = getattr(response, "result", None)
        hits = getattr(result, "hits", []) if result is not None else []

    return hits or []


def retrieve_relevant_chunks(question, doc_id, k=TOP_K):
    """Semantic search over this document's chunks only."""
    index = get_index()

    response = index.search(
        namespace=NAMESPACE,
        query={
            "inputs": {"text": question},
            "top_k": k,
            "filter": {"doc_id": {"$eq": doc_id}},
        },
    )

    retrieved = []
    for hit in extract_hits(response):
        fields = hit.get("fields") if isinstance(hit, dict) else getattr(hit, "fields", None)
        if not fields:
            continue
        text = fields.get("text") if isinstance(fields, dict) else getattr(fields, "text", None)
        if text:
            retrieved.append(text)

    return retrieved


def format_history(history):
    """Turns history dicts into a plain-text transcript of the recent turns."""
    if not history:
        return ""
    recent = history[-MAX_HISTORY_TURNS:]
    return "\n".join(f"{turn['role'].capitalize()}: {turn['content']}" for turn in recent)


def contextualize_question(question, history, api_key):
    """
    Rewrites a follow-up into a standalone question so retrieval works.
    Falls back to the original question if the rewrite fails -- a degraded
    query still beats a crashed app.
    """
    if not history:
        return question

    prompt = (
        "You are reformulating a follow-up question so it can be understood on "
        "its own. Use the conversation below to resolve any pronouns in the "
        "follow-up question. Return ONLY the rewritten standalone question, "
        "with no extra commentary.\n\n"
        f"Conversation so far:\n{format_history(history)}\n\n"
        f"Follow-up question: {question}\n"
        "Standalone question:"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=build_config(REWRITE_MAX_OUTPUT_TOKENS),
        )
        rewritten = (getattr(response, "text", "") or "").strip()
        return rewritten or question
    except Exception:
        return question


def run_rag_query(question, doc_id, api_key, history=None, on_retry=None):
    """
    Multi-turn RAG query. Raises on failure so the caller can surface the real
    error, rather than returning an error string that gets stored in the chat
    history as if the assistant had said it.
    """
    history = history or []

    standalone_question = contextualize_question(question, history, api_key)
    relevant_chunks = retrieve_relevant_chunks(standalone_question, doc_id)

    if not relevant_chunks:
        return "I couldn't find relevant content in the document to answer that."

    context = "\n\n---\n\n".join(relevant_chunks)
    history_text = format_history(history)

    parts = [
        "You are a knowledgeable assistant discussing a specific document with "
        "the user.\n\n"
        "How to use the document context below:\n"
        "- For factual questions about the document, ground your answer strictly "
        "in the context.\n"
        "- For evaluative or analytical questions (e.g. rating, critiquing, "
        "summarizing strengths/weaknesses), use your own reasoning on top of "
        "what is in the context -- don't refuse just because the exact phrasing "
        "isn't present.\n"
    ]

    if history_text:
        parts.append(f"\nConversation so far:\n{history_text}\n")

    parts.append(f"\nDocument context:\n{context}\n")
    parts.append(f"\nCurrent question: {question}\nAnswer:")

    client = genai.Client(api_key=api_key)
    response = generate_with_retry(
        client,
        on_retry=on_retry,
        model=MODEL_NAME,
        contents="".join(parts),
        config=build_config(ANSWER_MAX_OUTPUT_TOKENS),
    )

    return response_text_or_raise(response, "answering the question")
