"""Text -> summary via Gemini.

Same "fail loudly" contract as the rest of the app: on any error this RAISES
instead of returning None, so web_app.py can show the real cause instead of a
silently blank summary. Reuses MODEL_NAME / build_config / response_text_or_raise
from pdf_to_text_extraction so behaviour stays consistent across modules.
"""

from google import genai

from pdf_to_text_extraction import (
    MODEL_NAME,
    build_config,
    generate_with_retry,
    response_text_or_raise,
)

SUMMARY_MAX_OUTPUT_TOKENS = 2048

SUMMARY_PROMPT = (
    "Provide a summary of the following document, including: "
    "1. The main topic or theme. "
    "2. The key supporting points or arguments. "
    "3. The overall conclusion or message:\n\n"
)


def summarize_text(text, api_key, on_retry=None):
    """
    Summarizes the given text using Gemini. Raises on failure.

    Raises:
        ValueError:   empty/blank input text, or no API key.
        RuntimeError: the API call succeeded but returned no usable text.
        Exception:    whatever the Gemini SDK raises (auth, quota, network) --
                      deliberately NOT swallowed.
    """
    if not api_key:
        raise ValueError("An API key is required to summarize.")

    if not text or not text.strip():
        raise ValueError("There is no text to summarize.")

    client = genai.Client(api_key=api_key)
    response = generate_with_retry(
        client,
        on_retry=on_retry,
        model=MODEL_NAME,
        contents=SUMMARY_PROMPT + text,
        config=build_config(SUMMARY_MAX_OUTPUT_TOKENS),
    )

    return response_text_or_raise(response, "summarization")
