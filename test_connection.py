"""Check that the token, model and provider work: python test_connection.py"""
from llm.llm_provider import LLMError, LLMProvider

try:
    print(LLMProvider().chat([{"role": "user", "content": "Reply with the word OK."}]))
except LLMError as error:
    raise SystemExit(f"Failed: {error}")
