"""Thin client for any OpenAI-compatible chat API (Groq by default)."""
from openai import OpenAI, OpenAIError

from config import Settings


class LLMError(Exception):
    """A readable error from the LLM layer."""


class LLMProvider:
    """Send chat messages to the configured model."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        if not self.settings.api_key:
            raise LLMError("LLM_API_KEY is missing. Add it to your .env file.")
        self.client = OpenAI(base_url=self.settings.base_url,
                             api_key=self.settings.api_key,
                             timeout=self.settings.timeout)

    def chat(self, messages: list[dict], temperature: float = 0.1,
             max_tokens: int = 2000) -> str:
        """Return the model's reply text, or raise LLMError."""
        try:
            response = self.client.chat.completions.create(
                model=self.settings.model, messages=messages,
                temperature=temperature, max_tokens=max_tokens)
        except OpenAIError as exc:
            status = getattr(exc, "status_code", None)
            hints = {401: "Check that your API key is valid.",
                     402: "No credit left. Add credit with your provider.",
                     403: "The token needs permission to use this model.",
                     429: "Rate limit reached. Wait and retry."}
            raise LLMError(hints.get(status, f"LLM request failed: {exc}")) from exc
        text = response.choices[0].message.content if response.choices else None
        if not text:
            raise LLMError("The model returned an empty answer.")
        return text.strip()
