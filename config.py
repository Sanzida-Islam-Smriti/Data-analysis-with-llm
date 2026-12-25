"""Application settings, read from environment variables or a .env file."""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """LLM connection settings. Change .env to switch model or provider."""

    api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""), repr=False)
    base_url: str = field(default_factory=lambda: os.getenv(
        "LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    model: str = field(default_factory=lambda: os.getenv(
        "LLM_MODEL", "openai/gpt-oss-120b"))
    timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "60")))
