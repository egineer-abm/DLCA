import os
from dataclasses import dataclass
from dotenv import load_dotenv
from openai import OpenAI

# Load values from the .env file into Python.
load_dotenv()


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str


def get_settings() -> Settings:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1").strip()
    model = os.getenv("OPENAI_MODEL", "openai/gpt-oss-20b").strip()

    # Stop immediately if the API key is missing.
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in the .env file.")

    return Settings(api_key=api_key, base_url=base_url, model=model)


def create_client(settings: Settings) -> OpenAI:
    # A configurable base URL lets compatible providers use the same SDK client.
    return OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
    )


# Mini-exercises:
# 1. Test missing-key handling without depending on a real .env file.
# 2. Add provider-specific checks for the endpoint and model settings.
