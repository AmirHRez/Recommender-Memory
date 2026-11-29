"""
LLM clients. Everything else in the library only talks to the `LLMClient` interface,
so OpenAI, a local vLLM server, or a fake (for tests) are interchangeable.
"""

import json
import logging
import re
import time
import os
from collections.abc import Callable

logger = logging.getLogger(__name__)


def parse_json(text: str) -> dict | list:
    """Parse JSON from an LLM reply (tolerates ```json fences and extra text)."""
    text = re.sub(r"^```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def get_list(data, key: str) -> list:
    """
    The items of a reply that should look like {key: [...]}.
    Models sometimes answer with the bare list instead, so accept that too.
    """
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get(key), list):
        return data[key]
    return []


class LLMClient:
    """Base class. Subclasses implement complete(); everything else is shared."""

    def __init__(self, requests_per_minute: float | None = None):
        """requests_per_minute: pause between calls to stay under a provider's rate limit."""
        self.min_interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._last_call = float("-inf")
        # Token counters, handy for the paper's cost analysis
        self.n_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def complete(self, prompt: str, json_mode: bool = False) -> str:
        raise NotImplementedError

    def _wait_turn(self):
        """Call at the start of complete(): sleeps if the previous call was too recent."""
        wait = self._last_call + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def complete_json(self, prompt: str, retries: int = 2) -> dict | list:
        """Ask for JSON; if the reply can't be parsed, ask again (up to `retries` more times)."""
        error = None
        for attempt in range(retries + 1):
            reply = self.complete(prompt, json_mode=True)
            try:
                return parse_json(reply)
            except json.JSONDecodeError as e:
                error = e
                logger.warning(
                    "Invalid JSON from LLM (attempt %d/%d)", attempt + 1, retries + 1
                )
        raise ValueError(
            f"LLM did not return valid JSON after {retries + 1} attempts"
        ) from error


class OpenAIClient(LLMClient):
    """
    Any OpenAI-compatible endpoint. For a local model served by vLLM or LM Studio, set
    base_url (e.g. "http://localhost:8000/v1"). The API key is read from OPENAI_API_KEY.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,  # the paper uses 0 for reproducibility
        max_retries: int = 3,  # retries on network / rate-limit errors (handled by openai)
        requests_per_minute: float | None = None,  # e.g. 15 for Gemini's free tier
    ):
        super().__init__(requests_per_minute)
        from openai import (
            OpenAI,
        )  # imported here so the package is only needed if you use it

        self.model = model
        self.temperature = temperature
        self._client = OpenAI(
            base_url=base_url, api_key=api_key, max_retries=max_retries
        )

    @classmethod
    def ollama(
        cls, model: str, host: str = "http://localhost:11434", **kwargs
    ) -> "OpenAIClient":
        """Local Ollama server, e.g. OpenAIClient.ollama("qwen2.5:7b"). No real API key is needed."""
        return cls(
            model=model, base_url=f"{host.rstrip('/')}/v1", api_key="ollama", **kwargs
        )

    def complete(self, prompt: str, json_mode: bool = False) -> str:
        self._wait_turn()
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            **extra,
        )
        self.n_calls += 1
        if response.usage:
            self.input_tokens += response.usage.prompt_tokens
            self.output_tokens += response.usage.completion_tokens
        return response.choices[0].message.content or ""


class FakeLLM(LLMClient):
    """
    For tests and offline development. `responses` can be:
      - a string (returned every time)
      - a list of strings (returned in order, the last one repeats)
      - a function prompt -> string
    All prompts it receives are kept in `self.prompts`.
    """

    def __init__(
        self,
        responses: str | list[str] | Callable[[str], str],
        requests_per_minute: float | None = None,
    ):
        super().__init__(requests_per_minute)
        self.responses = responses
        self.prompts: list[str] = []

    def complete(self, prompt: str, json_mode: bool = False) -> str:
        self._wait_turn()
        self.prompts.append(prompt)
        self.n_calls += 1
        if callable(self.responses):
            return self.responses(prompt)
        if isinstance(self.responses, str):
            return self.responses
        return self.responses[min(len(self.prompts) - 1, len(self.responses) - 1)]


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_FREE_TIER_RPM = 15
DEFAULT_MODELS = {
    "ollama": "qwen2.5:7b",
    "openai": "gpt-4o-mini",
}  # no default for gemini: names change


def create_client(
    backend: str = "ollama", model: str | None = None, rpm: float | None = None
) -> LLMClient:
    """
    Build a client by name.
      ollama : local server, no key
      openai : needs OPENAI_API_KEY
      gemini : needs GEMINI_API_KEY; paced to 15 requests/min (free tier) unless rpm is given
    """
    model = model or DEFAULT_MODELS.get(backend)
    if backend not in ("ollama", "openai", "gemini"):
        raise ValueError(f"Unknown backend: {backend}")
    if model is None:
        raise ValueError(f"A model name is required for the {backend} backend")

    if backend == "ollama":
        return OpenAIClient.ollama(model, requests_per_minute=rpm)
    if backend == "gemini":
        key = os.environ.get("GEMINI_API_KEY")

        if not key:
            raise ValueError("Set the GEMINI_API_KEY environment variable")
        return OpenAIClient(
            model=model,
            api_key=key,
            base_url=GEMINI_URL,
            requests_per_minute=rpm or GEMINI_FREE_TIER_RPM,
        )
    return OpenAIClient(model=model, requests_per_minute=rpm)
