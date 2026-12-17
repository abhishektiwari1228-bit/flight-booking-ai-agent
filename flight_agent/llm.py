"""Model adapter. The agent depends on the small `LLMClient` interface, not on the SDK,
so tests and offline evals can plug in a scripted model.

Requires the `anthropic` package (Python 3.10+) only when AnthropicLLM is used.
"""
from __future__ import annotations

from typing import Any, List, Protocol

from .config import Settings
from .errors import LLMConfigError, LLMUnavailable

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMClient(Protocol):
    def create(self, *, system: List[dict], tools: List[dict], messages: List[dict]) -> Any: ...


class AnthropicLLM:
    def __init__(self, settings: Settings, client: Any = None) -> None:
        import anthropic  # imported lazily so the rest of the package runs without it

        self._anthropic = anthropic
        self.settings = settings
        # The SDK already retries 429/5xx/connection errors with backoff; don't add another loop.
        self.client = client or anthropic.Anthropic(max_retries=3, timeout=120.0)

    def create(self, *, system: List[dict], tools: List[dict], messages: List[dict]) -> Any:
        a, s = self._anthropic, self.settings
        kwargs = dict(
            model=s.model,
            max_tokens=s.max_tokens,
            system=system,
            tools=tools,
            messages=messages,
            output_config={"effort": s.effort},
        )
        try:
            if s.use_server_fallbacks:
                # If a safety classifier declines, the API re-runs the request on a
                # fallback model inside the same call instead of returning a refusal.
                return self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
            return self.client.messages.create(**kwargs)
        except (a.AuthenticationError, a.PermissionDeniedError, a.NotFoundError, a.BadRequestError) as e:
            raise LLMConfigError(f"{type(e).__name__}: {e}") from e  # a bug or bad config: fail loudly
        except a.RateLimitError as e:
            raise LLMUnavailable(f"rate limited after retries (request_id={getattr(e, 'request_id', None)})") from e
        except a.APIStatusError as e:
            raise LLMUnavailable(f"API error {e.status_code} after retries") from e
        except a.APIConnectionError as e:
            raise LLMUnavailable("could not reach the API after retries") from e
        except TypeError as e:
            if "authentication" in str(e).lower():  # the SDK found no credentials at all
                raise LLMConfigError("no Anthropic credentials found") from e
            raise
