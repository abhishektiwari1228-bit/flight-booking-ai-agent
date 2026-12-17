"""A scripted stand-in for the model: returns pre-written responses in order.

Responses mimic the SDK's shape (content blocks with .type, stop_reason, usage),
so the real agent loop runs unchanged. Used by unit tests and offline evals to
check the *harness* deterministically, with no API calls.
"""
from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any, Callable, List, Union

_ids = itertools.count(1)


def _response(blocks: List[Any], stop_reason: str, **extra: Any) -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=1000, output_tokens=50, cache_read_input_tokens=900,
                            cache_creation_input_tokens=0)
    return SimpleNamespace(content=blocks, stop_reason=stop_reason, usage=usage, model="scripted",
                           stop_details=extra.get("stop_details"), _request_id=None)


def say(text: str) -> SimpleNamespace:
    return _response([SimpleNamespace(type="text", text=text)], "end_turn")


def call(name: str, tool_input: dict) -> SimpleNamespace:
    return calls((name, tool_input))


def calls(*pairs: tuple) -> SimpleNamespace:
    """Several tool calls in one response (parallel tool use)."""
    blocks = [SimpleNamespace(type="tool_use", id=f"toolu_{next(_ids):04d}", name=n, input=i) for n, i in pairs]
    return _response(blocks, "tool_use")


def refusal(category: str = "cyber") -> SimpleNamespace:
    return _response([], "refusal", stop_details=SimpleNamespace(type="refusal", category=category))


def truncated() -> SimpleNamespace:
    return _response([SimpleNamespace(type="text", text="Sure, here is a very long")], "max_tokens")


Step = Union[SimpleNamespace, Callable[[List[dict]], SimpleNamespace]]


class ScriptedLLM:
    def __init__(self, steps: List[Step] = None) -> None:
        self.steps: List[Step] = list(steps or [])
        self.requests: List[dict] = []

    def extend(self, steps: List[Step]) -> None:
        self.steps.extend(steps)

    def create(self, *, system, tools, messages):
        self.requests.append({"system": system, "tools": tools, "messages": list(messages)})
        if not self.steps:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        step = self.steps.pop(0)
        return step(messages) if callable(step) else step
