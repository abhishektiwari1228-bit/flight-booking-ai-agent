"""Interactive terminal chat:  python -m flight_agent.cli

Logs go to stderr as JSON (or to $FLIGHT_AGENT_LOG). Redirect with 2>agent.log to keep the chat clean.
"""
from __future__ import annotations

import sys

from .app import build_environment
from .booking import ConsentRequest
from .config import Settings
from .errors import LLMConfigError


def terminal_consent(request: ConsentRequest) -> bool:
    # Rendered by code from the hold record, so the model cannot alter what the traveler approves.
    print("\n" + "=" * 52 + "\n  PLEASE CONFIRM YOUR BOOKING\n" + "=" * 52)
    print(request.summary)
    print("=" * 52)
    answer = input('Type "yes" to book and pay, anything else to cancel: ').strip().lower()
    return answer in ("yes", "y")


def main() -> int:
    from .llm import AnthropicLLM

    settings = Settings.from_env()
    env = build_environment(llm=AnthropicLLM(settings), consent_provider=terminal_consent, settings=settings)
    print("Flight booking assistant. Type 'quit' to exit.\n")
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if user.lower() in ("quit", "exit"):
            return 0
        try:
            reply = env.agent.send(user)
        except LLMConfigError as e:
            print(f"Configuration error: {e}\nSign in with `ant auth login` or set ANTHROPIC_API_KEY.", file=sys.stderr)
            return 1
        print(f"\nagent> {reply.text}\n")
        if reply.handoff:
            print(f"[handed off to a human: {reply.handoff.reason}]")
            return 0


if __name__ == "__main__":
    sys.exit(main())
