from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Settings:
    model: str = "claude-opus-5-5"
    # Opus 5.5 always thinks; effort is the depth/cost knob. Its default is
    # "medium" — set explicitly so a default change never silently shifts behavior.
    effort: str = "medium"
    max_tokens: int = 16000
    # Hard cap on model calls per user turn: stops runaway tool loops.
    max_steps_per_turn: int = 12
    # This many tool errors in a row means the agent is stuck -> human handoff.
    max_consecutive_tool_errors: int = 3
    hold_ttl_seconds: int = 15 * 60
    # Server-side refusal fallback (Claude API only; turn off on Bedrock/Vertex/Foundry).
    use_server_fallbacks: bool = True
    log_path: Optional[str] = None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model=os.getenv("FLIGHT_AGENT_MODEL", cls.model),
            effort=os.getenv("FLIGHT_AGENT_EFFORT", cls.effort),
            max_steps_per_turn=int(os.getenv("FLIGHT_AGENT_MAX_STEPS", cls.max_steps_per_turn)),
            use_server_fallbacks=os.getenv("FLIGHT_AGENT_FALLBACKS", "1") == "1",
            log_path=os.getenv("FLIGHT_AGENT_LOG"),
        )
