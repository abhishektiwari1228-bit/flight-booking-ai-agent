"""Wires the services together. The CLI, tests and evals all build agents here."""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from datetime import date
from typing import Callable, Optional

from .agent import FlightAgent, Handoff
from .booking import BookingService, ConsentGate
from .config import Settings
from .inventory import FlightInventory
from .llm import LLMClient
from .logging_utils import get_logger
from .retrieval import PolicyRetriever
from .tools import ConsentProvider, ToolExecutor


@dataclass
class Environment:
    inventory: FlightInventory
    gate: ConsentGate
    booking: BookingService
    retriever: PolicyRetriever
    executor: ToolExecutor
    agent: FlightAgent


def build_environment(*, llm: LLMClient, consent_provider: ConsentProvider, settings: Optional[Settings] = None,
                      today: Optional[date] = None, logger: Optional[logging.Logger] = None,
                      session_id: Optional[str] = None, clock: Callable[[], float] = time.time,
                      on_handoff: Optional[Callable[[Handoff], None]] = None,
                      retriever: Optional[PolicyRetriever] = None) -> Environment:
    settings = settings or Settings()
    today = today or date.today()
    inventory = FlightInventory()
    gate = ConsentGate()
    booking = BookingService(inventory, gate, clock=clock, hold_ttl_seconds=settings.hold_ttl_seconds)
    retriever = retriever or PolicyRetriever()
    executor = ToolExecutor(inventory=inventory, booking=booking, gate=gate, retriever=retriever,
                            consent_provider=consent_provider, session_id=session_id or uuid.uuid4().hex[:12],
                            today=today)
    agent = FlightAgent(llm, executor, settings, logger or get_logger(path=settings.log_path), today, on_handoff)
    return Environment(inventory, gate, booking, retriever, executor, agent)
