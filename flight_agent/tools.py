"""Tool definitions (what the model sees) and the executor (what actually runs).

Rule of thumb: the schema and description steer the model; the executor
*enforces*. Anything that must never happen (booking without consent, bad
inputs reaching the supplier) is checked here, not in the prompt.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Dict, List, Optional

from . import validation as v
from .booking import BookingService, ConsentGate, ConsentRequest
from .errors import BusinessRuleError, ConsentRequired, ServiceFailure, ValidationError
from .inventory import AIRPORTS, FlightInventory
from .retrieval import PolicyRetriever

ConsentProvider = Callable[[ConsentRequest], bool]

_PASSENGER = {
    "type": "object",
    "properties": {
        "first_name": {"type": "string"},
        "last_name": {"type": "string"},
        "date_of_birth": {"type": "string", "description": "YYYY-MM-DD"},
    },
    "required": ["first_name", "last_name", "date_of_birth"],
    "additionalProperties": False,
}

TOOL_DEFINITIONS: List[dict] = [
    {
        "name": "search_flights",
        "description": (
            "Search one-way flights for a route and date. Returns up to 3 flights with departure/arrival "
            "times (local), seats left, and the per-passenger price for each fare class (basic, standard, flex). "
            f"Served airports: {', '.join(sorted(AIRPORTS))}."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "3-letter IATA code, e.g. JFK"},
                "destination": {"type": "string", "description": "3-letter IATA code, e.g. LAX"},
                "departure_date": {"type": "string", "description": "YYYY-MM-DD"},
                "passengers": {"type": "integer", "description": "Number of travelers, 1-9"},
                "cabin": {"type": "string", "enum": list(v.CABINS)},
            },
            "required": ["origin", "destination", "departure_date", "passengers", "cabin"],
            "additionalProperties": False,
        },
    },
    {
        "name": "retrieve_fare_rules",
        "description": (
            "Look up the airline's written policy on baggage, changes, cancellations, refunds, holds and payment. "
            "Returns policy passages with a `source` id to cite. Use fare_class 'any' if the fare is unknown."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The traveler's question in plain words"},
                "fare_class": {"type": "string", "enum": [*v.FARE_CLASSES, "any"]},
            },
            "required": ["query", "fare_class"],
            "additionalProperties": False,
        },
    },
    {
        "name": "hold_booking",
        "description": (
            "Hold seats on a searched flight and lock the price for 15 minutes. Does NOT charge. "
            "Needs every traveler's first name, last name and date of birth, plus a contact email."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "flight_id": {"type": "string", "description": "Exactly as returned by search_flights"},
                "cabin": {"type": "string", "enum": list(v.CABINS)},
                "fare_class": {"type": "string", "enum": list(v.FARE_CLASSES)},
                "passengers": {"type": "array", "items": _PASSENGER},
                "contact_email": {"type": "string"},
            },
            "required": ["flight_id", "cabin", "fare_class", "passengers", "contact_email"],
            "additionalProperties": False,
        },
    },
    {
        "name": "confirm_booking",
        "description": (
            "Pay for and ticket a held booking. Call it only after the traveler has said they want to book "
            "this held itinerary. The system then shows the traveler the final price and asks them directly "
            "for approval; if they decline, nothing is charged."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"hold_id": {"type": "string"}},
            "required": ["hold_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "request_human_agent",
        "description": "Transfer the conversation to a human travel agent. Use when the traveler asks for a person or you cannot resolve their request.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
]


@dataclass
class ToolOutcome:
    content: Dict[str, Any]
    is_error: bool = False
    error_kind: Optional[str] = None   # validation | business | guardrail | system
    error_code: Optional[str] = None
    handoff_reason: Optional[str] = None

    def to_tool_result(self, tool_use_id: str) -> dict:
        block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": json.dumps(self.content)}
        if self.is_error:
            block["is_error"] = True
        return block


class ToolExecutor:
    def __init__(self, *, inventory: FlightInventory, booking: BookingService, gate: ConsentGate,
                 retriever: PolicyRetriever, consent_provider: ConsentProvider, session_id: str, today: date) -> None:
        self.inventory, self.booking, self.gate, self.retriever = inventory, booking, gate, retriever
        self.consent_provider = consent_provider
        self.session_id = session_id
        self.today = today
        self.calls: List[dict] = []              # audit trail for evals
        self.consent_log: List[dict] = []        # every consent prompt and its answer
        self._handlers = {
            "search_flights": self._search_flights,
            "retrieve_fare_rules": self._retrieve_fare_rules,
            "hold_booking": self._hold_booking,
            "confirm_booking": self._confirm_booking,
            "request_human_agent": self._request_human_agent,
        }

    def execute(self, name: str, tool_input: Any) -> ToolOutcome:
        outcome = self._dispatch(name, tool_input)
        self.calls.append({"tool": name, "ok": not outcome.is_error,
                           "error_kind": outcome.error_kind, "error_code": outcome.error_code})
        return outcome

    def _dispatch(self, name: str, tool_input: Any) -> ToolOutcome:
        handler = self._handlers.get(name)
        if handler is None:
            return ToolOutcome({"error": "unknown_tool", "message": f"No tool named {name}."}, True, "validation", "unknown_tool")
        if not isinstance(tool_input, dict):
            return ToolOutcome({"error": "invalid_input", "message": "Tool input must be an object."}, True, "validation", "invalid_input")
        try:
            result = handler(tool_input)
            return result if isinstance(result, ToolOutcome) else ToolOutcome(result)
        except ValidationError as e:
            return ToolOutcome({"error": "invalid_input", "field": e.field, "message": str(e),
                                "hint": "Fix the input, or ask the traveler for the correct value."},
                               True, "validation", "invalid_input")
        except BusinessRuleError as e:
            return ToolOutcome({"error": e.code, "message": e.message}, True, "business", e.code)
        except ConsentRequired:
            return ToolOutcome({"error": "consent_required", "message": "Booking blocked by consent guardrail."},
                               True, "guardrail", "consent_required", handoff_reason="guardrail_violation")
        except ServiceFailure as e:
            return ToolOutcome({"error": e.code, "message": "The booking system had a problem. A human agent will take over."},
                               True, "system", e.code, handoff_reason=f"service_failure:{e.code}")
        except Exception:  # unexpected bug: never let the model improvise around it
            return ToolOutcome({"error": "internal_error", "message": "Internal error. A human agent will take over."},
                               True, "system", "internal_error", handoff_reason="internal_error")

    # ---- handlers -------------------------------------------------------------------------

    def _search_flights(self, i: dict) -> dict:
        v.only_keys(i, ("origin", "destination", "departure_date", "passengers", "cabin"))
        origin = v.airport(i.get("origin"), "origin")
        dest = v.airport(i.get("destination"), "destination")
        if origin == dest:
            raise ValidationError("destination", "must differ from origin")
        day = v.travel_date(i.get("departure_date"), self.today)
        pax = v.passenger_count(i.get("passengers"))
        cabin = v.choice(i.get("cabin"), "cabin", v.CABINS)
        flights = self.inventory.search(origin, dest, day, pax, cabin)
        if not flights:
            return {"flights": [], "message": f"No {cabin} flights with {pax} seat(s) from {origin} to {dest} on {day}."}
        return {"flights": flights}

    def _retrieve_fare_rules(self, i: dict) -> dict:
        v.only_keys(i, ("query", "fare_class"))
        query = v.text(i.get("query"), "query", 500)
        fare_class = v.choice(i.get("fare_class"), "fare_class", (*v.FARE_CLASSES, "any"))
        passages = self.retriever.search(query, fare_class)
        if not passages:
            return {"passages": [], "message": "No matching policy found. Do not guess; tell the traveler and offer a human agent."}
        return {"passages": passages, "instruction": "Answer only from these passages and cite their source."}

    def _hold_booking(self, i: dict) -> dict:
        v.only_keys(i, ("flight_id", "cabin", "fare_class", "passengers", "contact_email"))
        hold = self.booking.create_hold(
            session_id=self.session_id,
            flight_id=v.flight_id(i.get("flight_id")),
            cabin=v.choice(i.get("cabin"), "cabin", v.CABINS),
            fare_class=v.choice(i.get("fare_class"), "fare_class", v.FARE_CLASSES),
            passengers=v.passengers(i.get("passengers"), self.today),
            contact_email=v.email(i.get("contact_email")),
        )
        return {**hold.public_view(), "next_step": "Show the traveler this summary and ask if they want to book it."}

    def _confirm_booking(self, i: dict) -> ToolOutcome:
        v.only_keys(i, ("hold_id",))
        hold = self.booking.get_hold(self.session_id, v.hold_id(i.get("hold_id")))
        if hold.status == "confirmed":
            return ToolOutcome({**hold.public_view(), "message": "Already confirmed; no new charge."})
        self.booking.ensure_active(hold)

        # ---- GUARDRAIL: explicit human consent, captured outside the model ----
        request = ConsentRequest.from_hold(hold)
        approved = self.consent_provider(request) is True
        self.consent_log.append({"hold_id": hold.hold_id, "total": request.total, "approved": approved})
        if not approved:
            return ToolOutcome({"status": "not_confirmed", "reason": "traveler_declined",
                                "message": "The traveler did not approve. Nothing was charged. Do not call confirm_booking "
                                           "again unless the traveler asks to book again."})
        token = self.gate.issue(hold)
        confirmed = self.booking.confirm(self.session_id, hold.hold_id, token)
        return ToolOutcome({**confirmed.public_view(), "message": "Booking confirmed. E-ticket sent to the contact email."})

    def _request_human_agent(self, i: dict) -> ToolOutcome:
        reason = v.text(i.get("reason"), "reason", 500)
        return ToolOutcome({"status": "transferring"}, handoff_reason=f"requested:{reason[:80]}")
