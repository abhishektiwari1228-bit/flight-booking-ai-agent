"""Hold / confirm booking service with a consent gate.

Booking is two steps:
  1. hold    - reserves seats and locks the price for a short TTL. No charge.
  2. confirm - charges and issues a PNR. Requires a single-use consent token.

The consent token can only come from ConsentGate.issue(), and the only caller
of issue() is the tool executor, right after a *human* answered "yes" to a
prompt the code rendered (not the model). The token is bound to the hold id
and the exact amount, so a price change after consent invalidates it.
That makes "the LLM booked without asking" impossible by construction, not
merely discouraged by the prompt.
"""
from __future__ import annotations

import itertools
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple

from .errors import BusinessRuleError, ConsentRequired, ServiceFailure
from .inventory import CURRENCY, FlightInventory, format_cents

_PNR_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


@dataclass
class Hold:
    hold_id: str
    session_id: str
    flight: dict
    cabin: str
    fare_class: str
    passengers: List[Dict[str, str]]
    contact_email: str
    total_cents: int
    currency: str
    expires_at: float
    status: str = "held"  # held | confirmed | expired | released
    pnr: Optional[str] = None

    def public_view(self) -> dict:
        return {
            "hold_id": self.hold_id,
            "status": self.status,
            "pnr": self.pnr,
            "flight_id": self.flight["flight_id"],
            "route": f"{self.flight['origin']}-{self.flight['destination']}",
            "departure": self.flight["departure"],
            "cabin": self.cabin,
            "fare_class": self.fare_class,
            "passenger_names": [f"{p['first_name']} {p['last_name']}" for p in self.passengers],
            "total": format_cents(self.total_cents),
            "currency": self.currency,
            "hold_expires_at": datetime.fromtimestamp(self.expires_at, tz=timezone.utc).isoformat(timespec="seconds"),
        }


@dataclass(frozen=True)
class ConsentRequest:
    """What the human sees. Rendered by code from the hold, never from model text."""
    hold_id: str
    summary: str
    total: str
    currency: str

    @classmethod
    def from_hold(cls, hold: Hold) -> "ConsentRequest":
        f = hold.flight
        names = ", ".join(f"{p['first_name']} {p['last_name']}" for p in hold.passengers)
        summary = (
            f"{f['airline']} {f['flight_id']}  {f['origin']} -> {f['destination']}\n"
            f"Departs {f['departure']}, arrives {f['arrival']}\n"
            f"{hold.cabin.replace('_', ' ').title()} / {hold.fare_class.title()} fare\n"
            f"Travelers: {names}\n"
            f"TOTAL: {format_cents(hold.total_cents)} {hold.currency}"
        )
        return cls(hold.hold_id, summary, format_cents(hold.total_cents), hold.currency)


class ConsentGate:
    def __init__(self) -> None:
        self._tokens: Dict[str, Tuple[str, int]] = {}

    def issue(self, hold: Hold) -> str:
        token = secrets.token_urlsafe(16)
        self._tokens[token] = (hold.hold_id, hold.total_cents)
        return token

    def redeem(self, token: Optional[str], hold: Hold) -> None:
        entry = self._tokens.pop(token or "", None)  # single use
        if entry != (hold.hold_id, hold.total_cents):
            raise ConsentRequired(f"no valid traveler consent for hold {hold.hold_id}")


class BookingService:
    def __init__(self, inventory: FlightInventory, gate: ConsentGate,
                 clock: Callable[[], float] = time.time, hold_ttl_seconds: int = 900) -> None:
        self.inventory = inventory
        self.gate = gate
        self.clock = clock
        self.hold_ttl_seconds = hold_ttl_seconds
        self.fail_payments = False  # failure injection for tests/evals
        self._holds: Dict[str, Hold] = {}
        self._seq = itertools.count(1001)

    def create_hold(self, session_id: str, flight_id: str, cabin: str, fare_class: str,
                    passengers: List[Dict[str, str]], contact_email: str) -> Hold:
        flight = self.inventory.get(flight_id)
        if flight is None:
            raise BusinessRuleError("unknown_flight", f"{flight_id} is not a flight from a search in this session. Search first.")
        # Idempotency: the same request twice returns the existing active hold, not a second seat block.
        for h in self._holds.values():
            if (h.session_id, h.flight["flight_id"], h.cabin, h.fare_class, h.passengers) == \
                    (session_id, flight_id, cabin, fare_class, passengers) and h.status == "held" \
                    and self.clock() < h.expires_at:
                return h
        if not self.inventory.reserve(flight_id, len(passengers)):
            raise BusinessRuleError("sold_out", f"Not enough seats left on {flight_id}. Offer the traveler another flight.")
        hold = Hold(
            hold_id=f"H{next(self._seq)}",
            session_id=session_id,
            flight=flight,
            cabin=cabin,
            fare_class=fare_class,
            passengers=passengers,
            contact_email=contact_email,
            total_cents=self.inventory.fare_cents(flight, cabin, fare_class) * len(passengers),
            currency=CURRENCY,
            expires_at=self.clock() + self.hold_ttl_seconds,
        )
        self._holds[hold.hold_id] = hold
        return hold

    def get_hold(self, session_id: str, hold_id: str) -> Hold:
        hold = self._holds.get(hold_id)
        # Authorization: a session can only see its own holds (ids are guessable).
        if hold is None or hold.session_id != session_id:
            raise BusinessRuleError("hold_not_found", f"No hold {hold_id} in this session.")
        return hold

    def ensure_active(self, hold: Hold) -> None:
        if hold.status == "held" and self.clock() >= hold.expires_at:
            hold.status = "expired"
            self.inventory.release(hold.flight["flight_id"], len(hold.passengers))
        if hold.status == "expired":
            raise BusinessRuleError("hold_expired", f"Hold {hold.hold_id} expired; the price is no longer guaranteed. Place a new hold.")
        if hold.status == "released":
            raise BusinessRuleError("hold_released", f"Hold {hold.hold_id} was released.")

    def confirm(self, session_id: str, hold_id: str, consent_token: Optional[str]) -> Hold:
        hold = self.get_hold(session_id, hold_id)
        if hold.status == "confirmed":
            return hold  # idempotent: never charge twice
        self.ensure_active(hold)
        self.gate.redeem(consent_token, hold)
        if self.fail_payments:
            raise ServiceFailure("payment_failed", "Payment processor returned an error.")
        hold.status = "confirmed"
        hold.pnr = "".join(secrets.choice(_PNR_ALPHABET) for _ in range(6))
        return hold

    def holds_for(self, session_id: str) -> List[Hold]:
        return [h for h in self._holds.values() if h.session_id == session_id]
