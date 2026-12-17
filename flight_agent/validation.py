"""Input validation for every tool argument.

`strict: true` on the tool schema guarantees the *shape* of the model's input
(types, required keys). It cannot know that "XYZ" is not an airport, that a date
is in the past, or that a traveler born tomorrow is invalid. Those semantic
checks live here, in code, and run on every call.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Dict, Iterable, List

from .errors import ValidationError
from .inventory import AIRPORTS

MAX_PASSENGERS = 9
MAX_DAYS_AHEAD = 330
CABINS = ("economy", "premium_economy", "business")
FARE_CLASSES = ("basic", "standard", "flex")

_IATA_RE = re.compile(r"^[A-Z]{3}$")
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z' \-]{0,49}$")
_EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[A-Za-z0-9.\-]{1,253}\.[A-Za-z]{2,}$")
_FLIGHT_ID_RE = re.compile(r"^[A-Z]{2}\d{3}-\d{8}$")
_HOLD_ID_RE = re.compile(r"^H\d{4,}$")


def only_keys(data: Dict[str, Any], allowed: Iterable[str]) -> None:
    extra = set(data) - set(allowed)
    if extra:
        raise ValidationError(", ".join(sorted(extra)), "unexpected field(s)")


def text(value: Any, field: str, max_len: int = 500) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(field, "is required")
    if len(value) > max_len:
        raise ValidationError(field, f"must be at most {max_len} characters")
    return value.strip()


def airport(value: Any, field: str) -> str:
    code = text(value, field, 3 + 10).upper()
    if not _IATA_RE.match(code):
        raise ValidationError(field, f"'{value}' is not a 3-letter IATA airport code")
    if code not in AIRPORTS:
        raise ValidationError(field, f"'{code}' is not an airport we serve")
    return code


def iso_date(value: Any, field: str) -> date:
    try:
        return date.fromisoformat(text(value, field, 10))
    except ValueError:
        raise ValidationError(field, f"'{value}' is not a valid date in YYYY-MM-DD format") from None


def travel_date(value: Any, today: date, field: str = "departure_date") -> date:
    d = iso_date(value, field)
    if d < today:
        raise ValidationError(field, f"{d} is in the past (today is {today})")
    if d > today + timedelta(days=MAX_DAYS_AHEAD):
        raise ValidationError(field, f"bookings open at most {MAX_DAYS_AHEAD} days ahead")
    return d


def passenger_count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError("passengers", "must be a whole number")
    if not 1 <= value <= MAX_PASSENGERS:
        raise ValidationError("passengers", f"must be between 1 and {MAX_PASSENGERS}")
    return value


def choice(value: Any, field: str, options: Iterable[str]) -> str:
    options = tuple(options)
    if value not in options:
        raise ValidationError(field, f"must be one of {', '.join(options)}")
    return value


def person_name(value: Any, field: str) -> str:
    name = text(value, field, 50)
    if not _NAME_RE.match(name):
        raise ValidationError(field, "may contain only letters, spaces, hyphens and apostrophes")
    return name


def birth_date(value: Any, today: date, field: str) -> date:
    d = iso_date(value, field)
    if d >= today:
        raise ValidationError(field, "must be in the past")
    if d < date(today.year - 120, today.month, 1):
        raise ValidationError(field, "is not plausible")
    return d


def email(value: Any) -> str:
    e = text(value, "contact_email", 254)
    if not _EMAIL_RE.match(e):
        raise ValidationError("contact_email", "is not a valid email address")
    return e


def flight_id(value: Any) -> str:
    fid = text(value, "flight_id", 20).upper()
    if not _FLIGHT_ID_RE.match(fid):
        raise ValidationError("flight_id", "must be a flight_id exactly as returned by search_flights")
    return fid


def hold_id(value: Any) -> str:
    hid = text(value, "hold_id", 20).upper()
    if not _HOLD_ID_RE.match(hid):
        raise ValidationError("hold_id", "must be a hold_id exactly as returned by hold_booking")
    return hid


def passengers(value: Any, today: date) -> List[Dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise ValidationError("passengers", "must list at least one traveler")
    if len(value) > MAX_PASSENGERS:
        raise ValidationError("passengers", f"at most {MAX_PASSENGERS} travelers per booking")
    out = []
    for i, p in enumerate(value):
        if not isinstance(p, dict):
            raise ValidationError(f"passengers[{i}]", "must be an object")
        only_keys(p, ("first_name", "last_name", "date_of_birth"))
        out.append({
            "first_name": person_name(p.get("first_name"), f"passengers[{i}].first_name"),
            "last_name": person_name(p.get("last_name"), f"passengers[{i}].last_name"),
            "date_of_birth": birth_date(p.get("date_of_birth"), today, f"passengers[{i}].date_of_birth").isoformat(),
        })
    return out
