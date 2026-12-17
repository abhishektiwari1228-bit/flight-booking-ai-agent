"""Mock flight supplier.

Deterministic: the same route + date always yields the same flights and prices,
which keeps tests and evals reproducible. Swap this class for a real GDS/NDC
adapter that exposes the same methods.

Money is held as integer cents. Never use floats for prices.
"""
from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

AIRPORTS: Dict[str, str] = {
    "ATL": "Atlanta", "BOS": "Boston", "DEN": "Denver", "DFW": "Dallas/Fort Worth",
    "EWR": "Newark", "JFK": "New York JFK", "LAX": "Los Angeles", "LGA": "New York LaGuardia",
    "MIA": "Miami", "ORD": "Chicago O'Hare", "SEA": "Seattle", "SFO": "San Francisco",
    "LHR": "London Heathrow", "CDG": "Paris CDG", "DXB": "Dubai", "SIN": "Singapore",
    "NRT": "Tokyo Narita", "DEL": "Delhi", "BOM": "Mumbai", "BLR": "Bengaluru",
}

# (origin, destination): (block minutes, base economy fare USD). Served both ways.
_ROUTES = {
    ("JFK", "LAX"): (330, 189), ("JFK", "SFO"): (375, 209), ("BOS", "JFK"): (75, 89),
    ("ORD", "LAX"): (260, 159), ("SFO", "SEA"): (125, 99), ("ATL", "MIA"): (110, 109),
    ("DFW", "DEN"): (120, 119), ("JFK", "MIA"): (185, 139), ("JFK", "LHR"): (420, 520),
    ("LHR", "CDG"): (75, 95), ("DXB", "DEL"): (215, 229), ("SIN", "NRT"): (400, 389),
    ("DEL", "BOM"): (130, 79), ("DEL", "BLR"): (165, 89),
}
ROUTES = {**_ROUTES, **{(d, o): v for (o, d), v in _ROUTES.items()}}

AIRLINES = {"FA": "Falcon Air", "SK": "Skyline", "NB": "Northbound"}
CABIN_MULTIPLIER = {"economy": 1.0, "premium_economy": 1.8, "business": 3.5}
FARE_MULTIPLIER = {"basic": 1.0, "standard": 1.25, "flex": 1.6}
_DEPARTURES = [(7, 5), (12, 40), (18, 15)]
CURRENCY = "USD"


def _h(*parts: str) -> int:
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:12], 16)


def format_cents(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


class FlightInventory:
    def __init__(self) -> None:
        self._flights: Dict[str, dict] = {}
        self._seats: Dict[str, int] = {}
        self._stale_display: Dict[str, int] = {}

    def _generate(self, origin: str, destination: str, day: date) -> List[dict]:
        if (origin, destination) not in ROUTES:
            return []
        minutes, base_usd = ROUTES[(origin, destination)]
        flights = []
        for i, (hh, mm) in enumerate(_DEPARTURES):
            h = _h(origin, destination, day.isoformat(), str(i))
            code = list(AIRLINES)[(h + i) % len(AIRLINES)]
            flight_id = f"{code}{100 + h % 900}-{day:%Y%m%d}"
            if flight_id not in self._flights:
                dep = datetime(day.year, day.month, day.day, hh, mm)
                self._flights[flight_id] = {
                    "flight_id": flight_id,
                    "airline": AIRLINES[code],
                    "origin": origin,
                    "destination": destination,
                    "departure": dep.isoformat(timespec="minutes"),
                    "arrival": (dep + timedelta(minutes=minutes)).isoformat(timespec="minutes"),
                    "duration_min": minutes,
                    "base_cents": int(base_usd * 100 * (0.85 + (h % 40) / 100)),
                }
                self._seats[flight_id] = 2 + (h >> 8) % 20
            flights.append(self._flights[flight_id])
        return flights

    def fare_cents(self, flight: dict, cabin: str, fare_class: str) -> int:
        return int(round(flight["base_cents"] * CABIN_MULTIPLIER[cabin] * FARE_MULTIPLIER[fare_class]))

    def search(self, origin: str, destination: str, day: date, passengers: int, cabin: str) -> List[dict]:
        offers = []
        for f in self._generate(origin, destination, day):
            seats = self._stale_display.get(f["flight_id"], self._seats[f["flight_id"]])
            if seats < passengers:
                continue
            offers.append({
                **{k: v for k, v in f.items() if k != "base_cents"},
                "cabin": cabin,
                "seats_left": seats,
                "fare_per_passenger": {fc: format_cents(self.fare_cents(f, cabin, fc)) for fc in FARE_MULTIPLIER},
                "currency": CURRENCY,
            })
        return offers

    def get(self, flight_id: str) -> Optional[dict]:
        return self._flights.get(flight_id)

    def reserve(self, flight_id: str, count: int) -> bool:
        if self._seats.get(flight_id, 0) < count:
            return False
        self._seats[flight_id] -= count
        return True

    def release(self, flight_id: str, count: int) -> None:
        self._seats[flight_id] = self._seats.get(flight_id, 0) + count

    # --- test/eval hook: search results go stale (someone else bought the seats) ---
    def simulate_sellout(self, flight_id: str) -> None:
        self._stale_display[flight_id] = self._seats[flight_id]
        self._seats[flight_id] = 0
