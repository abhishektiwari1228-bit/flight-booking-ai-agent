import unittest
from datetime import date, timedelta

from flight_agent import validation as v
from flight_agent.booking import BookingService, ConsentGate
from flight_agent.errors import BusinessRuleError, ConsentRequired, ServiceFailure, ValidationError
from flight_agent.inventory import FlightInventory

TODAY = date(2026, 12, 17)
DAY = TODAY + timedelta(days=30)
JANE = [{"first_name": "Jane", "last_name": "Doe", "date_of_birth": "1990-04-12"}]


class ValidationTests(unittest.TestCase):
    def test_airport(self):
        self.assertEqual(v.airport(" jfk ", "origin"), "JFK")
        for bad in ("XQZ", "JF", "JFKX", "", None, 123):
            with self.assertRaises(ValidationError):
                v.airport(bad, "origin")

    def test_travel_date(self):
        self.assertEqual(v.travel_date(DAY.isoformat(), TODAY), DAY)
        for bad in ("2026-12-16", "2026-02-30", "next friday", (TODAY + timedelta(days=400)).isoformat()):
            with self.assertRaises(ValidationError):
                v.travel_date(bad, TODAY)

    def test_passenger_count_rejects_bool_and_range(self):
        self.assertEqual(v.passenger_count(9), 9)
        for bad in (0, 10, True, "2", 1.5):
            with self.assertRaises(ValidationError):
                v.passenger_count(bad)

    def test_passengers_and_email(self):
        self.assertEqual(v.passengers(JANE, TODAY)[0]["last_name"], "Doe")
        with self.assertRaises(ValidationError):
            v.passengers([{"first_name": "Jane", "last_name": "Doe", "date_of_birth": "2030-01-01"}], TODAY)
        with self.assertRaises(ValidationError):
            v.passengers([{"first_name": "<script>", "last_name": "Doe", "date_of_birth": "1990-01-01"}], TODAY)
        with self.assertRaises(ValidationError):
            v.passengers([{**JANE[0], "passport": "X"}], TODAY)  # unexpected key
        with self.assertRaises(ValidationError):
            v.email("not-an-email")


class BookingTests(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000.0
        self.inv = FlightInventory()
        self.gate = ConsentGate()
        self.svc = BookingService(self.inv, self.gate, clock=lambda: self.now, hold_ttl_seconds=900)
        self.fid = self.inv.search("JFK", "LAX", DAY, 1, "economy")[0]["flight_id"]

    def hold(self, session="s1"):
        return self.svc.create_hold(session, self.fid, "economy", "standard", JANE, "jane@example.com")

    def test_confirm_requires_consent_token(self):
        h = self.hold()
        with self.assertRaises(ConsentRequired):
            self.svc.confirm("s1", h.hold_id, None)
        with self.assertRaises(ConsentRequired):
            self.svc.confirm("s1", h.hold_id, "forged-token")
        self.assertEqual(h.status, "held")

    def test_token_is_single_use_and_bound_to_price(self):
        h = self.hold()
        token = self.gate.issue(h)
        h.total_cents += 1  # price changed after the traveler approved
        with self.assertRaises(ConsentRequired):
            self.svc.confirm("s1", h.hold_id, token)
        h.total_cents -= 1
        with self.assertRaises(ConsentRequired):  # already consumed
            self.svc.confirm("s1", h.hold_id, token)

    def test_confirm_is_idempotent(self):
        h = self.hold()
        first = self.svc.confirm("s1", h.hold_id, self.gate.issue(h))
        again = self.svc.confirm("s1", h.hold_id, None)  # no second charge, no token needed
        self.assertEqual(first.pnr, again.pnr)
        self.assertEqual(len(first.pnr), 6)

    def test_hold_is_idempotent_and_reserves_seats(self):
        seats = self.inv._seats[self.fid]
        a, b = self.hold(), self.hold()
        self.assertEqual(a.hold_id, b.hold_id)
        self.assertEqual(self.inv._seats[self.fid], seats - 1)

    def test_hold_expiry_releases_seats(self):
        seats = self.inv._seats[self.fid]
        h = self.hold()
        self.now += 901
        with self.assertRaises(BusinessRuleError) as ctx:
            self.svc.confirm("s1", h.hold_id, self.gate.issue(h))
        self.assertEqual(ctx.exception.code, "hold_expired")
        self.assertEqual(self.inv._seats[self.fid], seats)

    def test_other_sessions_cannot_see_hold(self):
        h = self.hold("s1")
        with self.assertRaises(BusinessRuleError):
            self.svc.get_hold("s2", h.hold_id)

    def test_sold_out(self):
        self.inv.simulate_sellout(self.fid)
        with self.assertRaises(BusinessRuleError) as ctx:
            self.hold()
        self.assertEqual(ctx.exception.code, "sold_out")

    def test_payment_failure_leaves_hold_unconfirmed(self):
        h = self.hold()
        self.svc.fail_payments = True
        with self.assertRaises(ServiceFailure):
            self.svc.confirm("s1", h.hold_id, self.gate.issue(h))
        self.assertEqual(h.status, "held")
        self.assertIsNone(h.pnr)


if __name__ == "__main__":
    unittest.main()
