import unittest

from flight_agent.retrieval import PolicyRetriever, load_chunks


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = PolicyRetriever()

    def top3(self, query, fare_class="any"):
        results = self.r.search(query, fare_class, k=3)
        self.assertTrue(results, f"no results for {query!r}")
        return [x["source"] for x in results]

    def test_chunks_have_fare_class_tags(self):
        chunks = load_chunks()
        self.assertGreaterEqual(len(chunks), 15)
        self.assertTrue(all(c.fare_classes for c in chunks))

    # A small retrieval eval set: question -> the section that must be in the top 3
    # (recall@3, because the tool hands the model 3 passages).
    def test_recall_at_3(self):
        cases = [
            ("Do I get a refund if I cancel?", "basic", "fare_classes.md#basic-fare-rules"),
            ("can I get my money back", "flex", "fare_classes.md#flex-fare-rules"),
            ("how many checked bags are included", "flex", "baggage.md#checked-bags-for-flex-fares"),
            ("luggage cost", "basic", "baggage.md#checked-bags-for-basic-fares"),
            ("can I bring a carry-on to the overhead bin", "basic", "baggage.md#carry-on-bags-for-basic-fares"),
            ("how long is a hold valid", "any", "holds_and_payment.md#holding-a-fare"),
            ("airline changed my flight time by 4 hours", "any", "changes_and_cancellations.md#schedule-changes-by-the-airline"),
            ("book 12 people together", "any", "holds_and_payment.md#group-size"),
        ]
        for query, fc, expected in cases:
            with self.subTest(query=query):
                self.assertIn(expected, self.top3(query, fc))

    def test_fare_specific_rule_ranks_first_when_fare_known(self):
        self.assertEqual(self.top3("can I get my money back", "flex")[0], "fare_classes.md#flex-fare-rules")
        self.assertEqual(self.top3("refund if I cancel", "basic")[0], "fare_classes.md#basic-fare-rules")

    def test_fare_class_filter_excludes_other_fares(self):
        for hit in self.r.search("refund cancel", "basic", k=10):
            self.assertTrue({"basic", "any"} & set(hit["applies_to"]), hit)

    def test_no_match_returns_empty(self):
        self.assertEqual(self.r.search("zzzz qqqq", "any"), [])


if __name__ == "__main__":
    unittest.main()
