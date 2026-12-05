import unittest

from rollout_plane.scheduling import (QueuePolicy, Request, RequestTrace,
                                      mixed_workload, percentile, summarize_traces)


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        self.requests = [Request("long", "long", 64, 0), Request("short", "short", 8, .01)]

    def test_fifo_and_length_aging(self):
        self.assertEqual(QueuePolicy("fifo", {}).pick_index(self.requests, .02), 0)
        p = QueuePolicy("length_aging", {"long": 64, "short": 8}, .25)
        self.assertEqual(p.pick_index(self.requests, .02), 1)
        self.assertEqual(p.pick_index(self.requests, .25), 0)

    def test_no_future_requests_unknown_class_and_budget_cap(self):
        p = QueuePolicy("length_aging", {"short": 100})
        self.assertIsNone(p.pick_index(self.requests, -1))
        self.assertEqual(p.pick_index(self.requests, 0), 0)
        self.assertEqual(p.expected_tokens(self.requests[0]), 64)
        self.assertEqual(p.expected_tokens(self.requests[1]), 8)

    def test_ties_keep_arrival_order_even_if_pending_is_unsorted(self):
        p = QueuePolicy("length_aging", {})
        self.assertEqual(p.pick_index([Request("a", "x", 8, .1), Request("b", "x", 8, 0)], .2), 1)

    def test_manifest_is_repeatable_and_contains_no_outcomes(self):
        a = mixed_workload(7)
        self.assertEqual(a, mixed_workload(7))
        self.assertNotEqual(a, mixed_workload(8))
        self.assertEqual(sum(r["request_class"] == "long" for r in a["requests"]), 8)
        self.assertEqual(len({r["request_id"] for r in a["requests"]}), 24)
        self.assertTrue(all(set(r) == {"request_id", "request_class", "output_budget", "arrival_offset_s"}
                            for r in a["requests"]))

    def test_trace_summary_observed_stages_and_failed_denominator(self):
        traces = [RequestTrace("a", "short", 0, .1, .2, .3, 8, 8,
                               prefill_started_at=.1, prefill_completed_at=.15),
                  RequestTrace("b", "long", 0, .3, None, .4, 0, 0, "worker died")]
        result = summarize_traces(traces)
        self.assertEqual(result["requests"], 2)
        self.assertEqual(result["failures"], 1)
        self.assertEqual(result["accepted_tokens_per_s"], 20)
        self.assertEqual(result["ttft_p95_s"], .2)
        self.assertEqual(result["prefill_observations"], 1)
        self.assertEqual(result["cohorts"]["long"]["failures"], 1)
        self.assertIsNone(result["cohorts"]["long"]["prefill_p95_s"])
        self.assertEqual(traces[0].to_dict()["request_id"], "a")

    def test_invalid_timing_and_duplicate_summary_fail(self):
        with self.assertRaises(ValueError):
            RequestTrace("a", "x", 1, 0, None, 2, 0, 0)
        with self.assertRaises(ValueError):
            RequestTrace("a", "x", 0, 1, None, 2, 1, 1)
        with self.assertRaises(ValueError):
            RequestTrace("a", "x", 0, 1, 1.5, 2, 1, 2)
        t = RequestTrace("a", "x", 0, 1, 1.5, 2, 1, 1)
        with self.assertRaises(ValueError):
            summarize_traces([t, t])

    def test_empty_and_percentile(self):
        self.assertIsNone(percentile([], 95))
        self.assertEqual(percentile([0, 10], 95), 9.5)
        self.assertEqual(summarize_traces([])["requests"], 0)
        with self.assertRaises(ValueError):
            QueuePolicy("oracle", {})
        with self.assertRaises(ValueError):
            QueuePolicy("fifo", {}, -1)


if __name__ == "__main__":
    unittest.main()
