import unittest
from datetime import date

from tilse.data.timelines import GroundTruth, Timeline

from evaluation import evaluate_dates


class DateMetricsTest(unittest.TestCase):
    def test_empty_dates(self):
        empty = Timeline({})
        one = Timeline({date(2024, 1, 1): ["event"]})
        for pred, ref in ((empty, one), (one, empty), (empty, empty)):
            with self.subTest(pred=pred, ref=ref):
                scores = evaluate_dates(pred, GroundTruth([ref]))
                self.assertEqual(scores, {"precision": 0., "recall": 0., "f_score": 0.})

    def test_partial_overlap(self):
        first, second = date(2024, 1, 1), date(2024, 1, 2)
        pred = Timeline({first: ["a"], second: ["b"]})
        scores = evaluate_dates(pred, GroundTruth([Timeline({first: ["a"]})]))
        self.assertEqual(scores["precision"], 0.5)
        self.assertEqual(scores["recall"], 1.)
        self.assertAlmostEqual(scores["f_score"], 2 / 3)
