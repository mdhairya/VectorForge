import unittest
import metrics as m


class Tests(unittest.TestCase):
    def test_grades(self):
        scores = m.evaluate([([0, 2, 1], {1: 3, 2: 1})], 2)
        self.assertEqual(scores["precision"], .5)
        self.assertEqual(scores["recall"], .5)
        self.assertEqual(scores["mrr"], .5)
        self.assertAlmostEqual(scores["ndcg"], 1/(3*m.log2(3)+1))

    def test_macro(self):
        scores = m.evaluate([([], {}), ([1], {1: 1})], 2)
        self.assertEqual(scores["precision"], .25)
        self.assertEqual(scores["ndcg"], .5)
        with self.assertRaises(ValueError):
            m.evaluate([([1, 1], {})], 2)
