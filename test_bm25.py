import unittest
import bm25 as m


class Tests(unittest.TestCase):
    def test_length(self):
        index = m.BM25(["a b c", "a", ""])
        self.assertEqual(index.search("a")[0][0], 1)
        self.assertAlmostEqual(m.BM25(["a"]).search("a")[0][1], m.log1p(1/3))

    def test_empty(self):
        self.assertEqual(m.BM25([""]).search("a"), [])
        with self.assertRaises(ValueError):
            m.BM25([], b=2)
