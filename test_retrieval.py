import unittest

from retrieval import Index, demo


class RetrievalTests(unittest.TestCase):
    def test_cosine(self):
        index = Index(['red blue', 'red', 'RED', ''])
        hits = index.search('red unseen')
        self.assertEqual([i for i, _ in hits], [1, 2, 0])
        self.assertAlmostEqual(hits[0][1], 1.)
        self.assertLess(hits[2][1], 0.71)
        self.assertAlmostEqual(demo(), 1.)

    def test_empty(self):
        self.assertEqual(Index([]).search('a'), [])
        self.assertEqual(Index(['a']).search('?'), [])
        with self.assertRaises(ValueError):
            Index([]).search('', -1)
