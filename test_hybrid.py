import unittest
import hybrid as m


class Tests(unittest.TestCase):
    def test_complement(self):
        index = m.Hybrid(["car", "automobile"], [[0, 1], [1, 0]])
        self.assertEqual(index.search("car", [3, 0], alpha=.8)[0][0], 1)
        self.assertEqual(index.search("car", [3, 0], alpha=.2)[0][0], 0)
        self.assertEqual(index.search("vehicle", [3, 0])[0][0], 1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.Hybrid(["a"], [[0.]])
