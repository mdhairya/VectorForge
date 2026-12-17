import unittest
import chunks as m


class Tests(unittest.TestCase):
    def test_restore(self):
        from tempfile import TemporaryDirectory
        index = m.Chunks(["", "abc def ghi"], 7, 3)
        self.assertEqual(index.spans, [(1, 0, 7), (1, 4, 11)])
        with TemporaryDirectory() as tmp:
            path = m.Path(tmp)/"data.json"
            index.save(path)
            self.assertEqual(m.Chunks.load(path).search("ghi")[0][:3], (1, 4, 11))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.Chunks([], 5, 5)
