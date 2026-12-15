import unittest

from diff_view import UNCHANGED_MESSAGE, build_diff


class TestDiffView(unittest.TestCase):
    def test_unchanged_sentence(self):
        res = build_diff("Hà đã gửi lại bản báo cáo.", "Hà đã gửi lại bản báo cáo.")
        self.assertFalse(res["changed"])
        self.assertEqual(res["message"], UNCHANGED_MESSAGE)
        self.assertEqual(res["ops"], [])

    def test_vietnamese_replacement(self):
        res = build_diff("Trang sẻ ở lại đến trưa.", "Trang sẽ ở lại đến trưa.")
        self.assertTrue(res["changed"])
        self.assertIn("<del", res["html"])
        self.assertIn("<ins", res["html"])
        self.assertTrue(any(op["tag"] == "replace" for op in res["ops"]))

    def test_english_replacement(self):
        res = build_diff("Could you chek my notes?", "Could you check my notes?")
        self.assertTrue(res["changed"])
        self.assertIn("chek", res["ansi"])
        self.assertIn("check", res["ansi"])


if __name__ == "__main__":
    unittest.main()