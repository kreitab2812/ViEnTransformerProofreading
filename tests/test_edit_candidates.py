import unittest

from edit_candidates import candidates, learn_edits


class EditCandidateTests(unittest.TestCase):
    def test_learns_edits_only_from_train(self):
        rows = [
            dict(split="train", lang="vi", source="Tôi sẻ đến.", target="Tôi sẽ đến."),
            dict(split="dev", lang="vi", source="Em sữa xe.", target="Em sửa xe."),
        ]
        edits = learn_edits(rows)
        self.assertEqual(candidates("Hà sẻ đến.", edits["vi"]), ["Hà sẻ đến.", "Hà sẽ đến."])
        self.assertEqual(candidates("Em sữa xe.", edits["vi"]), ["Em sữa xe."])

    def test_spelling_edit_preserves_punctuation_and_whole_words(self):
        edits = learn_edits([
            dict(split="train", lang="en", source="Please chek.", target="Please check."),
        ])
        self.assertEqual(candidates("Can you chek?", edits["en"]), ["Can you chek?", "Can you check?"])
        self.assertEqual(candidates("cheklist", edits["en"]), ["cheklist"])
