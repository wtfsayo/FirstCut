import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from firstcut import analyze, edit, render, review
from firstcut.analysis import groups
from firstcut.broll import relevant
from firstcut.speech import candidates


class ProjectTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.plan = self.folder / "edit.json"
        self.plan.write_text(
            json.dumps(
                {
                    "source": "camera.mp4",
                    "duration": 7,
                    "focus": 0.5,
                    "cuts": [[1, 3]],
                    "shots": [{"at": 0, "template": "camera"}],
                    "inserts": [{"phrase": "island", "file": "island.jpg", "lead": 0, "tail": 0}],
                }
            )
        )
        (self.folder / "words.json").write_text(
            json.dumps([[0, 0.5, "An"], [1.1, 2, "island"], [3.5, 4.5, "island."]])
        )

    def test_review_anchors_after_cut_and_reports_missing_media(self):
        before = self.plan.read_bytes()
        result = review(self.folder)
        self.assertEqual(result["transcript"], "An island.")
        self.assertEqual(result["cutaways"][0]["start"], 1.5)
        self.assertEqual(result["missing"], ["camera.mp4", "island.jpg"])
        self.assertEqual(self.plan.read_bytes(), before)

    def test_existing_project_is_not_overwritten(self):
        before = self.plan.read_bytes()
        with self.assertRaisesRegex(ValueError, "new or empty"):
            analyze(self.plan, self.folder)
        self.assertEqual(self.plan.read_bytes(), before)

    def test_invalid_options_do_not_create_files(self):
        with self.assertRaisesRegex(ValueError, "auto-broll"):
            edit(self.plan, archive=["library.json"])
        with self.assertRaisesRegex(ValueError, "short edge"):
            render(self.folder, size=1)

    def test_different_numbers_are_not_retakes(self):
        text = "We bought five new cameras. We bought six new cameras."
        words = [[i, i + 0.4, token] for i, token in enumerate(text.split())]
        flags = []
        self.assertFalse(candidates(words, np.zeros(160000), flags))
        self.assertEqual(flags[0]["reason"], "similar wording, different content")

    def test_compounds_keep_source_indexes_and_require_exact_titles(self):
        words = [[i, i + 0.3, t] for i, t in enumerate(["I", "rode", "a", "mountain", "bike."])]
        self.assertIn([3, 4], list(groups(words)))
        self.assertTrue(relevant("mountain bike", "illustration", "Mountain bike on trail.jpg", ""))
        self.assertFalse(relevant("mountain bike", "illustration", "Toy mountain bike.jpg", ""))
        self.assertFalse(relevant("mountain bike", "illustration", "Mountain trail.jpg", "Mountain bike"))
