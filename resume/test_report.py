import glob
import os
import socket
import unittest

from check import ROOT, scrub
from report import combined, render


class Report(unittest.TestCase):
    def test_the_committed_table_is_the_generated_one(self):
        with open(os.path.join(ROOT, "RESULTS.md")) as f:
            self.assertEqual(f.read(), render(), "run python3 resume/report.py")

    def test_a_cell_shows_both_data_orders_when_they_differ(self):
        cell = {"shuffle=0": {"verdict": "exact"}, "shuffle=1": {"verdict": "not exact", "lost": 2, "repeated": 2}}
        self.assertEqual(combined(cell), "exact / shuffled: **not exact (loses 2, repeats 2)**")

    def test_a_silent_loss_and_a_warned_one_read_differently(self):
        silent = {"shuffle=%d" % s: {"verdict": "loses 48"} for s in (0, 1)}
        warned = {"shuffle=%d" % s: {"verdict": "loses 48", "warned": True} for s in (0, 1)}
        self.assertEqual((combined(silent), combined(warned)), ("**loses 48**", "**loses 48, warns**"))

    def test_a_loss_is_not_blamed_on_the_change_when_the_unchanged_resume_fails(self):
        cell = {"shuffle=%d" % s: {"verdict": "loses 48"} for s in (0, 1)}
        control = {"shuffle=0": {"verdict": "exact"}, "shuffle=1": {"verdict": "not exact"}}
        self.assertEqual(combined(cell, control), "**loses 48** / shuffled: \u2020")

    def test_published_text_has_no_home_path(self):
        text = 'File "%s/.venvs/a.py" and %s/.cache' % (ROOT, os.path.expanduser("~"))
        self.assertEqual(scrub(text), 'File "resume/.venvs/a.py" and ~/.cache')

    def test_committed_results_hold_no_home_path(self):
        # also catches a path whose first characters were cut off by truncation
        for path in glob.glob(os.path.join(ROOT, "results", "**", "*.json"), recursive=True):
            with open(path) as f:
                self.assertNotRegex(f.read(), r"\bh?ome/[\w-]+/", path)

    def test_the_machine_name_is_masked(self):
        self.assertEqual(scrub("  host      : " + socket.gethostname()), "  host      : HOST")
        for path in glob.glob(os.path.join(ROOT, "results", "**", "*.json"), recursive=True):
            with open(path) as f:
                self.assertNotRegex(f.read(), r"host +: (?!HOST)", path)


if __name__ == "__main__":
    unittest.main()
