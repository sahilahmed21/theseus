"""The harness end to end: a correct loop must pass and a planted bug must be counted exactly.

Needs the torchdata environment (see check.py for the install command).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

from check import COLUMNS, ROOT


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(os.path.join(ROOT, ".work"), exist_ok=True)  # absent in a fresh checkout
        out = tempfile.mkdtemp(prefix="controls-", dir=os.path.join(ROOT, ".work"))
        subprocess.run([sys.executable, os.path.join(ROOT, "check.py"), "correct", "broken", "--out", out], check=True)
        cls.cells = {}
        for tool in ("correct", "broken"):
            with open(os.path.join(out, tool + ".json")) as f:
                cls.cells[tool] = json.load(f)["cells"]

    def verdicts(self, tool, column):
        return {x["verdict"] for x in self.cells[tool][column].values()}

    def test_correct_loop_passes_every_column(self):
        for column in COLUMNS:
            want = "exact" if column.startswith("control") else "correct"
            self.assertEqual(self.verdicts("correct", column), {want}, column)

    def test_planted_bug_is_counted(self):
        self.assertEqual(self.verdicts("broken", "batch x2"), {"loses 48"})
        self.assertEqual(self.verdicts("broken", "batch /2"), {"repeats 24"})


if __name__ == "__main__":
    unittest.main()
