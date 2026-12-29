import unittest

from judge import verdict


def rows(steps, rank=0, start=0, bs=2):
    """`steps` rows of `bs` consecutive ids, the first row holding id `start`."""
    return [{"step": i + 1, "rank": rank, "ids": list(range(start + i * bs, start + (i + 1) * bs))} for i in range(steps)]


class Verdict(unittest.TestCase):
    def test_every_sample_once_is_correct(self):
        v = verdict(8, 2, rows(2), rows(2, start=4), 0, "")
        self.assertEqual((v["verdict"], v["lost"], v["repeated"]), ("correct", 0, 0))

    def test_lost_and_repeated_are_counted(self):
        v = verdict(8, 2, rows(2), rows(1, start=2) + rows(1, start=6), 0, "")
        self.assertEqual((v["verdict"], v["lost"], v["repeated"]), ("loses 2, repeats 2", 2, 2))

    def test_victim_rows_after_k_are_discarded(self):
        v = verdict(8, 2, rows(4), rows(2, start=4), 0, "")
        self.assertEqual(v["verdict"], "correct")

    def test_empty_resume_log_is_a_loss(self):
        v = verdict(8, 2, rows(2), [], 0, "")
        self.assertEqual((v["verdict"], v["lost"]), ("loses 4", 4))

    def test_every_rank_counts(self):
        v = verdict(8, 2, rows(2), rows(1, start=4) + rows(1, rank=1, start=6), 0, "")
        self.assertEqual(v["verdict"], "correct")

    def test_error_naming_the_change_is_refuses(self):
        v = verdict(8, 2, rows(2), [], 2, "error: resume changes the batch size")
        self.assertEqual(v["verdict"], "refuses")

    def test_other_error_is_crashes(self):
        v = verdict(8, 2, rows(2), [], 1, "Traceback\nKeyError: 'x'")
        self.assertEqual(v["verdict"], "crashes")

    def test_control_needs_same_state(self):
        same = verdict(8, 2, rows(2), rows(2, start=4), 0, "", control_state="a", state="a")
        diff = verdict(8, 2, rows(2), rows(2, start=4), 0, "", control_state="a", state="b")
        self.assertEqual((same["verdict"], diff["verdict"]), ("exact", "not exact"))

    def test_warning_about_the_change_is_recorded(self):
        err = "UserWarning: the saved batch size differs\nDeprecationWarning: pkg_resources"
        v = verdict(8, 2, rows(2), [], 0, err)
        self.assertEqual((v["warned"], v["warnings"]), (True, ["UserWarning: the saved batch size differs"]))

    def test_the_file_path_of_a_warning_is_not_its_topic(self):
        err = "/x/resume/.venvs/a/state.py:376: UserWarning: Failed to initialize NumPy"
        self.assertFalse(verdict(8, 2, rows(2), rows(2, start=4), 0, err)["warned"])

    def test_a_python_warning_without_the_word_warn_is_recorded(self):
        err = "/x/loops/epoch.py:224: You're resuming from a checkpoint that ended before the epoch ended"
        self.assertTrue(verdict(8, 2, rows(2), rows(2, start=4), 0, err)["warned"])

    def test_a_logger_warning_about_saved_arguments_is_recorded(self):
        err = "The following arguments do not match the ones in the `trainer_state.json` file"
        self.assertTrue(verdict(8, 2, rows(2), rows(2, start=4), 0, err)["warned"])

    def test_advice_about_speed_is_not_about_the_change(self):
        err = "/x/data.py:4: The 'train_dataloader' does not have many workers. Increase `num_workers`."
        self.assertFalse(verdict(8, 2, rows(2), rows(2, start=4), 0, err)["warned"])

    def test_a_path_inside_the_message_is_not_its_topic(self):
        err = "/x/model_checkpoint.py:881: Checkpoint directory /home/a/resume/.work/ck exists and is not empty."
        self.assertFalse(verdict(8, 2, rows(2), rows(2, start=4), 0, err)["warned"])

    def test_the_expected_ids_can_be_a_set(self):
        v = verdict({0, 1, 2, 3, 9}, 1, rows(1), rows(1, start=2), 0, "")
        self.assertEqual((v["verdict"], v["of"]), ("loses 1", 5))

    def test_theseus_refusal_wording_is_refuses(self):
        err = "theseus: refused: configured R differs from genesis.json; changing B, L, lr, T, seed or data is a fork into a new run directory"
        self.assertEqual(verdict(8, 2, rows(2), [], 2, err)["verdict"], "refuses")


if __name__ == "__main__":
    unittest.main()
