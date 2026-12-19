import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

import numpy as np

from face_detection import FaceDatabase
from python import calibrate
from python.camera import to_rgb_bytes


class ThresholdTest(unittest.TestCase):
    def test_equal_distance_is_accepted_as_in_rust(self):
        distance = float(np.float32(12.1))
        trials = [(1, 1, distance), (0, 1, 14.0)]
        self.assertEqual(calibrate.count_errors(trials, 12.1), (0, 0, 0))
        self.assertEqual(calibrate.choose_threshold(trials), 12.1)

    def test_counts_false_accept_reject_and_wrong_id_separately(self):
        trials = [(0, 2, 8), (0, 1, 15), (1, 1, 11), (1, 2, 9), (2, 2, 10)]
        self.assertEqual(calibrate.count_errors(trials, 10), (1, 1, 1))

    def test_few_unknowns_have_same_weight_as_many_knowns(self):
        trials = [(1, 1, 8)] * 3 + [(1, 1, 12)] * 7 + [(0, 1, 10)]
        self.assertEqual(calibrate.choose_threshold(trials), 8)

    def test_stricter_threshold_wins_when_errors_are_equal(self):
        trials = [(1, 1, 8), (1, 1, 12), (0, 1, 10), (0, 1, 15)]
        self.assertEqual(calibrate.choose_threshold(trials), 8)

    def test_calibration_needs_both_groups(self):
        for trials in [[], [(0, 1, 15)], [(1, 1, 8)]]:
            with self.assertRaises(ValueError):
                calibrate.choose_threshold(trials)


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.face = np.zeros((128, 128, 3), dtype=np.uint8)
        self.other = self.face.copy()
        for x in range(128):
            self.other[:, x] = x
        self.database = FaceDatabase()
        self.database.add_user("Демо", *to_rgb_bytes(self.face))

    def test_identical_users_stay_unknown_at_any_threshold(self):
        self.database.add_user("Другой", *to_rgb_bytes(self.face))
        found, distance, ms = calibrate.recognize_face(self.database, [self.face] * 3, 64.0)
        self.assertEqual((found, distance), (0, 0.0))
        self.assertEqual(calibrate.count_errors([(1, found, distance)], 64), (0, 1, 0))

    def test_calibration_uses_one_result_per_capture_and_never_changes_database(self):
        output = StringIO()
        captures = [None, ([self.face] * 3, 30, 2.0), ([self.other] * 3, 60, 2.0)]
        with (
            patch("builtins.input", side_effect=["99", "1", "1", "0", ""]),
            patch("python.calibrate.capture_face", side_effect=captures),
            redirect_stdout(output),
        ):
            calibrate.run(self.database, None, None)

        self.assertIn("Завершено 2, пропущено или отменено 1", output.getvalue())
        self.assertIn("22.5 FPS", output.getvalue())
        self.assertIn("--threshold 0.0", output.getvalue())
        self.assertIn("2/2 (100.0%)", output.getvalue())
        self.assertEqual(self.database.users(), [(1, "Демо", 1)])

    def test_fixed_threshold_does_not_fit_to_test_data(self):
        output = StringIO()
        with (
            patch("builtins.input", side_effect=["1", ""]),
            patch("python.calibrate.capture_face", return_value=([self.other] * 3, 30, 1.0)),
            patch("python.calibrate.choose_threshold") as choose,
            redirect_stdout(output),
        ):
            calibrate.run(self.database, None, 12)

        choose.assert_not_called()
        self.assertIn("FRR) — 1/1", output.getvalue())
        self.assertIn("FAR) — нет попыток", output.getvalue())

    def test_cancelling_capture_releases_camera(self):
        live = Mock()
        live.verified_crops.return_value = None
        with (
            patch("python.calibrate.open_camera") as camera,
            patch("python.calibrate.read_frame", return_value=self.face),
            patch("python.calibrate.measure", return_value=[]),
            patch("python.calibrate.cv2.imshow"),
            patch("python.calibrate.cv2.waitKey", return_value=27),
            patch("python.calibrate.cv2.destroyAllWindows") as close,
        ):
            self.assertIsNone(calibrate.capture_face(live))
        camera.return_value.release.assert_called_once()
        close.assert_called_once()
