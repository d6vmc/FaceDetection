import unittest
from unittest.mock import Mock, patch

import numpy as np

from face_detection import FaceDatabase
from python.camera import to_rgb_bytes
from python.detector import FaceDetector
from python.live_camera import LiveCamera, eye_height, mirrored_frame
from python.liveness import LivenessCheck


BOX = (50, 40, 120, 140)
OPEN = (BOX, 0.1, 0.1, 0.0)
CLOSED = (BOX, 0.9, 0.8, 0.0)
RIGHT = (BOX, 0.1, 0.1, 24.0)
LEFT = (BOX, 0.1, 0.1, -24.0)


class LivenessTest(unittest.TestCase):
    def setUp(self):
        self.check = LivenessCheck()
        self.time = 0.0
        self.passes = 0

    def frames(self, observation, count, heights=None):
        for _ in range(count):
            self.time = round(self.time + 0.1, 2)
            if self.check.update(*observation, self.time, eye_heights=heights):
                self.passes += 1

    def start(self, actions=("blink", "turn"), direction=1, blinks=1):
        with patch("python.liveness.secrets.choice", side_effect=[actions, direction, blinks]):
            self.frames(OPEN, 6)
        self.assertEqual(self.check.stage, actions[0])

    def blink(self):
        self.frames(CLOSED, 2)
        self.frames(OPEN, 1)

    def test_eye_height_in_pixels_is_independent_of_camera_aspect_ratio(self):
        points = [Mock(x=x, y=y) for x, y in [
            (0, 0), (0.5, 0), (0.1, 0.1), (0.1, 0.3), (0.4, 0.1), (0.4, 0.5)
        ]]
        self.assertAlmostEqual(eye_height(points, range(6), 200, 100), 0.3)
        points[1] = points[0]
        self.assertIsNone(eye_height(points, range(6), 200, 100))

    def test_blink_uses_individual_open_eyes_and_weak_scores(self):
        opened = (BOX, 0.36, 0.17, 0.0)
        with patch("python.liveness.secrets.choice", side_effect=[("blink", "turn"), 1, 1]):
            self.frames(opened, 6, (0.16, 0.24))
        self.assertEqual(self.check.stage, "blink")
        self.frames((BOX, 0.50, 0.42, 0.0), 2, (0.07, 0.14))
        self.assertEqual(self.check.blinks, 0)
        self.frames(opened, 1, (0.16, 0.24))
        self.assertEqual(self.check.blinks, 1)
        self.assertEqual(self.check.stage, "turn")
        self.check.reset()
        self.assertIsNone(self.check.left_baseline)
        self.assertIsNone(self.check.right_baseline)

    def test_quick_blink_requires_both_signals_on_both_eyes(self):
        with patch("python.liveness.secrets.choice", side_effect=[("blink", "turn"), 1, 2]):
            self.frames(OPEN, 6, (0.24, 0.26))
        self.frames(CLOSED, 1, (0.24, 0.26))
        self.frames(OPEN, 2, (0.24, 0.26))
        self.frames((BOX, 0.7, 0.1, 0.0), 3, (0.06, 0.26))
        self.frames(OPEN, 2, (0.24, 0.26))
        self.assertEqual(self.check.blinks, 0)
        for i in [1, 2]:
            self.frames((BOX, 0.49, 0.47, 0.0), 1, (0.08, 0.11))
            self.frames(OPEN, 2, (0.24, 0.26))
            self.assertEqual(self.check.blinks, i)
        self.assertEqual(self.check.stage, "turn")

    def test_capture_drops_crops_before_a_blink(self):
        self.start(("turn", "blink"))
        self.frames(RIGHT, 4)
        self.frames(OPEN, 5)
        self.blink()
        camera = LiveCamera(Mock(), None)
        camera.check = self.check
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        camera.detector.matching_crop.side_effect = list(range(1, 10))
        series = None
        for i, observation in enumerate([OPEN, OPEN, CLOSED, OPEN, OPEN, OPEN, OPEN], 1):
            series = camera.verified_crops(frame, [(*observation, None)], self.time + i / 10)
            if series is not None:
                break
        self.assertIn(series, [[4, 5, 6], [5, 6, 7]])

    def test_two_blinks_then_turn_and_return_give_one_frame(self):
        self.start(blinks=2)
        self.blink()
        self.assertEqual(self.check.blinks, 1)
        self.blink()
        self.frames(RIGHT, 5)
        self.assertEqual(self.check.stage, "return")
        self.assertEqual(self.passes, 0)
        self.frames(OPEN, 15)
        self.assertEqual(self.passes, 1)
        self.assertEqual(self.check.stage, "done")

    def test_wrong_direction_and_brief_turn_do_not_count(self):
        self.start(("turn", "blink"), -1)
        self.frames(RIGHT, 5)
        self.frames(LEFT, 1)
        self.frames(OPEN, 5)
        self.assertEqual(self.check.stage, "turn")
        self.frames(LEFT, 4)
        self.frames(OPEN, 5)
        self.blink()
        self.frames(OPEN, 5)
        self.assertEqual(self.passes, 1)

    def test_capture_has_its_own_time_after_a_slow_second_task(self):
        self.start(("turn", "blink"))
        self.frames(RIGHT, 4)
        self.frames(OPEN, 138)
        self.blink()
        self.assertEqual(self.check.stage, "capture")
        self.frames(OPEN, 10)
        self.assertEqual(self.passes, 1)

    def test_missing_frames_do_not_count_towards_turn_or_return(self):
        self.start(("turn", "blink"), -1)
        self.frames(LEFT, 1)
        self.time += 0.2
        self.check.missing_face(self.time)
        self.frames(LEFT, 1)
        self.assertEqual(self.check.stage, "turn")
        self.frames(LEFT, 3)
        self.assertEqual(self.check.stage, "return")

        self.frames(OPEN, 1)
        self.time += 0.2
        self.check.missing_face(self.time)
        self.frames(OPEN, 1)
        self.assertEqual(self.check.stage, "return")
        self.frames(OPEN, 4)
        self.assertEqual(self.check.stage, "blink")
        self.blink()
        self.frames(OPEN, 5)
        self.assertEqual(self.passes, 1)

    def test_reappearing_face_must_be_single_and_near_the_previous_box(self):
        camera = LiveCamera(Mock(), None)
        camera.check = self.check
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        moved = ((180, 40, 120, 140), 0.1, 0.1, 0.0)
        for faces in [[OPEN, OPEN], [(*moved, None)]]:
            self.start(("turn", "blink"))
            self.frames(RIGHT, 4)
            self.assertIsNone(camera.verified_crops(frame, [], self.time + 0.1))
            self.assertEqual(self.check.stage, "return")
            self.assertIsNone(camera.verified_crops(frame, faces, self.time + 0.2))
            self.assertEqual(self.check.stage, "ready")
        camera.detector.matching_crop.assert_not_called()

    def test_lost_face_during_capture_cannot_be_replaced(self):
        self.start(("turn", "blink"))
        self.frames(RIGHT, 4)
        self.frames(OPEN, 5)
        self.blink()
        camera = LiveCamera(Mock(), None)
        camera.check = self.check
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(self.check.stage, "capture")
        self.assertIsNone(camera.verified_crops(frame, [], self.time + 0.1))
        self.assertIsNone(camera.verified_crops(frame, [(*OPEN, None)], self.time + 0.2))
        self.assertEqual(self.check.stage, "ready")
        camera.detector.matching_crop.assert_not_called()

    def test_static_frame_and_timeout(self):
        self.start()
        self.frames(OPEN, 149)
        self.assertIsNone(self.check.started)
        self.assertEqual(self.passes, 0)

    def test_wink_noise_and_long_eye_closure_do_not_count(self):
        self.start()
        self.frames((BOX, 0.9, 0.1, 0.0), 3)
        self.frames(OPEN, 2)
        self.frames(CLOSED, 1)
        self.frames(OPEN, 2)
        self.frames(CLOSED, 12)
        self.frames(OPEN, 2)
        self.assertEqual(self.check.stage, "blink")
        self.assertEqual(self.check.blinks, 0)

    def test_cannot_start_with_eyes_closed_or_head_turned(self):
        self.frames(CLOSED, 6)
        self.frames(RIGHT, 6)
        self.assertEqual(self.check.stage, "ready")

    def test_jump_gap_and_invalid_signal_reset_progress(self):
        self.start()
        self.blink()
        self.frames(((180, 40, 120, 140), 0.1, 0.1, 0.0), 1)
        self.assertEqual(self.check.stage, "ready")
        self.start()
        self.time += 1.0
        self.frames(OPEN, 1)
        self.assertEqual(self.check.stage, "ready")
        self.start()
        self.frames((BOX, 0.1, 0.1, float("nan")), 1)
        self.assertEqual(self.check.stage, "ready")

    def test_missing_or_multiple_faces_cancel_the_attempt(self):
        camera = LiveCamera(Mock(), None)
        camera.check = self.check
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for faces in [[], [OPEN, OPEN]]:
            self.start()
            self.blink()
            self.assertIsNone(camera.verified_crops(frame, faces, self.time))
            self.assertEqual(self.check.stage, "ready")
            self.assertEqual(self.check.blinks, 0)

    def test_preview_draws_on_mirrored_copy_only(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[10, 0] = [10, 20, 30]
        original = frame.copy()
        color = (0, 190, 255)

        preview = mirrored_frame(frame, [OPEN], color)
        x, y, w, h = BOX
        left = frame.shape[1] - x - w
        np.testing.assert_array_equal(preview[10, -1], [10, 20, 30])
        np.testing.assert_array_equal(preview[y, left], color)
        np.testing.assert_array_equal(preview[y + h - 1, left + w - 1], color)
        np.testing.assert_array_equal(frame, original)

    def test_unrelated_crop_cannot_pass(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        detector = FaceDetector()
        with patch.object(detector, "detect_faces", return_value=[(200, 80, 90, 90)]):
            self.assertIsNone(detector.matching_crop(frame, BOX))

    def test_only_the_verified_series_reaches_rust(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[70, 60] = [255, 0, 0]
        detector = FaceDetector()
        database = FaceDatabase()
        database.add_user("Демо", *to_rgb_bytes(frame[50:170, 50:170]))
        calls = Mock(wraps=database)
        camera = LiveCamera(detector, None, calls, 0.0)

        sequence = [OPEN] * 6 + [CLOSED] * 2 + [OPEN] + [RIGHT] * 4 + [OPEN] * 15
        with (
            patch("python.live_camera.measure") as measure,
            patch("python.live_camera.time.monotonic") as clock,
            patch("python.liveness.secrets.choice", side_effect=[("blink", "turn"), 1, 1]),
            patch.object(detector, "detect_faces", return_value=[(50, 50, 120, 120)]),
        ):
            for i, observation in enumerate(sequence):
                clock.return_value = i / 10
                measure.return_value = [(*observation, None)]
                camera.preview(frame)
                if camera.check.stage != "done":
                    calls.recognize_frames.assert_not_called()

        calls.recognize_frames.assert_called_once()
        self.assertEqual(len(calls.recognize_frames.call_args.args[0]), 3)
        self.assertIn("Демо", camera.check.message)
