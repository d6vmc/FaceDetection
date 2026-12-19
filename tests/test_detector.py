import unittest
from unittest.mock import patch

import cv2
import numpy as np

from face_detection import FaceDatabase
from python.camera import to_rgb_bytes
from python.detector import FaceDetector, crop_single_face


def synthetic_face() -> np.ndarray:
    # Искусственное лицо для проверки каскада без фотографий и камеры.
    image = np.full((320, 320), 48, dtype=np.uint8)
    cv2.ellipse(image, (160, 155), (93, 124), 0, 0, 360, 195, -1)

    for x in [125, 195]:
        cv2.ellipse(image, (x, 125), (25, 16), 0, 0, 360, 135, -1)
        cv2.ellipse(image, (x, 125), (18, 9), 0, 0, 360, 245, -1)
        cv2.circle(image, (x, 125), 9, 25, -1)
        cv2.ellipse(image, (x, 108), (24, 7), 0, 180, 360, 55, 5)

    cv2.line(image, (160, 135), (150, 172), 140, 4)
    cv2.ellipse(image, (160, 172), (12, 6), 0, 0, 180, 85, 4)
    cv2.ellipse(image, (160, 200), (35, 15), 0, 0, 180, 65, 6)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


class DetectorTest(unittest.TestCase):
    def setUp(self):
        self.detector = FaceDetector()

    def test_blank_frame_has_no_faces(self):
        frame = np.zeros((320, 320, 3), dtype=np.uint8)
        faces = self.detector.detect_faces(frame)
        self.assertEqual(faces, [])
        self.assertIsNone(crop_single_face(frame, faces))

    def test_cascade_to_rust(self):
        frame = synthetic_face()
        faces = self.detector.detect_faces(frame)
        self.assertEqual(len(faces), 1)
        x, y, w, h = faces[0]
        self.assertTrue(x < 160 < x + w)
        self.assertTrue(y < 155 < y + h)

        face = crop_single_face(frame, faces)
        pixels, width, height = to_rgb_bytes(face)
        self.assertEqual(width, height)

        database = FaceDatabase()
        user_id = database.add_user("Демо", pixels, width, height)
        result = database.recognize(pixels, width, height, threshold=0.0)
        self.assertEqual(result["id"], user_id)
        self.assertEqual(result["distance"], 0.0)

    def test_two_faces_are_not_sent_for_recognition(self):
        frame = np.hstack([synthetic_face(), synthetic_face()])
        faces = self.detector.detect_faces(frame)
        self.assertEqual(len(faces), 2)
        self.assertIsNone(crop_single_face(frame, faces))

    def test_false_detection_below_chin_is_removed_before_cropping(self):
        frame = np.full((540, 320, 3), 120, dtype=np.uint8)
        frame[:320] = synthetic_face()
        # Первый каскад нашёл лицо и ложную область под ним.
        with patch.object(self.detector, "cascade") as model:
            model.detectMultiScale.return_value = [(60, 240, 200, 200), (40, 30, 240, 240)]
            faces = self.detector.detect_faces(frame)

        self.assertEqual(faces, [(40, 30, 240, 240)])
        face = crop_single_face(frame, faces)
        np.testing.assert_array_equal(face, frame[30:270, 40:280])

    def test_single_false_detection_without_eyes_is_rejected(self):
        frame = np.full((320, 320, 3), 120, dtype=np.uint8)
        with patch.object(self.detector, "cascade") as model:
            model.detectMultiScale.return_value = [(40, 30, 240, 240)]
            self.assertEqual(self.detector.detect_faces(frame), [])

    def test_one_visible_eye_is_enough(self):
        frame = synthetic_face()
        with patch.object(self.detector, "eye_cascade") as eyes:
            eyes.detectMultiScale.return_value = [(30, 52, 48, 48)]
            self.assertEqual(len(self.detector.detect_faces(frame)), 1)

    def test_crop_uses_row_then_column_and_preserves_colors(self):
        frame = np.zeros((8, 12, 3), dtype=np.uint8)
        frame[2, 5] = [10, 20, 30]
        face = crop_single_face(frame, [(4, 2, 6, 4)])
        self.assertEqual(face.shape, (4, 4, 3))
        self.assertEqual(face[0, 0].tolist(), [10, 20, 30])
        self.assertFalse(np.shares_memory(frame, face))

    def test_invalid_rectangles_are_rejected(self):
        frame = synthetic_face()
        for box in [(-1, 0, 5, 5), (0, 0, 0, 5), (310, 315, 20, 20)]:
            self.assertIsNone(crop_single_face(frame, [box]))

    def test_rectangles_are_clipped_to_frame(self):
        with patch.object(self.detector, "cascade") as model:
            model.detectMultiScale.return_value = [(-5, 10, 90, 90), (400, 0, 80, 80)]
            frame = np.zeros((80, 120, 3), dtype=np.uint8)
            with patch.object(self.detector, "has_eye", return_value=True):
                self.assertEqual(self.detector.detect_faces(frame), [(0, 10, 85, 70)])

    def test_invalid_frames_are_rejected(self):
        for frame in [
            np.zeros((0, 1, 3), dtype=np.uint8),
            np.zeros((10, 10), dtype=np.uint8),
            np.zeros((10, 10, 4), dtype=np.uint8),
            np.zeros((10, 10, 3), dtype=np.float32),
        ]:
            with self.assertRaises(ValueError):
                self.detector.detect_faces(frame)

    def test_missing_cascade_has_a_clear_error(self):
        with patch("python.detector.cv2.CascadeClassifier") as classifier:
            classifier.return_value.empty.return_value = True
            with self.assertRaises(RuntimeError):
                FaceDetector()
