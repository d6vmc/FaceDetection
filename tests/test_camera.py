import unittest
from unittest.mock import patch

import numpy as np

from face_detection import FaceDatabase
from python import camera


class CameraTest(unittest.TestCase):
    def setUp(self):
        # Подменяем только камеру и окно. Обработку цветов выполняет OpenCV.
        self.capture = self.enterContext(patch("python.camera.cv2.VideoCapture"))
        self.device = self.capture.return_value
        self.device.isOpened.return_value = True
        self.frame = np.zeros((2, 3, 3), dtype=np.uint8)
        self.device.read.return_value = (True, self.frame)
        self.show = self.enterContext(patch("python.camera.cv2.imshow"))
        self.key = self.enterContext(patch("python.camera.cv2.waitKey"))
        self.visible = self.enterContext(patch("python.camera.cv2.getWindowProperty"))
        self.visible.return_value = 1
        self.close = self.enterContext(patch("python.camera.cv2.destroyAllWindows"))

    def test_reads_frames_until_q(self):
        self.key.side_effect = [-1, ord("q")]
        camera.show_camera(1)

        self.capture.assert_called_once_with(1)
        self.assertEqual(self.device.read.call_count, 2)
        self.assertEqual(self.show.call_count, 2)
        self.show.assert_called_with(camera.WINDOW_NAME, self.frame)
        self.device.release.assert_called_once()
        self.close.assert_called_once()

    def test_escape_stops_preview(self):
        self.key.return_value = 27
        camera.show_camera()
        self.capture.assert_called_once_with(0)
        self.device.release.assert_called_once()
        self.close.assert_called_once()

    def test_preview_displays_processed_frame(self):
        self.key.return_value = 27
        processed = self.frame.copy()
        processed[0, 0] = [0, 255, 0]

        def draw(frame):
            self.assertIs(frame, self.frame)
            return processed

        camera.show_camera(process_frame=draw)
        self.show.assert_called_once_with(camera.WINDOW_NAME, processed)
        self.device.release.assert_called_once()

    def test_closing_window_stops_preview(self):
        self.key.return_value = -1
        self.visible.return_value = 0
        camera.show_camera()
        self.device.read.assert_called_once()
        self.device.release.assert_called_once()
        self.close.assert_called_once()

    def test_unavailable_camera_is_released(self):
        self.device.isOpened.return_value = False
        with self.assertRaises(RuntimeError):
            camera.show_camera()
        self.device.release.assert_called_once()
        self.device.read.assert_not_called()

    def test_lost_frame_stops_preview_and_releases_camera(self):
        self.device.read.return_value = (False, None)
        with self.assertRaises(RuntimeError):
            camera.show_camera()
        self.show.assert_not_called()
        self.device.release.assert_called_once()
        self.close.assert_called_once()

    def test_crop_becomes_packed_rgb_for_rust(self):
        self.frame[0, 1] = [10, 20, 30]
        self.frame[1, 1] = [40, 50, 60]
        crop = self.frame[:, 1:2]
        pixels, width, height = camera.to_rgb_bytes(crop)

        self.assertEqual((width, height), (1, 2))
        self.assertEqual(pixels, bytes([30, 20, 10, 60, 50, 40]))
        database = FaceDatabase()
        user_id = database.add_user("Анна", pixels, width, height)
        result = database.recognize(pixels, width, height, threshold=0.0)
        self.assertEqual(result["id"], user_id)
        self.assertEqual(result["distance"], 0.0)

    def test_rejects_empty_and_incompatible_images(self):
        for frame in [
            np.zeros((0, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.uint8),
            np.zeros((2, 2, 4), dtype=np.uint8),
            np.zeros((2, 2, 3), dtype=np.float32),
        ]:
            with self.assertRaises(ValueError):
                camera.to_rgb_bytes(frame)


if __name__ == "__main__":
    unittest.main()
