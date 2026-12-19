import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from face_detection import FaceDatabase


class BindingsTest(unittest.TestCase):
    def setUp(self):
        self.db = FaceDatabase()
        # Четыре RGB-пикселя. Камера и фотографии для тестов не нужны.
        self.rgb = bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255])
        self.black = bytes(12)

    def test_empty_database(self):
        self.assertEqual(self.db.users(), [])
        result = self.db.recognize(self.rgb, 2, 2, threshold=0.0)
        self.assertEqual(result, {"status": "empty_database"})

    def test_known_and_unknown(self):
        user_id = self.db.add_user("Максим", self.rgb, 2, 2)
        result = self.db.recognize(self.rgb, 2, 2, threshold=0.0)
        self.assertEqual(result, {
            "status": "known", "id": user_id, "name": "Максим", "distance": 0.0
        })

        result = self.db.recognize(self.black, 2, 2, threshold=0.0)
        self.assertEqual(result["status"], "unknown")
        self.assertGreater(result["distance"], 0.0)
        self.assertNotIn("name", result)

    def test_save_and_load_multiple_samples(self):
        user_id = self.db.add_user("Анна", self.rgb, 2, 2)
        self.db.add_sample(user_id, self.black, 2, 2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "база.lbph"
            self.db.save(path)
            loaded = FaceDatabase.load(str(path))

        self.assertEqual(loaded.users(), [(user_id, "Анна", 2)])
        for pixels in [self.rgb, self.black]:
            result = loaded.recognize(pixels, 2, 2, threshold=0.0)
            self.assertEqual(result["id"], user_id)
            self.assertEqual(result["distance"], 0.0)

    def test_same_samples_under_different_ids_are_ambiguous(self):
        self.db.add_user("Иван", self.rgb, 2, 2)
        self.db.add_user("Иван", self.rgb, 2, 2)
        result = self.db.recognize(self.rgb, 2, 2, threshold=0.0)
        self.assertEqual(result, {"status": "unknown", "distance": 0.0})

    def test_series_averages_features_instead_of_accepting_one_matching_frame(self):
        self.db.add_user("Демо", self.black, 2, 2)
        images = [(self.black, 2, 2), (self.rgb, 2, 2), (self.rgb, 2, 2)]
        result = self.db.recognize_frames(images, 0)
        self.assertEqual(result["status"], "unknown")
        self.assertGreater(result["distance"], 0)
        self.assertLess(result["distance"], self.db.recognize(self.rgb, 2, 2, 0)["distance"])
        self.assertEqual(self.db.recognize_frames(images[::-1], 0), result)
        with self.assertRaises(ValueError):
            self.db.recognize_frames([], 16)
        with self.assertRaises(ValueError):
            self.db.recognize_frames(images, 100)

    def test_invalid_input_does_not_change_database(self):
        with self.assertRaises(ValueError):
            self.db.add_user("Иван", self.rgb, 2, 3)
        with self.assertRaises(ValueError):
            self.db.add_user(" ", self.rgb, 2, 2)
        with self.assertRaises(ValueError):
            self.db.add_sample(42, self.rgb, 2, 2)
        with self.assertRaises(ValueError):
            self.db.recognize(b"", 0, 0, threshold=0.0)
        for threshold in [-1, 65, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                self.db.recognize(self.rgb, 2, 2, threshold)
        self.assertEqual(self.db.users(), [])

    def test_file_errors_reach_python(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "users.lbph"
            with self.assertRaises(FileNotFoundError):
                FaceDatabase.load(path)
            path.write_text("invalid", encoding="utf-8")
            with self.assertRaises(OSError):
                FaceDatabase.load(path)


if __name__ == "__main__":
    unittest.main()
