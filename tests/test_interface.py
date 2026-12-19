import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from face_detection import FaceDatabase
from python.interface import Interface, read_threshold


class InterfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")

    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "users.lbph"
        self.window = Interface(self.path)
        self.addCleanup(self.window.close)
        self.window.show()
        self.app.processEvents()
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.camera = self.enterContext(patch("python.interface.open_camera"))
        self.enterContext(patch("python.interface.create_landmarker"))
        self.read = self.enterContext(patch("python.interface.read_frame"))
        self.read.return_value = self.frame
        self.measure = self.enterContext(patch("python.interface.measure"))
        self.detector = self.enterContext(patch("python.interface.FaceDetector"))
        self.clock = self.enterContext(patch("python.interface.time"))
        self.choice = self.enterContext(patch("python.liveness.secrets.choice"))

    def click_and_verify(self, button, face, cancel=False, missed_frames=0):
        # Имитируем только измерения камеры. Задания, сигналы Qt и база Rust настоящие.
        box = (50, 40, 120, 140)
        straight = [(box, 0.1, 0.1, 0.0, (0.25, 0.20))]
        closed = [(box, 0.5, 0.4, 0.0, (0.10, 0.08))]
        turn = [(box, 0.1, 0.1, 25.0, (0.21, 0.18))]
        sequence = [straight] * 6 + [closed] * 2 + [straight] + [turn] * 4
        sequence += [[]] * missed_frames + [straight] * 55
        self.measure.side_effect = sequence
        self.clock.monotonic.side_effect = [i / 10 for i in range(len(sequence))]
        self.choice.side_effect = [("blink", "turn"), 1, 1]
        self.detector.return_value.matching_crop.return_value = face
        button.click()
        self.assertFalse(self.window.panel.isEnabled())
        self.assertTrue(self.window.prompt.isVisible())
        self.assertTrue(self.window.cancel.isVisible())
        self.assertFalse(self.window.start.isVisible())
        self.assertFalse(self.window.name.isVisible())
        self.assertFalse(self.window.threshold.isVisible())
        self.assertTrue(self.window.worker.wait(5000))
        # Отмена до обработки сигнала finished должна отбросить даже уже готовый кадр.
        if cancel:
            self.window.cancel.click()
        self.app.processEvents()
        self.assertIsNone(self.window.worker)
        self.assertTrue(self.window.panel.isEnabled())
        self.assertTrue(self.window.detail.isVisible())
        self.assertTrue(self.window.start.isVisible())
        self.assertEqual(self.camera.return_value.release.call_count, self.camera.call_count)

    def test_brief_loss_on_return_does_not_stop_registration(self):
        self.window.name.setText("Анна")
        self.click_and_verify(self.window.start, self.frame, missed_frames=3)
        self.assertEqual(self.window.title.text(), "Пользователь зарегистрирован")
        self.assertEqual(FaceDatabase.load(self.path).users(), [(1, "Анна", 1)])
        self.assertEqual(self.choice.call_count, 3)

    def test_long_loss_on_return_stops_registration(self):
        self.window.name.setText("Анна")
        self.click_and_verify(self.window.start, self.frame, missed_frames=8)
        self.assertEqual(self.window.title.text(), "Проверка прервана")
        self.assertFalse(self.path.exists())
        self.detector.return_value.matching_crop.assert_not_called()

    def test_missed_crops_do_not_restart_registration(self):
        self.window.name.setText("Анна")
        crop = self.detector.return_value.matching_crop
        crop.side_effect = [None] * 5 + [self.frame]
        self.click_and_verify(self.window.start, self.frame)
        self.assertEqual(self.window.title.text(), "Пользователь зарегистрирован")
        self.assertEqual(FaceDatabase.load(self.path).users(), [(1, "Анна", 1)])
        self.assertEqual(self.choice.call_count, 3)

    def test_failed_capture_stops_camera_and_explains_why(self):
        self.window.name.setText("Анна")
        self.click_and_verify(self.window.start, None)
        self.assertIn("выделить лицо", self.window.detail.text())
        self.assertFalse(self.path.exists())
        self.assertEqual(self.choice.call_count, 3)

    def test_registration_add_sample_reload_and_recognition(self):
        window = self.window
        window.name.setText("Анна")
        self.click_and_verify(window.start, self.frame)
        self.assertEqual(window.database.users(), [(1, "Анна", 1)])
        self.assertTrue(window.add.isEnabled())
        self.click_and_verify(window.add, self.frame)
        self.assertEqual(FaceDatabase.load(self.path).users(), [(1, "Анна", 2)])

        reopened = Interface(self.path)
        self.addCleanup(reopened.close)
        self.assertFalse(reopened.registering)
        self.assertEqual(reopened.start.text(), "Распознать")
        self.assertEqual(reopened.users.topLevelItem(0).text(2), "2")
        self.assertTrue(window.threshold.isVisible())
        window.threshold.lineEdit().setText("0,0")
        self.click_and_verify(window.start, self.frame)
        self.assertIn("Анна", window.title.text())
        self.assertIn("0.00", window.detail.text())
        gradient = np.zeros((128, 128, 3), dtype=np.uint8)
        for x in range(128):
            gradient[:, x] = x
        self.click_and_verify(window.start, gradient)
        self.assertEqual(window.title.text(), "Неизвестный человек")
        self.assertIn("64.00", window.detail.text())

    def test_trial_threshold_accepts_a_changed_image_and_respects_manual_limit(self):
        window = self.window
        window.name.setText("Анна")
        self.click_and_verify(window.start, self.frame)

        # Участок с градиентом меняет часть гистограмм. Расстояние получается около 15,06.
        changed = np.zeros((128, 128, 3), dtype=np.uint8)
        for x in range(1, 32):
            changed[:, x:] = x
        self.click_and_verify(window.start, changed)
        self.assertIn("Анна", window.title.text())
        self.assertIn("15.059", window.detail.text())

        window.threshold.lineEdit().setText("12")
        self.click_and_verify(window.start, changed)
        self.assertEqual(window.title.text(), "Неизвестный человек")
        self.assertIn("выше порога 12", window.detail.text())
        self.assertEqual(FaceDatabase.load(self.path).users(), [(1, "Анна", 1)])

    def test_tied_users_are_not_reported_as_above_threshold(self):
        self.window.name.setText("Анна")
        self.click_and_verify(self.window.start, self.frame)
        self.window.new.click()
        self.window.name.setText("Иван")
        self.click_and_verify(self.window.start, self.frame)
        self.click_and_verify(self.window.start, self.frame)
        self.assertEqual(self.window.title.text(), "Неизвестный человек")
        self.assertIn("одинаковое расстояние", self.window.detail.text())

    def test_extra_sample_uses_selected_id_even_for_equal_names(self):
        for _ in range(2):
            if not self.window.registering:
                self.window.new.click()
            self.window.name.setText("Саша")
            self.click_and_verify(self.window.start, self.frame)
        self.window.users.setCurrentItem(self.window.users.topLevelItem(0))
        self.click_and_verify(self.window.add, self.frame)
        self.assertEqual(self.window.database.users(), [(1, "Саша", 2), (2, "Саша", 1)])

    def test_new_and_escape_preserve_selected_user_and_threshold(self):
        window = self.window
        self.assertTrue(window.name.isVisible())
        self.assertTrue(window.icon.isVisible())
        self.assertFalse(window.new.isEnabled())
        window.name.setText("Анна")
        self.click_and_verify(window.start, self.frame)
        window.threshold.lineEdit().setText("15,5")
        window.new.click()
        self.assertTrue(window.name.hasFocus())
        self.assertFalse(window.add.isEnabled())
        self.assertFalse(window.new.isEnabled())
        self.assertFalse(window.threshold.isVisible())
        self.assertEqual(window.start.text(), "Зарегистрировать")
        window.name.setText("Иван")
        QTest.keyClick(window.name, Qt.Key_Escape)
        self.app.processEvents()
        self.assertTrue(window.threshold.isVisible())
        self.assertEqual(window.threshold.text(), "15,5")
        self.assertEqual(window.name.text(), "")
        self.assertEqual(window.users.selectedItems()[0].text(1), "Анна")
        self.assertTrue(window.add.isEnabled())
        self.assertEqual(self.camera.call_count, 1)

    def test_threshold_arrows_enter_and_validation(self):
        window = self.window
        window.name.setText("Анна")
        self.click_and_verify(window.start, self.frame)
        field = window.threshold
        self.assertEqual(field.text(), "16,8")
        QTest.mouseClick(field, Qt.LeftButton, pos=QPoint(73, 8))
        self.assertEqual(field.text(), "16,9")
        QTest.mouseClick(field, Qt.LeftButton, pos=QPoint(73, 24))
        self.assertEqual(field.text(), "16,8")
        field.lineEdit().setText("64")
        QTest.keyClick(field, Qt.Key_Up)
        self.assertEqual(field.text(), "64")
        field.lineEdit().setText("0")
        QTest.keyClick(field, Qt.Key_Down)
        self.assertEqual(field.text(), "0")
        with patch.object(window, "begin") as begin:
            field.lineEdit().setText("99")
            window.start.click()
            begin.assert_not_called()
            self.assertEqual(window.title.text(), "Проверь порог")
            field.lineEdit().setText("12.35")
            QTest.keyClick(field, Qt.Key_Return)
            begin.assert_called_once_with("recognize", 12.35)

    def test_cancel_does_not_store_a_face(self):
        self.window.name.setText("Анна")
        self.click_and_verify(self.window.start, self.frame, cancel=True)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.window.database.users(), [])

    def test_save_failure_keeps_previous_users(self):
        self.window.name.setText("Анна")
        self.click_and_verify(self.window.start, self.frame)
        Path(str(self.path) + ".tmp").write_text("занято")
        self.window.new.click()
        self.window.name.setText("Иван")
        self.click_and_verify(self.window.start, self.frame)
        self.assertEqual(self.window.database.users(), [(1, "Анна", 1)])
        self.assertEqual(FaceDatabase.load(self.path).users(), [(1, "Анна", 1)])
        self.assertIn("Не удалось", self.window.title.text())

    def test_read_error_releases_camera_and_does_not_save(self):
        self.read.side_effect = RuntimeError("Обрыв потока")
        self.window.name.setText("Иван")
        self.click_and_verify(self.window.start, self.frame)
        self.assertEqual(self.window.detail.text(), "Обрыв потока")
        self.assertFalse(self.path.exists())

    def test_invalid_input_and_empty_database_do_not_open_camera(self):
        self.window.name.setText("  ")
        self.window.start.click()
        self.window.cancel.click()
        self.window.start.click()
        self.assertEqual(self.window.title.text(), "База пуста")
        for text in ["", "abc", "nan", "-1", "64.1", "inf"]:
            with self.assertRaises(ValueError):
                read_threshold(text)
        self.assertEqual(read_threshold("12,5"), 12.5)
        self.camera.assert_not_called()

    def test_damaged_file_is_not_overwritten(self):
        self.path.write_text("invalid")
        damaged = Interface(self.path)
        self.addCleanup(damaged.close)
        self.assertFalse(damaged.panel.isEnabled())
        self.assertFalse(damaged.controls.isEnabled())
        self.assertEqual(self.path.read_text(), "invalid")
