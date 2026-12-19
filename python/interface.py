import sys
import time
from html import escape
from pathlib import Path

import numpy as np
from PySide6.QtCore import QDir, Qt, QThread, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QPushButton, QSizePolicy, QStackedWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from face_detection import FaceDatabase

if __package__:
    from .camera import open_camera, read_frame, to_rgb_bytes
    from .detector import FaceDetector
    from .live_camera import LiveCamera, RECOGNITION_FRAMES, create_landmarker, measure, mirrored_frame
else:
    from camera import open_camera, read_frame, to_rgb_bytes
    from detector import FaceDetector
    from live_camera import LiveCamera, RECOGNITION_FRAMES, create_landmarker, measure, mirrored_frame


FOLDER = Path(__file__).resolve().parent
DATABASE_PATH = FOLDER.parent / "users.lbph"
TRIAL_THRESHOLD = 16.8


def load_database(path: Path) -> FaceDatabase:
    try:
        return FaceDatabase.load(path)
    except FileNotFoundError:
        return FaceDatabase()


def read_threshold(text: str) -> float:
    try:
        threshold = float(text.replace(",", "."))
    except ValueError:
        raise ValueError("Введи число от 0 до 64.") from None
    if not 0 <= threshold <= 64:
        raise ValueError("Порог должен быть от 0 до 64.")
    return threshold


# Камеру читаем в отдельном потоке, чтобы окно отвечало на нажатия.
class CameraWorker(QThread):
    preview = Signal(QImage, str)

    def __init__(self, count):
        super().__init__()
        self.count = count
        self.crops = None
        self.error = ""

    def run(self):
        try:
            detector = FaceDetector()
            with create_landmarker() as model:
                if self.isInterruptionRequested():
                    return

                live = LiveCamera(detector, model)
                camera = open_camera()
                try:
                    self.read_until_verified(camera, live)
                finally:
                    camera.release()
        except Exception as error:
            self.error = str(error) or "Не удалось запустить проверку."

    def read_until_verified(self, camera, live):
        while not self.isInterruptionRequested():
            frame = read_frame(camera)
            faces = measure(frame, live.model)
            now = time.monotonic()
            checking = live.check.started is not None
            self.crops = live.verified_crops(frame, faces, now, self.count)
            if self.crops is not None:
                return
            if checking and live.check.started is None:
                self.error = live.check.message
                return

            image = mirrored_frame(frame, faces, (145, 236, 55))
            height, width = image.shape[:2]

            # Qt получит свою копию кадра, пока OpenCV читает следующий.
            picture = QImage(image.data, width, height, image.strides[0], QImage.Format_BGR888)
            self.preview.emit(picture.copy(), live.prompt(now))


def label(text: str, style: str) -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(style)
    widget.setTextFormat(Qt.PlainText)
    return widget


class ThresholdInput(QAbstractSpinBox):
    # Стрелки меняют порог на 0,1. Вручную можно ввести число с точкой или запятой.
    def stepEnabled(self):
        return self.StepEnabledFlag.StepUpEnabled | self.StepEnabledFlag.StepDownEnabled

    def stepBy(self, steps):
        try:
            value = read_threshold(self.text())
        except ValueError:
            value = TRIAL_THRESHOLD
        value = min(64, max(0, value + steps / 10))
        self.lineEdit().setText(f"{value:g}".replace(".", ","))


class Interface(QWidget):
    def __init__(self, path: Path = DATABASE_PATH):
        super().__init__()
        self.path = path
        self.worker = None
        self.registering = False
        self.closing = False
        self.cancelled = False
        self.setWindowTitle("FaceDetection")
        self.resize(930, 442)
        self.setMinimumSize(820, 400)
        QDir.setSearchPaths("faceicons", [str(FOLDER)])
        self.setStyleSheet((FOLDER / "interface.qss").read_text(encoding="utf-8"))
        self.build_window()
        self.escape = QShortcut(Qt.Key_Escape, self)
        self.escape.activated.connect(self.cancel_action)
        self.database = None
        try:
            self.database = load_database(path)
        except OSError as error:
            self.show_controls()
            self.panel.setEnabled(False)
            self.controls.setEnabled(False)
            self.status("Не удалось открыть базу", str(error))
            return

        self.refresh_users()
        self.set_mode(not self.database.users())
        if not self.registering:
            self.users.setFocus()

    def build_window(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        left = QVBoxLayout()
        left.setContentsMargins(18, 18, 18, 18)
        left.setSpacing(16)
        layout.addLayout(left, 1)

        self.screen = label("", "screen")
        self.screen.setAlignment(Qt.AlignCenter)
        self.screen.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        left.addWidget(self.screen, 1)

        # Когда камера выключена, в области видео показываем значок или результат.
        info = QVBoxLayout(self.screen)
        info.setContentsMargins(24, 16, 24, 16)
        info.setSpacing(8)
        info.addStretch()
        self.icon = QLabel()
        self.icon.setAlignment(Qt.AlignCenter)
        camera_icon = QIcon(str(FOLDER / "preview.svg"))
        self.icon.setPixmap(camera_icon.pixmap(40, 32))
        self.title = label("", "title")
        self.detail = label("", "detail")
        info.addWidget(self.icon)
        for text in [self.title, self.detail]:
            text.setAlignment(Qt.AlignCenter)
            text.setWordWrap(True)
            info.addWidget(text)
        info.addStretch()

        self.controls = QWidget()
        left.addWidget(self.controls)
        row = QHBoxLayout(self.controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.field_label = QLabel()
        self.field_label.setContentsMargins(0, 0, 5, 0)
        row.addWidget(self.field_label)
        self.threshold = ThresholdInput()
        self.threshold.setFixedSize(84, 32)
        self.threshold.setAccessibleName("Порог распознавания")
        self.threshold.setToolTip("От 0 до 64. Чем ниже порог, тем строже сравнение.")
        self.threshold.lineEdit().setText(str(TRIAL_THRESHOLD).replace(".", ","))
        self.threshold.lineEdit().returnPressed.connect(self.start_action)
        row.addWidget(self.threshold)

        self.name = QLineEdit()
        self.name.setPlaceholderText("Имя пользователя")
        self.name.setMaxLength(60)
        self.name.returnPressed.connect(self.start_action)
        row.addWidget(self.name, 1)
        self.prompt = label("", "prompt")
        self.prompt.setWordWrap(True)
        row.addWidget(self.prompt, 1)
        self.cancel = QPushButton("Отмена")
        self.cancel.setFixedWidth(86)
        self.cancel.clicked.connect(self.cancel_action)
        row.addWidget(self.cancel)
        self.start = QPushButton()
        self.start.setObjectName("primary")
        self.start.clicked.connect(self.start_action)
        row.addWidget(self.start)
        self.build_users()
        layout.addWidget(self.panel)

    def build_users(self):
        self.panel = QFrame()
        self.panel.setObjectName("panel")
        self.panel.setFixedWidth(310)
        form = QVBoxLayout(self.panel)
        form.setContentsMargins(19, 18, 20, 18)
        form.setSpacing(16)
        header = QHBoxLayout()
        header.setContentsMargins(0, 1, 0, 2)
        header.addWidget(label("Пользователи", "heading"), 1)
        self.new = QPushButton("＋ Новый")
        self.new.setObjectName("new")
        self.new.setFixedSize(86, 28)
        self.new.clicked.connect(self.registration_mode)
        header.addWidget(self.new)
        form.addLayout(header)

        self.users = QTreeWidget()
        self.users.setRootIsDecorated(False)
        self.users.setAlternatingRowColors(True)
        self.users.setHeaderLabels(["ID", "Имя", "Образцы"])
        self.users.header().setStretchLastSection(False)
        self.users.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.users.setColumnWidth(0, 36)
        self.users.setColumnWidth(2, 78)
        self.users.headerItem().setTextAlignment(2, Qt.AlignCenter)
        self.users.itemSelectionChanged.connect(self.update_selection)
        self.empty = label("Пока нет пользователей", "empty")
        self.empty.setAlignment(Qt.AlignCenter)
        self.list_area = QStackedWidget()
        self.list_area.addWidget(self.users)
        self.list_area.addWidget(self.empty)
        form.addWidget(self.list_area, 1)
        self.add = QPushButton("Добавить образец")
        self.add.clicked.connect(self.start_sample)
        form.addWidget(self.add)

    def status(self, title="", detail=""):
        self.screen.clear()
        self.icon.setVisible(not title)
        # У длинного имени оставляем видимыми начало и ID в конце строки.
        width = max(420, self.screen.width() - 48)
        self.title.setText(self.title.fontMetrics().elidedText(title, Qt.ElideMiddle, width))
        self.title.setVisible(bool(title))
        self.detail.setText(detail if title else "Камера выключена")
        self.detail.show()

    def registration_mode(self):
        self.set_mode(True)
        self.name.setFocus()

    def set_mode(self, register: bool):
        self.registering = register
        self.new.setEnabled(not register)
        self.users.setEnabled(not register)
        if register:
            self.users.clearSelection()
        elif self.users.currentItem():
            self.users.currentItem().setSelected(True)
        self.update_selection()
        self.show_controls()
        self.status()

    def show_controls(self):
        busy = self.worker is not None
        self.controls.setFixedHeight(40 if busy else 34)
        self.panel.setEnabled(not busy)
        self.field_label.setVisible(not busy)
        self.name.setVisible(self.registering and not busy)
        self.threshold.setVisible(not self.registering and not busy)
        self.start.setVisible(not busy)
        self.cancel.setVisible(self.registering or busy)
        self.prompt.setVisible(busy or not self.registering)
        self.prompt.clear()
        if self.registering:
            self.field_label.setText("Имя")
            self.field_label.setBuddy(self.name)
            self.start.setText("Зарегистрировать")
            self.start.setFixedWidth(164)
        else:
            self.field_label.setText("Порог χ²")
            self.field_label.setBuddy(self.threshold)
            self.start.setText("Распознать")
            self.start.setFixedWidth(141)

    def refresh_users(self, selected_id=None):
        self.users.clear()
        users = self.database.users()
        if selected_id is None and users:
            selected_id = users[0][0]
        for user_id, name, count in users:
            row = QTreeWidgetItem([str(user_id), name, str(count)])
            row.setToolTip(1, f"<span>{escape(name)}</span>")
            row.setTextAlignment(2, Qt.AlignCenter)
            self.users.addTopLevelItem(row)
            if user_id == selected_id:
                self.users.setCurrentItem(row)
        self.list_area.setCurrentWidget(self.users if users else self.empty)
        self.update_selection()

    def update_selection(self):
        self.add.setEnabled(not self.registering and bool(self.users.selectedItems()))

    def start_action(self):
        if self.registering:
            name = self.name.text().strip()
            if not name or "\t" in name:
                self.status("Укажи имя", "Введи имя без символов табуляции.")
                self.name.setFocus()
                return
            self.begin("register", name)
        else:
            if not self.database.users():
                self.status("База пуста", "Сначала зарегистрируй пользователя.")
                return
            try:
                threshold = read_threshold(self.threshold.text())
            except ValueError as error:
                self.status("Проверь порог", str(error))
                return
            self.begin("recognize", threshold)

    def start_sample(self):
        selected = self.users.selectedItems()
        if selected:
            self.begin("sample", int(selected[0].text(0)))

    def begin(self, action: str, value):
        if self.worker is not None:
            return
        self.action = action
        self.value = value
        self.cancelled = False
        self.worker = CameraWorker(RECOGNITION_FRAMES if action == "recognize" else 1)
        self.show_controls()
        self.status("Запускаю камеру", "Подготовка модели может занять несколько секунд.")
        self.cancel.setFocus()
        self.worker.preview.connect(self.show_frame)
        self.worker.finished.connect(self.finish)
        self.worker.start()

    def show_frame(self, picture: QImage, message: str):
        if self.cancelled or self.worker is None:
            return
        self.title.hide()
        self.detail.hide()
        image = QPixmap.fromImage(picture)
        self.screen.setPixmap(image.scaled(self.screen.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.prompt.setText(message)

    def cancel_action(self):
        if self.worker is not None:
            self.cancelled = True
            self.worker.requestInterruption()
            self.prompt.setText("Выключаю камеру…")
        elif self.registering:
            self.name.clear()
            self.set_mode(False)

    def finish(self):
        worker = self.worker
        self.worker = None
        self.show_controls()

        if self.closing:
            self.close()
        elif self.cancelled:
            self.status("Проверка отменена", "База осталась без изменений.")
        elif worker.error or worker.crops is None:
            self.status("Проверка прервана", worker.error or "Кадр не получен.")
        else:
            try:
                self.use_crops(worker.crops)
            except (OSError, ValueError) as error:
                self.status("Не удалось завершить действие", str(error))

    def use_crops(self, crops):
        if self.action == "recognize":
            images = [to_rgb_bytes(face) for face in crops]
            result = self.database.recognize_frames(images, self.value)
            if result["status"] == "empty_database":
                self.status("База пуста", "Сначала зарегистрируй пользователя.")
                return
            distance = result["distance"]
            detail = f"Расстояние χ² {distance:.3f}   ·   Порог {self.value:g}"
            if result["status"] == "known":
                title = f"{result['name']}  ·  ID {result['id']}"
            else:
                title = "Неизвестный человек"
                # Rust сравнивает числа с точностью f32.
                if distance > float(np.float32(self.value)):
                    detail = f"Расстояние χ² {distance:.3f} выше порога {self.value:g}."
                else:
                    detail = f"У нескольких пользователей одинаковое расстояние χ² {distance:.3f}."
            self.status(title, detail)
            return

        # Меняем отдельную копию. При ошибке записи текущая база останется прежней.
        pixels, width, height = to_rgb_bytes(crops[0])
        updated = load_database(self.path)
        if updated.users() != self.database.users():
            raise ValueError("База изменилась на диске. Открой приложение заново.")
        if self.action == "register":
            user_id = updated.add_user(self.value, pixels, width, height)
            title = "Пользователь зарегистрирован"
        else:
            user_id = self.value
            updated.add_sample(user_id, pixels, width, height)
            title = "Образец добавлен"

        updated.save(self.path)
        self.database = updated
        self.refresh_users(user_id)
        if self.action == "register":
            self.name.clear()
            self.set_mode(False)
        self.status(title, f"{self.users.currentItem().text(1)}  ·  ID {user_id}")

    def closeEvent(self, event):
        if self.worker is not None:
            self.closing = True
            self.cancel_action()
            event.ignore()
        else:
            event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = Interface()
    window.show()
    sys.exit(app.exec())
