import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .camera import show_camera, to_rgb_bytes
    from .download_model import MODEL_PATH
    from .liveness import LivenessCheck
else:
    from camera import show_camera, to_rgb_bytes
    from download_model import MODEL_PATH
    from liveness import LivenessCheck


RECOGNITION_FRAMES = 3


def create_landmarker():
    if not MODEL_PATH.is_file():
        raise RuntimeError("Сначала выполни .venv/bin/python python/download_model.py")

    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        num_faces=2,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def eye_height(points, indices, width, height):
    # Делим среднее расстояние между веками на ширину глаза.
    def distance(a, b):
        dx = (points[a].x - points[b].x) * width
        dy = (points[a].y - points[b].y) * height
        return math.hypot(dx, dy)

    outer, inner, top1, bottom1, top2, bottom2 = indices
    eye_width = distance(outer, inner)
    if eye_width < 1:
        return None
    return (distance(top1, bottom1) + distance(top2, bottom2)) / (2 * eye_width)


def measure(frame: np.ndarray, model) -> list:
    import mediapipe as mp

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = model.detect(image)

    faces = []
    for i in range(len(result.face_landmarks)):
        points = result.face_landmarks[i]
        xs = [point.x for point in points]
        ys = [point.y for point in points]
        x = int(min(xs) * width)
        y = int(min(ys) * height)
        w = int(max(xs) * width) - x
        h = int(max(ys) * height) - y

        left = right = -1.0
        for score in result.face_blendshapes[i]:
            if score.category_name == "eyeBlinkLeft":
                left = score.score
            if score.category_name == "eyeBlinkRight":
                right = score.score

        # Направление лица по матрице поворота. Знак меняем для зеркального окна.
        matrix = result.facial_transformation_matrixes[i]
        yaw = -math.degrees(math.atan2(matrix[0, 2], matrix[2, 2]))
        left_height = eye_height(points, (263, 362, 387, 373, 385, 380), width, height)
        right_height = eye_height(points, (33, 133, 160, 144, 158, 153), width, height)
        heights = None
        if left_height is not None and right_height is not None:
            heights = (left_height, right_height)
        faces.append(((x, y, w, h), left, right, yaw, heights))
    return faces


def mirrored_frame(frame: np.ndarray, faces: list, color: tuple) -> np.ndarray:
    # Рамки рисуем на зеркальной копии. Для распознавания нужен исходный кадр.
    image = cv2.flip(frame, 1)
    width = image.shape[1]
    for observation in faces:
        x, y, w, h = observation[0]
        left = width - x - w
        cv2.rectangle(image, (left, y), (left + w - 1, y + h - 1), color, 2)
    return image


class LiveCamera:
    def __init__(self, detector, model, database=None, threshold=None):
        self.detector = detector
        self.model = model
        self.database = database
        self.threshold = threshold
        self.check = LivenessCheck()
        self.crops = []
        self.font = None

    def verified_crops(
        self, frame: np.ndarray, faces: list, now: float, count: int = RECOGNITION_FRAMES
    ) -> list[np.ndarray] | None:
        if self.check.stage != "capture" or len(faces) != 1:
            self.crops.clear()
        if len(faces) == 0:
            self.check.missing_face(now)
            return None
        if len(faces) > 1:
            self.check.reset()
            self.check.message = "В кадре должен быть один человек"
            return None

        box, left, right, yaw, heights = faces[0]
        x, y, w, h = box
        if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0] or w < 60:
            self.crops.clear()
            self.check.reset()
            self.check.message = "Держи лицо целиком в кадре"
            return None

        # После двух заданий пробуем следующие кадры, пока каскад не найдёт то же лицо.
        face = None
        if self.check.stage == "capture":
            face = self.detector.matching_crop(frame, box)
        ready = face is not None and len(self.crops) + 1 >= count
        done = self.check.update(box, left, right, yaw, now, crop_ready=ready, eye_heights=heights)
        # При повороте, моргании или потере лица начинаем серию заново.
        if face is None or self.check.hold_start is None:
            self.crops.clear()
            return None
        self.crops.append(face)
        if len(self.crops) > count:
            self.crops.pop(0)
        if done:
            crops = self.crops
            self.crops = []
            return crops
        return None

    def prompt(self, now: float) -> str:
        if self.check.stage in ("ready", "done"):
            return self.check.message
        seconds = math.ceil(self.check.deadline - now)
        return f"{self.check.step}/2   {self.check.message}   ·   {seconds} с"

    def preview(self, frame: np.ndarray) -> np.ndarray:
        faces = measure(frame, self.model)
        now = time.monotonic()
        crops = self.verified_crops(frame, faces, now)

        if crops is not None and self.database is not None:
            images = [to_rgb_bytes(face) for face in crops]
            result = self.database.recognize_frames(images, self.threshold)
            if result["status"] == "known":
                self.check.message = "Привет, " + result["name"]
            elif result["status"] == "unknown":
                self.check.message = "Лицо не распознано"
            else:
                self.check.message = "База пуста"

        return self.draw_preview(frame, faces, now)

    def draw_preview(self, frame: np.ndarray, faces: list, now: float) -> np.ndarray:
        color = (0, 190, 255)
        if self.check.stage == "done":
            color = (60, 220, 90)
        image = mirrored_frame(frame, faces, color)
        width = image.shape[1]
        message = self.prompt(now)

        # Встроенный шрифт OpenCV не поддерживает кириллицу.
        if self.font is None:
            from matplotlib import get_data_path

            path = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
            self.font = ImageFont.truetype(str(path), max(14, min(32, width // 28)))
        panel = Image.new("RGB", (width, self.font.size * 2), (24, 28, 35))
        draw = ImageDraw.Draw(panel)
        draw.text((width // 2, self.font.size), message, fill="white", font=self.font, anchor="mm")
        return np.vstack([cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR), image])


def run(detector):
    parser = argparse.ArgumentParser(description="Проверка моргания и поворота головы")
    parser.add_argument("--database", type=Path, help="Существующая база .lbph")
    parser.add_argument("--threshold", type=float, help="Порог расстояния χ²")
    args = parser.parse_args()

    database = None
    if args.database is not None:
        if args.threshold is None or not 0 <= args.threshold <= 64:
            parser.error("Для базы укажи --threshold от 0 до 64")
        from face_detection import FaceDatabase

        database = FaceDatabase.load(args.database)
    elif args.threshold is not None:
        parser.error("Для распознавания укажи --database")

    with create_landmarker() as model:
        camera = LiveCamera(detector, model, database, args.threshold)
        print("Для выхода нажми Q или Esc в окне камеры.")
        show_camera(process_frame=camera.preview)
