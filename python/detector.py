import cv2
import numpy as np

if __package__:
    from .camera import check_frame
else:
    from camera import check_frame


class FaceDetector:
    def __init__(self):
        # Загружаем оба каскада один раз до начала обработки кадров.
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)

        if self.cascade.empty():
            raise RuntimeError(f"Не удалось загрузить каскад Хаара из файла {path}")

        eye_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
        self.eye_cascade = cv2.CascadeClassifier(eye_path)

        if self.eye_cascade.empty():
            raise RuntimeError(f"Не удалось загрузить каскад для поиска глаз из файла {eye_path}")

    def has_eye(self, face: np.ndarray) -> bool:
        # Ищем глаза в верхних 60% области. Одинаковый масштаб удобен и для дальних лиц.
        height = face.shape[0]
        top = face[:max(1, height * 3 // 5), :]
        top = cv2.resize(top, (200, 120))

        eyes = self.eye_cascade.detectMultiScale(
            top,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(25, 25),
            maxSize=(68, 68),
        )

        # При небольшом повороте головы или блике на очках может быть виден один глаз.
        return len(eyes) > 0

    def detect_faces(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        check_frame(frame)
        height, width = frame.shape[:2]

        # Серый кадр нужен только для поиска. Для Rust сохраним исходные цвета.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        contrast = cv2.equalizeHist(gray)

        rectangles = self.cascade.detectMultiScale(
            contrast,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        faces = []
        for x, y, w, h in rectangles:
            # Ограничиваем прямоугольник границами кадра.
            left = max(0, int(x))
            top = max(0, int(y))
            right = min(width, int(x) + int(w))
            bottom = min(height, int(y) + int(h))

            if right <= left or bottom <= top:
                continue

            face = gray[top:bottom, left:right]
            if self.has_eye(face):
                faces.append((left, top, right - left, bottom - top))

        return faces

    def matching_crop(self, frame: np.ndarray, tracked_box) -> np.ndarray | None:
        # После задания проверяем, что каскад нашёл то же лицо на этом же кадре.
        faces = self.detect_faces(frame)
        if len(faces) != 1:
            return None

        x, y, w, h = faces[0]
        left, top, width, height = tracked_box
        overlap_w = max(0, min(x + w, left + width) - max(x, left))
        overlap_h = max(0, min(y + h, top + height) - max(y, top))
        overlap = overlap_w * overlap_h
        union = w * h + width * height - overlap
        if overlap < 0.4 * union:
            return None

        return crop_single_face(frame, faces)


def crop_single_face(
    frame: np.ndarray, faces: list[tuple[int, int, int, int]]
) -> np.ndarray | None:
    if len(faces) != 1:
        return None

    x, y, width, height = faces[0]
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        return None
    if x + width > frame.shape[1] or y + height > frame.shape[0]:
        return None

    # Берём квадрат по центру области, чтобы не растягивать лицо при изменении размера.
    size = min(width, height)
    left = x + (width - size) // 2
    top = y + (height - size) // 2

    return frame[top:top + size, left:left + size].copy()


if __name__ == "__main__":
    if __package__:
        from .live_camera import run
    else:
        from live_camera import run

    try:
        run(FaceDetector())
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        raise SystemExit(str(error))
