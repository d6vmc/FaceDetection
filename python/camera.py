import cv2
import numpy as np


WINDOW_NAME = "FaceDetection"


def open_camera(index: int = 0) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(index)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Не удалось открыть камеру {index}. Проверь номер камеры и доступ к ней."
        )

    return camera


def read_frame(camera: cv2.VideoCapture) -> np.ndarray:
    success, frame = camera.read()

    if not success or frame is None or frame.size == 0:
        raise RuntimeError("Не удалось получить кадр с камеры.")

    return frame


def check_frame(frame: np.ndarray) -> None:
    if frame.ndim != 3 or frame.size == 0:
        raise ValueError("Ожидается непустой цветной кадр.")
    if frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Ожидается BGR-изображение с тремя каналами по 8 бит.")


def to_rgb_bytes(frame: np.ndarray) -> tuple[bytes, int, int]:
    check_frame(frame)
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return rgb.tobytes(), width, height


def show_frame(frame: np.ndarray) -> bool:
    cv2.imshow(WINDOW_NAME, frame)
    if cv2.waitKey(1) in (27, ord("q"), ord("Q")):
        return False
    return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1


def show_camera(index: int = 0, process_frame=None) -> None:
    camera = open_camera(index)
    try:
        while True:
            frame = read_frame(camera)
            if process_frame is not None:
                frame = process_frame(frame)

            if not show_frame(frame):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        print("Для выхода нажми Q или Esc в окне камеры.")
        show_camera()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, cv2.error) as error:
        raise SystemExit(str(error))
