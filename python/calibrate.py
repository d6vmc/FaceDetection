import argparse
import time
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

from face_detection import FaceDatabase

if __package__:
    from .camera import open_camera, read_frame, show_frame, to_rgb_bytes
    from .detector import FaceDetector
    from .live_camera import LiveCamera, create_landmarker, measure
else:
    from camera import open_camera, read_frame, show_frame, to_rgb_bytes
    from detector import FaceDetector
    from live_camera import LiveCamera, create_landmarker, measure


DATABASE_PATH = Path(__file__).resolve().parent.parent / "users.lbph"


def count_errors(trials: list, threshold: float) -> tuple[int, int, int]:
    accepted = 0
    rejected = 0
    wrong_id = 0

    # В Rust порог имеет тип f32. На самой границе результат должен совпадать.
    limit = float(np.float32(threshold))
    for expected, nearest, distance in trials:
        found = nearest
        if distance > limit:
            found = 0

        if expected == 0:
            if found != 0:
                accepted += 1
        elif found == 0:
            rejected += 1
        elif found != expected:
            wrong_id += 1

    return accepted, rejected, wrong_id


def choose_threshold(trials: list) -> float:
    unknown = 0
    for expected, _, _ in trials:
        if expected == 0:
            unknown += 1
    known = len(trials) - unknown
    if known == 0 or unknown == 0:
        raise ValueError("Для подбора нужны и зарегистрированные люди, и незнакомые.")

    best_threshold = 0.0
    best_error = float("inf")
    for i in range(641):
        threshold = i / 10
        accepted, rejected, wrong_id = count_errors(trials, threshold)
        # Сумма двух долей ошибок с общим знаменателем known * unknown.
        # Знаменатель одинаковый для всех порогов, сравниваем только числители.
        error = accepted * known + (rejected + wrong_id) * unknown
        if error < best_error:
            best_error = error
            best_threshold = threshold

    return best_threshold


def recognize_face(database, crops, threshold: float):
    images = [to_rgb_bytes(face) for face in crops]
    # Первый вызов прогревает алгоритм. Повторы нужны только для замера времени.
    result = database.recognize_frames(images, threshold)
    start = time.perf_counter()
    for _ in range(10):
        database.recognize_frames(images, threshold)
    milliseconds = (time.perf_counter() - start) * 1000 / 10

    # При равном расстоянии до двух пользователей Rust не возвращает ID.
    return result.get("id", 0), result["distance"], milliseconds


def capture_face(live):
    live.check.reset()
    camera = open_camera()
    frames = 0
    try:
        start = time.perf_counter()
        while True:
            frame = read_frame(camera)
            frames += 1
            faces = measure(frame, live.model)
            now = time.monotonic()
            checking = live.check.started is not None
            crops = live.verified_crops(frame, faces, now)
            if crops is not None:
                seconds = time.perf_counter() - start
                return crops, frames, seconds
            if checking and live.check.started is None:
                print(live.check.message)
                return None

            image = live.draw_preview(frame, faces, now)
            if not show_frame(image):
                return None
    finally:
        camera.release()
        cv2.destroyAllWindows()


def show_rate(title: str, count: int, total: int):
    if total == 0:
        print(f"{title} — нет попыток")
    else:
        print(f"{title} — {count}/{total} ({count / total:.1%})")


def run(database, live, threshold):
    ids = ["0"]
    for user_id, name, count in database.users():
        ids.append(str(user_id))
        print(f"ID {user_id} — {name}, образцов {count}")
    if threshold is None:
        print("Для подбора нужны попытки от людей из базы и от людей вне базы.")
    print("0 — человек вне базы. Esc отменяет съёмку. Пустая строка завершает замер.")

    trials = []
    times = []
    unknown = 0
    skipped = 0
    frames = 0
    seconds = 0.0
    # На этапе подбора запоминаем ближайший ID при максимальном пороге.
    limit = 64.0 if threshold is None else threshold
    while True:
        text = input("Кто перед камерой? Введи настоящий ID или 0 > ").strip()
        if not text:
            break
        if text not in ids:
            print("Такого ID нет в списке.")
            continue

        capture = capture_face(live)
        if capture is None:
            skipped += 1
            print("Кадр не получен. Попытка пропущена.")
            continue

        crops, count, duration = capture
        frames += count
        seconds += duration
        found, distance, ms = recognize_face(database, crops, limit)
        trials.append((int(text), found, distance))
        times.append(ms)
        if text == "0":
            unknown += 1
        print(f"Попытка {len(trials)} · χ² {distance:.3f} · распознавание {ms:.3f} мс")

    print(f"Завершено {len(trials)}, пропущено или отменено {skipped}")
    if not trials:
        return
    print(f"Камера с проверкой движений — {frames / seconds:.1f} FPS")
    print(f"Распознавание — среднее {mean(times):.3f} мс, медиана {median(times):.3f} мс")

    if threshold is None:
        threshold = choose_threshold(trials)
        print(f"Подобранный порог χ² — {threshold}. Для проверки запусти заново с --threshold {threshold}")
    else:
        print(f"Проверка с фиксированным порогом χ² {threshold}")

    known = len(trials) - unknown
    accepted, rejected, wrong_id = count_errors(trials, threshold)
    correct = len(trials) - accepted - rejected - wrong_id
    show_rate("Верные ответы", correct, len(trials))
    show_rate("Приняли незнакомого (FAR)", accepted, unknown)
    show_rate("Отклонили своего (FRR)", rejected, known)
    show_rate("Перепутали ID", wrong_id, known)
    if known > 0 and rejected + wrong_id == known:
        print("Ни один зарегистрированный участник не распознан верно. Проверь образцы и ID.")


def main():
    parser = argparse.ArgumentParser(description="Подбор и проверка порога распознавания LBPH")
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    parser.add_argument("--threshold", type=float, help="Проверить заданный порог без подбора")
    args = parser.parse_args()
    if args.threshold is not None and not 0 <= args.threshold <= 64:
        parser.error("Порог должен быть от 0 до 64.")
    if not args.database.is_file():
        parser.error(f"Нет базы {args.database}. Сначала зарегистрируйся в interface.py.")
    database = FaceDatabase.load(args.database)
    if not database.users():
        parser.error("База пуста. Сначала зарегистрируйся в interface.py.")

    with create_landmarker() as model:
        run(database, LiveCamera(FaceDetector(), model), args.threshold)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        pass
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        raise SystemExit(str(error))
