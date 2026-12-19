import math
import secrets
from statistics import median


OPEN = 0.30
CLOSED = 0.55
CENTER_ANGLE = 9
TURN_ANGLE = 18
TIME_LIMIT = 15.0
CAPTURE_LIMIT = 4.0
MAX_FACE_GAP = 0.5


# Во время подготовки запоминаем, как выглядит каждый открытый глаз.
def eye_state(score, height, baseline):
    if height is None:
        return score <= OPEN, score >= CLOSED, False
    if baseline is None:
        opened = (score <= OPEN and height >= 0.06) or (score <= 0.48 and height >= 0.14)
        return opened, score >= CLOSED, False

    normal_score, normal_height = baseline
    relative_height = height / normal_height
    change = score - normal_score
    opened = score <= max(OPEN, normal_score + 0.10) and relative_height >= 0.75
    closed = score >= CLOSED and change >= 0.18
    if relative_height <= 0.55 or (relative_height <= 0.72 and change >= 0.20):
        closed = True
    # Для очень быстрого моргания требуем подтверждение от обоих измерений.
    confirmed = relative_height <= 0.60 and change >= 0.25
    return opened, closed, confirmed


class LivenessCheck:
    def __init__(self):
        self.reset()

    def reset(self):
        self.stage = "ready"
        self.message = "Смотри прямо, глаза открыты"
        self.last_time = None
        self.last_box = None
        self.started = None
        self.deadline = None
        self.hold_start = None
        self.closed_start = None
        self.closed_frames = 0
        self.confirmed = False
        self.eye_samples = []
        self.left_baseline = None
        self.right_baseline = None
        self.eyes_open = False
        self.blink_ready = False
        self.blinks = 0
        self.turning = False
        self.step = 0

    def start(self, now: float):
        if self.eye_samples:
            left, right, left_height, right_height = zip(*self.eye_samples)
            self.left_baseline = median(left), median(left_height)
            self.right_baseline = median(right), median(right_height)
        self.actions = secrets.choice([("blink", "turn"), ("turn", "blink")])
        self.direction = secrets.choice([-1, 1])
        self.target_blinks = secrets.choice([1, 2])
        self.started = now
        self.deadline = now + TIME_LIMIT
        self.next_step()

    def next_step(self):
        self.hold_start = None
        if self.step == len(self.actions):
            self.stage = "capture"
            self.deadline = self.last_time + CAPTURE_LIMIT
            self.message = "Задания выполнены. Смотри прямо в камеру"
            return

        self.stage = self.actions[self.step]
        self.step += 1
        if self.stage == "blink":
            self.blink_ready = True
            self.message = f"Медленно моргни   0/{self.target_blinks}"
        elif self.direction == 1:
            self.message = "Слегка поверни голову вправо"
        else:
            self.message = "Слегка поверни голову влево"

    def missing_face(self, now: float):
        if self.stage == "return" or (self.stage == "turn" and self.turning):
            # Время считаем от последнего кадра с лицом. Пропуски не продлевают ожидание.
            self.hold_start = None
            if 0 <= now - self.last_time <= MAX_FACE_GAP and now < self.deadline:
                return

            self.reset()
            self.message = "Потерял лицо при повороте. Попробуй повернуть голову чуть меньше."
            return

        self.reset()
        self.message = "Помести лицо в кадр"

    # Условие должно выполняться подряд в течение заданного времени.
    def held(self, condition: bool, now: float, seconds: float) -> bool:
        if not condition:
            self.hold_start = None
            return False
        if self.hold_start is None:
            self.hold_start = now
        return now - self.hold_start >= seconds

    def check_blink(self, closed: bool, confirmed: bool, now: float):
        if not self.blink_ready:
            self.blink_ready = self.eyes_open
            if self.blink_ready:
                self.message = f"Медленно моргни   {self.blinks}/{self.target_blinks}"
            return

        if closed:
            if self.closed_start is None:
                self.closed_start = now
                self.confirmed = confirmed
                self.message = "Теперь открой глаза"
            self.closed_frames += 1
        elif self.eyes_open and self.closed_start is not None:
            duration = now - self.closed_start
            normal = self.closed_frames >= 2 and 0.025 <= duration <= 0.9
            quick = self.closed_frames == 1 and self.confirmed and 0.015 <= duration <= 0.25
            if normal or quick:
                self.blinks += 1
            self.message = f"Медленно моргни   {self.blinks}/{self.target_blinks}"
            if self.blinks == self.target_blinks:
                self.next_step()
            self.closed_start = None
            self.closed_frames = 0

    def moved_abruptly(self, box) -> bool:
        x, y, w, h = box
        old_x, old_y, old_w, old_h = self.last_box
        dx = (x + w / 2) - (old_x + old_w / 2)
        dy = (y + h / 2) - (old_y + old_h / 2)
        if abs(dx) > old_w * 0.4 or abs(dy) > old_h * 0.4:
            return True
        return w > 1.5 * old_w or old_w > 1.5 * w

    # True разрешает завершить текущую съёмку только один раз.
    def update(
        self, box, left: float, right: float, yaw: float, now: float, crop_ready: bool = True,
        eye_heights=None
    ) -> bool:
        if not (0 <= left <= 1 and 0 <= right <= 1 and math.isfinite(yaw)):
            self.reset()
            self.message = "Не удалось определить положение глаз и головы."
            return False

        if self.last_time is not None:
            gap = now - self.last_time
            if gap < 0 or gap > MAX_FACE_GAP or self.moved_abruptly(box):
                self.reset()
                self.message = "Потерял лицо. Попробуй двигаться плавнее."
                return False
        self.last_box = box
        self.last_time = now

        if self.stage == "done":
            if now - self.finished >= 3.0:
                self.reset()
            return False

        if self.deadline is not None and now >= self.deadline:
            message = "Время на задания вышло. Попробуй ещё раз."
            if self.stage == "capture":
                message = "Не удалось выделить лицо. Добавь света и убери блики на очках."
            self.reset()
            self.message = message
            return False

        straight = abs(yaw) <= CENTER_ANGLE
        left_height, right_height = eye_heights or (None, None)
        left_open, left_closed, left_confirmed = eye_state(left, left_height, self.left_baseline)
        right_open, right_closed, right_confirmed = eye_state(right, right_height, self.right_baseline)
        self.eyes_open = left_open and right_open

        if self.stage == "ready":
            self.message = "Смотри прямо, глаза открыты"
            if not straight or not self.eyes_open:
                self.eye_samples.clear()
            elif eye_heights is not None:
                self.eye_samples.append((left, right, left_height, right_height))
            if self.held(straight and self.eyes_open, now, 0.4):
                self.start(now)
        elif self.stage == "blink":
            if straight:
                self.check_blink(left_closed and right_closed, left_confirmed and right_confirmed, now)
            else:
                self.message = "Посмотри прямо перед морганием"
                self.closed_start = None
                self.closed_frames = 0
                self.blink_ready = False
        elif self.stage == "turn":
            self.turning = yaw * self.direction > CENTER_ANGLE
            if self.held(yaw * self.direction >= TURN_ANGLE, now, 0.15):
                self.stage = "return"
                self.message = "Снова смотри прямо"
                self.hold_start = None
        elif self.stage == "return":
            if self.held(straight and self.eyes_open, now, 0.2):
                self.next_step()
        elif self.stage == "capture":
            if self.held(straight and self.eyes_open, now, 0.2):
                if not crop_ready:
                    self.message = "Ищу лицо. Смотри прямо, держи глаза открытыми"
                    return False
                self.stage = "done"
                self.finished = now
                self.message = "Проверка пройдена"
                return True
        return False
