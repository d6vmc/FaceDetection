import hashlib
from pathlib import Path
from urllib.request import urlopen


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"
URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


if __name__ == "__main__":
    if MODEL_PATH.exists() and hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == SHA256:
        print("Модель уже установлена.")
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise SystemExit("Контрольная сумма модели не совпадает.")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODEL_PATH.write_bytes(data)
        print("Модель сохранена", MODEL_PATH)
