# FaceDetection

Настольное приложение для регистрации и распознавания лиц с веб-камеры. Rust обрабатывает изображения, строит признаки LBPH и сравнивает их с локальной базой. Python отвечает за окно, камеру, поиск лица и проверку движений.

**[Техническая документация](docs/documentation.md)** · [Результаты измерений](docs/measurements.md) · [Инструкция по калибровке](python/README.md)

## Демонстрация

На видео показан полный процесс распознавания лица, включая проверку моргания, поворота головы и добавление нового образца пользователя.

**[▶ Смотреть демонстрацию (1:08)](video/FaceDetection.mp4?raw=true)** · [Русские субтитры](video/FaceDetection.ru.srt?raw=true)

[![FaceDetection Demo](docs/images/registration.png)](video/FaceDetection.mp4?raw=true)

## Быстрый запуск

Нужны веб-камера, Python и Rust с Cargo. Проект проверен на macOS arm64 с Python 3.14.3 и Rust 1.99.1. Выполни команды из корня проекта.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'maturin>=1.9.4,<2'
maturin develop --release --extras camera
python python/download_model.py
python python/interface.py
```

При первом запуске разреши доступ к камере. Введи имя, нажми «Зарегистрировать» и выполни команды на экране. Затем нажми «Распознать». Чтобы сохранить ещё один образец, выбери свой ID и нажми «Добавить образец».

## Тесты без камеры

```bash
cargo test --locked
.venv/bin/python -m unittest discover -s tests -p 'test_*.py'
```

Приложение хранит имена и признаки лиц в незашифрованном файле `users.lbph`. Файл исключён из Git. Не публикуй его вместе с проектом.
