# Rust RPA Pipeline (Linux)

Автономный RPA-конвейер на языке Rust для Linux, объединяющий:
1. Мониторинг ресурсов системы (`sysinfo`, `nix`).
2. Парсинг веб-страниц в фоновом режиме (`headless_chrome`).
3. Извлечение структурированных данных (JSON) с помощью локальной языковой модели Qwen2.5-3B GGUF на чистом Rust (`candle-core`, `candle-transformers`) без установки `libtorch`.
4. Сохранение отчетов в CSV (`csv`, `serde`).
5. Отправку системных уведомлений на рабочий стол Linux (`notify-rust`).

## Системные требования (Ubuntu / Debian)

Перед сборкой установите базовые зависимости и браузер Chromium/Chrome:

```bash
sudo apt update
sudo apt install -y build-essential pkg-config libssl-dev chromium-browser
```

## Сборка и запуск

Для быстрой работы нейросети на CPU обязательно используйте флаг `--release`:

```bash
cargo run --release
```

При первом запуске модель `qwen2.5-3b-instruct-q4_k_m.gguf` (~2 ГБ) будет автоматически загружена в локальный кэш `~/.cache/huggingface/hub`.
