# Деплой на Render

Сервис — обычное Python-веб-приложение (FastAPI + Uvicorn), поэтому его можно бесплатно разместить на [Render](https://render.com) (план Free). Ниже — пошаговая инструкция.

## Что понадобится

1. Аккаунт GitHub и репозиторий с кодом проекта (см. раздел «Git» в README).
2. Аккаунт Render (вход через GitHub).
3. Обученные веса `weights/best.pt` — **в git они не коммитятся** (`.gitignore`), поэтому для Render их нужно опубликовать отдельно, например как ассет GitHub Release `v1.0.0`.

## Шаг 1. Опубликовать веса `best.pt`

После обучения (`python scripts/train.py`) файл лежит в `weights/best.pt` (≈ 5–6 МБ для YOLO26n).

Вариант А — через сайт GitHub:

1. Откройте репозиторий → **Releases** → **Create a new release** (или **Draft a new release**).
2. Tag: `v1.0.0`, заголовок: `v1.0.0 — первая версия`, описание — кратко о сервисе.
3. Прикрепите файл `best.pt` (переименуйте в `best.pt`, если нужно) в раздел **Attach binaries**.
4. Нажмите **Publish release**.
5. Скопируйте ссылку на ассет вида
   `https://github.com/<user>/<repo>/releases/download/v1.0.0/best.pt`

Вариант Б — через GitHub CLI:

```bash
gh release create v1.0.0 weights/best.pt --title "v1.0.0 — первая версия" --notes "YOLO26n book_spine / reference_object"
```

> Ссылка должна быть публичной (репозиторий публичный или ассет доступен без авторизации), иначе Render не сможет скачать веса. Для приватного репозитория положите `best.pt` в любое доступное по прямой ссылке место (например, Hugging Face) или используйте Docker-образ.

## Шаг 2. Деплой: вариант А — Blueprint (`render.yaml`)

В репозитории уже есть `render.yaml` (Blueprint) и `Procfile`:

```yaml
services:
  - type: web
    name: bookshelf-space
    runtime: python
    plan: free
    region: frankfurt
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn app.main:app --host 0.0.0.0 --port $PORT
    healthCheckPath: /health
    autoDeploy: true
    envVars:
      - key: PYTHON_VERSION
        value: "3.11.9"
      - key: MODEL_PATH
        value: weights/best.pt
      - key: WEIGHTS_URL
        sync: false
      - key: YOLO_DEVICE
        value: cpu
      ...
```

1. Запушьте проект в GitHub (ветка `main`).
2. В Render: **New +** → **Blueprint** → выберите репозиторий.
3. Render прочитает `render.yaml`. Для переменной `WEIGHTS_URL` (у неё `sync: false`) введите ссылку на ассет `best.pt` из шага 1.
4. **Apply** — Render создаст сервис `bookshelf-space` и запустит сборку.

## Шаг 2. Деплой: вариант Б — вручную (Web Service)

Если не хочется использовать Blueprint:

1. **New +** → **Web Service** → подключите репозиторий.
2. Настройки:
   - **Runtime**: Python 3
   - **Region**: Frankfurt (или ближайший к вам)
   - **Branch**: `main`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Instance Type**: Free
   - **Health Check Path**: `/health`
3. **Environment Variables** (Advanced):

| Переменная | Значение | Зачем |
|---|---|---|
| `PYTHON_VERSION` | `3.11.9` | Совпадает с `runtime.txt`; проверенные версии зависимостей |
| `MODEL_PATH` | `weights/best.pt` | Куда сервис скачает веса по `WEIGHTS_URL` |
| `WEIGHTS_URL` | `https://github.com/<user>/<repo>/releases/download/v1.0.0/best.pt` | Прямая ссылка на обученные веса |
| `YOLO_DEVICE` | `cpu` | На Free-плане нет GPU |
| `YOLO_CONF` | `0.25` | Порог уверенности детекций (можно не задавать) |
| `YOLO_IOU` | `0.45` | Порог NMS (можно не задавать) |
| `YOLO_IMGSZ` | `640` | Размер входа модели (можно не задавать) |
| `MAX_UPLOAD_MB` | `20` | Лимит размера фото (можно не задавать) |
| `CORS_ORIGINS` | `*` | Или список origin через запятую |
| `LOG_LEVEL` | `INFO` | Уровень логирования |

4. **Create Web Service**.

## Что происходит при сборке и старте

1. **Build**: `pip install -r requirements.txt`. В `requirements.txt` подключён индекс CPU-колёс PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`), поэтому на Linux-сборщике Render ставятся лёгкие CPU-сборки `torch==2.14.1+cpu` и `torchvision==0.29.1+cpu` (метка `+cpu` считается более новой, чем `2.14.1` с PyPI), а не тяжёлые CUDA-колёса. Первая сборка занимает несколько минут, повторные — быстрее за счёт кэша.
2. **Старт**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`. При старте поднимается фоновый поток прогрева: сервис ищет веса (`MODEL_PATH` → `weights/best.pt` → `weights/yolo26n.pt` → `WEIGHTS_URL` → автоскачивание `yolo26n.pt`). На Render файлов `weights/*.pt` в репозитории нет, поэтому первый запуск скачает `best.pt` по `WEIGHTS_URL` в `weights/best.pt`. Файловая система на Free-плане эфемерная: после перезапуска/засыпания веса скачаются заново.
3. **Health check**: Render проверяет `GET /health` → `{"status":"ok"}`. Эндпоинт не ждёт загрузки модели, поэтому сервис становится `Live` быстро; первый запрос к `/predict_*` дождётся загрузки весов и прогрева.

## Особенности бесплатного плана Render

- **Засыпание.** Free-инстанс засыпает после ~15 минут бездействия. Первый запрос после паузы может ждать **30–60 секунд**, пока Render поднимет сервис (затем ещё загрузка весов). Это нормально; в интерфейсе на это время показывается состояние загрузки, а при таймауте — понятная ошибка с кнопкой «Попробовать снова».
- **CPU медленнее.** На Free-плане 0,1 CPU (иногда 0,5 на коротких всплесках) и 512 МБ RAM. Инференс YOLO26n при `imgsz=640` может занимать несколько секунд; большие фото (12 МП) обрабатываются дольше. Не отключайте `imgsz=640` без необходимости и не повышайте `MAX_UPLOAD_MB` без причины.
- **Память.** CPU-сборка PyTorch и YOLO26n помещаются в 512 МБ, но запас небольшой. Если сервис падает с OOM, уменьшите `YOLO_IMGSZ` до `512` (немного снизит точность на мелких корешках) и убедитесь, что `batch` инференса равен 1 (он всегда 1).
- **Эфемерный диск.** Загруженные пользователем файлы не сохраняются, веса скачиваются заново после каждого холодного старта.

## Проверка после деплоя

1. Откройте `https://<ваш-сервис>.onrender.com/health` — должно быть `{"status":"ok"}`.
2. Откройте корень `https://<ваш-сервис>.onrender.com/` — загрузится интерфейс.
3. Загрузите фото полки из `dataset_raw/images/`, проведите линию по нижней кромке корешков, нажмите «Рассчитать». На уже прогретом сервисе ответ должен прийти за несколько секунд; в ответе `reference.source` = `"yolo"`.
4. Откройте `/docs` — Swagger UI со схемами `/predict_shelf` и `/predict_book`.
5. В логах Render (**Logs**) проверьте строку вида `Модель загружена: weights/best.pt (источник: WEIGHTS_URL), классы: book_spine=0, reference_object=1`. Если там `model_not_ready`, значит `WEIGHTS_URL` не задан/недоступен или скачался не тот файл.

## Частые проблемы

| Симптом | Причина и решение |
|---|---|
| `503 model_not_ready`: «…не обучена под задачу: нужны классы book_spine и reference_object…» | Скачалась базовая COCO-модель `yolo26n.pt`. Задайте `WEIGHTS_URL` на `best.pt` или положите файл в `weights/best.pt` |
| `503 model_not_ready`: «Не удалось скачать веса по WEIGHTS_URL…» | Ссылка приватная/битая. Проверьте, что ассет Release доступен без авторизации |
| Долго не отвечает первый запрос | Free-план «проснулся»: 30–60 с на старт + загрузка весов. Подождите или повторите запрос |
| Сборка падает на установке torch / не хватает места | Убедитесь, что используется `requirements.txt` с `--extra-index-url …/whl/cpu`; на Free-плане не пытайтесь ставить CUDA-колёса |
| Сервис перезапускается с ошибкой памяти | Уменьшите `YOLO_IMGSZ=512`, убедитесь, что `MAX_UPLOAD_MB` не завышен |
| `413 file_too_large` на телефоне | Фото больше 20 МБ. Уменьшите `MAX_UPLOAD_MB` нельзя (нужно наоборот увеличить) или сожмите фото; на телефоне снимите в меньшем разрешении |

## Альтернативы Render

- **Локальный запуск / свой сервер**: `uvicorn app.main:app --host 0.0.0.0 --port 8000` (см. README). Для GPU-инференса уберите `YOLO_DEVICE=cpu`.
- **Hugging Face Spaces (Docker/Gradio)**: сервис можно запустить как обычный Docker-контейнер с `uvicorn` и `PORT`.
- **Docker-образ** (пример):

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV YOLO_DEVICE=cpu MODEL_PATH=weights/best.pt
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Веса `best.pt` в образ не входят — передайте `WEIGHTS_URL` или смонтируйте `weights/best.pt`.

## Замечание про OpenCV

Ultralytics тянет `opencv-python` (с GUI-зависимостями), а в `requirements.txt` зафиксирован `opencv-python-headless` для серверов без графических библиотек. Пакеты используют одно пространство имён `cv2`, поэтому одновременно в окружении они не нужны и могут конфликтовать при переустановке. На Linux-сборке Render `opencv-python`, установленный как зависимость Ultralytics, и `opencv-python-headless` из `requirements.txt` сосуществуют; если `pip` начнёт ругаться на конфликт файлов, удалите `opencv-python-headless` из `requirements.txt` (для Render это безопасно) или добавьте `opencv-python==5.1.0.95` вместо headless.
