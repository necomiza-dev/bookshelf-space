# Архитектура

## Общая схема

```mermaid
flowchart LR
    subgraph Browser["Браузер (ванильные HTML/CSS/JS)"]
        UI["index.html<br/>4 блока: Фото полки, Граница полки,<br/>Результаты, Новая книга"]
        Theme["Тема: localStorage<br/>bookshelf.theme + prefers-color-scheme"]
        Canvas["Canvas 2D: линии полок,<br/>рамки детекций, полоса допуска"]
        JS["app.js: pointer-события,<br/>валидация, fetch, рендер"]
        UI --- Theme
        UI --- Canvas
        Canvas --- JS
    end

    subgraph Server["FastAPI (app/main.py)"]
        API["POST /predict_shelf<br/>POST /predict_book<br/>GET /health<br/>GET / (статика)"]
        Schemas["schemas.py<br/>Pydantic-валидация,<br/>parse_lines_json"]
        Analyzer["model.py: ShelfAnalyzer<br/>декодирование, YOLO, калибровка"]
        Measure["measurement.py<br/>чистая геометрия и формулы"]
    end

    subgraph Weights["Веса"]
        W1["MODEL_PATH → weights/best.pt →<br/>weights/yolo26n.pt"]
        W2["WEIGHTS_URL (скачивание)<br/>или автоскачивание yolo26n.pt"]
    end

    subgraph Data["Данные и обучение (офлайн)"]
        Raw["dataset_raw/ (исходники)<br/>image/ + annotations_yolo/"]
        Prep["scripts/prepare_dataset.py"]
        DS["dataset/ (генерируется,<br/>в git не попадает)"]
        Train["scripts/train.py"]
        Runs["runs/train/bookshelf/<br/>results.csv, metrics_summary.json"]
    end

    JS -->|"multipart/form-data"| API
    API --> Schemas
    API --> Analyzer
    Analyzer --> Measure
    Analyzer --> W1
    Analyzer --> W2
    Raw --> Prep --> DS --> Train --> Runs
    Train -->|"best.pt"| W1
```

## Компоненты

### Backend (`app/`)

| Файл | Ответственность |
|---|---|
| `main.py` | Создание FastAPI-приложения, CORS, единые обработчики ошибок (`ShelfServiceError`, `RequestValidationError`), лимит размера файла, эндпоинты, раздача `app/static/`, фоновый прогрев модели в `lifespan` |
| `model.py` | `ShelfAnalyzer`: ленивая потокобезопасная загрузка весов, проверка классов `book_spine`/`reference_object`, декодирование изображения с EXIF-ориентацией, инференс YOLO26n, калибровка масштаба, сценарии `analyze_shelf` и `analyze_book`, доменные ошибки |
| `measurement.py` | Чистые функции без torch/OpenCV: `px_per_cm_from_reference`, `pick_reference`, `tolerance_px`, `line_angle_deg`, `line_y_at_x`, `select_books_for_shelf`, `measure_shelf`, `decide_fit`, `fmt_cm`, `round1`/`round2`/`round3`, `detection_to_dict` |
| `schemas.py` | Pydantic-модели запросов/ответов, `parse_lines_json` с понятными сообщениями об ошибках, примеры для Swagger |
| `config.py` | `Settings.from_env()`: чтение переменных окружения и `.env`, пути, лимиты, пороги |
| `static/` | `index.html`, `styles.css`, `app.js` — интерфейс без сборщика и фреймворков |

Поток обработки `POST /predict_shelf`:

1. `read_upload` читает файл с лимитом `MAX_UPLOAD_MB` → `413 file_too_large` / `422 empty_file`.
2. `parse_lines_json` разбирает поле `lines` → `422 invalid_lines`.
3. `check_optional_params` проверяет диапазоны `reference_cm` (`0.5…500`), `manual_px_per_cm` (`0.1…10000`), `new_book_thickness_cm` (`0.01…100`).
4. В отдельном потоке (`run_in_threadpool`): `decode_image` (Pillow + EXIF) → `_detect` (YOLO26n под `threading.Lock`) → `_calibrate` (эталон YOLO или ручной масштаб) → `measure_shelf` по каждой линии → `advice` и вердикт `new_book`.
5. Ответ валидируется моделью `ShelfResponse` и сериализуется.

`Lock` вокруг загрузки/инференса нужен, потому что модель одна на процесс, а FastAPI выполняет обработчики в пуле потоков. Тяжёлый импорт `torch`/`ultralytics` происходит только при первой загрузке модели, поэтому `/health` и статика отвечают сразу.

### Ключевые решения

- **Приоритет эталона.** Если YOLO нашёл эталон, масштаб считается только по нему; `manual_px_per_cm` игнорируется с пояснением в `advice`. Ручной масштаб — fallback при `reference_not_found`.
- **Несколько эталонов.** Берётся самый уверенный среди рамок шириной ≥ 8 px (при равенстве — большей площади); в `advice` добавляется рекомендация оставить один эталон.
- **EXIF-ориентация.** И браузер, и сервер видят изображение после `ImageOps.exif_transpose`, поэтому нормированные координаты линии, нарисованной на Canvas, совпадают с пикселями, в которых работает модель.
- **Единицы и округление.** Все размеры — в сантиметрах (см). `px_per_cm = ширина рамки эталона (px) / известная длина (см)`; `width_cm`, `thickness_cm`, `occupied_cm`, `free_cm` округляются до **0,01 см** (`round2`), пиксели и градусы — до 0,1 (`round1`), `px_per_cm` и уверенности — до 0,001 (`round3`). «Занято» — сумма показанных толщин; «свободно» = `max(0, ширина − занято)` по округлённым значениям. Так «Ширина − Занято = Свободно» и сумма чипов сходятся в интерфейсе. Для сообщений используется `fmt_cm` (без лишних нулей: `20`, `2.5`, `2.45`).
- **Единый формат ошибок.** `{"detail": {"code", "message"}}` для всех ошибок, включая ошибки валидации FastAPI.
- **Веса.** В git не коммитятся. Порядок поиска: `MODEL_PATH` → `weights/best.pt` → `weights/yolo26n.pt` → скачивание по `WEIGHTS_URL` → автозагрузка Ultralytics `yolo26n.pt`. Базовая COCO-модель не содержит нужных классов, поэтому сервис честно отвечает `503 model_not_ready` с инструкцией, а не выдаёт случайные рамки.

### Frontend (`app/static/`)

- Три файла без сборки: разметка, стили, скрипт. Все цвета — CSS-переменные в `:root,[data-theme="dark"]` и `[data-theme="light"]`; Canvas читает цвета через `getComputedStyle`.
- Тема хранится в `localStorage` под ключом `bookshelf.theme`; при первом заходе учитывается `prefers-color-scheme`, при смене системной темы (пока пользователь не выбрал вручную) интерфейс следует за ней. Ранний inline-скрипт в `<head>` выставляет `data-theme` до первой отрисовки, чтобы не было вспышки.
- Canvas: `ResizeObserver` + `devicePixelRatio`, режим `fit-contain`; два тапа/клика ставят точки A и B; drag тоже поддерживается (порог 12 px, 900 мс). Координаты CSS px → px исходного изображения → нормированные `0..1` (с округлением до 4 знаков). Несколько линий, активная линия, сброс последней/активной, «Добавить ещё полку».
- Канвас новой книги: второй неинтерактивный Canvas (`#bookCanvas`, `fit-contain`, DPR, `ResizeObserver`) в блоке «Новая книга». После ответа `/predict_book` на фото рисуются рамки из `reference.bbox` и `book.bbox` (пиксели EXIF-ориентированного изображения → CSS-координаты вписанного фото): эталон — пунктир Fawn Gold с подписью «эталон · уверенность», выбранный корешок — сплошная линия Teal с подписью «корешок · толщина, см» (при ручной правке — «корешок · толщина, см · вручную»). Превью повторяет пропорции снимка (`fit-content` + `max-height`), перекрашивается при смене темы (цвета читаются из CSS-переменных через `getComputedStyle`) и скрывается при ошибке или новом расчёте; на время запроса поверх него показывается оверлей «Поворачиваем…» / «Измеряем…».
- Поворот фото новой книги (клиентский, API не меняется): кнопки «Влево на 90°» / «Вправо на 90°» накапливают угол `bookRotation` (0/90/180/270° по часовой стрелке), перерисовывают исходник в offscreen Canvas (`drawRotatedToCanvas`), кодируют в JPEG (`toBlob`/`canvasToBlob`, при размере > 20 МБ — повторное сжатие 0.82) и отправляют новый `File` в `/predict_book`; при 0° уходит исходный файл без пересжатия. `bookRotateSeq` отбрасывает устаревшие асинхронные повороты, `bookImg`/`bookFile` указывают на один и тот же повёрнутый растр, поэтому превью, разметка и расчёт согласованы. Исходный файл и URL хранятся отдельно (`bookOriginalFile`/`bookOriginalUrl`), повёрнутый URL освобождается при замене.
- Ручная правка толщины (клиентская, поверх авто-оценки ИИ): `bookManualThickness` (`null` — авто) хранит значение 0,01…100 см; `effectiveBookThickness()` подставляет его в вердикт (`computeVerdict`), баннер (`renderFitBanner`), карточку «Толщина новой книги», подсказки и подпись на Canvas. Форма `#bookEditForm` (`#bookThicknessInput`, «Применить» / «Отмена», закрытие по Esc и «Отмена») валидирует ввод (запятая или точка, `aria-invalid`, подсказка об ошибке), «Вернуть авто» и загрузка нового фото сбрасывают ручное значение, поворот — сохраняет. При ручной толщине показываются бейдж «вручную», пояснение «Авто-оценка ИИ: X см. В расчёте и вердикте используется ручное значение Y см.», суффикс «(толщина вручную)» в вердиктах и заменённый совет API о толщине; в строке масштаба выводится «Толщина вручную: Y см.». Для вердикта «Не поместится» дополнительно считается `shortage = round2(thickness − free)` и выводится «Не хватает X см — освободите место или выберите другую полку.».
- Запросы: `AbortController` + счётчик поколений защищают от гонок при быстром изменении линий/масштаба; смена калибровки перезапускает расчёт с debounce 200 мс.
- Состояния блока результатов: `idle`, `loading`, `error` (с кнопкой «Попробовать снова»), `ready`; вкладки полок с клавиатурной навигацией, chips корешков, предупреждения, советы.
- Адаптив: ≥ 1024 px — две колонки (правая закреплена при высоте > 860 px), 600–1023 px — одна колонка, < 600 px — телефон. Кнопки ≥ 44×44 px, шрифты на `clamp()`, горизонтальных скроллов нет на 360 px. Canvas использует pointer-события и `touch-action: none`.

### Данные и обучение (`scripts/`)

| Скрипт | Назначение |
|---|---|
| `prepare_dataset.py` | Автопоиск пар изображение/метка (плоская и pre-split структуры), проверка сирот и строк разметки, стратифицированный split 70/20/10 (seed 42) по набору классов, копирование в `dataset/`, `data.yaml`, `prepare_report.json`. `--dry-run`, `--seed`, `--ratios`, `--move-unpaired` |
| `train.py` | Дообучение `yolo26n.pt` (локальный или автоскачивание в `weights/yolo26n.pt`), runtime-YAML с абсолютным `path`, оценка `val` и `test`, копирование `best.pt` → `weights/best.pt`, `metrics_summary.json` |
| `visualize_labels.py` | Детерминированные превью разметки в `docs/images/labels/` + `manifest.json` |

Подробности — в [TRAINING.md](TRAINING.md).

## Структура репозитория

```
.
├── app/
│   ├── __init__.py          # версия сервиса
│   ├── config.py            # настройки из окружения/.env
│   ├── main.py              # FastAPI: эндпоинты, ошибки, статика
│   ├── measurement.py       # формулы и геометрия (чистые функции)
│   ├── model.py             # YOLO26n, калибровка, сценарии
│   ├── schemas.py           # Pydantic-схемы и parse_lines_json
│   └── static/
│       ├── index.html
│       ├── styles.css
│       └── app.js
├── scripts/
│   ├── prepare_dataset.py
│   ├── train.py
│   └── visualize_labels.py
├── tests/
│   └── test_measurement.py
├── docs/
│   ├── API.md · ARCHITECTURE.md · TRAINING.md · DEPLOY.md · LIMITATIONS.md
│   └── images/              # скриншоты UI и превью разметки
├── dataset_raw/             # исходные пары (в git не коммитятся)
├── dataset/                 # сгенерированный датасет (в git не коммитится)
├── weights/                 # .gitkeep; *.pt в git не коммитятся
├── runs/                    # логи обучения (в git не коммитятся)
├── requirements.txt
├── Procfile · render.yaml · runtime.txt
├── .env.example · .gitignore
├── CHANGELOG.md
└── README.md
```

## Тестирование

`tests/test_measurement.py` (стандартный `unittest`, без torch/GPU) — 42 теста: покрывает калибровку `px_per_cm`, геометрию линии, отбор книг, округления до 0,01 см и `fmt_cm`, вердикт, приоритет эталона и ручного масштаба, декодирование изображений и разбор `lines`:

```bash
python -m unittest discover tests -v
```
