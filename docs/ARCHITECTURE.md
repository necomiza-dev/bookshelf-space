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
| `measurement.py` | Чистые функции без torch/OpenCV: `px_per_cm_from_reference`, `pick_reference`, `tolerance_px`, `line_angle_deg`, `line_y_at_x`, `select_books_for_shelf`, `measure_shelf` (в т. ч. ручная длина полки и `width_source`), `decide_fit`, `fmt_cm`, `round1`/`round2`/`round3`, `detection_to_dict` |
| `schemas.py` | Pydantic-модели запросов/ответов, `parse_lines_json` и `parse_manual_widths_json` с понятными сообщениями об ошибках, примеры для Swagger |
| `config.py` | `Settings.from_env()`: чтение переменных окружения и `.env`, пути, лимиты, пороги |
| `static/` | `index.html`, `styles.css`, `app.js` — интерфейс без сборщика и фреймворков |

Поток обработки `POST /predict_shelf`:

1. `read_upload` читает файл с лимитом `MAX_UPLOAD_MB` → `413 file_too_large` / `422 empty_file`.
2. `parse_lines_json` разбирает поле `lines` → `422 invalid_lines`.
3. `parse_manual_widths_json` разбирает `manual_shelf_widths_cm` (JSON-массив длин по числу линий, `null` — авто, каждая длина `0.5…1000` см) → `422 invalid_shelf_width`.
4. `check_optional_params` проверяет диапазоны `reference_cm` (`0.5…500`), `manual_px_per_cm` (`0.1…10000`), `new_book_thickness_cm` (`0.01…100`).
5. В отдельном потоке (`run_in_threadpool`): `decode_image` (Pillow + EXIF) → `_detect` (YOLO26n под `threading.Lock`) → `_calibrate` (эталон YOLO или ручной масштаб) → `measure_shelf(..., manual_width_cm=...)` по каждой линии → `advice` и вердикт `new_book`.
6. Ответ валидируется моделью `ShelfResponse` и сериализуется.

`POST /predict_book`: `_detect` возвращает все корешки `book_spine`; `measure_book_spines` нумерует их слева направо (`index` с 1), считает толщину каждого, `analyze_book` выбирает основной `book` по `(площадь, уверенность)`; в ответе `book_count`, `books[]` и `book`.

`Lock` вокруг загрузки/инференса нужен, потому что модель одна на процесс, а FastAPI выполняет обработчики в пуле потоков. Тяжёлый импорт `torch`/`ultralytics` происходит только при первой загрузке модели, поэтому `/health` и статика отвечают сразу.

### Ключевые решения

- **Приоритет эталона.** Если YOLO нашёл эталон, масштаб считается только по нему; `manual_px_per_cm` игнорируется с пояснением в `advice`. Ручной масштаб — fallback при `reference_not_found`; в веб-интерфейсе поле ручного масштаба убрано, параметр доступен только в API.
- **Только лист A4 в интерфейсе.** UI предлагает только ориентацию A4: `reference_cm` = 21 (портрет) или 29.7 (альбом); пресетов линейки и произвольного размера нет. API для совместимости принимает `reference_cm` `0.5…500`.
- **Решение о полке зависит только от `book_spine`.** `_detect` возвращает для полки только корешки; `reference_object` (лист A4) в `books[]` и `occupied_cm` не попадает. `free_cm = max(0, width_cm − occupied_cm)`, `overfilled = occupied_cm > width_cm`.
- **Ручная длина полки.** `measure_shelf(..., manual_width_cm=None)` подставляет ручную длину вместо `width_px / px_per_cm`, не меняя `width_px` и `occupied_cm`; в ответе `width_source: "auto" | "manual"`. В API ручные длины передаются массивом по числу линий (`null` — авто).
- **Мультикниги.** `/predict_book` возвращает все корешки (`books[]`, `index` с 1 слева направо, `bbox`, `bbox_norm`, `confidence`, `width_px`, `thickness_cm`), `book_count` и `book` — крупнейший по `(площадь, уверенность)` для совместимости; `thickness_cm` в корне равен толщине основного корешка.
- **Несколько эталонов.** Берётся самый уверенный среди рамок шириной ≥ 8 px (при равенстве — большей площади); в `advice` добавляется рекомендация оставить один эталон.
- **EXIF-ориентация.** И браузер, и сервер видят изображение после `ImageOps.exif_transpose`, поэтому нормированные координаты линии, нарисованной на Canvas, совпадают с пикселями, в которых работает модель.
- **Единицы и округление.** Все размеры — в сантиметрах (см). `px_per_cm = ширина рамки эталона (px) / известная длина (см)`; `width_cm`, `thickness_cm`, `occupied_cm`, `free_cm` округляются до **0,01 см** (`round2`), пиксели и градусы — до 0,1 (`round1`), `px_per_cm` и уверенности — до 0,001 (`round3`). «Занято» — сумма показанных толщин; «свободно» = `max(0, ширина − занято)` по округлённым значениям. Так «Ширина − Занято = Свободно» и сумма чипов сходятся в интерфейсе. Для сообщений используется `fmt_cm` (без лишних нулей: `20`, `2.5`, `2.45`).
- **Единый формат ошибок.** `{"detail": {"code", "message"}}` для всех ошибок, включая ошибки валидации FastAPI.
- **Веса.** В git не коммитятся. Порядок поиска: `MODEL_PATH` → `weights/best.pt` → `weights/yolo26n.pt` → скачивание по `WEIGHTS_URL` → автозагрузка Ultralytics `yolo26n.pt`. Базовая COCO-модель не содержит нужных классов, поэтому сервис честно отвечает `503 model_not_ready` с инструкцией, а не выдаёт случайные рамки.

### Frontend (`app/static/`)

- Три файла без сборки: разметка, стили, скрипт. Все цвета — CSS-переменные в `:root,[data-theme="dark"]` и `[data-theme="light"]`; Canvas читает цвета через `getComputedStyle`.
- Тема хранится в `localStorage` под ключом `bookshelf.theme`; при первом заходе учитывается `prefers-color-scheme`, при смене системной темы (пока пользователь не выбрал вручную) интерфейс следует за ней. Ранний inline-скрипт в `<head>` выставляет `data-theme` до первой отрисовки, чтобы не было вспышки.
- Canvas: `ResizeObserver` + `devicePixelRatio`, режим `fit-contain`; два тапа/клика ставят точки A и B; drag тоже поддерживается (порог 12 px, 900 мс). Координаты CSS px → px исходного изображения → нормированные `0..1` (с округлением до 4 знаков). Несколько линий, активная линия, сброс последней/активной, «Добавить ещё полку».
- **Редизайн и сворачиваемые блоки.** Четыре карточки (`Фото полки`, `Граница полки`, `Результаты`, `Новая книга`) с `.card-head` / `.card-toggle` / `.card-body`; состояние свёрнутости — `localStorage` (`bookshelf.cards`), в заголовке краткий итог (`updateCardSummaries`: размеры фото, «Линий: N», «Свободно X см», «Кн. N · X см»). На ≥1024 px `.book-layout` — одна колонка и превью новой книги на всю ширину карточки; на ≥1280 px `.stat-grid` — четыре колонки с выровненными подписями/значениями; на ≥1024 px две основные колонки; на 600–1023 px одна; на <600 px телефонная раскладка.
- **Ручная длина полки (клиент).** `manualWidths[]` (по индексам линий), `manualWidthsForLines()` и `currentKey()` (ручные длины входят в ключ запроса); UI «Длина полки вручную» (`#shelfWidthBox`) с «Применить» / «Вернуть авто», ошибкой `widthError`, флагом `width_source === "manual"` и подсказкой с авто-значением. Ручная длина действует только на выбранную полку и уходит в `manual_shelf_widths_cm`.
- **Яркие рамки корешков и полное окно фото.** В обе темы добавлена CSS-переменная `--frame-book` (тёмная тема `#8EF2E8`, светлая `#0E9F94`), Canvas читает её через `canvasTokens()`. Рамки корешков на фото полки и новой книги рисуются этим цветом: на полке выбранная/при активной книге — ярче, остальные — `alpha 0.7–0.9`; на канвасе новой книги выбранная — 2.6 px, остальные — 2 px при `alpha 0.9`. На ПК (≥1024 px) `.book-layout` — одна колонка, `.canvas-stage--book` занимает всю ширину карточки (`max-width: 100%`, `max-height: none`), результаты — под фото.
- **Удалён ручной масштаб из UI.** Поля `#manualScale` и логики `state.manualScale`/`onManualScaleChanged` больше нет; в калибровке осталась только ориентация A4 («Книжная (портрет) — 21 см» / «Альбомная (ландшафт) — 29,7 см»), подписи `calibSummary`/`bookRefNote`/`describeReference` не упоминают ручной масштаб. API-параметр `manual_px_per_cm` и его валидация сохранены для совместимости.
- **Ручное добавление книги, которую не нашёл ИИ.** В блоке «Новая книга» под списком книг — кнопка `#btnAddBook` «Добавить и посчитать книгу» (`aria-pressed` → «Отменить добавление»). Состояние: `bookExtras[]` (`{ index, thickness_cm: null, confidence: null, extra: true }`), `bookAddMode`; `bookList()` объединяет корешки ИИ и ручные (сортировка по `index`), `nextBookIndex()` даёт следующий номер, `reconcileBookExtras()` разводит индексы после нового ответа сервера. Нажатие создаёт запись, выбирает её и включает `bookPointMode`; два касания на фото через `handleBookPointTap()` сохраняют толщину и точки как override (`points`), после чего `bookAddMode` сбрасывается и показывается toast «Книга N добавлена: толщина по двум точкам X см.». Отмена (повторное нажатие, Esc, выбор другой книги, `renderBook`/`requestBook`) удаляет незавершённую запись (`removePendingExtra()`), а уже измеренные ручные книги сохраняются при повороте фото. Для `extra`-книг `autoBookThickness()` возвращает `null`, «Вернуть авто» скрыта, в списке без замера — «Отметьте две точки на фото», в вердикте/сводках `null` отображается как «—» без `NaN%`.
- **Мультикниги, удаление и ручные overrides (клиент).** Состояние `bookSelected` (`null` → основной `book`), `bookOverrides = { [index]: { thickness, points } }`, `bookExtras[]`, `bookDeleted[]`, `bookAddMode`; хелперы `bookList/serverBooks/bookByIndex/selectedBook/bookOverride/setBookOverride/autoBookThickness/effectiveBookThickness/bookThicknessIsManual/selectedBookPoints/computeVerdict/bookTotals/computeAllVerdict/deleteBook/nextBookIndex/reconcileBookExtras/removePendingExtra`. Список «Книги на фото» («Книга N», толщина, вердикт и кнопка удаления `[data-delete-book]` у каждой строки; у выбранной книги — `#btnDeleteBook` «Удалить книгу»). `deleteBook(index)` закрывает режимы выбора точек/формы, для найденной ИИ книги добавляет индекс в `bookDeleted`, для ручной — убирает из `bookExtras`, удаляет override, выбирает соседнюю книгу и перерисовывает всё; `bookList()` исключает `bookDeleted` и сортирует результат, поэтому удалённые книги пропадают с Canvas, из подписей и расчётов. `nextBookIndex()` учитывает и удалённые индексы, чтобы новая ручная книга не заняла их номер; `requestBook()` и загрузка нового фото очищают `bookDeleted` (индексы привязаны к ответу модели). При нескольких оставшихся книгах `renderBookTotal()` заполняет блок «Все книги вместе» (`#bookTotal`: сумма эффективных толщин, вердикт по свободному месту, нехватка в см), а `renderFitBanner()` в «Результатах» показывает общий вердикт `computeAllVerdict` вместо личного; для одной книги — личный вердикт. Ручная толщина задаётся числом `0,01…100` см (`#bookEditForm`, «Применить» / «Отмена», Esc) **или двумя точками на фото** (`bookPointMode/bookPointA/bookPress`: «Отметить 2 точки на фото», «Начать заново», «Отменить отметку на фото»; расстояние в px переводится в см через масштаб эталона с точностью до 0,01 см; ошибки при слишком близких/далёких точках; успех — toast «Толщина по двум точкам: X см.»). Поворот фото переносит точки (`rotateNormalizedPoint`: 90° cw `(1−y, x)`, 180° `(1−x, 1−y)`, 270° `(y, 1−x)`), загрузка нового фото сбрасывает `bookOverrides`, `bookExtras` и `bookDeleted`.
- **Канвас новой книги**: второй Canvas (`#bookCanvas`, `fit-contain`, DPR, `ResizeObserver`) в блоке «Новая книга». После ответа `/predict_book` рисуются рамки из `reference.bbox` и `book.bbox`/`books[].bbox` (пиксели EXIF-ориентированного изображения → CSS-координаты вписанного фото): эталон — пунктир Fawn Gold с подписью «эталон · уверенность»; выбранный корешок — яркая сплошная рамка `--frame-book` 2.6 px (или отрезок A–B с маркерами после замера двумя точками) и подпись «Книга N · X см» для нескольких книг или «корешок · X см» для одиночной (при ручной правке добавляется «· вручную»); невыбранные корешки — рамки `--frame-book` 2 px при `alpha 0.9` и подписи «№N · X см» с проверкой пересечений (`drawTag(..., avoid)`: при коллизии короткая «№N», иначе подпись пропускается). В список попадают и добавленные вручную книги (`bookList()`). Превью повторяет пропорции снимка: ширина задаётся контейнером и CSS-переменной `--book-ratio` (`naturalWidth / naturalHeight`, выставляется `setBookStageRatio`), а не `fit-content` — иначе intrinsic-размер canvas зависит от backing store (`canvas.width`), который меняет `resizeBookCanvas`, и после поворота/ресайза превью могло «схлопнуться». На ПК (≥1024 px) превью занимает всю ширину блока. Перекрашивается при смене темы (цвета из CSS-переменных через `getComputedStyle`), остаётся видимым во время повторного расчёта и скрывается при ошибке; на время запроса поверх показывается оверлей «Поворачиваем…» / «Измеряем…».
- **Поворот фото новой книги** (клиентский, API не меняется): кнопки «Влево на 90°» / «Вправо на 90°» накапливают угол `bookRotation` (0/90/180/270° по часовой стрелке), перерисовывают исходник в offscreen Canvas (`drawRotatedToCanvas`), кодируют в JPEG (`toBlob`/`canvasToBlob`, при размере > 20 МБ — повторное сжатие 0.82) и отправляют новый `File` в `/predict_book`; при 0° уходит исходный файл без пересжатия. `bookRotateSeq` отбрасывает устаревшие асинхронные повороты, `bookImg`/`bookFile` указывают на один и тот же повёрнутый растр, поэтому превью, разметка и расчёт согласованы. Исходный файл и URL хранятся отдельно (`bookOriginalFile`/`bookOriginalUrl`), повёрнутый URL освобождается при замене.
- **Ручная правка толщины (итог)**: ручное значение (число или две точки) подставляется в вердикт выбранной книги (`computeVerdict`), баннер, карточку «Толщина новой книги», подсказки и подпись на Canvas; авто-оценка ИИ остаётся в пояснении. «Вернуть авто» и загрузка нового фото сбрасывают правку, поворот — сохраняет. Для не помещающейся книги считается `shortage = round2(thickness − free)` и выводится «Не хватает X см — освободите место или выберите другую полку.».
- **Свёрнутые блоки и пересчёт Canvas.** При разворачивании карточки вызывается пересчёт канвасов (`ResizeObserver` + явный вызов), при смене вкладки/выбора книги перерисовываются подписи и подсветка. Подсказка `#lineHint` (`.canvas-hint`) резервирует две строки (`min-height: 2.9em`), чтобы её появление/смена текста не сдвигала канвас между касаниями A и B.
- Запросы: `AbortController` + счётчик поколений защищают от гонок при быстром изменении линий/масштаба; смена калибровки перезапускает расчёт с debounce 200 мс.
- Состояния блока результатов: `idle`, `loading`, `error` (с кнопкой «Попробовать снова»), `ready`; вкладки полок с клавиатурной навигацией, chips корешков, предупреждения, советы; `.stat-value.is-empty .unit` скрывает «см» при пустом значении.
- Адаптив: ≥ 1024 px — две колонки (правая закреплена при высоте > 860 px), 600–1023 px — одна колонка, < 600 px — телефон. Кнопки ≥ 44×44 px, шрифты на `clamp()`, горизонтальных скроллов нет на 360 px. Canvas использует pointer-события и `touch-action: none` (у превью книги — `pan-y`, в режиме выбора точек — `none`).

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

`tests/test_measurement.py` (стандартный `unittest`, без torch/GPU) — 53 теста: покрывает калибровку `px_per_cm`, геометрию линии, отбор книг, округления до 0,01 см и `fmt_cm`, вердикт, приоритет эталона и ручного масштаба, ручную длину полки (`width_source`, `overfilled`, `free_cm`) и разбор `manual_shelf_widths_cm`, что лист A4 не входит в «занято», нумерацию и толщину каждого корешка (`measure_book_spines`, мультикниги в `analyze_book`), декодирование изображений и разбор `lines`:

```bash
python -m unittest discover tests -v
```
