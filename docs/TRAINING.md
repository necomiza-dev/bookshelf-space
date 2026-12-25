# Датасет и обучение YOLO26n

Все числа ниже взяты из фактического прогона `scripts/train.py` (сводка — `runs/train/bookshelf/metrics_summary.json`, по-эпохные метрики — `runs/train/bookshelf/results.csv`). Каталоги `dataset/`, `runs/` и файлы `weights/*.pt` в git не коммитятся — их можно воспроизвести скриптами.

## Данные

Исходники — 63 изображения с YOLO-разметкой в `dataset_raw/` (структура `images/*.jpg` + `labels/*.txt`; в исходных данных также есть `image/` + `annotations_yolo/`). Классы: `0 = book_spine`, `1 = reference_object`.

```bash
python scripts/prepare_dataset.py --source dataset_raw --out dataset
```

Скрипт проверяет пары изображение/метка, строки разметки (`class_id ∈ {0, 1}`, координаты `0..1`, `w/h > 0`), считает сирот и дубликаты (их нет), делает стратифицированный split 70/20/10 (`seed=42`) и пишет `dataset/data.yaml`:

```yaml
path: ./dataset
train: images/train
val: images/val
test: images/test
nc: 2
names: [book_spine, reference_object]
```

| Сплит | Изображений | `book_spine` | `reference_object` | Всего объектов |
|---|---|---|---|---|
| train | 43 | 427 | 42 | 469 |
| val | 13 | 160 | 12 | 172 |
| test | 7 | 36 | 7 | 43 |
| **Всего** | **63** | **623** | **61** | **684** |

Наборы классов в кадрах: `0` (только корешки) — 2, `0+1` — 57, `1` (только эталон) — 3, фон (пустой `.txt`) — 1. Полный отчёт — `dataset/prepare_report.json`. Превью разметки — `docs/images/labels/` (генерируются `scripts/visualize_labels.py`).

## Обучение

```bash
python scripts/train.py --epochs 80 --batch 8 --workers 2
```

Скрипт берёт базовые веса `yolo26n.pt` (локальный `weights/yolo26n.pt` или автоскачивание Ultralytics), создаёт runtime-YAML с абсолютным `path`, запускает дообучение Ultralytics, копирует `runs/train/bookshelf/weights/best.pt` → `weights/best.pt`, затем считает `model.val()` на `val` и `test` и сохраняет `metrics_summary.json`. Флаг `--eval-only` выполняет только оценку уже обученных весов, `--no-test` пропускает тест.

### Условия прогона

| Параметр | Значение |
|---|---|
| Дата обучения | 2026-12-24T14:07:05+00:00 |
| ОС / Python | Windows 11 (`Windows-11-10.0.26300-SP0`), Python 3.13.7 |
| PyTorch / CUDA | 2.14.1+cu126, CUDA доступна |
| GPU | NVIDIA GeForce GTX 1650, 4.0 ГБ VRAM, `device=0` |
| Длительность | 447.6 с (≈ 7,5 мин на 80 эпох) |
| Базовая модель | `yolo26n.pt` (локальный `weights/yolo26n.pt`) |
| Эпохи / batch / imgsz | 80 / 8 / 640 |
| `lr0` / `patience` / `seed` | 0.01 / 20 / 42 |
| `optimizer` / `amp` / `workers` | `auto` / `true` / 2 |

### Гиперпараметры по умолчанию в `scripts/train.py`

Значения по умолчанию рассчитаны в том числе на 4 ГБ VRAM; для другого железа доступны флаги `--epochs`, `--batch`, `--imgsz`, `--lr0`, `--patience`, `--seed`, `--workers`, `--device`.

## Результаты

### Итоговая оценка (из `metrics_summary.json`)

| Сплит | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| val (13 изображений, 172 объекта) | 0.8574 | 0.8812 | 0.9165 | 0.6388 |
| test (7 изображений, 43 объекта) | 0.9542 | 0.6992 | 0.7936 | 0.5688 |

### Лучшие значения по эпохам (`results.csv`)

| Метрика | Лучшее значение | Эпоха |
|---|---|---|
| `metrics/mAP50(B)` | 0.9244 | 44 |
| `metrics/mAP50-95(B)` | 0.6369 | 70 |

Последняя (80-я) эпоха в `results.csv`: `metrics/precision(B)=0.85423`, `metrics/recall(B)=0.86875`, `metrics/mAP50(B)=0.90379`, `metrics/mAP50-95(B)=0.61599`.

### Артефакты

- `weights/best.pt` — 5 457 221 байт (≈ 5,2 МБ), SHA-256 `53a199b9594f5096298ec2d1996c1a483cda68cb238fbd2a5e17e5b77025b1f1`.
- `runs/train/bookshelf/metrics_summary.json` — среда, гиперпараметры, метрики val/test, длительность.
- `runs/train/bookshelf/results.csv` — метрики по эпохам.
- `runs/train/bookshelf/` — кривые, матрица ошибок и прочие файлы Ultralytics (в git не коммитятся).

> **Оговорка.** Тестовая выборка очень маленькая (7 изображений, 43 объекта), поэтому метрики test чувствительны к составу кадров; разница recall между val и test может объясняться одним-двумя пропущенными объектами. Значения `val` также смещены: в val всего 13 изображений. Для курсовой работы этих метрик достаточно, чтобы показать работоспособность подхода, но для продакшена датасет нужно расширять (разные полки, освещение, камеры, ракурсы).

## Интерпретация для сервиса

- Модель детектирует два класса в пикселях **после EXIF-ориентации** изображения.
- Масштаб `px/см` калибруется по ширине рамки эталона (`reference_object`): `px_per_cm = ширина_рамки_эталона / reference_cm` (по умолчанию 21 см для A4 портретно). Если эталонов несколько, берётся самый уверенный с шириной ≥ 8 px.
- Толщина корешка (`book_spine`) — ширина рамки / `px_per_cm`, до 0,01 см. Толщина не переводится в число страниц: она зависит от типа бумаги.

Ограничения метода и типичные ошибки — в [LIMITATIONS.md](LIMITATIONS.md); формулы и поля API — в [API.md](API.md).
