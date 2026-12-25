#!/usr/bin/env python3
"""Обучение YOLO26n на подготовленном датасете «корешки книг + эталон».

Что делает скрипт
-----------------
1. Проверяет `dataset/data.yaml` (его создаёт scripts/prepare_dataset.py).
2. Готовит runtime-копию data.yaml с АБСОЛЮТНЫМ `path`: Ultralytics разрешает
   относительный `path` от своего datasets_dir, а не от текущего каталога,
   поэтому исходный data.yaml не трогаем, а пишем `runs/train/_runtime/data.yaml`.
3. Берёт базовые веса `yolo26n.pt`: `weights/yolo26n.pt` (если уже скачаны) или
   передаёт Ultralytics путь `weights/yolo26n.pt` — тогда ультралитикс сама
   скачает официальные веса в weights/. Обучение стартует с COCO-весов и меняет
   голову на 2 класса (или 1, если так получилось в data.yaml).
4. Запускает обучение (по умолчанию: epochs=80, imgsz=640, batch=8, lr0=0.01,
   patience=20, project=runs/train, name=bookshelf). Параметры соответствуют ТЗ:
   epochs 50–100, batch 8–16 (8 — чтобы поместилось в 4 ГБ VRAM GTX 1650).
5. Копирует `runs/train/bookshelf/weights/best.pt` → `weights/best.pt`
   (веса в git не коммитятся — см. .gitignore).
6. Загружает `weights/best.pt` и честно считает mAP50 (и mAP50-95, precision,
   recall) на val и test. Если test-сплита нет — test-метрики будут null.
   Per-epoch метрики Ultralytics пишет в `runs/train/bookshelf/results.csv`.
7. Пишет сводку `runs/train/bookshelf/metrics_summary.json` (только реальные
   числа; при ошибке оценки поля остаются null).

Примеры
-------
    python scripts/train.py
    python scripts/train.py --epochs 60 --batch 8
    python scripts/train.py --eval-only            # только замерить готовые веса

Зависимости: ultralytics, torch, torchvision, PyYAML (ставятся из requirements.txt).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml  # PyYAML входит в зависимости Ultralytics

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "dataset" / "data.yaml"
DEFAULT_PROJECT = ROOT / "runs" / "train"
DEFAULT_NAME = "bookshelf"
EXPECTED_CLASSES = {0: "book_spine", 1: "reference_object"}


# --------------------------------------------------------------------------- #
# Консоль
# --------------------------------------------------------------------------- #


def setup_console() -> None:
    """UTF-8 для stdout/stderr, чтобы русский текст не падал на cp1251 в Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def section(title: str) -> None:
    print(f"\n{title}")
    print("-" * max(40, len(title)))


# --------------------------------------------------------------------------- #
# Данные и runtime-yaml
# --------------------------------------------------------------------------- #


def _split_dir(dataset_dir: Path, kind: str, split: str) -> Path:
    return dataset_dir / kind / split


def _has_files(directory: Path, suffixes: tuple[str, ...]) -> bool:
    if not directory.is_dir():
        return False
    return any(p.is_file() and p.suffix.lower() in suffixes for p in directory.iterdir())


def load_dataset_yaml(data_yaml: Path) -> dict[str, Any]:
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Не найден {data_yaml}. Сначала подготовьте датасет: python scripts/prepare_dataset.py"
        )
    raw = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{data_yaml}: ожидался YAML-словарь")
    return raw


def resolve_dataset_dir(data_yaml: Path, raw: dict[str, Any]) -> Path:
    path_value = raw.get("path")
    if path_value:
        candidate = Path(str(path_value))
        if not candidate.is_absolute():
            # data.yaml лежит в dataset/, а path: ./dataset задан от корня проекта.
            candidate = (ROOT / candidate).resolve()
    else:
        candidate = data_yaml.parent.resolve()
    if not candidate.is_dir():
        raise FileNotFoundError(
            f"Каталог датасета из data.yaml не найден: {candidate}. "
            "Запустите python scripts/prepare_dataset.py"
        )
    return candidate


def check_splits(dataset_dir: Path, raw: dict[str, Any]) -> dict[str, bool]:
    """Проверить наличие изображений/меток в сплитах. Возвращает доступность test."""
    image_ext = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    problems: list[str] = []
    for split in ("train", "val"):
        images = _split_dir(dataset_dir, "images", split)
        labels = _split_dir(dataset_dir, "labels", split)
        if not _has_files(images, image_ext):
            problems.append(f"нет изображений в {images}")
        if not _has_files(labels, (".txt",)):
            problems.append(f"нет меток в {labels}")
    if problems:
        raise FileNotFoundError(
            "Датасет неполный: " + "; ".join(problems) + ". Запустите python scripts/prepare_dataset.py"
        )
    has_test = _has_files(_split_dir(dataset_dir, "images", "test"), image_ext) and _has_files(
        _split_dir(dataset_dir, "labels", "test"), (".txt",)
    )
    if not has_test:
        print("  ! test-сплит пуст или отсутствует — mAP50 на test будет null.")
    return {"test": has_test}


def make_runtime_yaml(raw: dict[str, Any], dataset_dir: Path, runtime_dir: Path, has_test: bool) -> Path:
    """Записать копию data.yaml с абсолютным path (исходный data.yaml не меняется)."""
    runtime_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "path": str(dataset_dir.resolve()),
        "train": str(raw.get("train", "images/train")),
        "val": str(raw.get("val", "images/val")),
    }
    if has_test:
        config["test"] = str(raw.get("test", "images/test"))
    for key in ("nc", "names"):
        if key in raw:
            config[key] = raw[key]
    if "nc" not in config and "names" in config:
        config["nc"] = len(config["names"])
    target = runtime_dir / "data.yaml"
    target.write_text(
        "# Временный YAML для Ultralytics: path абсолютный (сгенерировано scripts/train.py).\n"
        + yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return target


def describe_classes(raw: dict[str, Any]) -> tuple[int, list[str]]:
    names_raw = raw.get("names")
    if isinstance(names_raw, dict):
        names = [str(names_raw[k]) for k in sorted(names_raw, key=lambda x: int(x))]
    elif isinstance(names_raw, (list, tuple)):
        names = [str(v) for v in names_raw]
    else:
        names = []
    nc = int(raw.get("nc", len(names)) or len(names))
    if names and len(names) == 1:
        print(
            f"  ! В data.yaml один класс: {names}. Сервису нужны оба класса "
            f"({EXPECTED_CLASSES[0]}=book_spine, {EXPECTED_CLASSES[1]}=reference_object)."
        )
    return nc, names


# --------------------------------------------------------------------------- #
# Устройство и базовые веса
# --------------------------------------------------------------------------- #


def pick_device(requested: str | None) -> tuple[str, dict[str, Any]]:
    """Выбрать устройство: '0' для CUDA, 'cpu' для процессора."""
    info: dict[str, Any] = {"torch": None, "cuda_available": False, "gpu": None, "vram_gb": None}
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        print(f"  ! PyTorch не импортирован ({exc}) — будет использован CPU.")
        return "cpu", info

    info["torch"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    if info["cuda_available"]:
        try:
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        except Exception:
            pass
        if requested is None:
            return "0", info
    if requested:
        return requested, info
    return "cpu", info


def resolve_base_weights(explicit: str | None) -> tuple[str, str]:
    """Найти стартовые веса yolo26n.pt. Возвращает (путь для YOLO, описание источника)."""
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Базовые веса не найдены: {path}")
        return str(path), f"локальный файл {path}"

    candidates = [ROOT / "weights" / "yolo26n.pt", ROOT / "yolo26n.pt"]
    for path in candidates:
        if path.is_file():
            return str(path), f"локальный файл {path.relative_to(ROOT)}"

    # Ultralytics скачает официальные yolo26n.pt в weights/yolo26n.pt при загрузке.
    target = ROOT / "weights" / "yolo26n.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    return str(target), "автоскачивание Ultralytics (официальные веса yolo26n.pt)"


# --------------------------------------------------------------------------- #
# Метрики
# --------------------------------------------------------------------------- #


def _metric_dict(metrics: Any) -> dict[str, float | None]:
    """Достать mAP50 / mAP50-95 / precision / recall из объекта метрик Ultralytics."""
    result: dict[str, float | None] = {"precision": None, "recall": None, "map50": None, "map50_95": None}
    box = getattr(metrics, "box", None)
    if box is None:
        return result
    for name, attr in (
        ("precision", "mp"),
        ("recall", "mr"),
        ("map50", "map50"),
        ("map50_95", "map"),
    ):
        value = getattr(box, attr, None)
        if value is not None:
            try:
                result[name] = round(float(value), 4)
            except (TypeError, ValueError):
                result[name] = None
    return result


def evaluate(model_path: Path, runtime_yaml: Path, split: str, device: str, imgsz: int, batch: int, project: Path) -> dict[str, Any]:
    """Прогнать model.val() на указанном сплите выбранными весами."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(runtime_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        plots=False,
        verbose=False,
        project=str(project),
        name=f"eval_{split}",
        exist_ok=True,
    )
    summary = _metric_dict(metrics)
    summary["split"] = split
    return summary


def read_results_csv(path: Path) -> dict[str, Any]:
    """Краткая сводка по results.csv (без pandas): число эпох и лучшие значения."""
    if not path.is_file():
        return {"exists": False, "path": str(path), "epochs_logged": 0}
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    cleaned = [{str(k).strip(): (v or "").strip() for k, v in row.items() if k is not None} for row in rows]
    info: dict[str, Any] = {"exists": True, "path": str(path), "epochs_logged": len(cleaned)}
    if cleaned:
        last = cleaned[-1]
        info["last_row"] = {k: last[k] for k in list(last)[:12]}
        for key in ("metrics/mAP50(B)", "metrics/mAP50-95(B)"):
            values: list[tuple[float, float]] = []
            for row in cleaned:
                try:
                    values.append((float(row.get("epoch", "0")), float(row.get(key, "nan"))))
                except (TypeError, ValueError):
                    continue
            values = [v for v in values if v[1] == v[1]]  # отбрасываем NaN
            if values:
                best_epoch, best_value = max(values, key=lambda pair: pair[1])
                info[f"best_{key}"] = round(best_value, 4)
                info[f"best_{key}_epoch"] = int(best_epoch) if best_epoch.is_integer() else best_epoch
    return info


def copy_best_weights(run_dir: Path, weights_dir: Path) -> Path:
    source = run_dir / "weights" / "best.pt"
    if not source.is_file():
        raise FileNotFoundError(
            f"После обучения не найден {source}. Проверьте лог обучения выше."
        )
    weights_dir.mkdir(parents=True, exist_ok=True)
    target = weights_dir / "best.pt"
    shutil.copy2(source, target)
    return target


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Обучение YOLO26n (Ultralytics) на датасете «корешки книг + эталон».",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Путь к dataset/data.yaml")
    parser.add_argument("--epochs", type=int, default=80, help="Число эпох (по ТЗ 50–100)")
    parser.add_argument("--batch", type=int, default=8, help="Размер батча (по ТЗ 8–16; 8 — для 4 ГБ VRAM)")
    parser.add_argument("--imgsz", type=int, default=640, help="Размер входного изображения")
    parser.add_argument("--lr0", type=float, default=0.01, help="Начальный learning rate")
    parser.add_argument("--patience", type=int, default=20, help="Ранняя остановка после N эпох без улучшения")
    parser.add_argument("--workers", type=int, default=2, help="Процессов загрузки данных (0 — в главном процессе)")
    parser.add_argument("--seed", type=int, default=42, help="Seed воспроизводимости")
    parser.add_argument("--device", default=None, help="Устройство Ultralytics: 0, cpu и т.п. (по умолчанию авто)")
    parser.add_argument("--project", default=str(DEFAULT_PROJECT), help="Каталог прогонов Ultralytics")
    parser.add_argument("--name", default=DEFAULT_NAME, help="Имя прогона (runs/train/<name>)")
    parser.add_argument("--base-weights", default=None, help="Свои стартовые веса (по умолчанию yolo26n.pt)")
    parser.add_argument("--weights-dir", default=str(ROOT / "weights"), help="Куда скопировать best.pt")
    parser.add_argument("--eval-only", action="store_true", help="Не обучать, только оценить готовые веса на val/test")
    parser.add_argument("--no-test", action="store_true", help="Не оценивать test-сплит")
    return parser


def main(argv: list[str] | None = None) -> int:
    setup_console()
    args = build_parser().parse_args(argv)

    started = time.time()
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data_yaml = Path(args.data)
    if not data_yaml.is_absolute():
        data_yaml = (ROOT / data_yaml).resolve()
    project = Path(args.project)
    if not project.is_absolute():
        project = (ROOT / project).resolve()
    run_dir = project / args.name
    weights_dir = Path(args.weights_dir)
    if not weights_dir.is_absolute():
        weights_dir = (ROOT / weights_dir).resolve()
    runtime_dir = project / "_runtime"

    print("=" * 72)
    print("Обучение YOLO26n: book_spine (0), reference_object (1)")
    print("=" * 72)

    try:
        raw = load_dataset_yaml(data_yaml)
        dataset_dir = resolve_dataset_dir(data_yaml, raw)
        availability = check_splits(dataset_dir, raw)
    except (FileNotFoundError, ValueError, yaml.YAMLError) as exc:
        print(f"\nОшибка: {exc}", file=sys.stderr)
        return 2

    nc, names = describe_classes(raw)
    runtime_yaml = make_runtime_yaml(raw, dataset_dir, runtime_dir, availability["test"])
    device, device_info = pick_device(args.device)

    summary: dict[str, Any] = {
        "status": "running",
        "trained_at": trained_at,
        "generated_by": "scripts/train.py",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **device_info,
            "device_used": device,
        },
        "dataset": {
            "data_yaml": str(data_yaml),
            "dataset_dir": str(dataset_dir),
            "runtime_yaml": str(runtime_yaml),
            "nc": nc,
            "names": names,
            "test_available": availability["test"],
        },
        "hyperparameters": {
            "model": "yolo26n.pt",
            "epochs": args.epochs,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "lr0": args.lr0,
            "patience": args.patience,
            "seed": args.seed,
            "optimizer": "auto",
            "amp": True,
            "workers": args.workers,
        },
        "run_dir": str(run_dir),
        "results_csv": str(run_dir / "results.csv"),
        "best_weights_source": str(run_dir / "weights" / "best.pt"),
        "weights_copy": str(weights_dir / "best.pt"),
        "val": None,
        "test": None,
        "error": None,
    }

    if args.epochs < 50 or args.epochs > 100:
        print(f"  ! epochs={args.epochs} вне рекомендованного ТЗ диапазона 50–100.")
    if args.batch < 8 or args.batch > 16:
        print(f"  ! batch={args.batch} вне рекомендованного ТЗ диапазона 8–16.")

    print(f"\nДатасет:      {dataset_dir}  (nc={nc}, names={names})")
    print(f"Runtime YAML: {runtime_yaml}")
    print(f"Прогон:       {run_dir}")
    print(
        f"Устройство:   {device}"
        + (f" ({device_info['gpu']}, {device_info['vram_gb']} ГБ VRAM)" if device_info.get("gpu") else " (CPU)")
    )
    print(f"Torch:        {device_info.get('torch')}  CUDA: {device_info.get('cuda_available')}")

    # ------------------------------------------------------------------ #
    # 1. Обучение
    # ------------------------------------------------------------------ #
    if args.eval_only:
        print("\n[--eval-only] Обучение пропускается, оцениваем готовые веса.")
        if not (run_dir / "weights" / "best.pt").is_file() and not (weights_dir / "best.pt").is_file():
            print(
                "Ошибка: нет готовых весов (runs/train/bookshelf/weights/best.pt или weights/best.pt).",
                file=sys.stderr,
            )
            return 2
    else:
        section("ОБУЧЕНИЕ")
        try:
            from ultralytics import YOLO

            base_path, base_source = resolve_base_weights(args.base_weights)
            print(f"Базовые веса: {base_path}  ({base_source})")
            summary["hyperparameters"]["base_weights"] = base_path
            summary["hyperparameters"]["base_weights_source"] = base_source

            model = YOLO(base_path)
            model.train(
                data=str(runtime_yaml),
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                lr0=args.lr0,
                patience=args.patience,
                seed=args.seed,
                deterministic=True,
                project=str(project),
                name=args.name,
                exist_ok=True,
                device=device,
                workers=args.workers,
                optimizer="auto",
                amp=True,
                plots=False,
                verbose=True,
                pretrained=True,
                cache=False,
                val=True,
                save=True,
            )
        except KeyboardInterrupt:
            print("\nОбучение прервано пользователем.", file=sys.stderr)
            summary["status"] = "interrupted"
            summary["error"] = "KeyboardInterrupt"
            _write_summary(run_dir, summary)
            return 130
        except Exception as exc:  # noqa: BLE001 - хотим честно записать причину в сводку
            print(f"\nОшибка обучения: {type(exc).__name__}: {exc}", file=sys.stderr)
            summary["status"] = "failed"
            summary["error"] = f"{type(exc).__name__}: {exc}"
            _write_summary(run_dir, summary)
            return 1

        try:
            target = copy_best_weights(run_dir, weights_dir)
            print(f"\nЛучшие веса скопированы: {target}  ({target.stat().st_size / 1024 / 1024:.1f} МБ)")
        except FileNotFoundError as exc:
            print(f"\nОшибка: {exc}", file=sys.stderr)
            summary["status"] = "failed"
            summary["error"] = str(exc)
            _write_summary(run_dir, summary)
            return 1

    # ------------------------------------------------------------------ #
    # 2. Оценка на val и test
    # ------------------------------------------------------------------ #
    best_for_eval = run_dir / "weights" / "best.pt"
    if not best_for_eval.is_file():
        best_for_eval = weights_dir / "best.pt"
    eval_problems: list[str] = []

    section("ОЦЕНКА КАЧЕСТВА (mAP50)")
    print(f"Веса для оценки: {best_for_eval}")
    try:
        val = evaluate(best_for_eval, runtime_yaml, "val", device, args.imgsz, args.batch, project)
        summary["val"] = val
        print(
            f"  val : mAP50={_fmt_metric(val['map50'])}  mAP50-95={_fmt_metric(val['map50_95'])}  "
            f"precision={_fmt_metric(val['precision'])}  recall={_fmt_metric(val['recall'])}"
        )
    except Exception as exc:  # noqa: BLE001
        eval_problems.append(f"val: {type(exc).__name__}: {exc}")
        print(f"  ! Не удалось оценить val: {exc}")

    if availability["test"] and not args.no_test:
        try:
            test = evaluate(best_for_eval, runtime_yaml, "test", device, args.imgsz, args.batch, project)
            summary["test"] = test
            print(
                f"  test: mAP50={_fmt_metric(test['map50'])}  mAP50-95={_fmt_metric(test['map50_95'])}  "
                f"precision={_fmt_metric(test['precision'])}  recall={_fmt_metric(test['recall'])}"
            )
        except Exception as exc:  # noqa: BLE001
            eval_problems.append(f"test: {type(exc).__name__}: {exc}")
            print(f"  ! Не удалось оценить test: {exc}")
    else:
        print("  test: пропущен (нет test-сплита или указан --no-test) — в сводке null")

    # ------------------------------------------------------------------ #
    # 3. Сводка
    # ------------------------------------------------------------------ #
    summary["results_csv_info"] = read_results_csv(run_dir / "results.csv")
    summary["duration_sec"] = round(time.time() - started, 1)
    summary["status"] = "ok" if not eval_problems else "partial"
    if eval_problems:
        summary["error"] = "; ".join(eval_problems)
    summary_path = _write_summary(run_dir, summary)

    section("ИТОГ")
    print(f"Статус:            {summary['status']}")
    print(f"Per-epoch метрики: {run_dir / 'results.csv'}")
    print(f"Сводка:            {summary_path}")
    print(f"Веса для сервиса:  {weights_dir / 'best.pt'}  (в git не коммитятся)")
    print(f"Время:             {summary['duration_sec']} с")
    if summary["val"]:
        print(f"mAP50 val:         {_fmt_metric(summary['val']['map50'])}")
    if summary["test"]:
        print(f"mAP50 test:        {_fmt_metric(summary['test']['map50'])}")
    print("\nДальше: запустите сервис  uvicorn app.main:app --host 0.0.0.0 --port 8000")
    print("Для Render: загрузите weights/best.pt в релиз/хранилище и задайте WEIGHTS_URL.")
    return 0 if summary["status"] == "ok" else 1


def _fmt_metric(value: float | None) -> str:
    return "null" if value is None else f"{value:.4f}"


def _write_summary(run_dir: Path, summary: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / "metrics_summary.json"
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    raise SystemExit(main())
