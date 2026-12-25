#!/usr/bin/env python3
"""Подготовка YOLO-датасета для задачи «корешки книг + эталон».

Что делает скрипт
-----------------
1. Находит изображения и .txt-разметку. Поддерживает два формата исходников:
     * плоский:   <source>/images/*.jpg|jpeg|png + <source>/labels/*.txt
                  (либо каталоги, заданные через --images-dir / --labels-dir);
     * уже разделённый: <source>/images/{train,val,test} + labels/{train,val,test}.
2. Проверяет пары «изображение — метка». Для сирот (изображение без .txt или
   .txt без изображения) выводит список проблем и пропускает их. С флагом
   --move-unpaired переносит сирот в <source>/unpaired/ (без удаления!).
   Служебный classes.txt / classes.names считается списком классов, а не сиротой.
3. Валидирует строки разметки: 5 значений, class_id ∈ {0, 1}, координаты в [0,1],
   width/height > 0. Невалидные строки логируются и в датасет не попадают
   (исходные файлы не изменяются). Рамка, слегка выходящая за кадр, — предупреждение.
4. Определяет фактически встретившиеся классы и формирует data.yaml:
     0 = book_spine, 1 = reference_object (nc: 2).
   Если в разметке только один класс — предупреждает и пишет data.yaml с одним классом.
5. В плоском режиме делит данные на train/val/test со стратификацией по набору
   присутствующих классов (кадры без объектов — отдельная группа «background») и
   воспроизводимым перемешиванием (--seed, по умолчанию 42).
   В уже разделённом режиме split НЕ пересоздаётся: данные проверяются и копируются.
6. Копирует (не перемещает) файлы в:
     dataset/images/{train,val,test}, dataset/labels/{train,val,test}, dataset/data.yaml
7. Печатает статистику и сохраняет её в dataset/prepare_report.json.

Флаги: --dry-run (ничего не писать), --seed, --ratios, --move-unpaired,
       --source, --out, --images-dir, --labels-dir.

Зависимости: только стандартная библиотека Python 3.10+.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# --------------------------------------------------------------------------- #
# Константы предметной области
# --------------------------------------------------------------------------- #

CLASS_NAMES: dict[int, str] = {0: "book_spine", 1: "reference_object"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")
METADATA_LABEL_FILES = {"classes.txt", "classes.names"}  # не метки, а список классов


# --------------------------------------------------------------------------- #
# Разбор меток
# --------------------------------------------------------------------------- #


@dataclass
class LabelObject:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_line(self) -> str:
        return f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"


@dataclass
class ParsedLabel:
    objects: list[LabelObject] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)      # строки отброшены
    warnings: list[str] = field(default_factory=list)    # строки приняты, но есть замечания
    raw_non_empty_lines: int = 0

    @property
    def is_empty_file(self) -> bool:
        """Пустой .txt — это валидный фон (изображение без объектов)."""
        return self.raw_non_empty_lines == 0


def parse_label_text(text: str, label_name: str) -> ParsedLabel:
    """Проверить содержимое YOLO-метки.

    Формат строки: ``class_id x_center y_center width height`` (координаты 0..1).
    """
    parsed = ParsedLabel()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parsed.raw_non_empty_lines += 1
        where = f"{label_name}:{lineno}"
        parts = line.split()
        if len(parts) != 5:
            parsed.errors.append(
                f"{where}: ожидается 5 значений (class x y w h), получено {len(parts)} — строка пропущена"
            )
            continue
        try:
            class_id = int(parts[0])
        except ValueError:
            parsed.errors.append(f"{where}: class_id «{parts[0]}» не целое число — строка пропущена")
            continue
        if class_id not in CLASS_NAMES:
            parsed.errors.append(
                f"{where}: недопустимый class_id={class_id} (ожидается 0=book_spine или 1=reference_object) — строка пропущена"
            )
            continue
        try:
            x, y, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            parsed.errors.append(f"{where}: координаты должны быть числами — строка пропущена")
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            parsed.errors.append(f"{where}: координаты содержат NaN/inf — строка пропущена")
            continue
        out_of_range = [name for name, v in (("x", x), ("y", y), ("w", w), ("h", h)) if not (0.0 <= v <= 1.0)]
        if out_of_range:
            parsed.errors.append(
                f"{where}: значения вне [0,1] ({', '.join(out_of_range)}) — строка пропущена"
            )
            continue
        if w <= 0.0 or h <= 0.0:
            parsed.errors.append(f"{where}: width/height должны быть > 0 (w={w}, h={h}) — строка пропущена")
            continue

        x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        tolerance = 1e-3
        if x1 < -tolerance or y1 < -tolerance or x2 > 1 + tolerance or y2 > 1 + tolerance:
            parsed.warnings.append(
                f"{where}: рамка выходит за границы кадра "
                f"(x1={x1:.4f}, y1={y1:.4f}, x2={x2:.4f}, y2={y2:.4f}) — строка оставлена без изменений"
            )
        parsed.objects.append(LabelObject(class_id, x, y, w, h))
    return parsed


# --------------------------------------------------------------------------- #
# Структуры данных
# --------------------------------------------------------------------------- #


@dataclass
class Sample:
    """Пара «изображение + очищенные объекты разметки»."""

    stem: str
    image_path: Path
    label_path: Path
    objects: list[LabelObject]
    split: str | None = None

    @property
    def signatures(self) -> tuple[int, ...]:
        return tuple(sorted({o.class_id for o in self.objects}))

    @property
    def signature_key(self) -> str:
        sig = self.signatures
        return "+".join(str(c) for c in sig) if sig else "background"


@dataclass
class Problems:
    unpaired_images: list[Path] = field(default_factory=list)
    unpaired_labels: list[Path] = field(default_factory=list)
    duplicate_stems: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    invalid_labels: list[str] = field(default_factory=list)   # файл целиком отброшен
    invalid_lines: list[str] = field(default_factory=list)    # отдельные строки отброшены
    label_warnings: list[str] = field(default_factory=list)   # некритичные замечания


@dataclass
class SplitPlan:
    items: list[Sample]
    problems: Problems
    mode: str                       # "flat" | "presplit"
    ratios: tuple[float, float, float] | None
    metadata_files: list[str] = field(default_factory=list)


def _russian_stdout() -> None:
    """Чтобы русский текст не ломался в консоли Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def _pairs(items: Iterable[Path]) -> list[Path]:
    return sorted(items, key=lambda p: (p.stem.lower(), p.name))


# --------------------------------------------------------------------------- #
# Сканирование плоского каталога
# --------------------------------------------------------------------------- #


def scan_flat(images_dir: Path, labels_dir: Path) -> tuple[list[Sample], Problems, list[str]]:
    """Сопоставить изображения и метки в плоских каталогах, провалидировать."""
    problems = Problems()
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Каталог изображений не найден: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Каталог меток не найден: {labels_dir}")

    images = _pairs(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    label_files = _pairs(p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")

    metadata: list[str] = []
    labels: list[Path] = []
    for path in label_files:
        if path.name.lower() in METADATA_LABEL_FILES:
            metadata.append(path.name)
        else:
            labels.append(path)

    # Дубликаты stem среди изображений (например, photo.jpg и photo.png).
    image_by_stem: dict[str, list[Path]] = defaultdict(list)
    for image in images:
        image_by_stem[image.stem].append(image)
    for stem, group in sorted(image_by_stem.items()):
        if len(group) > 1:
            problems.duplicate_stems.append(f"{stem}: {', '.join(p.name for p in group)}")

    label_by_stem = {p.stem: p for p in labels}

    samples: list[Sample] = []
    for image in images:
        stem = image.stem
        group = image_by_stem[stem]
        if len(group) > 1:
            continue  # неоднозначная пара — пропускаем все файлы с этим stem
        label = label_by_stem.get(stem)
        if label is None:
            problems.unpaired_images.append(image)
            continue
        sample = _build_sample(image, label, problems)
        if sample is not None:
            samples.append(sample)

    image_stems = set(image_by_stem)
    for label in labels:
        if label.stem not in image_stems:
            problems.unpaired_labels.append(label)

    return samples, problems, sorted(metadata)


def _build_sample(image: Path, label: Path, problems: Problems) -> Sample | None:
    """Прочитать метку, провалидировать и вернуть Sample (или None, если файл битый)."""
    try:
        text = label.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        problems.unreadable.append(f"{label.name}: не удалось прочитать метку ({exc})")
        return None
    if not image.is_file() or image.stat().st_size == 0:
        problems.unreadable.append(f"{image.name}: пустой или недоступный файл изображения")
        return None

    parsed = parse_label_text(text, label.name)
    problems.invalid_lines.extend(parsed.errors)
    problems.label_warnings.extend(parsed.warnings)

    if parsed.is_empty_file:
        # Пустая метка — валидный фон (negative sample).
        return Sample(stem=image.stem, image_path=image, label_path=label, objects=[])

    if not parsed.objects:
        problems.invalid_labels.append(
            f"{label.name}: нет ни одной валидной строки разметки — пара пропущена"
        )
        return None
    return Sample(stem=image.stem, image_path=image, label_path=label, objects=parsed.objects)


# --------------------------------------------------------------------------- #
# Сканирование уже разделённого каталога
# --------------------------------------------------------------------------- #


def scan_presplit(images_root: Path, labels_root: Path) -> tuple[list[Sample], Problems, list[str]]:
    """Провалидировать уже разделённые train/val/test, сохраняя split как есть."""
    problems = Problems()
    samples: list[Sample] = []
    metadata: list[str] = []

    for split in SPLITS:
        images_dir = images_root / split
        labels_dir = labels_root / split
        if not images_dir.is_dir() and not labels_dir.is_dir():
            continue
        if not images_dir.is_dir() or not labels_dir.is_dir():
            problems.unreadable.append(
                f"{split}: найдена только одна половина пары каталогов "
                f"(images/{split} или labels/{split}) — split пропущен"
            )
            continue

        split_samples, split_problems, split_metadata = scan_flat(images_dir, labels_dir)
        for sample in split_samples:
            sample.split = split
        samples.extend(split_samples)
        metadata.extend(split_metadata)
        problems.unpaired_images.extend(split_problems.unpaired_images)
        problems.unpaired_labels.extend(split_problems.unpaired_labels)
        problems.duplicate_stems.extend(split_problems.duplicate_stems)
        problems.unreadable.extend(split_problems.unreadable)
        problems.invalid_labels.extend(split_problems.invalid_labels)
        problems.invalid_lines.extend(split_problems.invalid_lines)
        problems.label_warnings.extend(split_problems.label_warnings)
    return samples, problems, sorted(set(metadata))


# --------------------------------------------------------------------------- #
# Стратифицированное разделение
# --------------------------------------------------------------------------- #


def normalize_ratios(ratios: Iterable[float]) -> tuple[float, float, float]:
    values = [float(r) for r in ratios]
    if len(values) != 3:
        raise ValueError("Нужно ровно три коэффициента: train val test (например, 0.7 0.2 0.1)")
    if any(r < 0 for r in values):
        raise ValueError("Коэффициенты --ratios не могут быть отрицательными")
    total = sum(values)
    if total <= 0:
        raise ValueError("Сумма коэффициентов --ratios должна быть больше 0")
    if values[0] <= 0:
        raise ValueError("Доля train должна быть больше 0")
    return (values[0] / total, values[1] / total, values[2] / total)


def allocate_group(n: int, ratios: tuple[float, float, float], rng: random.Random) -> list[str]:
    """Распределить n элементов одной страты по train/val/test.

    Используется метод наибольших остатков; для n >= 3 каждая ненулевая доля
    получает хотя бы один элемент. Для n = 1, 2 — минимально возможное покрытие.
    """
    if n <= 0:
        return []
    counts = [0, 0, 0]
    if n == 1:
        counts[0] = 1
    elif n == 2:
        counts[0] = 1
        second = 1 if ratios[1] > 0 else (2 if ratios[2] > 0 else 0)
        counts[second] += 1
    else:
        quotas = [n * r for r in ratios]
        counts = [int(math.floor(q)) for q in quotas]
        leftover = n - sum(counts)
        order = sorted(range(3), key=lambda i: (-(quotas[i] - counts[i]), i))
        for i in order[:leftover]:
            counts[i] += 1
        active = [i for i, r in enumerate(ratios) if r > 0]
        for i in active:
            if counts[i] == 0:
                donor = max(range(3), key=lambda j: counts[j])
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[i] += 1
    result = ["train"] * counts[0] + ["val"] * counts[1] + ["test"] * counts[2]
    rng.shuffle(result)
    return result


def stratified_split(
    samples: list[Sample], ratios: tuple[float, float, float], seed: int
) -> list[Sample]:
    """Разбить выборку на train/val/test, стратифицируя по набору классов в кадре."""
    rng = random.Random(seed)
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in sorted(samples, key=lambda s: (s.stem.lower(), s.image_path.name)):
        groups[sample.signature_key].append(sample)

    assigned: list[Sample] = []
    for key in sorted(groups):
        group = groups[key][:]
        rng.shuffle(group)
        labels = allocate_group(len(group), ratios, rng)
        for sample, split in zip(group, labels):
            sample.split = split
            assigned.append(sample)
    assigned.sort(key=lambda s: (SPLITS.index(s.split or "train"), s.stem.lower(), s.image_path.name))
    return assigned


# --------------------------------------------------------------------------- #
# Классы и data.yaml
# --------------------------------------------------------------------------- #


def detect_classes(samples: list[Sample]) -> tuple[list[int], dict[int, int], list[str]]:
    """Определить классы по факту.

    Возвращает (список class_id для names, remap старых id → новых, предупреждения).
    """
    present = sorted({o.class_id for s in samples for o in s.objects})
    warnings: list[str] = []
    if not present:
        return [], {}, ["В разметке нет ни одного объекта: невозможно определить классы."]
    if present == [0, 1]:
        return [0, 1], {0: 0, 1: 1}, warnings
    only = present[0]
    warnings.append(
        f"В разметке встретился только один класс: {only} ({CLASS_NAMES[only]}). "
        "data.yaml будет создан с nc: 1. Для полного сервиса нужны оба класса (0 и 1)."
    )
    if only == 0:
        return [0], {0: 0}, warnings
    # Только класс 1 (reference_object): в YOLO id классов должны идти с нуля,
    # поэтому в КОПИЯХ меток id 1 → 0 (исходники не меняются).
    warnings.append(
        "Единственный класс reference_object перенумерован 1 → 0 в скопированных метках (исходники не изменяются)."
    )
    return [1], {1: 0}, warnings


def build_data_yaml(class_ids: list[int]) -> str:
    names = [CLASS_NAMES[c] for c in class_ids]
    return (
        "# Generated by scripts/prepare_dataset.py — do not edit by hand.\n"
        "# 'path' is relative to the project root; scripts/train.py resolves it to an absolute path.\n"
        "path: ./dataset\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(names)}\n"
        f"names: [{', '.join(names)}]\n"
    )


# --------------------------------------------------------------------------- #
# Запись результата
# --------------------------------------------------------------------------- #


def _unique_destination(directory: Path, filename: str) -> Path:
    target = directory / filename
    if not target.exists():
        return target
    stem, suffix = target.stem, target.suffix
    counter = 1
    while True:
        candidate = directory / f"{stem}__{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def move_unpaired(problems: Problems, source: Path, dry_run: bool) -> list[str]:
    """Перенести сирот в <source>/unpaired/{images,labels}. Ничего не удаляется."""
    moved: list[str] = []
    targets = {
        "images": source / "unpaired" / "images",
        "labels": source / "unpaired" / "labels",
    }
    for kind, files in (("images", problems.unpaired_images), ("labels", problems.unpaired_labels)):
        for path in files:
            if not path.is_file():
                continue
            destination = _unique_destination(targets[kind], path.name)
            if dry_run:
                moved.append(f"[dry-run] {path} → {destination}")
                continue
            targets[kind].mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(destination))
            moved.append(f"{path} → {destination}")
    return moved


def clean_output(out: Path) -> None:
    """Очистить только сгенерированные артефакты в каталоге --out (не исходники)."""
    for sub in ("images", "labels"):
        target = out / sub
        if target.exists():
            shutil.rmtree(target)
    for filename in ("data.yaml", "prepare_report.json"):
        target = out / filename
        if target.exists():
            target.unlink()


def write_dataset(
    samples: list[Sample],
    out: Path,
    class_ids: list[int],
    remap: dict[int, int],
    dry_run: bool,
) -> list[dict[str, str]]:
    """Скопировать изображения и очищенные метки в структуру dataset/."""
    written: list[dict[str, str]] = []
    if not dry_run:
        for split in SPLITS:
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    for sample in samples:
        split = sample.split or "train"
        image_dst = out / "images" / split / sample.image_path.name
        label_dst = out / "labels" / split / f"{sample.stem}.txt"
        lines = []
        for obj in sample.objects:
            new_id = remap.get(obj.class_id)
            if new_id is None:
                continue
            lines.append(
                f"{new_id} {obj.x_center:.6f} {obj.y_center:.6f} {obj.width:.6f} {obj.height:.6f}"
            )
        if not dry_run:
            shutil.copy2(sample.image_path, image_dst)
            label_dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written.append(
            {
                "split": split,
                "image": str(image_dst),
                "label": str(label_dst),
                "source_image": str(sample.image_path),
                "source_label": str(sample.label_path),
            }
        )
    if not dry_run:
        (out / "data.yaml").write_text(build_data_yaml(class_ids), encoding="utf-8")
    return written


# --------------------------------------------------------------------------- #
# Статистика и отчёт
# --------------------------------------------------------------------------- #


def build_stats(samples: list[Sample], problems: Problems) -> dict[str, Any]:
    per_split: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        group = [s for s in samples if s.split == split]
        objects = Counter(CLASS_NAMES[o.class_id] for s in group for o in s.objects)
        per_split[split] = {
            "images": len(group),
            "background_images": sum(1 for s in group if not s.objects),
            "objects_total": sum(objects.values()),
            "objects_by_class": dict(sorted(objects.items())),
        }
    all_objects = Counter(CLASS_NAMES[o.class_id] for s in samples for o in s.objects)
    signatures = Counter(s.signature_key for s in samples)
    return {
        "images_total": len(samples),
        "objects_total": sum(all_objects.values()),
        "objects_by_class": dict(sorted(all_objects.items())),
        "images_by_class_set": dict(sorted(signatures.items())),
        "splits": per_split,
        "problems": {
            "unpaired_images": [p.name for p in problems.unpaired_images],
            "unpaired_labels": [p.name for p in problems.unpaired_labels],
            "duplicate_stems": problems.duplicate_stems,
            "unreadable": problems.unreadable,
            "invalid_labels": problems.invalid_labels,
            "invalid_lines": problems.invalid_lines,
            "label_warnings": problems.label_warnings,
        },
        "counts": {
            "unpaired_images": len(problems.unpaired_images),
            "unpaired_labels": len(problems.unpaired_labels),
            "duplicate_stems": len(problems.duplicate_stems),
            "unreadable": len(problems.unreadable),
            "invalid_label_files": len(problems.invalid_labels),
            "invalid_lines": len(problems.invalid_lines),
            "label_warnings": len(problems.label_warnings),
            "skipped_pairs": len(problems.duplicate_stems)
            + len(problems.invalid_labels)
            + len(problems.unreadable),
        },
    }


def print_section(title: str) -> None:
    print(f"\n{title}")
    print("-" * max(40, len(title)))


def print_report(
    stats: dict[str, Any],
    class_ids: list[int],
    warnings: list[str],
    mode: str,
    out: Path,
    dry_run: bool,
    moved: list[str],
    move_requested: bool,
) -> None:
    print_section("ИТОГОВАЯ СТАТИСТИКА")
    print(f"Режим исходников: {'плоский (split создаётся)' if mode == 'flat' else 'уже разделённый (split сохранён)'}")
    print(f"Всего изображений в датасете: {stats['images_total']}")
    for split in SPLITS:
        info = stats["splits"][split]
        by_class = ", ".join(f"{k}={v}" for k, v in info["objects_by_class"].items()) or "нет объектов"
        print(
            f"  {split:5s}: изображений {info['images']:3d} "
            f"(фон без объектов: {info['background_images']}), объектов {info['objects_total']:4d} [{by_class}]"
        )
    total_classes = ", ".join(f"{k}={v}" for k, v in stats["objects_by_class"].items()) or "нет"
    print(f"Объектов по классам (всего {stats['objects_total']}): {total_classes}")
    sets = ", ".join(f"{k}: {v}" for k, v in stats["images_by_class_set"].items()) or "нет"
    print(f"Наборы классов в кадрах: {sets}")

    c = stats["counts"]
    print_section("ПРОБЛЕМЫ И ПРОПУЩЕННЫЕ ПАРЫ")
    print(f"Изображений без метки: {c['unpaired_images']}")
    print(f"Меток без изображения:  {c['unpaired_labels']}")
    print(f"Дубликатов stem:        {c['duplicate_stems']}")
    print(f"Нечитаемых файлов:      {c['unreadable']}")
    print(f"Меток без валидных строк (пара пропущена): {c['invalid_label_files']}")
    print(f"Невалидных строк (отброшены): {c['invalid_lines']}")
    print(f"Предупреждений по разметке:   {c['label_warnings']}")
    if c["unpaired_images"] or c["unpaired_labels"]:
        if move_requested:
            print("Сироты перенесены в unpaired/:" if not dry_run else "Сироты будут перенесены (dry-run):")
            for line in moved:
                print(f"  {line}")
        else:
            print("Сироты пропущены (исходные файлы не тронуты). Перенести их в <source>/unpaired/ можно флагом --move-unpaired.")
    examples = (
        stats["problems"]["invalid_lines"][:10]
        + stats["problems"]["label_warnings"][:5]
        + stats["problems"]["invalid_labels"][:5]
        + stats["problems"]["duplicate_stems"][:5]
    )
    if examples:
        print("Примеры замечаний:")
        for line in examples:
            print(f"  • {line}")

    if warnings:
        print_section("ПРЕДУПРЕЖДЕНИЯ")
        for warning in warnings:
            print(f"  ! {warning}")

    print_section("КЛАССЫ И data.yaml")
    names = [CLASS_NAMES[c_id] for c_id in class_ids]
    print(f"nc: {len(names)}; names: [{', '.join(names)}]")
    print(f"Файл data.yaml: {out / 'data.yaml'}")
    if dry_run:
        print("\n[dry-run] Файлы не копировались, data.yaml не записывался, исходники не изменялись.")


def print_plan(plan: SplitPlan) -> None:
    print_section("ПЛАН")
    print(f"Изображений к обработке: {len(plan.items)}")
    print(f"Сирот-изображений: {len(plan.problems.unpaired_images)}, сирот-меток: {len(plan.problems.unpaired_labels)}")
    if plan.metadata_files:
        print(f"Служебные файлы классов (не сироты): {', '.join(plan.metadata_files)}")
    if plan.mode == "flat" and plan.ratios:
        r = plan.ratios
        print(f"Пропорции split: train={r[0]:.3f}, val={r[1]:.3f}, test={r[2]:.3f}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Подготовка YOLO-датасета (book_spine, reference_object): валидация, split, data.yaml.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", default="dataset_raw", help="Каталог исходников (dataset_raw)")
    parser.add_argument("--out", default="dataset", help="Каталог для готового датасета (dataset)")
    parser.add_argument("--images-dir", default=None, help="Плоский режим: свой каталог изображений (например, image)")
    parser.add_argument("--labels-dir", default=None, help="Плоский режим: свой каталог меток (например, annotations_yolo)")
    parser.add_argument("--seed", type=int, default=42, help="Seed воспроизводимого перемешивания")
    parser.add_argument(
        "--ratios", nargs=3, type=float, default=[0.7, 0.2, 0.1], metavar=("TRAIN", "VAL", "TEST"),
        help="Пропорции train/val/test (игнорируются для уже разделённых исходников)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Только проверить и показать план, ничего не записывая")
    parser.add_argument(
        "--move-unpaired", action="store_true",
        help="Перенести сирот (без пары) в <source>/unpaired/ (по умолчанию только пропускаются)",
    )
    return parser


def detect_layout(args: argparse.Namespace) -> tuple[str, Path | None, Path | None, Path]:
    """Определить режим исходников: flat | presplit и пути каталогов."""
    source = Path(args.source)
    if args.images_dir or args.labels_dir:
        images_dir = Path(args.images_dir) if args.images_dir else source / "images"
        labels_dir = Path(args.labels_dir) if args.labels_dir else source / "labels"
        return "flat", images_dir, labels_dir, source

    images_root = source / "images"
    labels_root = source / "labels"
    has_split = any((images_root / split).is_dir() for split in SPLITS) or any(
        (labels_root / split).is_dir() for split in SPLITS
    )
    if has_split:
        return "presplit", images_root, labels_root, source
    if images_root.is_dir() and labels_root.is_dir():
        return "flat", images_root, labels_root, source
    raise FileNotFoundError(
        f"Не найдена структура датасета в «{source}». Ожидается:\n"
        f"  {source}/images/*.jpg|jpeg|png + {source}/labels/*.txt\n"
        f"  либо {source}/images/{{train,val,test}} + {source}/labels/{{train,val,test}}.\n"
        "Другие каталоги можно указать через --images-dir и --labels-dir."
    )


def main(argv: list[str] | None = None) -> int:
    _russian_stdout()
    args = build_parser().parse_args(argv)

    source = Path(args.source)
    out = Path(args.out)
    dry_run: bool = args.dry_run

    try:
        ratios = normalize_ratios(args.ratios)
    except ValueError as exc:
        print(f"Ошибка параметров: {exc}", file=sys.stderr)
        return 2

    try:
        mode, images_dir, labels_dir, unpaired_root = detect_layout(args)
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2

    # Защита от случайного удаления исходников: --out не должен совпадать с исходниками.
    resolved_out = out.resolve()
    for forbidden in {source.resolve(), images_dir.resolve() if images_dir else None, labels_dir.resolve() if labels_dir else None}:
        if forbidden is not None and resolved_out == forbidden:
            print(f"Ошибка: --out ({out}) совпадает с каталогом исходников. Укажите другой --out.", file=sys.stderr)
            return 2
    if not out.name and not out.drive:
        print("Ошибка: --out не может быть корнем диска.", file=sys.stderr)
        return 2

    print("=" * 72)
    print("Подготовка датасета: book_spine (0), reference_object (1)")
    print("=" * 72)
    print(f"Исходники: {source}  (режим: {'плоский' if mode == 'flat' else 'уже разделённый'})")
    print(f"Результат: {out}{'  [DRY-RUN]' if dry_run else ''}")

    # 1-3. Сканирование, сопоставление пар и валидация разметки.
    if mode == "flat":
        assert images_dir is not None and labels_dir is not None
        print(f"Изображения: {images_dir}")
        print(f"Метки:      {labels_dir}")
        samples, problems, metadata = scan_flat(images_dir, labels_dir)
    else:
        assert images_dir is not None and labels_dir is not None
        print(f"Изображения: {images_dir}/{{train,val,test}}")
        print(f"Метки:      {labels_dir}/{{train,val,test}}")
        samples, problems, metadata = scan_presplit(images_dir, labels_dir)

    if not samples:
        print("\nОшибка: не найдено ни одной валидной пары «изображение — метка».", file=sys.stderr)
        print("Проверьте структуру каталогов и содержимое меток.", file=sys.stderr)
        return 1

    # 4. Классы по факту.
    class_ids, remap, class_warnings = detect_classes(samples)
    if not class_ids:
        print("\nОшибка: в разметке нет объектов — нечего обучать.", file=sys.stderr)
        return 1

    # 5. Split.
    split_mode = mode
    if mode == "presplit":
        # Split уже задан исходниками — не пересоздаём; проверяем, что заполнены нужные части.
        missing = [s for s in SPLITS if not any(sample.split == s for sample in samples)]
        print("\nИсходники уже разделены на train/val/test — split не пересоздаётся, пропорции --ratios игнорируются.")
        if missing:
            class_warnings.append(
                f"В исходниках пустые split: {', '.join(missing)}. Для обучения обязательны train и val."
            )
        plan = SplitPlan(items=samples, problems=problems, mode=split_mode, ratios=None, metadata_files=metadata)
    else:
        samples = stratified_split(samples, ratios, args.seed)
        plan = SplitPlan(items=samples, problems=problems, mode=split_mode, ratios=ratios, metadata_files=metadata)

    print_plan(plan)

    # 6. Копирование и data.yaml (или dry-run).
    moved: list[str] = []
    if args.move_unpaired:
        moved = move_unpaired(problems, unpaired_root, dry_run)

    if not dry_run:
        clean_output(out)
        out.mkdir(parents=True, exist_ok=True)
        write_dataset(plan.items, out, class_ids, remap, dry_run=False)
    else:
        write_dataset(plan.items, out, class_ids, remap, dry_run=True)

    # 7. Статистика и отчёт.
    stats = build_stats(plan.items, problems)
    print_report(
        stats=stats,
        class_ids=class_ids,
        warnings=class_warnings,
        mode=split_mode,
        out=out,
        dry_run=dry_run,
        moved=moved,
        move_requested=args.move_unpaired,
    )

    if not dry_run:
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": str(source),
            "mode": split_mode,
            "seed": args.seed,
            "ratios": list(plan.ratios) if plan.ratios else None,
            "classes": {c: CLASS_NAMES[c] for c in class_ids},
            "stats": stats,
            "warnings": class_warnings,
        }
        (out / "prepare_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nОтчёт сохранён: {out / 'prepare_report.json'}")
        print(f"Готово. Следующий шаг: python scripts/train.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
