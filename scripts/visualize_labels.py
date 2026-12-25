#!/usr/bin/env python3
"""Визуализация YOLO-разметки для быстрой проверки датасета.

Рисует поверх уменьшенных копий фото рамки из .txt-меток:
  * класс 0 — book_spine (бирюзовый Teal #65A29D);
  * класс 1 — reference_object (золотистый Fawn Gold #E3BD8D);
  * пустая метка — «фон (без объектов)».
Исходные изображения и метки не изменяются; результат складывается в --out
(по умолчанию docs/images/labels).

Поддерживаются структуры:
  * <source>/images/{train,val,test} + <source>/labels/{train,val,test} (dataset/);
  * <source>/images/*.jpg + <source>/labels/*.txt (dataset_raw/, image/ + annotations_yolo/);
  * явные каталоги --images-dir и --labels-dir.

Примеры
-------
    python scripts/visualize_labels.py
    python scripts/visualize_labels.py --source dataset --count 6 --seed 42
    python scripts/visualize_labels.py --source dataset_raw --out docs/images/labels_raw
    python scripts/visualize_labels.py --images-dir image --labels-dir annotations_yolo --count 4

Зависимости: Pillow (PIL). Разбор меток переиспользуется из prepare_dataset.py.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

# Разбор и валидация меток — тот же код, что и при подготовке датасета.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import CLASS_NAMES, IMAGE_EXTENSIONS, parse_label_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ("train", "val", "test")

# Палитра из ТЗ (тёмная тема): Teal #65A29D, Fawn Gold #E3BD8D, Coal Black #312520, фон #1E1714.
COLOR_BOOK = (101, 162, 157)     # #65A29D
COLOR_REFERENCE = (227, 189, 141)  # #E3BD8D
COLOR_BG = (30, 23, 20)          # #1E1714
COLOR_PANEL = (49, 37, 32, 235)  # #312520
COLOR_TEXT = (244, 239, 234)     # #F4EFEA
COLOR_MUTED = (207, 195, 184)
COLOR_DARK_TEXT = (30, 23, 20)


# --------------------------------------------------------------------------- #
# Шрифты
# --------------------------------------------------------------------------- #


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Подобрать системный шрифт с кириллицей; при неудаче — встроенный Pillow."""
    names = (
        ["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    )
    font_dirs = [
        Path("C:/Windows/Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/Library/Fonts"),
    ]
    for directory in font_dirs:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                try:
                    return ImageFont.truetype(str(candidate), size=size)
                except OSError:
                    continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:  # pragma: no cover - старый Pillow
        return ImageFont.load_default()


# --------------------------------------------------------------------------- #
# Поиск пар «изображение — метка»
# --------------------------------------------------------------------------- #


@dataclass
class Sample:
    split: str
    image: Path
    label: Path


def _natural_key(text: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def _pairs_in(images_dir: Path, labels_dir: Path, split: str) -> list[Sample]:
    if not images_dir.is_dir() or not labels_dir.is_dir():
        return []
    labels = {p.stem: p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"}
    samples: list[Sample] = []
    for image in sorted(images_dir.iterdir(), key=lambda p: _natural_key(p.name)):
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = labels.get(image.stem)
        if label is not None:
            samples.append(Sample(split=split, image=image, label=label))
    return samples


def discover(source: Path, images_dir: Path | None, labels_dir: Path | None) -> tuple[list[Sample], bool]:
    """Найти пары. Возвращает (список, был ли исходник уже разделён на сплиты)."""
    if images_dir is not None or labels_dir is not None:
        img_root = images_dir or (source / "images")
        lbl_root = labels_dir or (source / "labels")
        return _pairs_in(img_root, lbl_root, "all"), False

    img_root = source / "images"
    lbl_root = source / "labels"
    if not img_root.is_dir() or not lbl_root.is_dir():
        raise FileNotFoundError(
            f"Не найдены каталоги {img_root} и {lbl_root}. Укажите --source, --images-dir или --labels-dir."
        )
    presplit = any((img_root / split).is_dir() or (lbl_root / split).is_dir() for split in SPLITS)
    if presplit:
        samples: list[Sample] = []
        for split in SPLITS:
            samples.extend(_pairs_in(img_root / split, lbl_root / split, split))
        return samples, True
    return _pairs_in(img_root, lbl_root, "all"), False


def select_samples(
    samples: list[Sample], count: int, split: str, seed: int
) -> list[Sample]:
    """Воспроизводимо выбрать до count примеров на каждый сплит."""
    rng = random.Random(seed)
    chosen: list[Sample] = []
    if split == "all":
        pool = sorted(samples, key=lambda s: (s.split, _natural_key(s.image.name)))
        # Сначала берём по одному из каждого сплита (если они есть), потом добираем.
        per_split: dict[str, list[Sample]] = {}
        for sample in pool:
            per_split.setdefault(sample.split, []).append(sample)
        for key in sorted(per_split):
            chosen.extend(rng.sample(per_split[key], min(count, len(per_split[key]))))
        if not per_split:  # pragma: no cover
            return []
        chosen.sort(key=lambda s: (s.split, _natural_key(s.image.name)))
        return chosen

    pool = sorted((s for s in samples if s.split == split), key=lambda s: _natural_key(s.image.name))
    return rng.sample(pool, min(count, len(pool)))


# --------------------------------------------------------------------------- #
# Отрисовка одного примера
# --------------------------------------------------------------------------- #


def _rounded(draw: ImageDraw.ImageDraw, xy: tuple[float, float, float, float], radius: int, fill: Any) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill)


def render_sample(
    sample: Sample,
    out_path: Path,
    *,
    max_side: int,
    quality: int,
) -> dict[str, Any]:
    """Нарисовать рамки и подписи поверх уменьшенного фото, сохранить JPEG."""
    with Image.open(sample.image) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    original_width, original_height = image.size
    scale = min(1.0, max_side / max(original_width, original_height))
    width = max(1, round(original_width * scale))
    height = max(1, round(original_height * scale))
    if scale < 1.0:
        image = image.resize((width, height), Image.Resampling.LANCZOS)

    # Парсим метку тем же валидатором, что и prepare_dataset.py.
    try:
        text = sample.label.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        text = ""
        parse_note = f"метка не прочитана: {exc}"
    else:
        parse_note = ""
    parsed = parse_label_text(text, sample.label.name)
    objects = parsed.objects

    counts = Counter(o.class_id for o in objects)
    # Крупные рамки (эталон) рисуем первыми, корешки — поверх.
    ordered = sorted(objects, key=lambda o: (0 if o.class_id == 1 else 1, o.width * o.height))

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    unit = max(10.0, min(width, height) / 75.0)
    line_width = max(2, round(unit * 0.16))
    label_font = _load_font(max(11, round(unit * 0.52)), bold=True)
    stroke = 2

    for obj in ordered:
        x1 = (obj.x_center - obj.width / 2.0) * width
        y1 = (obj.y_center - obj.height / 2.0) * height
        x2 = (obj.x_center + obj.width / 2.0) * width
        y2 = (obj.y_center + obj.height / 2.0) * height
        color = COLOR_REFERENCE if obj.class_id == 1 else COLOR_BOOK
        fill = (*color, 34 if obj.class_id == 1 else 22)
        odraw.rectangle([x1, y1, x2, y2], fill=fill)
        odraw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=line_width)

        label = f"{obj.class_id} {CLASS_NAMES.get(obj.class_id, '?')}"
        tw = odraw.textlength(label, font=label_font)
        th = label_font.size + 6
        tx = min(max(2.0, x1), max(2.0, width - tw - 10))
        ty = y1 - th - 2
        if ty < 2:
            ty = min(y2 + 2, height - th - 2)
        odraw.rounded_rectangle([tx, ty, tx + tw + 10, ty + th], radius=5, fill=(*color, 250))
        odraw.text((tx + 5, ty + th / 2), label, font=label_font, fill=(*COLOR_DARK_TEXT, 255), anchor="lm")

    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Верхняя плашка: сплит, имя файла, счётчики.
    title_font = _load_font(max(12, round(unit * 0.62)), bold=True)
    title = f"{sample.split} · {sample.image.name}"
    stats = (
        " · ".join(f"{CLASS_NAMES.get(cid, str(cid))}: {n}" for cid, n in sorted(counts.items()))
        if objects
        else "фон (без объектов)"
    )
    if parsed.errors:
        stats += f" · отброшено строк: {len(parsed.errors)}"
    subtitle_font = _load_font(max(11, round(unit * 0.48)))
    pad = max(8, round(unit * 0.35))
    bar_h = pad * 2 + title_font.size + subtitle_font.size + 4
    draw.rectangle([0, 0, width, bar_h], fill=COLOR_BG)

    # Легенда справа в плашке.
    legend_items = [(COLOR_BOOK, "book_spine (0)"), (COLOR_REFERENCE, "reference_object (1)")]
    legend_font = subtitle_font
    lx = width - pad
    for color, text in reversed(legend_items):
        tw = draw.textlength(text, font=legend_font)
        lx -= tw
        draw.text((lx, bar_h - pad - legend_font.size), text, font=legend_font, fill=COLOR_TEXT)
        lx -= 16
        draw.ellipse([lx, bar_h - pad - legend_font.size + 2, lx + 10, bar_h - pad - legend_font.size + 12], fill=color)
        lx -= pad

    draw.text((pad, pad - 2), title, font=title_font, fill=COLOR_TEXT)
    draw.text((pad, pad + title_font.size + 2), stats, font=subtitle_font, fill=COLOR_MUTED)
    if parse_note:
        draw.text((pad, bar_h + 4), parse_note, font=subtitle_font, fill=(240, 149, 122))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, "JPEG", quality=quality, optimize=True)
    return {
        "file": out_path.name,
        "split": sample.split,
        "source_image": str(sample.image),
        "source_label": str(sample.label),
        "original_size": [original_width, original_height],
        "saved_size": [width, height],
        "objects_total": len(objects),
        "objects_by_class": {CLASS_NAMES.get(cid, str(cid)): n for cid, n in sorted(counts.items())},
        "is_background": not objects,
        "invalid_lines": len(parsed.errors),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Визуализация YOLO-разметки (book_spine / reference_object) в JPEG-превью.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", default=str(ROOT / "dataset"), help="Каталог датасета (images/ + labels/)")
    parser.add_argument("--images-dir", default=None, help="Явный каталог изображений (плоский режим)")
    parser.add_argument("--labels-dir", default=None, help="Явный каталог меток (плоский режим)")
    parser.add_argument("--out", default=str(ROOT / "docs" / "images" / "labels"), help="Куда сохранить превью")
    parser.add_argument("--count", type=int, default=2, help="Сколько примеров на каждый сплит (train/val/test)")
    parser.add_argument("--split", choices=["all", *SPLITS], default="all", help="Какой сплит визуализировать")
    parser.add_argument("--seed", type=int, default=42, help="Seed воспроизводимого выбора примеров")
    parser.add_argument("--max-side", type=int, default=1200, help="Максимальная сторона превью, px")
    parser.add_argument("--quality", type=int, default=86, help="JPEG quality превью (1–95)")
    return parser


def _project_path(value: str | None) -> Path | None:
    """Относительный путь: сначала от текущего каталога, затем от корня проекта."""
    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    cwd_candidate = Path.cwd() / path
    return cwd_candidate.resolve() if cwd_candidate.exists() else (ROOT / path).resolve()


def main(argv: list[str] | None = None) -> int:
    setup_console()
    args = build_parser().parse_args(argv)

    source = _project_path(args.source) or ROOT / "dataset"
    out_dir = _project_path(args.out) or ROOT / "docs" / "images" / "labels"
    images_dir = _project_path(args.images_dir)
    labels_dir = _project_path(args.labels_dir)

    try:
        samples, presplit = discover(source, images_dir, labels_dir)
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    if not samples:
        print(f"Ошибка: в {source} не найдено ни одной пары «изображение — метка».", file=sys.stderr)
        return 2

    count = max(1, min(args.count, 50))
    chosen = select_samples(samples, count, args.split, args.seed)
    if not chosen:
        print(f"Ошибка: нет примеров для split={args.split}.", file=sys.stderr)
        return 2

    max_side = max(320, min(args.max_side, 3000))
    quality = max(40, min(args.quality, 95))

    print(f"Источник: {source}{' (уже разделён на сплиты)' if presplit else ' (плоский)'}")
    print(f"Пар найдено: {len(samples)}; выбрано к отрисовке: {len(chosen)} (seed={args.seed})")
    print(f"Результат: {out_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for index, sample in enumerate(chosen, start=1):
        filename = f"{index:02d}_{sample.split}_{sample.image.stem}.jpg"
        target = out_dir / filename
        try:
            info = render_sample(sample, target, max_side=max_side, quality=quality)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            print(f"  ! {sample.image.name}: не удалось обработать ({exc}) — пропущено")
            continue
        manifest.append(info)
        classes = ", ".join(f"{k}={v}" for k, v in info["objects_by_class"].items()) or "фон"
        print(
            f"  {index:02d}. [{sample.split}] {sample.image.name} → {filename} "
            f"({info['original_size'][0]}×{info['original_size'][1]} → {info['saved_size'][0]}×{info['saved_size'][1]}, {classes})"
        )

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "source": str(source),
                "split": args.split,
                "seed": args.seed,
                "count_per_split": count,
                "items": manifest,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nГотово: {len(manifest)} превью и manifest.json в {out_dir}")
    return 0 if manifest else 1


if __name__ == "__main__":
    raise SystemExit(main())
