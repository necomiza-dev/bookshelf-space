"""Геометрия замера полки.

Модуль намеренно не зависит от torch/ultralytics/OpenCV — только стандартная
библиотека. Это позволяет покрыть расчёты unit-тестами (tests/test_measurement.py)
и переиспользовать их в скриптах.

Единицы измерения — сантиметры (см); точность расчётов и показаний — 0,01 см.
Система координат:
  * нормированные координаты линии — 0..1 (x вправо, y вниз), как их отдаёт клиент;
  * пиксельные координаты — пиксели исходного изображения ПОСЛЕ применения EXIF-
    ориентации (именно в таком виде изображение видит и браузер, и модель).

Формулы (согласованы с README и docs/API.md):
  px_per_cm   = ширина_рамки_эталона_px / известная_длина_эталона_см
  tolerance   = max(10 px, 2 % высоты изображения)
  книга       = корешок, у которого нижний центр (x_center, y2) лежит в полосе
                ±tolerance вокруг линии (y линии берётся в точке x_center),
                а x_center находится между x1 и x2 линии
  толщина     = ширина_рамки_книги_px / px_per_cm
  ширина_полки= |x2 - x1|_px / px_per_cm   (горизонтальная проекция линии)
  занято      = сумма толщин книг на полке
  свободно    = max(0, ширина_полки - занято)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

# Предупреждение, если линия полки наклонена сильнее этого угла (в градусах).
TILT_WARNING_DEG = 10.0
# Минимальная ширина рамки эталона в пикселях: более узкие рамки считаем мусором.
MIN_REFERENCE_WIDTH_PX = 8.0


@dataclass(frozen=True)
class Detection:
    """Одна детекция модели в пикселях ориентированного изображения."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def x_center(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def y_center(self) -> float:
        return (self.y1 + self.y2) / 2.0


@dataclass(frozen=True)
class ShelfLine:
    """Нормированная линия-граница измеряемого участка полки (точки A и B)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def as_dict(self) -> dict[str, float]:
        return {
            "x1": round(self.x1, 5),
            "y1": round(self.y1, 5),
            "x2": round(self.x2, 5),
            "y2": round(self.y2, 5),
        }


# --------------------------------------------------------------------------- #
# Округление и форматирование
# --------------------------------------------------------------------------- #


def round1(value: float) -> float:
    """Округлить до 0,1 (для пикселей, градусов, углов)."""
    return round(float(value), 1) + 0.0  # + 0.0 убирает -0.0


def round2(value: float) -> float:
    """Округлить до 0,01 см — точность показаний в сантиметрах."""
    return round(float(value), 2) + 0.0


def round3(value: float) -> float:
    """Округлить до 0,001 (для px/см и уверенностей)."""
    return round(float(value), 3) + 0.0


def fmt_cm(value: float) -> str:
    """Строка для сообщений API: до 2 знаков после точки, без лишних нулей (2.45, 1.5, 20)."""
    text = f"{round2(value):.2f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


# --------------------------------------------------------------------------- #
# Линия и масштаб
# --------------------------------------------------------------------------- #


def line_to_px(line: ShelfLine, image_width: int, image_height: int) -> tuple[float, float, float, float]:
    """Перевести нормированную линию в пиксели изображения."""
    return (
        line.x1 * image_width,
        line.y1 * image_height,
        line.x2 * image_width,
        line.y2 * image_height,
    )


def line_horizontal_px(line_px: Sequence[float]) -> float:
    """Горизонтальная проекция линии в пикселях (ширина измеряемого участка)."""
    return abs(line_px[2] - line_px[0])


def line_angle_deg(line_px: Sequence[float]) -> float:
    """Угол наклона линии к горизонту в градусах: 0 — горизонталь, 90 — вертикаль."""
    dx = abs(line_px[2] - line_px[0])
    dy = abs(line_px[3] - line_px[1])
    if dx == 0.0 and dy == 0.0:
        return 0.0
    return math.degrees(math.atan2(dy, dx))


def line_y_at_x(line_px: Sequence[float], x: float) -> float:
    """Значение y на линии в точке x (линейная интерполяция).

    Для вертикальной линии (x1 == x2) возвращается середина отрезка: книга всё
    равно не пройдёт проверку «x_center между x1 и x2» с ненулевой шириной.
    """
    x1, y1, x2, y2 = line_px
    if abs(x2 - x1) < 1e-9:
        return (y1 + y2) / 2.0
    t = (x - x1) / (x2 - x1)
    return y1 + t * (y2 - y1)


def tolerance_px(image_height: float, ratio: float = 0.02, min_px: float = 10.0) -> float:
    """Полуширина полосы вокруг линии: max(10 px, 2 % высоты изображения)."""
    return max(float(min_px), float(ratio) * float(image_height))


def px_per_cm_from_reference(reference_width_px: float, known_cm: float) -> float:
    """Масштаб px/см по эталону: ширина его рамки в пикселях / известная длина в см."""
    if reference_width_px <= 0 or known_cm <= 0:
        raise ValueError("Ширина эталона и известная длина в см должны быть положительными")
    return float(reference_width_px) / float(known_cm)


def pick_reference(
    references: Iterable[Detection], min_width_px: float = MIN_REFERENCE_WIDTH_PX
) -> Detection | None:
    """Выбрать эталон: самая уверенная детекция среди достаточно широких рамок."""
    usable = [d for d in references if d.width >= min_width_px]
    if not usable:
        return None
    return max(usable, key=lambda d: (d.confidence, d.area))


# --------------------------------------------------------------------------- #
# Отбор книг на полку и расчёт
# --------------------------------------------------------------------------- #


def select_books_for_shelf(
    books: Sequence[Detection],
    line_px: Sequence[float],
    image_height: float,
    *,
    tolerance_ratio: float = 0.02,
    tolerance_min_px: float = 10.0,
) -> tuple[list[Detection], float]:
    """Отобрать корешки, стоящие на участке полки.

    Книга относится к полке, если:
      * нижний центр её рамки (x_center, y2) лежит в полосе ±tolerance вокруг
        линии (y линии берётся при x = x_center);
      * x_center находится между x1 и x2 линии (включительно).

    Возвращает (книги слева направо, tolerance в пикселях).
    """
    tol = tolerance_px(image_height, tolerance_ratio, tolerance_min_px)
    left, right = sorted((line_px[0], line_px[2]))
    selected: list[Detection] = []
    for book in books:
        cx = book.x_center
        if cx < left or cx > right:
            continue
        if abs(book.y2 - line_y_at_x(line_px, cx)) > tol:
            continue
        selected.append(book)
    selected.sort(key=lambda b: (b.x_center, b.y1))
    return selected, tol


def measure_shelf(
    index: int,
    line: ShelfLine,
    books: Sequence[Detection],
    px_per_cm: float,
    image_width: int,
    image_height: int,
    *,
    manual_width_cm: float | None = None,
    tolerance_ratio: float = 0.02,
    tolerance_min_px: float = 10.0,
    tilt_warning_deg: float = TILT_WARNING_DEG,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Посчитать одну полку.

    manual_width_cm — необязательная ручная длина полки в см (если пользователь
    считает, что авто-расчёт по масштабу неверен). Занятое место при этом не
    меняется, а свободное = max(0, ручная длина − занято).

    Возвращает (словарь полки для ответа API, список предупреждений).
    Предупреждения содержат code/message/shelf_index.
    """
    if px_per_cm <= 0:
        raise ValueError("px_per_cm должен быть положительным")
    if manual_width_cm is not None and manual_width_cm <= 0:
        raise ValueError("manual_width_cm должен быть положительным")

    line_px = line_to_px(line, image_width, image_height)
    angle = line_angle_deg(line_px)
    tol = tolerance_px(image_height, tolerance_ratio, tolerance_min_px)
    width_px = line_horizontal_px(line_px)
    auto_width_cm = width_px / px_per_cm

    selected, _ = select_books_for_shelf(
        books,
        line_px,
        image_height,
        tolerance_ratio=tolerance_ratio,
        tolerance_min_px=tolerance_min_px,
    )

    shelf_books: list[dict[str, Any]] = []
    occupied_r = 0.0
    for number, det in enumerate(selected, start=1):
        # Каждая толщина округляется до 0,01 см; «занято» = сумма
        # показанных толщин, поэтому сумма чипов совпадает с занятым местом.
        thickness_r = round2(det.width / px_per_cm)
        occupied_r += thickness_r
        shelf_books.append(
            {
                "index": number,
                "bbox": [round(det.x1, 1), round(det.y1, 1), round(det.x2, 1), round(det.y2, 1)],
                "bbox_norm": [
                    round(det.x1 / image_width, 5),
                    round(det.y1 / image_height, 5),
                    round(det.x2 / image_width, 5),
                    round(det.y2 / image_height, 5),
                ],
                "confidence": round3(det.confidence),
                "thickness_cm": thickness_r,
            }
        )

    # Считаем по округлённым до 0,01 см значениям, чтобы в интерфейсе
    # «ширина − занято = свободно» сходилось без расхождений на 0,01 см.
    width_source = "manual" if manual_width_cm is not None else "auto"
    width_r = round2(manual_width_cm) if manual_width_cm is not None else round2(auto_width_cm)
    occupied_r = round2(occupied_r)
    overfilled = occupied_r > width_r
    free_r = round2(max(0.0, width_r - occupied_r))

    warnings: list[dict[str, Any]] = []
    if angle > tilt_warning_deg:
        warnings.append(
            {
                "code": "line_tilted",
                "message": (
                    f"Линия полки {index + 1} наклонена на {angle:.1f}° "
                    f"(больше {tilt_warning_deg:.0f}°): наклон камеры и перспектива "
                    "искажают толщину книг."
                ),
                "shelf_index": index,
            }
        )
    if overfilled:
        warnings.append(
            {
                "code": "shelf_overfilled",
                "message": (
                    f"Сумма толщин книг ({fmt_cm(occupied_r)} см) больше ширины полки "
                    f"({fmt_cm(width_r)} см). Проверьте эталон, линию и угол съёмки; "
                    "свободное место принято равным 0."
                ),
                "shelf_index": index,
            }
        )
    if not shelf_books:
        warnings.append(
            {
                "code": "empty_shelf",
                "message": (
                    f"На полке {index + 1} не найдено ни одного корешка. Линия должна "
                    f"проходить по нижней кромке книг (допуск ±{tol:.0f} px), а эталон — "
                    "лежать в плоскости корешков."
                ),
                "shelf_index": index,
            }
        )

    shelf = {
        "index": index,
        "line": line.as_dict(),
        "line_angle_deg": round1(angle),
        "width_px": round1(width_px),
        "width_cm": width_r,
        "width_source": width_source,
        "occupied_cm": occupied_r,
        "free_cm": free_r,
        "book_count": len(shelf_books),
        "overfilled": overfilled,
        "books": shelf_books,
        "warning": " ".join(w["message"] for w in warnings) or None,
    }
    return shelf, warnings


def measure_book_spines(
    books: Sequence[Detection],
    px_per_cm: float,
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    """Посчитать толщину каждого найденного корешка (слева направо, с 1).

    Используется для фото новой книги, когда в кадре несколько книг: у каждой
    своя рамка и своя толщина = ширина рамки / px_per_cm.
    """
    if px_per_cm <= 0:
        raise ValueError("px_per_cm должен быть положительным")

    ordered = sorted(books, key=lambda d: (d.x_center, d.y1))
    measured: list[dict[str, Any]] = []
    for number, det in enumerate(ordered, start=1):
        measured.append(
            {
                "index": number,
                "bbox": [round(det.x1, 1), round(det.y1, 1), round(det.x2, 1), round(det.y2, 1)],
                "bbox_norm": [
                    round(det.x1 / image_width, 5),
                    round(det.y1 / image_height, 5),
                    round(det.x2 / image_width, 5),
                    round(det.y2 / image_height, 5),
                ],
                "confidence": round3(det.confidence),
                "thickness_cm": round2(det.width / px_per_cm),
                "width_px": round1(det.width),
            }
        )
    return measured


def decide_fit(thickness_cm: float, free_cm: float) -> dict[str, Any]:
    """Вердикт «поместится / не поместится» для новой книги.

    Сравнение идёт по округлённым до 0,01 см значениям — тем же, что видит пользователь.
    """
    thickness = round2(thickness_cm)
    free = round2(max(0.0, free_cm))
    fits = thickness <= free
    comparison = (
        f"{fmt_cm(thickness)} см {'≤' if fits else '>'} {fmt_cm(free)} см свободного места"
    )
    return {
        "thickness_cm": thickness,
        "free_cm": free,
        "fits": fits,
        "message": f"Поместится: {comparison}." if fits else f"Не поместится: {comparison}.",
    }


def detection_to_dict(det: Detection, image_width: int, image_height: int) -> dict[str, Any]:
    """Сериализовать детекцию для ответа API (пиксели + нормированные координаты)."""
    return {
        "class_id": det.class_id,
        "class_name": det.class_name,
        "confidence": round3(det.confidence),
        "bbox": [round(det.x1, 1), round(det.y1, 1), round(det.x2, 1), round(det.y2, 1)],
        "bbox_norm": [
            round(det.x1 / image_width, 5),
            round(det.y1 / image_height, 5),
            round(det.x2 / image_width, 5),
            round(det.y2 / image_height, 5),
        ],
    }
