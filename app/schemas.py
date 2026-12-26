"""Pydantic-схемы запросов и ответов API (используются и для валидации, и для OpenAPI)."""

from __future__ import annotations

import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

MAX_SHELVES = 20  # защита от случайных сотен линий в одном запросе
MIN_SHELF_WIDTH_CM = 0.5
MAX_SHELF_WIDTH_CM = 1000.0


# --------------------------------------------------------------------------- #
# Входные данные
# --------------------------------------------------------------------------- #


class ShelfLineIn(BaseModel):
    """Нормированная (0..1) линия-граница измеряемого участка полки."""

    model_config = ConfigDict(extra="ignore")

    x1: float = Field(ge=0.0, le=1.0, description="X первой точки, 0..1")
    y1: float = Field(ge=0.0, le=1.0, description="Y первой точки, 0..1")
    x2: float = Field(ge=0.0, le=1.0, description="X второй точки, 0..1")
    y2: float = Field(ge=0.0, le=1.0, description="Y второй точки, 0..1")

    @model_validator(mode="after")
    def _check_span(self) -> "ShelfLineIn":
        # Горизонтальное разнесение точек: при |x2 − x1| < 0.01 ширина полки
        # меньше 1 % кадра и измерение теряет смысл (и линия почти вертикальна).
        if abs(self.x2 - self.x1) < 0.01:
            raise ValueError("точки A и B должны быть разнесены по горизонтали (|x2 − x1| ≥ 0.01)")
        return self

    def to_px(self, width: int, height: int) -> tuple[float, float, float, float]:
        return (self.x1 * width, self.y1 * height, self.x2 * width, self.y2 * height)


def parse_lines_json(raw: str) -> list[ShelfLineIn]:
    """Разобрать поле формы `lines` (JSON-строка) и понятно объяснить ошибку.

    Ожидается: ``[{"x1":0.05,"y1":0.63,"x2":0.7,"y2":0.63}, ...]``.
    """
    if raw is None or not str(raw).strip():
        raise ValueError("Поле lines пустое: передайте JSON-массив линий полок.")
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Поле lines должно быть корректной JSON-строкой с массивом линий.") from exc
    if not isinstance(data, list) or not data:
        raise ValueError("Поле lines должно быть непустым массивом линий вида {x1,y1,x2,y2}.")
    if len(data) > MAX_SHELVES:
        raise ValueError(f"Слишком много линий: максимум {MAX_SHELVES} за один запрос.")
    lines: list[ShelfLineIn] = []
    for number, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Линия {number}: ожидался объект вида {{x1,y1,x2,y2}}.")
        try:
            lines.append(ShelfLineIn.model_validate(item))
        except ValidationError as exc:
            details = []
            for err in exc.errors():
                loc = err.get("loc") or ("поле",)
                msg = str(err.get("msg", "некорректное значение"))
                if msg.startswith("Value error, "):
                    msg = msg[len("Value error, "):]
                details.append(f"{loc[0]}: {msg}")
            raise ValueError(f"Линия {number}: {'; '.join(details)}.") from exc
    return lines


def parse_manual_widths_json(
    raw: str | None, expected_count: int | None = None
) -> list[float | None] | None:
    """Разобрать необязательное поле `manual_shelf_widths_cm` — JSON-массив длин полок.

    Пример: ``[null, 75.5]`` — для первой полки длина автоматическая, для второй 75.5 см.
    Пустая строка/None означают, что ручные длины не заданы.
    """
    if raw is None or not str(raw).strip():
        return None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(
            "Поле manual_shelf_widths_cm должно быть корректной JSON-строкой с массивом длин полок."
        ) from exc
    if not isinstance(data, list) or not data:
        raise ValueError("Поле manual_shelf_widths_cm должно быть непустым массивом вида [null, 75.5].")
    if len(data) > MAX_SHELVES:
        raise ValueError(f"Слишком много длин полок: максимум {MAX_SHELVES} за один запрос.")
    if expected_count is not None and len(data) != expected_count:
        raise ValueError(
            f"Ручных длин полок должно быть столько же, сколько линий ({expected_count}), "
            f"а передано {len(data)}."
        )
    widths: list[float | None] = []
    for number, item in enumerate(data, start=1):
        if item is None:
            widths.append(None)
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"Полка {number}: длина должна быть числом или null.")
        value = float(item)
        if not math.isfinite(value) or not (MIN_SHELF_WIDTH_CM <= value <= MAX_SHELF_WIDTH_CM):
            raise ValueError(
                f"Полка {number}: длина полки должна быть от {MIN_SHELF_WIDTH_CM:g} "
                f"до {MAX_SHELF_WIDTH_CM:g} см."
            )
        widths.append(round(value, 2))
    return widths


# --------------------------------------------------------------------------- #
# Ответы
# --------------------------------------------------------------------------- #


class ImageSize(BaseModel):
    width: int = Field(description="Ширина изображения после применения EXIF-ориентации, px")
    height: int = Field(description="Высота изображения после применения EXIF-ориентации, px")


class LineOut(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionOut(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float] = Field(description="[x1, y1, x2, y2] в пикселях ориентированного изображения")
    bbox_norm: list[float] = Field(description="[x1, y1, x2, y2], нормировано 0..1")


class ShelfBookOut(BaseModel):
    index: int = Field(description="Порядковый номер корешка на полке, слева направо (с 1)")
    bbox: list[float]
    bbox_norm: list[float]
    confidence: float
    thickness_cm: float


class ShelfOut(BaseModel):
    index: int = Field(description="Индекс полки в запросе (с 0)")
    line: LineOut
    line_angle_deg: float = Field(description="Наклон линии к горизонту, градусы (0 — горизонталь)")
    width_px: float
    width_cm: float
    width_source: Literal["auto", "manual"] = Field(
        default="auto",
        description="Откуда ширина полки: auto — расчёт по масштабу, manual — введена вручную",
    )
    occupied_cm: float
    free_cm: float
    book_count: int
    overfilled: bool = Field(description="Сумма толщин больше ширины полки (свободно принято 0)")
    books: list[ShelfBookOut]
    warning: str | None = Field(default=None, description="Предупреждение по этой полке или null")


class ReferenceOut(BaseModel):
    found: bool = Field(description="Найден ли эталон моделью")
    source: Literal["yolo", "manual"] = Field(
        description="Откуда взят масштаб: детекция эталона (yolo) или ручной ввод (manual)"
    )
    known_cm: float | None = Field(
        default=None, description="Известная длина эталона в см (для ручного масштаба — null)"
    )
    bbox: list[float] | None = None
    bbox_norm: list[float] | None = None
    confidence: float | None = None
    width_px: float | None = Field(default=None, description="Ширина рамки эталона, px")
    px_per_cm: float = Field(description="Масштаб, px/см")


class WarningOut(BaseModel):
    code: str
    message: str
    shelf_index: int | None = None


class NewBookVerdict(BaseModel):
    thickness_cm: float
    free_cm: float
    fits: bool
    message: str


class BookOut(BaseModel):
    index: int = Field(ge=1, description="Порядковый номер корешка на фото слева направо (с 1)")
    bbox: list[float]
    bbox_norm: list[float]
    confidence: float
    thickness_cm: float
    width_px: float


class ErrorDetail(BaseModel):
    code: str
    message: str


def _example_detection() -> dict[str, Any]:
    return {
        "class_id": 0,
        "class_name": "book_spine",
        "confidence": 0.87,
        "bbox": [520.0, 1420.0, 612.0, 2050.0],
        "bbox_norm": [0.1275, 0.4641, 0.15, 0.6699],
    }


class ShelfResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "reference_px_per_cm": 28.57,
                "reference": {
                    "found": True,
                    "source": "yolo",
                    "known_cm": 21.0,
                    "bbox": [2600.0, 1400.0, 3200.0, 2185.0],
                    "bbox_norm": [0.6373, 0.4575, 0.7843, 0.7141],
                    "confidence": 0.94,
                    "width_px": 600.0,
                    "px_per_cm": 28.57,
                },
                "image_size": {"width": 4080, "height": 3060},
                "tolerance_px": 61.2,
                "shelves": [
                    {
                        "index": 0,
                        "line": {"x1": 0.05, "y1": 0.68, "x2": 0.62, "y2": 0.68},
                        "line_angle_deg": 0.0,
                        "width_px": 2325.6,
                        "width_cm": 81.4,
                        "width_source": "auto",
                        "occupied_cm": 59.6,
                        "free_cm": 21.8,
                        "book_count": 17,
                        "overfilled": False,
                        "books": [
                            {
                                "index": 1,
                                "bbox": [520.0, 1420.0, 612.0, 2050.0],
                                "bbox_norm": [0.1275, 0.4641, 0.15, 0.6699],
                                "confidence": 0.87,
                                "thickness_cm": 3.22,
                            }
                        ],
                        "warning": None,
                    }
                ],
                "detections": [_example_detection()],
                "warnings": [],
                "advice": [
                    "Масштаб откалиброван по эталону: 600 px соответствуют 21 см (28.571 px/см).",
                    "Толщина корешка не определяет однозначно число страниц: она зависит от типа бумаги. "
                    "Сервис оценивает толщину и свободное место.",
                ],
                "new_book": {
                    "thickness_cm": 2.45,
                    "free_cm": 21.8,
                    "fits": True,
                    "message": "Поместится: 2.45 см ≤ 21.8 см свободного места.",
                },
            }
        }
    )

    reference_px_per_cm: float = Field(description="Масштаб, px/см")
    reference: ReferenceOut
    image_size: ImageSize
    tolerance_px: float = Field(description="Полуширина полосы отбора книг вокруг линии, px")
    shelves: list[ShelfOut]
    detections: list[DetectionOut]
    warnings: list[WarningOut]
    advice: list[str]
    new_book: NewBookVerdict | None = Field(
        default=None, description="Вердикт по новой книге, если передан new_book_thickness_cm"
    )


class BookResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "thickness_cm": 2.45,
                "reference_px_per_cm": 98.0,
                "reference": {
                    "found": True,
                    "source": "yolo",
                    "known_cm": 21.0,
                    "bbox": [900.0, 300.0, 2958.0, 1650.0],
                    "bbox_norm": [0.2206, 0.098, 0.725, 0.5392],
                    "confidence": 0.96,
                    "width_px": 2058.0,
                    "px_per_cm": 98.0,
                },
                "book_count": 1,
                "book": {
                    "index": 1,
                    "bbox": [1000.0, 1900.0, 1240.0, 2150.0],
                    "bbox_norm": [0.2451, 0.6209, 0.3039, 0.7026],
                    "confidence": 0.91,
                    "thickness_cm": 2.45,
                    "width_px": 240.0,
                },
                "books": [
                    {
                        "index": 1,
                        "bbox": [1000.0, 1900.0, 1240.0, 2150.0],
                        "bbox_norm": [0.2451, 0.6209, 0.3039, 0.7026],
                        "confidence": 0.91,
                        "thickness_cm": 2.45,
                        "width_px": 240.0,
                    }
                ],
                "image_size": {"width": 4080, "height": 3060},
                "detections": [_example_detection()],
                "warnings": [],
                "advice": [
                    "Толщина корешка не определяет однозначно число страниц: она зависит от типа бумаги. "
                    "Сервис оценивает толщину и свободное место.",
                ],
            }
        }
    )

    thickness_cm: float = Field(description="Толщина основного (самого крупного) корешка, см")
    reference_px_per_cm: float = Field(description="Масштаб, px/см")
    reference: ReferenceOut
    book: BookOut = Field(description="Основной корешок — самый крупный в кадре (совместимость)")
    book_count: int = Field(description="Сколько корешков найдено на фото новой книги")
    books: list[BookOut] = Field(description="Все найденные корешки слева направо со своей толщиной")
    image_size: ImageSize
    detections: list[DetectionOut]
    warnings: list[WarningOut]
    advice: list[str]


class ErrorResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "detail": {
                    "code": "reference_not_found",
                    "message": "Эталон (лист A4 или линейка) не найден на фото.",
                }
            }
        }
    )

    detail: ErrorDetail
