"""Unit-тесты геометрии замеров, калибровки и декодирования изображений.

Все величины — в сантиметрах (см); точность — 0,01 см.

Запуск (из корня проекта):
    python -m unittest discover tests -v
    python -m unittest tests.test_measurement -v

Тесты используют стандартную библиотеку unittest, библиотеку обработки
изображений и Pydantic (без torch/Ultralytics), поэтому идут быстро и не требуют GPU.
"""

from __future__ import annotations

import io
import json
import math
import sys
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import measurement as m  # noqa: E402
from app.config import Settings  # noqa: E402
from app.model import (  # noqa: E402
    ImageDecodeError,
    ReferenceNotFoundError,
    ShelfAnalyzer,
    decode_image,
)
from app.schemas import (
    BookResponse,
    ShelfLineIn,
    ShelfResponse,
    parse_lines_json,
    parse_manual_widths_json,
)


def book(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> m.Detection:
    return m.Detection(0, "book_spine", conf, x1, y1, x2, y2)


def reference(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> m.Detection:
    return m.Detection(1, "reference_object", conf, x1, y1, x2, y2)


class CalibrationTests(unittest.TestCase):
    """px_per_cm = ширина рамки эталона (px) / известная длина эталона (см)."""

    def test_px_per_cm_from_reference(self) -> None:
        self.assertAlmostEqual(m.px_per_cm_from_reference(600.0, 21.0), 28.571428571, places=6)
        self.assertAlmostEqual(m.px_per_cm_from_reference(500.0, 50.0), 10.0)
        self.assertAlmostEqual(m.px_per_cm_from_reference(297.0, 29.7), 10.0)

    def test_px_per_cm_rejects_non_positive(self) -> None:
        for width, cm in ((0.0, 21.0), (-100.0, 21.0), (600.0, 0.0), (600.0, -29.7)):
            with self.subTest(width=width, cm=cm):
                with self.assertRaises(ValueError):
                    m.px_per_cm_from_reference(width, cm)

    def test_pick_reference_prefers_confident_wide_box(self) -> None:
        small_junk = reference(0, 0, 6, 6, conf=0.99)      # уже 8 px — не эталон
        wide_low = reference(100, 100, 500, 900, conf=0.60)
        wide_high = reference(1000, 100, 1450, 900, conf=0.92)
        chosen = m.pick_reference([small_junk, wide_low, wide_high])
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.confidence, 0.92)
        self.assertIsNone(m.pick_reference([small_junk]))
        self.assertIsNone(m.pick_reference([]))


class LineGeometryTests(unittest.TestCase):
    def test_angle(self) -> None:
        self.assertAlmostEqual(m.line_angle_deg((0, 100, 300, 100)), 0.0)
        self.assertAlmostEqual(m.line_angle_deg((100, 0, 100, 300)), 90.0)
        self.assertAlmostEqual(m.line_angle_deg((0, 0, 100, 100)), 45.0)
        # Наклон вниз-вверх тоже измеряется по модулю.
        self.assertAlmostEqual(m.line_angle_deg((0, 200, 100, 100)), 45.0)
        self.assertAlmostEqual(m.line_angle_deg((50, 50, 50, 50)), 0.0)

    def test_line_y_at_x(self) -> None:
        line = (100.0, 700.0, 600.0, 750.0)
        self.assertAlmostEqual(m.line_y_at_x(line, 100.0), 700.0)
        self.assertAlmostEqual(m.line_y_at_x(line, 600.0), 750.0)
        self.assertAlmostEqual(m.line_y_at_x(line, 350.0), 725.0)
        # Вертикальная линия: возвращается середина отрезка.
        self.assertAlmostEqual(m.line_y_at_x((100.0, 600.0, 100.0, 800.0), 100.0), 700.0)

    def test_tolerance(self) -> None:
        # tolerance = max(10 px, 2 % высоты изображения)
        self.assertAlmostEqual(m.tolerance_px(1000), 20.0)
        self.assertAlmostEqual(m.tolerance_px(3060), 61.2)
        self.assertAlmostEqual(m.tolerance_px(400), 10.0)          # 2% = 8 < 10 → 10
        self.assertAlmostEqual(m.tolerance_px(500), 10.0)          # ровно 10
        self.assertAlmostEqual(m.tolerance_px(1000, ratio=0.05), 50.0)
        self.assertAlmostEqual(m.tolerance_px(100, ratio=0.0, min_px=10), 10.0)


class BookSelectionTests(unittest.TestCase):
    """Книга на полке: нижний центр в полосе ±tolerance и x-центр между x1..x2."""

    def setUp(self) -> None:
        # 1000×1000 px; tolerance = max(10, 0.02*1000) = 20 px.
        self.width = 1000
        self.height = 1000
        self.line = [100.0, 700.0, 600.0, 700.0]

    def select(self, books: list[m.Detection], line: list[float] | None = None) -> list[m.Detection]:
        chosen, _ = m.select_books_for_shelf(books, line or self.line, self.height)
        return chosen

    def test_bottom_center_inside_band(self) -> None:
        inside = book(120, 400, 180, 720)        # y2 = 720, |720-700| = 20 = tolerance → входит
        too_low = book(250, 400, 310, 721)       # 21 px ниже линии → не входит
        too_high = book(400, 100, 460, 679)      # 21 px выше линии → не входит
        self.assertEqual([b.x_center for b in self.select([inside, too_low, too_high])], [150.0])

    def test_x_center_must_be_between_endpoints(self) -> None:
        left_out = book(40, 400, 100, 700)       # x_center = 70 < 100
        left_edge = book(70, 400, 130, 700)      # x_center = 100 — на границе, входит
        right_edge = book(570, 400, 630, 700)    # x_center = 600 — на границе, входит
        right_out = book(610, 400, 670, 700)     # x_center = 640 > 600
        chosen = self.select([right_out, left_out, right_edge, left_edge])
        self.assertEqual([b.x_center for b in chosen], [100.0, 600.0])

    def test_books_sorted_left_to_right(self) -> None:
        a = book(420, 400, 480, 700)
        b = book(150, 400, 210, 700)
        c = book(280, 400, 340, 700)
        self.assertEqual([x.x_center for x in self.select([a, b, c])], [180.0, 310.0, 450.0])

    def test_tilted_line_uses_y_at_book_center(self) -> None:
        # Линия: (100,700) → (600,740); угол ≈ 4.57°, tolerance = 20 px.
        tilted = [100.0, 700.0, 600.0, 740.0]
        # При cx=350 линия на y=720: книга с y2=735 (|15| ≤ 20) входит.
        on_line = book(320, 400, 380, 735)
        # При cx=450 линия на y=728: книга с y2=749 (|21| > 20) уже не входит.
        off_line = book(420, 400, 480, 749)
        self.assertEqual([b.x_center for b in self.select([on_line, off_line], tilted)], [350.0])

    def test_reversed_endpoints_are_ok(self) -> None:
        # Пользователь мог провести линию справа налево: x1 > x2.
        reversed_line = [600.0, 700.0, 100.0, 700.0]
        inside = book(280, 400, 340, 700)
        self.assertEqual(len(self.select([inside], reversed_line)), 1)

    def test_vertical_line_has_no_width(self) -> None:
        vertical = [300.0, 400.0, 300.0, 900.0]
        self.assertEqual(self.select([book(280, 400, 320, 700)], vertical), [])


class MeasureShelfTests(unittest.TestCase):
    W = 1000
    H = 1000

    def test_basic_measurement(self) -> None:
        # width_px = 500 → при 20 px/см ширина полки 25 см.
        line = m.ShelfLine(0.1, 0.7, 0.6, 0.7)
        books = [
            book(110, 400, 190, 700),   # 80 px → 4.0 см
            book(210, 350, 330, 700),   # 120 px → 6.0 см
            book(350, 420, 410, 700),   # 60 px → 3.0 см
            book(500, 400, 560, 740),   # на другой полке (y2=740, |40| > 20) — не считается
        ]
        shelf, warnings = m.measure_shelf(0, line, books, px_per_cm=20.0, image_width=self.W, image_height=self.H)

        self.assertEqual(shelf["book_count"], 3)
        self.assertEqual([b["index"] for b in shelf["books"]], [1, 2, 3])
        self.assertEqual([b["thickness_cm"] for b in shelf["books"]], [4.0, 6.0, 3.0])
        self.assertAlmostEqual(shelf["width_px"], 500.0)
        self.assertEqual(shelf["width_cm"], 25.0)
        self.assertEqual(shelf["occupied_cm"], 13.0)
        self.assertEqual(shelf["free_cm"], 12.0)
        self.assertFalse(shelf["overfilled"])
        self.assertEqual(shelf["line_angle_deg"], 0.0)
        self.assertEqual(warnings, [])
        self.assertIsNone(shelf["warning"])
        # Сумма сходится: ширина − занято = свободно.
        self.assertAlmostEqual(shelf["width_cm"] - shelf["occupied_cm"], shelf["free_cm"], places=6)

    def test_empty_shelf_is_warned(self) -> None:
        line = m.ShelfLine(0.1, 0.7, 0.6, 0.7)
        shelf, warnings = m.measure_shelf(0, line, [], px_per_cm=20.0, image_width=self.W, image_height=self.H)
        self.assertEqual(shelf["book_count"], 0)
        self.assertEqual(shelf["occupied_cm"], 0.0)
        self.assertEqual(shelf["free_cm"], 25.0)
        self.assertEqual([w["code"] for w in warnings], ["empty_shelf"])
        self.assertIsNotNone(shelf["warning"])

    def test_tilt_over_10_degrees_is_warned(self) -> None:
        # dx = 400, dy = 80 → atan(0.2) ≈ 11.31° > 10°
        line = m.ShelfLine(0.1, 0.7, 0.5, 0.78)
        shelf, warnings = m.measure_shelf(1, line, [], px_per_cm=20.0, image_width=self.W, image_height=self.H)
        codes = [w["code"] for w in warnings]
        self.assertIn("line_tilted", codes)
        tilted = next(w for w in warnings if w["code"] == "line_tilted")
        self.assertIn("11.3°", tilted["message"])
        self.assertIn("полки 2", tilted["message"])
        self.assertEqual(tilted["shelf_index"], 1)
        self.assertIn("наклонена", shelf["warning"])
        self.assertGreater(shelf["line_angle_deg"], 10.0)
        # Ширина полки — горизонтальная проекция: 400 px / 20 = 20 см.
        self.assertEqual(shelf["width_cm"], 20.0)

    def test_tilt_exactly_10_degrees_not_warned(self) -> None:
        # Линия под 10°: dx=0.5*W=500 px, dy = 500*tan(10°) ≈ 88.163 px.
        dy_norm = (500.0 * math.tan(math.radians(10.0))) / self.H
        line = m.ShelfLine(0.1, 0.6, 0.6, 0.6 + dy_norm)
        _shelf, warnings = m.measure_shelf(0, line, [], px_per_cm=20.0, image_width=self.W, image_height=self.H)
        self.assertNotIn("line_tilted", [w["code"] for w in warnings])

    def test_overfilled_shelf_clamps_free_to_zero(self) -> None:
        # width = 100 px = 10 см (10 px/см); книги 6.0 + 4.5 = 10.5 см.
        line = m.ShelfLine(0.1, 0.7, 0.2, 0.7)
        books = [book(120, 400, 180, 700), book(160, 400, 205, 700)]  # cx = 150 и 182.5 — внутри линии
        shelf, warnings = m.measure_shelf(0, line, books, px_per_cm=10.0, image_width=self.W, image_height=self.H)
        self.assertEqual(shelf["width_cm"], 10.0)
        self.assertEqual(shelf["occupied_cm"], 10.5)
        self.assertEqual(shelf["free_cm"], 0.0)
        self.assertTrue(shelf["overfilled"])
        self.assertEqual([w["code"] for w in warnings], ["shelf_overfilled"])
        self.assertIn("10.5", warnings[0]["message"])
        self.assertIn("10", warnings[0]["message"])
        self.assertIn("см", warnings[0]["message"])

    def test_rounding_to_hundredth_keeps_displayed_identity(self) -> None:
        # width = 100.04 px / 1 = 100.04 см; книги 60.0 px → 60 см и 40.06 px → 40.06 см.
        # Сумма показанных толщин 100.06 > 100.04 — честно помечаем overfilled, свободно 0.
        line = m.ShelfLine(0.1, 0.7, 0.20004, 0.7)
        books = [book(110, 400, 170, 700), book(150, 400, 190.06, 700)]
        shelf, warnings = m.measure_shelf(0, line, books, px_per_cm=1.0, image_width=self.W, image_height=self.H)
        self.assertEqual([b["thickness_cm"] for b in shelf["books"]], [60.0, 40.06])
        self.assertEqual(shelf["width_cm"], 100.04)
        self.assertEqual(shelf["occupied_cm"], 100.06)
        self.assertEqual(shelf["free_cm"], 0.0)
        self.assertTrue(shelf["overfilled"])
        self.assertIn("shelf_overfilled", [w["code"] for w in warnings])

    def test_occupied_equals_sum_of_displayed_thicknesses(self) -> None:
        # width = 100 px / 3 = 33.333… → 33.33 см; книги 10 px → 3.33 см каждая.
        # Занято = 3.33 + 3.33 = 6.66 (сумма показанных толщин), свободно = 33.33 − 6.66 = 26.67.
        line = m.ShelfLine(0.1, 0.7, 0.2, 0.7)
        books = [book(120, 400, 130, 700), book(160, 400, 170, 700)]
        shelf, warnings = m.measure_shelf(0, line, books, px_per_cm=3.0, image_width=self.W, image_height=self.H)
        self.assertEqual(shelf["width_cm"], 33.33)
        self.assertEqual([b["thickness_cm"] for b in shelf["books"]], [3.33, 3.33])
        self.assertEqual(shelf["occupied_cm"], 6.66)
        self.assertEqual(shelf["free_cm"], 26.67)
        self.assertFalse(shelf["overfilled"])
        self.assertNotIn("shelf_overfilled", [w["code"] for w in warnings])
        self.assertAlmostEqual(shelf["width_cm"] - shelf["occupied_cm"], shelf["free_cm"], places=6)
        self.assertAlmostEqual(sum(b["thickness_cm"] for b in shelf["books"]), shelf["occupied_cm"], places=6)

    def test_invalid_scale_raises(self) -> None:
        with self.assertRaises(ValueError):
            m.measure_shelf(0, m.ShelfLine(0.1, 0.7, 0.5, 0.7), [], 0.0, self.W, self.H)

    def test_manual_width_overrides_width_and_free(self) -> None:
        line = m.ShelfLine(0.1, 0.7, 0.6, 0.7)
        books = [book(110, 400, 190, 700), book(210, 350, 330, 700)]  # 4 + 6 = 10 см
        shelf, warnings = m.measure_shelf(
            0, line, books, px_per_cm=20.0, image_width=self.W, image_height=self.H,
            manual_width_cm=35.5,
        )
        self.assertEqual(shelf["width_source"], "manual")
        self.assertEqual(shelf["width_cm"], 35.5)
        self.assertEqual(shelf["occupied_cm"], 10.0)
        self.assertEqual(shelf["free_cm"], 25.5)
        self.assertFalse(shelf["overfilled"])
        self.assertEqual(warnings, [])

    def test_manual_width_smaller_than_occupied_is_overfilled(self) -> None:
        line = m.ShelfLine(0.1, 0.7, 0.6, 0.7)
        books = [book(110, 400, 190, 700), book(210, 350, 330, 700)]  # 10 см
        shelf, warnings = m.measure_shelf(
            1, line, books, px_per_cm=20.0, image_width=self.W, image_height=self.H,
            manual_width_cm=8.0,
        )
        self.assertEqual(shelf["width_source"], "manual")
        self.assertEqual(shelf["width_cm"], 8.0)
        self.assertEqual(shelf["free_cm"], 0.0)
        self.assertTrue(shelf["overfilled"])
        self.assertIn("shelf_overfilled", [w["code"] for w in warnings])

    def test_auto_width_source(self) -> None:
        line = m.ShelfLine(0.1, 0.7, 0.6, 0.7)
        shelf, _ = m.measure_shelf(0, line, [], px_per_cm=20.0, image_width=self.W, image_height=self.H)
        self.assertEqual(shelf["width_source"], "auto")
        self.assertEqual(shelf["width_cm"], 25.0)

    def test_manual_width_must_be_positive(self) -> None:
        line = m.ShelfLine(0.1, 0.7, 0.6, 0.7)
        for bad in (0.0, -5.0):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    m.measure_shelf(
                        0, line, [], px_per_cm=20.0, image_width=self.W, image_height=self.H,
                        manual_width_cm=bad,
                    )

    def test_detection_to_dict_norm(self) -> None:
        det = book(100, 200, 300, 500, conf=0.87654)
        data = m.detection_to_dict(det, 1000, 1000)
        self.assertEqual(data["class_name"], "book_spine")
        self.assertEqual(data["confidence"], 0.877)
        self.assertEqual(data["bbox"], [100, 200, 300, 500])
        self.assertEqual(data["bbox_norm"], [0.1, 0.2, 0.3, 0.5])


class FitTests(unittest.TestCase):
    def test_fits_when_thickness_not_greater_than_free(self) -> None:
        verdict = m.decide_fit(2.0, 2.5)
        self.assertTrue(verdict["fits"])
        self.assertEqual(verdict["thickness_cm"], 2.0)
        self.assertEqual(verdict["free_cm"], 2.5)
        self.assertEqual(verdict["message"], "Поместится: 2 см ≤ 2.5 см свободного места.")

    def test_equal_rounds_to_fit(self) -> None:
        verdict = m.decide_fit(2.444, 2.446)
        self.assertEqual(verdict["thickness_cm"], 2.44)
        self.assertEqual(verdict["free_cm"], 2.45)
        self.assertTrue(verdict["fits"])

    def test_does_not_fit(self) -> None:
        verdict = m.decide_fit(3.0, 2.99)
        self.assertFalse(verdict["fits"])
        self.assertEqual(verdict["message"], "Не поместится: 3 см > 2.99 см свободного места.")

    def test_exact_equality_fits(self) -> None:
        self.assertTrue(m.decide_fit(2.5, 2.5)["fits"])

    def test_negative_free_is_clamped(self) -> None:
        verdict = m.decide_fit(1.0, -0.5)
        self.assertEqual(verdict["free_cm"], 0.0)
        self.assertFalse(verdict["fits"])

    def test_fmt_cm(self) -> None:
        self.assertEqual(m.fmt_cm(20.0), "20")
        self.assertEqual(m.fmt_cm(2.5), "2.5")
        self.assertEqual(m.fmt_cm(2.456), "2.46")
        self.assertEqual(m.fmt_cm(0.0), "0")


class CalibrateServiceTests(unittest.TestCase):
    """Приоритет эталона и fallback на ручной масштаб (без запуска нейросети)."""

    def setUp(self) -> None:
        self.analyzer = ShelfAnalyzer(Settings())

    def test_reference_found_overrides_manual_scale(self) -> None:
        refs = [reference(1000, 300, 1600, 1900, conf=0.91)]  # ширина 600 px
        reference_out, scale, warnings, advice = self.analyzer._calibrate(
            refs, 21.0, 9.99, 4080, 3060
        )
        self.assertAlmostEqual(scale, 600.0 / 21.0)
        self.assertTrue(reference_out["found"])
        self.assertEqual(reference_out["source"], "yolo")
        self.assertEqual(reference_out["known_cm"], 21.0)
        self.assertEqual(reference_out["width_px"], 600.0)
        self.assertEqual(reference_out["px_per_cm"], round(600.0 / 21.0, 3))
        self.assertEqual(warnings, [])
        self.assertTrue(any("Ручной масштаб не использован" in a for a in advice))
        self.assertTrue(any("28.571 px/см" in a for a in advice))

    def test_manual_scale_fallback_when_no_reference(self) -> None:
        reference_out, scale, warnings, advice = self.analyzer._calibrate(
            [], 21.0, 28.6, 4080, 3060
        )
        self.assertAlmostEqual(scale, 28.6)
        self.assertFalse(reference_out["found"])
        self.assertEqual(reference_out["source"], "manual")
        self.assertIsNone(reference_out["bbox"])
        self.assertIsNone(reference_out["known_cm"])
        self.assertEqual([w["code"] for w in warnings], ["reference_not_found"])
        self.assertTrue(any("28.600 px/см" in a for a in advice))

    def test_no_reference_and_no_manual_scale_raises(self) -> None:
        with self.assertRaises(ReferenceNotFoundError) as ctx:
            self.analyzer._calibrate([], 21.0, None, 4080, 3060)
        self.assertEqual(ctx.exception.code, "reference_not_found")
        self.assertEqual(ctx.exception.status_code, 422)
        self.assertIn("Эталон", ctx.exception.message)

    def test_tiny_reference_box_is_ignored(self) -> None:
        with self.assertRaises(ReferenceNotFoundError):
            self.analyzer._calibrate([reference(10, 10, 15, 15, conf=0.99)], 21.0, None, 1000, 1000)

    def test_reference_cm_none_uses_default_21(self) -> None:
        refs = [reference(0, 0, 420, 800, conf=0.9)]
        reference_out, scale, _warnings, _advice = self.analyzer._calibrate(refs, None, None, 1000, 1000)
        self.assertEqual(reference_out["known_cm"], 21.0)
        self.assertAlmostEqual(scale, 20.0)


class DecodeImageTests(unittest.TestCase):
    def test_png_roundtrip(self) -> None:
        buffer = io.BytesIO()
        Image.new("RGB", (30, 20), (200, 30, 40)).save(buffer, "PNG")
        image = decode_image(buffer.getvalue())
        self.assertEqual(image.size, (30, 20))
        self.assertEqual(image.mode, "RGB")
        r, g, b = image.getpixel((5, 5))
        self.assertGreater(r, 150)
        self.assertLess(g, 80)

    def test_exif_orientation_is_applied(self) -> None:
        buffer = io.BytesIO()
        exif = Image.Exif()
        exif[0x0112] = 6  # поворот на 90° по часовой (типичное фото с телефона)
        Image.new("RGB", (40, 30), (10, 120, 220)).save(buffer, "JPEG", exif=exif)
        image = decode_image(buffer.getvalue())
        self.assertEqual(image.size, (30, 40))

    def test_invalid_bytes(self) -> None:
        with self.assertRaises(ImageDecodeError) as ctx:
            decode_image(b"this is definitely not an image")
        self.assertEqual(ctx.exception.code, "invalid_image")
        self.assertEqual(ctx.exception.status_code, 422)

    def test_empty_bytes(self) -> None:
        with self.assertRaises(ImageDecodeError) as ctx:
            decode_image(b"")
        self.assertEqual(ctx.exception.code, "invalid_image")

    def test_unsupported_format_gif(self) -> None:
        buffer = io.BytesIO()
        Image.new("RGB", (16, 16), (1, 2, 3)).save(buffer, "GIF")
        with self.assertRaises(ImageDecodeError) as ctx:
            decode_image(buffer.getvalue())
        self.assertIn("GIF", ctx.exception.message)


class LinesInputTests(unittest.TestCase):
    def test_valid_json(self) -> None:
        lines = parse_lines_json('[{"x1":0.05,"y1":0.68,"x2":0.62,"y2":0.68}]')
        self.assertEqual(len(lines), 1)
        self.assertIsInstance(lines[0], ShelfLineIn)
        self.assertAlmostEqual(lines[0].x2, 0.62)

    def test_multiple_lines(self) -> None:
        raw = json.dumps(
            [
                {"x1": 0.05, "y1": 0.68, "x2": 0.62, "y2": 0.68},
                {"x1": 0.05, "y1": 0.30, "x2": 0.40, "y2": 0.30},
            ]
        )
        self.assertEqual(len(parse_lines_json(raw)), 2)

    def test_errors_are_polite(self) -> None:
        cases = {
            "": "пустое",
            "не json": "корректной JSON-строкой",
            "{}": "непустым массивом",
            "[]": "непустым массивом",
            '[{"x1":0.1,"y1":0.7,"x2":0.5}]': "Линия 1",
            '[{"x1":0.1,"y1":0.7,"x2":1.5,"y2":0.7}]': "x2",
            '[{"x1":0.1,"y1":0.7,"x2":0.1,"y2":0.7}]': "разнесены по горизонтали",
            '[{"x1":0.1,"y1":0.7,"x2":0.105,"y2":0.7}]': "разнесены по горизонтали",
            '[{"x1":0.1,"y1":0.7,"x2":0.5,"y2":0.7}, "oops"]': "Линия 2",
        }
        for raw, fragment in cases.items():
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as ctx:
                    parse_lines_json(raw)
                self.assertIn(fragment, str(ctx.exception))

    def test_line_with_zero_span_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_lines_json('[{"x1":0.3,"y1":0.7,"x2":0.3,"y2":0.7}]')


class ManualWidthsInputTests(unittest.TestCase):
    def test_empty_means_auto(self) -> None:
        self.assertIsNone(parse_manual_widths_json(None, 1))
        self.assertIsNone(parse_manual_widths_json("", 1))
        self.assertIsNone(parse_manual_widths_json("   ", 1))

    def test_valid_values_and_null(self) -> None:
        self.assertEqual(parse_manual_widths_json("[null, 75.5]", 2), [None, 75.5])
        self.assertEqual(parse_manual_widths_json("[42]", 1), [42.0])
        self.assertEqual(parse_manual_widths_json("[35.567]", 1), [35.57])

    def test_errors_are_polite(self) -> None:
        cases = {
            ("не json", 1): "JSON-строкой",
            ("{}", 1): "непустым массивом",
            ("[]", 1): "непустым массивом",
            ("[10, 20]", 1): "столько же",
            ("[10, 20]", 3): "столько же",
            ("[true]", 1): "числом или null",
            ('["50"]', 1): "числом или null",
            ("[0.1]", 1): "от 0.5 до 1000",
            ("[1001]", 1): "от 0.5 до 1000",
        }
        for (raw, count), fragment in cases.items():
            with self.subTest(raw=raw, count=count):
                with self.assertRaises(ValueError) as ctx:
                    parse_manual_widths_json(raw, count)
                self.assertIn(fragment, str(ctx.exception))


def png_bytes(width: int = 1000, height: int = 1000) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (240, 240, 240)).save(buffer, "PNG")
    return buffer.getvalue()


class BookMeasurementTests(unittest.TestCase):
    def test_measure_book_spines_left_to_right(self) -> None:
        books = [
            book(450, 100, 500, 900, 0.95),  # 50 px → 5 см; справа
            book(100, 100, 160, 800, 0.90),  # 60 px → 6 см; слева
        ]
        measured = m.measure_book_spines(books, px_per_cm=10.0, image_width=1000, image_height=1000)
        self.assertEqual([b["index"] for b in measured], [1, 2])
        self.assertEqual([b["thickness_cm"] for b in measured], [6.0, 5.0])
        self.assertEqual([b["bbox"][0] for b in measured], [100, 450])
        self.assertEqual(measured[0]["width_px"], 60.0)

    def test_measure_book_spines_requires_positive_scale(self) -> None:
        with self.assertRaises(ValueError):
            m.measure_book_spines([], 0.0, 1000, 1000)

    def test_analyze_book_returns_all_books_and_primary(self) -> None:
        analyzer = ShelfAnalyzer(Settings())
        ref = reference(700, 50, 910, 600, conf=0.95)  # 210 px / 21 см = 10 px/см
        left = book(100, 200, 160, 800, 0.90)          # 60 px → 6 см
        right = book(400, 150, 500, 950, 0.97)         # 100 px → 10 см (крупнее)
        analyzer._detect = lambda image: ([ref, left, right], [left, right], [ref])  # type: ignore[method-assign]

        result = analyzer.analyze_book(png_bytes(), reference_cm=21.0)
        self.assertEqual(result["book_count"], 2)
        self.assertEqual([b["index"] for b in result["books"]], [1, 2])
        self.assertEqual([b["thickness_cm"] for b in result["books"]], [6.0, 10.0])
        self.assertEqual(result["thickness_cm"], 10.0)
        self.assertEqual(result["book"]["index"], 2)
        self.assertEqual(result["book"]["thickness_cm"], 10.0)
        self.assertTrue(any("Найдено корешков: 2" in a for a in result["advice"]))
        response = BookResponse.model_validate(result)
        self.assertEqual(len(response.books), 2)
        self.assertEqual(response.book.index, 2)


class AnalyzeShelfFlowTests(unittest.TestCase):
    def test_only_book_spines_count_as_occupied_and_manual_width_works(self) -> None:
        analyzer = ShelfAnalyzer(Settings())
        ref = reference(700, 50, 910, 1050, conf=0.95)   # 210 px / 21 см = 10 px/см
        first = book(100, 300, 150, 700, 0.90)           # 50 px → 5 см
        second = book(200, 300, 280, 700, 0.92)          # 80 px → 8 см
        # Эталон (class reference_object) не должен попадать в «занято».
        analyzer._detect = lambda image: ([ref, first, second], [first, second], [ref])  # type: ignore[method-assign]

        line = ShelfLineIn(x1=0.1, y1=0.7, x2=0.6, y2=0.7)
        result = analyzer.analyze_shelf(
            png_bytes(), [line, line], reference_cm=21.0, manual_widths_cm=[None, 30.0]
        )
        self.assertEqual(len(result["shelves"]), 2)
        auto_shelf, manual_shelf = result["shelves"]
        self.assertEqual(auto_shelf["occupied_cm"], 13.0)  # только 5 + 8 см, без A4
        self.assertEqual(auto_shelf["width_cm"], 50.0)
        self.assertEqual(auto_shelf["free_cm"], 37.0)
        self.assertEqual(auto_shelf["width_source"], "auto")
        self.assertEqual(manual_shelf["width_cm"], 30.0)
        self.assertEqual(manual_shelf["free_cm"], 17.0)
        self.assertEqual(manual_shelf["width_source"], "manual")
        self.assertTrue(any("лист A4 (эталон) в него не входит" in a for a in result["advice"]))
        response = ShelfResponse.model_validate(result)
        self.assertEqual(response.shelves[1].width_source, "manual")


class EndToEndGeometryTests(unittest.TestCase):
    """Сквозной сценарий без нейросети: те же функции, что вызывает /predict_shelf."""

    def test_shelf_scenario(self) -> None:
        width, height = 4080, 3060
        refs = [reference(2600, 1300, 3440, 2100, conf=0.94)]  # 840 px / 21 см
        scale = m.px_per_cm_from_reference(m.pick_reference(refs).width, 21.0)
        self.assertAlmostEqual(scale, 40.0, places=6)

        # Линия по нижней кромке корешков: x 5%..62%, y ≈ 0.67.
        line = m.ShelfLine(0.05, 0.67, 0.62, 0.67)
        line_px = m.line_to_px(line, width, height)
        self.assertAlmostEqual(line_px[3], 0.67 * height)
        tol = m.tolerance_px(height)
        self.assertAlmostEqual(tol, 61.2)

        y2 = round(0.67 * height)  # нижняя кромка книг точно на линии
        books = [
            book(300, 1300, 420, y2, 0.91),      # 120 px → 3.0 см
            book(460, 1250, 640, y2, 0.93),      # 180 px → 4.5 см
            book(700, 1400, 790, y2 + tol, 0.8),  # 90 px → 2.25 см; y2 на границе допуска
            book(900, 1400, 1000, y2 + tol + 1, 0.8),  # ниже допуска → мимо
        ]
        shelf, warnings = m.measure_shelf(0, line, books, scale, width, height)
        self.assertEqual(shelf["book_count"], 3)
        self.assertEqual([b["thickness_cm"] for b in shelf["books"]], [3.0, 4.5, 2.25])
        self.assertEqual(shelf["occupied_cm"], 9.75)
        expected_width = round(m.line_horizontal_px(line_px) / scale, 2)
        self.assertEqual(shelf["width_cm"], expected_width)
        self.assertEqual(shelf["free_cm"], round(expected_width - 9.75, 2))
        self.assertFalse(shelf["overfilled"])
        self.assertEqual(warnings, [])

        verdict = m.decide_fit(2.5, shelf["free_cm"])
        self.assertTrue(verdict["fits"])
        self.assertFalse(m.decide_fit(shelf["free_cm"] + 1.0, shelf["free_cm"])["fits"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
