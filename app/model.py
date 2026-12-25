"""Инференс YOLO26n и бизнес-логика замеров полки и новой книги.

Слой отвечает за:
  * ленивую загрузку весов (MODEL_PATH → weights/best.pt → weights/yolo26n.pt →
    WEIGHTS_URL → автозагрузка Ultralytics) и проверку, что модель обучена
    классам book_spine / reference_object;
  * декодирование изображения и применение EXIF-ориентации (Pillow);
  * вызов модели (Ultralytics YOLO26n) и разбор рамок;
  * калибровку масштаба по эталону (или ручной масштаб как fallback);
  * расчёт полок через чистые функции app.measurement.
"""

from __future__ import annotations

import io
import logging
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError

from . import measurement
from .config import Settings, get_settings
from .measurement import Detection
from .schemas import ShelfLineIn

logger = logging.getLogger("bookshelf.model")

BOOK_CLASS = "book_spine"
REFERENCE_CLASS = "reference_object"
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}


# --------------------------------------------------------------------------- #
# Ошибки предметной области (main.py превращает их в HTTP-ответы)
# --------------------------------------------------------------------------- #


class ShelfServiceError(Exception):
    """Ошибка с HTTP-статусом, машиночитаемым кодом и понятным сообщением."""

    def __init__(self, message: str, *, code: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class ImageDecodeError(ShelfServiceError):
    def __init__(self, message: str = "Не удалось прочитать изображение. Загрузите фото в формате JPG, PNG или WEBP.") -> None:
        super().__init__(message, code="invalid_image", status_code=422)


class ReferenceNotFoundError(ShelfServiceError):
    def __init__(
        self,
        message: str = (
            "Эталон (лист A4 или линейка) не найден на фото. Положите эталон в ту же плоскость, "
            "что и корешки, чтобы он был виден целиком, или укажите масштаб вручную (px/см)."
        ),
    ) -> None:
        super().__init__(message, code="reference_not_found", status_code=422)


class BookNotFoundError(ShelfServiceError):
    def __init__(
        self,
        message: str = (
            "Корешок книги не распознан на фото. Сфотографируйте книгу строго сверху под прямым углом: "
            "корешок в кадре, эталон рядом в той же плоскости."
        ),
    ) -> None:
        super().__init__(message, code="book_not_found", status_code=422)


class ModelNotReadyError(ShelfServiceError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="model_not_ready", status_code=503)


# --------------------------------------------------------------------------- #
# Изображение
# --------------------------------------------------------------------------- #


def decode_image(data: bytes) -> Image.Image:
    """Декодировать байты в RGB-изображение с учётом EXIF-ориентации.

    Браузер показывает фото с учётом EXIF-ориентации, поэтому сервер обязан
    работать с тем же поворотом кадра — иначе нормированные координаты линии,
    нарисованной пользователем, не совпадут с детекциями модели.
    """
    if not data:
        raise ImageDecodeError("Файл изображения пуст.")
    try:
        with Image.open(io.BytesIO(data)) as raw:
            fmt = (raw.format or "").upper()
            if fmt and fmt not in ALLOWED_IMAGE_FORMATS:
                raise ImageDecodeError(
                    f"Формат {fmt} не поддерживается. Загрузите фото в формате JPG, PNG или WEBP."
                )
            oriented = ImageOps.exif_transpose(raw)
            image = oriented.convert("RGB")
            image.load()
    except ShelfServiceError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageDecodeError() from exc
    return image


# --------------------------------------------------------------------------- #
# Анализатор
# --------------------------------------------------------------------------- #


class ShelfAnalyzer:
    """Загрузка модели и расчёты. Один экземпляр на процесс (см. get_analyzer)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model: Any = None
        self._book_class_id: int | None = None
        self._reference_class_id: int | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Загрузка весов
    # ------------------------------------------------------------------ #

    def _weights_target_path(self) -> Path:
        """Куда сохранять веса, скачанные по WEIGHTS_URL."""
        candidates = [self.settings.resolve_path(self.settings.model_path)]
        candidates.append(self.settings.resolve_path("weights/best.pt"))
        for path in candidates:
            if path.suffix.lower() in {".pt", ".onnx", ".engine"}:
                return path if path.is_absolute() else (Path.cwd() / path)
        return self.settings.resolve_path("weights/best.pt")

    def _resolve_model_path(self) -> tuple[str, str]:
        """Найти файл весов. Возвращает (путь, источник)."""
        candidates: list[tuple[Path, str]] = []
        if self.settings.model_path:
            candidates.append((self.settings.resolve_path(self.settings.model_path), "MODEL_PATH"))
        candidates.append((self.settings.resolve_path("weights/best.pt"), "weights/best.pt"))
        candidates.append((self.settings.resolve_path("weights/yolo26n.pt"), "weights/yolo26n.pt"))
        for path, source in candidates:
            if path.is_file():
                return str(path), source

        if self.settings.weights_url:
            target = self._weights_target_path()
            self._download_weights(self.settings.weights_url, target)
            return str(target), "WEIGHTS_URL"

        # Локальных весов нет — Ultralytics сам скачает базовую yolo26n.pt.
        # Она обучена на COCO, поэтому ниже сработает понятная ошибка model_not_ready.
        return "yolo26n.pt", "ultralytics-auto"

    def _download_weights(self, url: str, target: Path) -> None:
        """Скачать веса по URL (например, ассет GitHub Release) во временный файл."""
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        logger.info("Скачиваю веса из WEIGHTS_URL в %s", target)
        request = urllib.request.Request(url, headers={"User-Agent": "bookshelf-space/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=180) as response, open(tmp, "wb") as fh:
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    fh.write(chunk)
            if tmp.stat().st_size < 1024:
                raise OSError("файл весов подозрительно мал")
            tmp.replace(target)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise ModelNotReadyError(
                f"Не удалось скачать веса по WEIGHTS_URL ({exc}). Проверьте ссылку или положите best.pt в weights/."
            ) from exc

    def _load_model_locked(self) -> None:
        """Загрузить модель и определить id классов. Вызывается под self._lock."""
        if self._model is not None:
            return

        # Тяжёлый импорт torch/ultralytics — только в момент первой загрузки модели.
        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover - зависит от окружения
            raise ModelNotReadyError(
                f"Не удалось импортировать Ultralytics/PyTorch: {exc}. Установите зависимости: pip install -r requirements.txt."
            ) from exc

        started = time.perf_counter()
        path, source = self._resolve_model_path()
        try:
            model = YOLO(path)
        except Exception as exc:
            raise ModelNotReadyError(
                f"Не удалось загрузить модель «{Path(path).name}» (источник: {source}): {exc}"
            ) from exc

        names = {int(k): str(v).strip() for k, v in (getattr(model, "names", {}) or {}).items()}
        by_name = {v.lower(): k for k, v in names.items()}
        book_id = by_name.get(BOOK_CLASS)
        reference_id = by_name.get(REFERENCE_CLASS)
        if book_id is None or reference_id is None:
            raise ModelNotReadyError(
                f"Модель «{Path(path).name}» (источник: {source}) не обучена под задачу: "
                f"нужны классы {BOOK_CLASS} и {REFERENCE_CLASS}, а в ней {len(names)} других классов. "
                "Положите дообученный best.pt в weights/best.pt, задайте MODEL_PATH или WEIGHTS_URL. "
                "Обучение: python scripts/train.py."
            )

        self._model = model
        self._book_class_id = book_id
        self._reference_class_id = reference_id
        logger.info(
            "Модель загружена: %s (источник: %s), классы: %s=%d, %s=%d, %.2f с",
            path,
            source,
            BOOK_CLASS,
            book_id,
            REFERENCE_CLASS,
            reference_id,
            time.perf_counter() - started,
        )

    def warmup(self) -> bool:
        """Фоновая предзагрузка модели при старте приложения (не блокирует /health)."""
        try:
            with self._lock:
                self._load_model_locked()
            return True
        except ShelfServiceError as exc:
            logger.warning("Модель не предзагружена: %s", exc.message)
        except Exception:
            logger.exception("Непредвиденная ошибка предзагрузки модели")
        return False

    # ------------------------------------------------------------------ #
    # Инференс
    # ------------------------------------------------------------------ #

    def _infer_locked(self, image: Image.Image) -> list[Detection]:
        """Запустить YOLO и вернуть детекции только наших двух классов."""
        import numpy as np  # numpy уже приходит с Ultralytics

        width, height = image.size
        # Ultralytics ожидает BGR-массив (как после cv2.imread).
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        results = self._model.predict(
            source=bgr,
            conf=self.settings.conf,
            iou=self.settings.iou,
            imgsz=self.settings.imgsz,
            device=self.settings.device,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy()
        for box, conf, cls_id in zip(xyxy, confs, classes):
            cid = int(cls_id)
            if cid == self._book_class_id:
                name = BOOK_CLASS
            elif cid == self._reference_class_id:
                name = REFERENCE_CLASS
            else:
                continue
            x1 = min(max(float(box[0]), 0.0), float(width))
            y1 = min(max(float(box[1]), 0.0), float(height))
            x2 = min(max(float(box[2]), 0.0), float(width))
            y2 = min(max(float(box[3]), 0.0), float(height))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            detections.append(
                Detection(
                    class_id=cid,
                    class_name=name,
                    confidence=float(conf),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections

    def _detect(self, image: Image.Image) -> tuple[list[Detection], list[Detection], list[Detection]]:
        """Потокобезопасный инференс. Возвращает (все, корешки, эталоны)."""
        with self._lock:
            self._load_model_locked()
            try:
                detections = self._infer_locked(image)
            except ShelfServiceError:
                raise
            except Exception as exc:
                logger.exception("Ошибка инференса")
                raise ShelfServiceError(
                    f"Ошибка инференса модели: {exc}", code="inference_failed", status_code=500
                ) from exc
        books = [d for d in detections if d.class_name == BOOK_CLASS]
        references = [d for d in detections if d.class_name == REFERENCE_CLASS]
        return detections, books, references

    # ------------------------------------------------------------------ #
    # Калибровка масштаба
    # ------------------------------------------------------------------ #

    def _calibrate(
        self,
        references: Sequence[Detection],
        reference_cm: float,
        manual_px_per_cm: float | None,
        image_width: int,
        image_height: int,
    ) -> tuple[dict[str, Any], float, list[dict[str, Any]], list[str]]:
        """Определить px/см по эталону или вручную.

        Возвращает (reference для ответа, px_per_cm, warnings, advice).
        """
        warnings: list[dict[str, Any]] = []
        advice: list[str] = []
        ref = measurement.pick_reference(references)

        if reference_cm is None or reference_cm <= 0:
            reference_cm = self.settings.default_reference_cm

        if ref is not None:
            scale = measurement.px_per_cm_from_reference(ref.width, reference_cm)
            reference = {
                "found": True,
                "source": "yolo",
                "known_cm": measurement.round2(reference_cm),
                "bbox": [round(ref.x1, 1), round(ref.y1, 1), round(ref.x2, 1), round(ref.y2, 1)],
                "bbox_norm": [
                    round(ref.x1 / image_width, 5),
                    round(ref.y1 / image_height, 5),
                    round(ref.x2 / image_width, 5),
                    round(ref.y2 / image_height, 5),
                ],
                "confidence": measurement.round3(ref.confidence),
                "width_px": measurement.round1(ref.width),
                "px_per_cm": measurement.round3(scale),
            }
            advice.append(
                f"Масштаб откалиброван по эталону: {ref.width:.0f} px соответствуют "
                f"{measurement.fmt_cm(reference_cm)} см ({scale:.3f} px/см)."
            )
            usable_refs = [r for r in references if r.width >= measurement.MIN_REFERENCE_WIDTH_PX]
            if len(usable_refs) > 1:
                advice.append(
                    f"Найдено эталонов: {len(usable_refs)} — использован самый уверенный. "
                    "Лучше, чтобы эталон в кадре был один."
                )
            if manual_px_per_cm:
                advice.append("Ручной масштаб не использован: эталон найден на фото.")
            return reference, scale, warnings, advice

        if manual_px_per_cm is not None and manual_px_per_cm > 0:
            scale = float(manual_px_per_cm)
            reference = {
                "found": False,
                "source": "manual",
                "known_cm": None,
                "bbox": None,
                "bbox_norm": None,
                "confidence": None,
                "width_px": None,
                "px_per_cm": measurement.round3(scale),
            }
            warnings.append(
                {
                    "code": "reference_not_found",
                    "message": (
                        "Эталон не найден на фото — использован масштаб, введённый вручную. "
                        "Точность результата зависит от правильности этого значения."
                    ),
                    "shelf_index": None,
                }
            )
            advice.append(f"Использован ручной масштаб: {scale:.3f} px/см (эталон в кадре не найден).")
            return reference, scale, warnings, advice

        raise ReferenceNotFoundError()

    # ------------------------------------------------------------------ #
    # Публичные сценарии
    # ------------------------------------------------------------------ #

    def analyze_shelf(
        self,
        image_bytes: bytes,
        lines: Sequence[ShelfLineIn],
        *,
        reference_cm: float | None = None,
        manual_px_per_cm: float | None = None,
        new_book_thickness_cm: float | None = None,
    ) -> dict[str, Any]:
        """Полный расчёт по фото полки: детекция → калибровка → полки → вердикт."""
        image = decode_image(image_bytes)
        width, height = image.size
        detections, books, references = self._detect(image)

        known_cm = reference_cm if (reference_cm and reference_cm > 0) else self.settings.default_reference_cm
        reference, scale, warnings, advice = self._calibrate(
            references, known_cm, manual_px_per_cm, width, height
        )

        shelves: list[dict[str, Any]] = []
        for index, raw_line in enumerate(lines):
            line = measurement.ShelfLine(raw_line.x1, raw_line.y1, raw_line.x2, raw_line.y2)
            shelf, shelf_warnings = measurement.measure_shelf(
                index,
                line,
                books,
                scale,
                width,
                height,
                tolerance_ratio=self.settings.tolerance_ratio,
                tolerance_min_px=self.settings.tolerance_min_px,
                tilt_warning_deg=self.settings.tilt_warning_deg,
            )
            shelves.append(shelf)
            warnings.extend(shelf_warnings)

        for shelf in shelves:
            if shelf["book_count"] > 0:
                advice.append(
                    f"Полка {shelf['index'] + 1}: корешков — {shelf['book_count']}, "
                    f"занято {measurement.fmt_cm(shelf['occupied_cm'])} см, "
                    f"свободно {measurement.fmt_cm(shelf['free_cm'])} см."
                )
            else:
                advice.append(
                    f"Полка {shelf['index'] + 1}: корешки не найдены. Проведите линию по нижней кромке книг "
                    "и убедитесь, что эталон лежит в той же плоскости."
                )
        if len(shelves) > 1:
            advice.append(
                "Корешок относится к полке, если нижний центр его рамки попадает в полосу вокруг линии, "
                "а x-центр — между концами линии."
            )
        if any(w["code"] in {"line_tilted", "shelf_overfilled"} for w in warnings):
            advice.append(
                "Есть предупреждения по геометрии кадра: переснимите полку строго под прямым углом "
                "или проверьте линию и эталон."
            )
        advice.append(
            "Толщина корешка не определяет однозначно число страниц: она зависит от типа бумаги. "
            "Сервис оценивает толщину и свободное место."
        )
        advice.append(
            "Наклон камеры и перспектива искажают толщину: снимайте строго под прямым углом, "
            "эталон — в плоскости корешков."
        )

        tolerance = measurement.tolerance_px(
            height, self.settings.tolerance_ratio, self.settings.tolerance_min_px
        )

        verdict: dict[str, Any] | None = None
        if new_book_thickness_cm is not None and new_book_thickness_cm > 0 and shelves:
            # Вердикт API считается для первой полки;
            # интерфейс сравнивает толщину со свободным местом выбранной полки.
            verdict = measurement.decide_fit(new_book_thickness_cm, shelves[0]["free_cm"])

        return {
            "reference_px_per_cm": measurement.round3(scale),
            "reference": reference,
            "image_size": {"width": width, "height": height},
            "tolerance_px": round(tolerance, 1),
            "shelves": shelves,
            "detections": [measurement.detection_to_dict(d, width, height) for d in detections],
            "warnings": warnings,
            "advice": advice,
            "new_book": verdict,
        }

    def analyze_book(
        self,
        image_bytes: bytes,
        *,
        reference_cm: float | None = None,
        manual_px_per_cm: float | None = None,
    ) -> dict[str, Any]:
        """Измерить толщину корешка новой книги по фото с эталоном."""
        image = decode_image(image_bytes)
        width, height = image.size
        detections, books, references = self._detect(image)

        known_cm = reference_cm if (reference_cm and reference_cm > 0) else self.settings.default_reference_cm
        reference, scale, warnings, advice = self._calibrate(
            references, known_cm, manual_px_per_cm, width, height
        )

        if not books:
            raise BookNotFoundError()

        # В кадре с новой книгой она занимает основную часть площади корешка,
        # поэтому выбираем самый крупный корешок (при равенстве — более уверенный).
        book = max(books, key=lambda d: (d.area, d.confidence))
        thickness = book.width / scale

        if len(books) > 1:
            advice.append(
                f"Найдено корешков: {len(books)} — выбран самый крупный в кадре. "
                "Для точного замера фотографируйте одну книгу."
            )
        advice.append(f"Толщина выбранного корешка: {measurement.fmt_cm(thickness)} см.")
        advice.append(
            "Если эталон и корешок лежат на разной высоте от камеры (разная глубина), "
            "масштаб и толщина будут искажены."
        )
        advice.append(
            "Толщина корешка не определяет однозначно число страниц: она зависит от типа бумаги. "
            "Сервис оценивает толщину и свободное место."
        )

        return {
            "thickness_cm": measurement.round2(thickness),
            "reference_px_per_cm": measurement.round3(scale),
            "reference": reference,
            "book": {
                "bbox": [round(book.x1, 1), round(book.y1, 1), round(book.x2, 1), round(book.y2, 1)],
                "bbox_norm": [
                    round(book.x1 / width, 5),
                    round(book.y1 / height, 5),
                    round(book.x2 / width, 5),
                    round(book.y2 / height, 5),
                ],
                "confidence": measurement.round3(book.confidence),
                "thickness_cm": measurement.round2(thickness),
                "width_px": round(book.width, 1),
            },
            "image_size": {"width": width, "height": height},
            "detections": [measurement.detection_to_dict(d, width, height) for d in detections],
            "warnings": warnings,
            "advice": advice,
        }


# --------------------------------------------------------------------------- #
# Синглтон для FastAPI
# --------------------------------------------------------------------------- #

_analyzer: ShelfAnalyzer | None = None
_analyzer_lock = threading.Lock()


def get_analyzer() -> ShelfAnalyzer:
    """Вернуть общий экземпляр анализатора (создаётся при первом обращении)."""
    global _analyzer
    if _analyzer is None:
        with _analyzer_lock:
            if _analyzer is None:
                _analyzer = ShelfAnalyzer(get_settings())
    return _analyzer


def set_analyzer(analyzer: ShelfAnalyzer | None) -> None:
    """Подменить анализатор (используется в тестах/скриптах)."""
    global _analyzer
    _analyzer = analyzer
