"""Точка входа FastAPI: REST API + раздача статики (index.html, styles.css, app.js).

Запуск:  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
Документация API (Swagger): http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import STATIC_DIR, Settings, get_settings
from .model import ShelfServiceError, get_analyzer
from .schemas import (
    BookResponse,
    ErrorResponse,
    ShelfResponse,
    parse_lines_json,
    parse_manual_widths_json,
)

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("bookshelf.api")

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    413: {"model": ErrorResponse, "description": "Файл слишком большой"},
    422: {"model": ErrorResponse, "description": "Ошибка валидации или эталон/корешок не найден"},
    503: {"model": ErrorResponse, "description": "Модель не обучена или не загружена"},
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Прогреваем модель в фоне: /health отвечает сразу, первый запрос ждёт загрузку."""
    logger.info("Старт сервиса «Корешок» v%s", __version__)
    threading.Thread(target=get_analyzer().warmup, name="model-warmup", daemon=True).start()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="Корешок — Bookshelf Space API",
        version=__version__,
        description=(
            "Детектирование книжных корешков на фото полки (YOLO26n), калибровка масштаба "
            "по листу A4 и оценка занятого/свободного места в сантиметрах."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ #
    # Обработчики ошибок: единый формат {"detail": {"code", "message"}}
    # ------------------------------------------------------------------ #

    @application.exception_handler(ShelfServiceError)
    async def handle_service_error(_: Request, exc: ShelfServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": {"code": exc.code, "message": exc.message}},
        )

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Частые сообщения Pydantic переводим, чтобы ошибка была понятна пользователю.
        translations = {
            "Field required": "обязательное поле",
            "Input should be a valid number": "должно быть числом",
            "Input should be a valid number, unable to parse string as a number": "должно быть числом",
            "Input should be a valid string": "должно быть строкой",
            "Input should be greater than or equal to 0": "должно быть ≥ 0",
            "Input should be less than or equal to 1": "должно быть ≤ 1",
        }
        parts: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(x) for x in err.get("loc", ()) if x not in {"body", "query", "path"})
            msg = str(err.get("msg", "некорректное значение"))
            parts.append(f"{loc or 'запрос'}: {translations.get(msg, msg)}")
        return JSONResponse(
            status_code=422,
            content={
                "detail": {
                    "code": "validation_error",
                    "message": "Некорректные параметры запроса — " + "; ".join(parts[:4]),
                }
            },
        )

    # ------------------------------------------------------------------ #
    # Вспомогательные функции
    # ------------------------------------------------------------------ #

    async def read_upload(file: UploadFile, cfg: Settings) -> bytes:
        limit = cfg.max_upload_bytes
        data = await file.read(limit + 1)
        await file.close()
        if not data:
            raise ShelfServiceError("Файл изображения пуст.", code="empty_file", status_code=422)
        if len(data) > limit:
            raise ShelfServiceError(
                f"Файл больше {cfg.max_upload_mb} МБ. Уменьшите фото или сожмите его перед загрузкой.",
                code="file_too_large",
                status_code=413,
            )
        return data

    def check_optional_params(
        reference_cm: float | None,
        manual_px_per_cm: float | None,
        new_book_thickness_cm: float | None = None,
    ) -> None:
        if reference_cm is not None and not (0.5 <= reference_cm <= 500.0):
            raise ShelfServiceError(
                "reference_cm должен быть в диапазоне 0.5…500 см (A4: 21 — портрет, 29.7 — альбом).",
                code="invalid_reference_cm",
            )
        if manual_px_per_cm is not None and not (0.1 <= manual_px_per_cm <= 10000.0):
            raise ShelfServiceError(
                "manual_px_per_cm должен быть в диапазоне 0.1…10000 px/см (например, 40 px/см для A4 шириной 840 px).",
                code="invalid_manual_scale",
            )
        if new_book_thickness_cm is not None and not (0.01 <= new_book_thickness_cm <= 100.0):
            raise ShelfServiceError(
                "new_book_thickness_cm должен быть в диапазоне 0.01…100 см.", code="invalid_book_thickness"
            )

    # ------------------------------------------------------------------ #
    # Эндпоинты
    # ------------------------------------------------------------------ #

    @application.get("/health", summary="Проверка живости сервиса", tags=["service"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post(
        "/predict_shelf",
        response_model=ShelfResponse,
        responses=ERROR_RESPONSES,
        summary="Измерить полку: ширина, занято, свободно",
        tags=["measurements"],
    )
    async def predict_shelf(
        image: UploadFile = File(..., description="Фото полки (JPG, PNG или WEBP)"),
        lines: str = Form(
            ...,
            description='JSON-массив линий: [{"x1":0.05,"y1":0.63,"x2":0.7,"y2":0.63}] (координаты 0..1)',
            examples=['[{"x1":0.05,"y1":0.68,"x2":0.62,"y2":0.68}]'],
        ),
        reference_cm: float | None = Form(
            None,
            description="Известная ширина эталона в кадре (по горизонтали), см. По умолчанию 21 (A4 портрет).",
        ),
        manual_px_per_cm: float | None = Form(
            None,
            description="Ручной масштаб, px/см. Используется только если эталон не найден моделью.",
        ),
        new_book_thickness_cm: float | None = Form(
            None,
            description="Толщина новой книги, см. Если передана — в ответе будет вердикт new_book для первой полки.",
        ),
        manual_shelf_widths_cm: str | None = Form(
            None,
            description=(
                'JSON-массив ручных длин полок в см по порядку линий: [null, 75.5]. '
                "null — автоматический расчёт по масштабу."
            ),
            examples=['[null, 75.5]'],
        ),
    ) -> ShelfResponse:
        """Детекция корешков и эталона, калибровка px/см и расчёт по каждой линии."""
        cfg = get_settings()
        data = await read_upload(image, cfg)
        try:
            parsed_lines = parse_lines_json(lines)
        except ValueError as exc:
            raise ShelfServiceError(str(exc), code="invalid_lines", status_code=422) from exc
        try:
            manual_widths = parse_manual_widths_json(manual_shelf_widths_cm, len(parsed_lines))
        except ValueError as exc:
            raise ShelfServiceError(str(exc), code="invalid_shelf_width", status_code=422) from exc
        check_optional_params(reference_cm, manual_px_per_cm, new_book_thickness_cm)

        result = await run_in_threadpool(
            get_analyzer().analyze_shelf,
            data,
            parsed_lines,
            reference_cm=reference_cm,
            manual_px_per_cm=manual_px_per_cm,
            new_book_thickness_cm=new_book_thickness_cm,
            manual_widths_cm=manual_widths,
        )
        return ShelfResponse.model_validate(result)

    @application.post(
        "/predict_book",
        response_model=BookResponse,
        responses=ERROR_RESPONSES,
        summary="Измерить толщину корешка новой книги",
        tags=["measurements"],
    )
    async def predict_book(
        image: UploadFile = File(..., description="Фото корешка новой книги с эталоном (JPG, PNG или WEBP)"),
        reference_cm: float | None = Form(
            None,
            description="Известная ширина эталона в кадре (по горизонтали), см. По умолчанию 21 (A4 портрет).",
        ),
        manual_px_per_cm: float | None = Form(
            None,
            description="Ручной масштаб, px/см. Используется только если эталон не найден моделью.",
        ),
    ) -> BookResponse:
        """Масштаб по листу A4 → толщина каждого найденного корешка (основной — самый крупный)."""
        cfg = get_settings()
        data = await read_upload(image, cfg)
        check_optional_params(reference_cm, manual_px_per_cm)

        result = await run_in_threadpool(
            get_analyzer().analyze_book,
            data,
            reference_cm=reference_cm,
            manual_px_per_cm=manual_px_per_cm,
        )
        return BookResponse.model_validate(result)

    # Статика подключается последней, чтобы не перехватывать /health, /predict_* и /docs.
    if STATIC_DIR.is_dir():
        application.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
    else:  # pragma: no cover
        logger.warning("Папка статики не найдена: %s", STATIC_DIR)

    return application


app = create_app()
