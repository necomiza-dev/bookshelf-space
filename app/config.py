"""Настройки сервиса.

Значения читаются из переменных окружения. Если в корне проекта есть файл `.env`,
он подгружается минимальным встроенным парсером (без сторонних зависимостей);
уже заданные переменные окружения имеют приоритет.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# Корень проекта: .../bookshelf-web (родитель папки app/)
ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

DEFAULT_REFERENCE_CM = 21.0  # A4 в портретной ориентации: ширина листа 21 см
DEFAULT_TOLERANCE_RATIO = 0.02  # ±2 % высоты изображения
DEFAULT_TOLERANCE_MIN_PX = 10.0  # но не меньше 10 px
TILT_WARNING_DEG = 10.0  # предупреждение о наклоне линии полки


def load_dotenv(path: Path) -> None:
    """Загрузить KEY=VALUE из .env, не перезаписывая уже существующие переменные."""
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Параметры приложения (неизменяемый снимок переменных окружения)."""

    model_path: str = "weights/best.pt"
    weights_url: str | None = None
    conf: float = 0.25
    iou: float = 0.45
    imgsz: int = 640
    device: str | None = None
    max_upload_mb: int = 20
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    tolerance_ratio: float = DEFAULT_TOLERANCE_RATIO
    tolerance_min_px: float = DEFAULT_TOLERANCE_MIN_PX
    tilt_warning_deg: float = TILT_WARNING_DEG
    default_reference_cm: float = DEFAULT_REFERENCE_CM

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def resolve_path(self, value: str) -> Path:
        """Относительные пути считаются от корня проекта, а не от текущей папки."""
        p = Path(value)
        return p if p.is_absolute() else (ROOT_DIR / p)

    @classmethod
    def from_env(cls) -> "Settings":
        max_mb = max(1, _env_int("MAX_UPLOAD_MB", 20))
        origins_raw = os.environ.get("CORS_ORIGINS", "*").strip() or "*"
        origins = [o.strip() for o in origins_raw.split(",") if o.strip()] or ["*"]
        device = os.environ.get("YOLO_DEVICE", "").strip() or None
        weights_url = os.environ.get("WEIGHTS_URL", "").strip() or None
        return cls(
            model_path=os.environ.get("MODEL_PATH", "").strip() or "weights/best.pt",
            weights_url=weights_url,
            conf=min(max(_env_float("YOLO_CONF", 0.25), 0.01), 0.95),
            iou=min(max(_env_float("YOLO_IOU", 0.45), 0.05), 0.95),
            imgsz=max(160, _env_int("YOLO_IMGSZ", 640)),
            device=device,
            max_upload_mb=max_mb,
            cors_origins=origins,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(ROOT_DIR / ".env")
    return Settings.from_env()
