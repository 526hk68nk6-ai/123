from decimal import Decimal
from typing import Any, TYPE_CHECKING

from config import AppConfig
from db import execute, fetch_all

if TYPE_CHECKING:
    from recognition_backend import RecognitionResult


def normalize_record_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for row in rows:
        item = dict(row)
        confidence = item.get("confidence")
        if isinstance(confidence, Decimal):
            item["confidence"] = float(confidence)
        elif confidence is not None:
            item["confidence"] = float(confidence)
        normalized.append(item)
    return normalized


def insert_record(
    config: AppConfig,
    *,
    user_id: int | None,
    result: "RecognitionResult",
    image_filename: str,
    image_path: str,
) -> int:
    return execute(
        config,
        """
        INSERT INTO recognition_records
          (user_id, plate_number, confidence, image_filename, image_path, status, error_message)
        VALUES
          (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            user_id,
            result.plate_number,
            result.confidence,
            image_filename,
            image_path,
            result.status,
            result.error_message,
        ),
    )


def fetch_records(config: AppConfig) -> list[dict[str, Any]]:
    rows = fetch_all(
        config,
        """
        SELECT id, plate_number, confidence, image_filename, image_path,
               status, error_message, recognized_at
        FROM recognition_records
        ORDER BY recognized_at DESC, id DESC
        """,
    )
    return normalize_record_rows(rows)
