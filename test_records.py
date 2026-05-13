from dataclasses import dataclass
from decimal import Decimal

import records
from records import normalize_record_rows


@dataclass
class FakeRecognitionResult:
    plate_number: str
    confidence: float
    status: str
    error_message: str | None


def test_normalize_record_rows_converts_confidence_to_float():
    rows = [
        {
            "id": 1,
            "plate_number": "粤B12345",
            "confidence": "0.9876",
            "image_filename": "car.jpg",
            "image_path": "static/uploads/car.jpg",
            "status": "success",
            "error_message": None,
            "recognized_at": "2026-05-05 10:00:00",
        }
    ]

    normalized = normalize_record_rows(rows)

    assert normalized[0]["confidence"] == 0.9876
    assert normalized[0]["plate_number"] == "粤B12345"


def test_insert_record_maps_result_to_insert_params(monkeypatch):
    config = object()
    result = FakeRecognitionResult(
        plate_number="粤B12345",
        confidence=0.9876,
        status="success",
        error_message=None,
    )
    captured = {}

    def fake_execute(received_config, sql, params):
        captured["config"] = received_config
        captured["sql"] = sql
        captured["params"] = params
        return 123

    monkeypatch.setattr(records, "execute", fake_execute)

    record_id = records.insert_record(
        config,
        user_id=7,
        result=result,
        image_filename="car.jpg",
        image_path="static/uploads/car.jpg",
    )

    assert record_id == 123
    assert captured["config"] is config
    assert "INSERT INTO recognition_records" in captured["sql"]
    assert captured["params"] == (
        7,
        "粤B12345",
        0.9876,
        "car.jpg",
        "static/uploads/car.jpg",
        "success",
        None,
    )


def test_fetch_records_orders_rows_and_normalizes_confidence(monkeypatch):
    config = object()
    captured = {}

    def fake_fetch_all(received_config, sql):
        captured["config"] = received_config
        captured["sql"] = sql
        return [
            {
                "id": 1,
                "plate_number": "粤B12345",
                "confidence": Decimal("0.9876"),
                "image_filename": "car.jpg",
                "image_path": "static/uploads/car.jpg",
                "status": "success",
                "error_message": None,
                "recognized_at": "2026-05-05 10:00:00",
            }
        ]

    monkeypatch.setattr(records, "fetch_all", fake_fetch_all)

    fetched = records.fetch_records(config)

    assert captured["config"] is config
    assert "ORDER BY recognized_at DESC, id DESC" in captured["sql"]
    assert fetched[0]["confidence"] == 0.9876
