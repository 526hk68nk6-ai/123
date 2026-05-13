from pathlib import Path

import pytest

import auth
import db
from config import AppConfig
from db import get_connection
from recognition_backend import RecognitionResult
from records import fetch_records, insert_record


class FakeCursor:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def close(self):
        pass


class FakeConnection:
    def __init__(self):
        self.commit_count = 0
        self.rollback_count = 0
        self.close_count = 0
        self.cursor_count = 0

    def cursor(self):
        self.cursor_count += 1
        return FakeCursor()

    def commit(self):
        self.commit_count += 1

    def rollback(self):
        self.rollback_count += 1

    def close(self):
        self.close_count += 1


def make_config() -> AppConfig:
    return AppConfig(
        secret_key="secret",
        db_backend="mysql",
        mysql_host="localhost",
        mysql_port=3307,
        mysql_user="admin",
        mysql_password="password",
        mysql_database="plates",
        upload_folder=Path("static/uploads"),
        detect_model_path=Path("detect.onnx"),
        rec_model_path=Path("rec.onnx"),
        font_path=Path("platech.ttf"),
        allowed_extensions=frozenset({"jpg", "jpeg", "png"}),
    )


def make_sqlite_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        secret_key="secret",
        db_backend="sqlite",
        sqlite_path=tmp_path / "data" / "app.db",
        upload_folder=tmp_path / "uploads",
        detect_model_path=Path("detect.onnx"),
        rec_model_path=Path("rec.onnx"),
        font_path=Path("platech.ttf"),
        allowed_extensions=frozenset({"jpg", "jpeg", "png"}),
    )


def test_get_connection_commits_and_closes_on_success(monkeypatch):
    config = make_config()
    fake_connection = FakeConnection()
    captured = {}

    def fake_connect(**kwargs):
        captured["kwargs"] = kwargs
        return fake_connection

    monkeypatch.setattr(db.pymysql, "connect", fake_connect)

    with get_connection(config) as connection:
        assert connection is fake_connection

    assert fake_connection.commit_count == 1
    assert fake_connection.rollback_count == 0
    assert fake_connection.close_count == 1
    assert captured["kwargs"]["host"] == config.mysql_host
    assert captured["kwargs"]["port"] == config.mysql_port
    assert captured["kwargs"]["user"] == config.mysql_user
    assert captured["kwargs"]["password"] == config.mysql_password
    assert captured["kwargs"]["database"] == config.mysql_database
    assert captured["kwargs"]["charset"] == "utf8mb4"
    assert captured["kwargs"]["autocommit"] is False


def test_get_connection_rolls_back_and_closes_on_exception(monkeypatch):
    config = make_config()
    fake_connection = FakeConnection()

    def fake_connect(**kwargs):
        return fake_connection

    monkeypatch.setattr(db.pymysql, "connect", fake_connect)

    with pytest.raises(RuntimeError):
        with get_connection(config):
            raise RuntimeError("boom")

    assert fake_connection.commit_count == 0
    assert fake_connection.rollback_count == 1
    assert fake_connection.close_count == 1


def test_initialize_database_creates_sqlite_file_and_seeds_admin(tmp_path):
    config = make_sqlite_config(tmp_path)

    db.initialize_database(config)

    assert config.sqlite_path.exists()
    user = auth.find_user_by_username(config, "admin")
    assert user is not None
    assert user["username"] == "admin"
    assert auth.verify_password("Admin@123456", user["password_hash"])


def test_sqlite_records_round_trip_orders_newest_first(tmp_path):
    config = make_sqlite_config(tmp_path)
    db.initialize_database(config)
    old_result = RecognitionResult(
        status="success",
        plate_number="粤B11111",
        confidence=0.8123,
        plate_color="蓝色",
    )
    new_result = RecognitionResult(
        status="success",
        plate_number="粤B22222",
        confidence=0.9321,
        plate_color="蓝色",
    )

    first_id = insert_record(
        config,
        user_id=1,
        result=old_result,
        image_filename="old.jpg",
        image_path="static/uploads/old.jpg",
    )
    second_id = insert_record(
        config,
        user_id=1,
        result=new_result,
        image_filename="new.jpg",
        image_path="static/uploads/new.jpg",
    )

    rows = fetch_records(config)
    assert first_id > 0
    assert second_id > first_id
    assert [row["plate_number"] for row in rows[:2]] == ["粤B22222", "粤B11111"]
    assert rows[0]["confidence"] == 0.9321
