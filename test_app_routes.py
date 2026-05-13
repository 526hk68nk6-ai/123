from io import BytesIO
import logging
from pathlib import Path

import app as app_module
from app import create_app
from config import AppConfig
from recognition_backend import RecognitionResult


class FakeRecognizer:
    def recognize_image(self, image_path: str) -> RecognitionResult:
        return RecognitionResult(
            status="success",
            plate_number="粤B12345",
            confidence=0.9876,
            plate_color="蓝色",
        )


class FailingRecognizer:
    def recognize_image(self, image_path: str) -> RecognitionResult:
        raise AssertionError("recognizer should not be called")


def make_config(upload_folder: Path) -> AppConfig:
    return AppConfig(
        secret_key="secret",
        db_backend="sqlite",
        sqlite_path=upload_folder.with_name(f"{upload_folder.name}.db"),
        mysql_host="127.0.0.1",
        mysql_port=3306,
        mysql_user="root",
        mysql_password="pw",
        mysql_database="plate_recognition",
        upload_folder=upload_folder,
        detect_model_path=Path("detect.onnx"),
        rec_model_path=Path("rec.onnx"),
        font_path=Path("font.ttf"),
        allowed_extensions=frozenset({"jpg", "jpeg", "png"}),
    )


def set_required_env(monkeypatch, tmp_path):
    monkeypatch.setenv("FLASK_SECRET_KEY", "secret")
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("UPLOAD_FOLDER", str(tmp_path))


def test_login_page_loads(monkeypatch, tmp_path):
    set_required_env(monkeypatch, tmp_path)

    app = create_app()
    response = app.test_client().get("/login")

    assert response.status_code == 200
    assert "车牌识别系统" in response.get_data(as_text=True)


def test_upload_redirects_when_not_logged_in(monkeypatch, tmp_path):
    set_required_env(monkeypatch, tmp_path)

    app = create_app()
    response = app.test_client().get("/")

    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_login_post_success_redirects_to_index(monkeypatch, tmp_path):
    monkeypatch.setattr(
        app_module,
        "find_user_by_username",
        lambda config, username: {
            "id": 1,
            "username": username,
            "password_hash": "hashed-password",
        },
    )
    monkeypatch.setattr(app_module, "verify_password", lambda password, password_hash: True)

    app = create_app(config=make_config(tmp_path), recognizer=FakeRecognizer())
    response = app.test_client().post(
        "/login",
        data={"username": "admin", "password": "Admin@123456"},
    )

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/")


def test_create_app_uses_runtime_static_folder_for_upload_previews(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "static").mkdir()
    (tmp_path / "templates").mkdir()
    config = AppConfig(
        secret_key="secret",
        db_backend="sqlite",
        sqlite_path=tmp_path / "data" / "app.db",
        upload_folder=Path("static/uploads"),
        detect_model_path=Path("detect.onnx"),
        rec_model_path=Path("rec.onnx"),
        font_path=Path("font.ttf"),
        allowed_extensions=frozenset({"jpg", "jpeg", "png"}),
    )

    app = create_app(config=config, recognizer=FakeRecognizer())

    assert Path(app.static_folder) == (tmp_path / "static").resolve()
    assert app_module._is_static_upload_folder(
        app,
        (tmp_path / "static" / "uploads").resolve(),
    )


def test_records_page_renders_authenticated_history(monkeypatch, tmp_path):
    monkeypatch.setattr(
        app_module,
        "fetch_records",
        lambda config: [
            {
                "id": 1,
                "plate_number": "粤B12345",
                "confidence": 0.9876,
                "image_filename": "car.jpg",
                "image_path": "static/uploads/car.jpg",
                "status": "success",
                "error_message": None,
                "recognized_at": "2026-05-05 10:00:00",
            }
        ],
    )

    app = create_app(config=make_config(tmp_path), recognizer=FakeRecognizer())
    client = app.test_client()
    with client.session_transaction() as session:
        session["user_id"] = 1
        session["username"] = "admin"

    response = client.get("/records")

    assert response.status_code == 200
    text = response.get_data(as_text=True)
    assert "历史记录" in text
    assert "粤B12345" in text
    assert 'class="thumb-button"' in text
    assert 'data-preview-src="/static/uploads/car.jpg"' in text
    assert 'id="image-modal"' in text
    assert "data-preview-close" in text
    assert 'addEventListener("keydown"' in text


def test_authenticated_upload_saves_file_and_renders_result(monkeypatch, tmp_path):
    inserted = {}

    def fake_insert_record(config, *, user_id, result, image_filename, image_path):
        inserted["user_id"] = user_id
        inserted["result"] = result
        inserted["image_filename"] = image_filename
        inserted["image_path"] = image_path
        return 1

    monkeypatch.setattr(app_module, "insert_record", fake_insert_record)

    app = create_app(config=make_config(tmp_path), recognizer=FakeRecognizer())
    client = app.test_client()
    with client.session_transaction() as session:
        session["user_id"] = 1
        session["username"] = "admin"

    response = client.post(
        "/",
        data={"image": (BytesIO(b"fake image bytes"), "car.jpg")},
        content_type="multipart/form-data",
    )

    saved_files = list(Path(tmp_path).glob("*.jpg"))
    assert response.status_code == 200
    assert len(saved_files) == 1
    assert inserted["user_id"] == 1
    assert inserted["image_filename"] == saved_files[0].name
    assert inserted["result"].plate_number == "粤B12345"
    assert "粤B12345" in response.get_data(as_text=True)


def test_upload_db_write_failure_logs_and_flashes(monkeypatch, tmp_path, caplog):
    def fake_insert_record(config, *, user_id, result, image_filename, image_path):
        raise RuntimeError("db down")

    monkeypatch.setattr(app_module, "insert_record", fake_insert_record)

    app = create_app(config=make_config(tmp_path), recognizer=FakeRecognizer())
    client = app.test_client()
    with client.session_transaction() as session:
        session["user_id"] = 1
        session["username"] = "admin"

    caplog.set_level(logging.ERROR, logger="app")
    response = client.post(
        "/",
        data={"image": (BytesIO(b"fake image bytes"), "car.jpg")},
        content_type="multipart/form-data",
    )

    text = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "识别完成，但写入数据库失败，请检查数据库" in text
    assert "Saving recognition record failed" in caplog.text


def test_invalid_upload_extension_flashes_and_skips_recognition(monkeypatch, tmp_path):
    insert_called = False

    def fake_insert_record(config, *, user_id, result, image_filename, image_path):
        nonlocal insert_called
        insert_called = True

    monkeypatch.setattr(app_module, "insert_record", fake_insert_record)

    app = create_app(config=make_config(tmp_path), recognizer=FailingRecognizer())
    client = app.test_client()
    with client.session_transaction() as session:
        session["user_id"] = 1
        session["username"] = "admin"

    response = client.post(
        "/",
        data={"image": (BytesIO(b"not an image"), "car.gif")},
        content_type="multipart/form-data",
    )

    text = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "只支持 jpg、jpeg、png 图片" in text
    assert not insert_called
    assert list(Path(tmp_path).iterdir()) == []


def test_records_db_failure_logs_and_flashes(monkeypatch, tmp_path, caplog):
    def fake_fetch_records(config):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(app_module, "fetch_records", fake_fetch_records)

    app = create_app(config=make_config(tmp_path), recognizer=FakeRecognizer())
    client = app.test_client()
    with client.session_transaction() as session:
        session["user_id"] = 1
        session["username"] = "admin"

    caplog.set_level(logging.ERROR, logger="app")
    response = client.get("/records")

    text = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "数据库连接失败，请检查数据库配置" in text
    assert "暂无识别记录" in text
    assert "Fetching recognition records failed" in caplog.text


def test_login_db_failure_logs_and_flashes(monkeypatch, tmp_path, caplog):
    def fake_find_user_by_username(config, username):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(app_module, "find_user_by_username", fake_find_user_by_username)

    app = create_app(config=make_config(tmp_path), recognizer=FakeRecognizer())
    caplog.set_level(logging.ERROR, logger="app")
    response = app.test_client().post(
        "/login",
        data={"username": "admin", "password": "Admin@123456"},
    )

    text = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "数据库连接失败，请检查数据库配置" in text
    assert "User lookup failed" in caplog.text


def test_non_static_upload_folder_inserts_real_path_without_preview(monkeypatch, tmp_path):
    inserted = {}

    def fake_insert_record(config, *, user_id, result, image_filename, image_path):
        inserted["image_filename"] = image_filename
        inserted["image_path"] = image_path
        return 1

    monkeypatch.setattr(app_module, "insert_record", fake_insert_record)

    app = create_app(config=make_config(tmp_path), recognizer=FakeRecognizer())
    client = app.test_client()
    with client.session_transaction() as session:
        session["user_id"] = 1
        session["username"] = "admin"

    response = client.post(
        "/",
        data={"image": (BytesIO(b"fake image bytes"), "car.jpg")},
        content_type="multipart/form-data",
    )

    saved_files = list(Path(tmp_path).glob("*.jpg"))
    text = response.get_data(as_text=True)
    assert response.status_code == 200
    assert len(saved_files) == 1
    assert Path(inserted["image_path"]) == saved_files[0]
    assert inserted["image_filename"] == saved_files[0].name
    assert '<img class="preview-image"' not in text
