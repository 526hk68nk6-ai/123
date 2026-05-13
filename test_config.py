from pathlib import Path

import pytest

from config import AppConfig


DEFAULT_UPLOAD_FOLDER = Path("static/uploads")
DEFAULT_DETECT_MODEL_PATH = Path(
    "vendor/Chinese_license_plate_detection_recognition/weights/plate_detect.onnx"
)
DEFAULT_REC_MODEL_PATH = Path(
    "vendor/Chinese_license_plate_detection_recognition/weights/plate_rec_color.onnx"
)
DEFAULT_FONT_PATH = Path(
    "vendor/Chinese_license_plate_detection_recognition/fonts/platech.ttf"
)


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    monkeypatch.setattr("config.load_dotenv", lambda: None)


def clear_database_env(monkeypatch):
    for name in (
        "DB_BACKEND",
        "SQLITE_PATH",
        "MYSQL_HOST",
        "MYSQL_PORT",
        "MYSQL_USER",
        "MYSQL_PASSWORD",
        "MYSQL_DATABASE",
        "FLASK_SECRET_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def set_mysql_env(monkeypatch, mysql_port: str | None = "3306"):
    monkeypatch.setenv("DB_BACKEND", "mysql")
    monkeypatch.setenv("FLASK_SECRET_KEY", "secret")
    monkeypatch.setenv("MYSQL_HOST", "127.0.0.1")
    monkeypatch.setenv("MYSQL_USER", "root")
    monkeypatch.setenv("MYSQL_PASSWORD", "pw")
    monkeypatch.setenv("MYSQL_DATABASE", "plate_recognition")
    if mysql_port is None:
        monkeypatch.delenv("MYSQL_PORT", raising=False)
    else:
        monkeypatch.setenv("MYSQL_PORT", mysql_port)


def test_config_from_env_defaults_to_sqlite_without_mysql(monkeypatch):
    clear_database_env(monkeypatch)
    monkeypatch.delenv("UPLOAD_FOLDER", raising=False)
    monkeypatch.delenv("DETECT_MODEL_PATH", raising=False)
    monkeypatch.delenv("REC_MODEL_PATH", raising=False)
    monkeypatch.delenv("FONT_PATH", raising=False)

    cfg = AppConfig.from_env()

    assert cfg.db_backend == "sqlite"
    assert cfg.sqlite_path == Path("data/app.db")
    assert cfg.secret_key
    assert cfg.mysql_host == "127.0.0.1"
    assert cfg.mysql_port == 3306
    assert cfg.upload_folder == DEFAULT_UPLOAD_FOLDER
    assert cfg.allowed_extensions == frozenset({"jpg", "jpeg", "png"})
    assert isinstance(cfg.allowed_extensions, frozenset)
    assert not hasattr(cfg.allowed_extensions, "add")


def test_config_optional_paths_use_defaults_for_whitespace(monkeypatch):
    clear_database_env(monkeypatch)
    monkeypatch.setenv("UPLOAD_FOLDER", "  ")
    monkeypatch.setenv("DETECT_MODEL_PATH", "\t")
    monkeypatch.setenv("REC_MODEL_PATH", "")
    monkeypatch.setenv("FONT_PATH", " \n ")

    cfg = AppConfig.from_env()

    assert cfg.upload_folder == DEFAULT_UPLOAD_FOLDER
    assert cfg.detect_model_path == DEFAULT_DETECT_MODEL_PATH
    assert cfg.rec_model_path == DEFAULT_REC_MODEL_PATH
    assert cfg.font_path == DEFAULT_FONT_PATH


def test_config_invalid_mysql_port_mentions_env_var(monkeypatch):
    set_mysql_env(monkeypatch)
    monkeypatch.setenv("MYSQL_PORT", "not-a-port")

    with pytest.raises(ValueError, match="MYSQL_PORT"):
        AppConfig.from_env()


def test_config_invalid_mysql_port_with_whitespace_mentions_env_var(monkeypatch):
    set_mysql_env(monkeypatch)
    monkeypatch.setenv("MYSQL_PORT", "  not-a-port  ")

    with pytest.raises(ValueError, match="MYSQL_PORT"):
        AppConfig.from_env()


def test_config_mysql_backend_reads_mysql_settings(monkeypatch):
    set_mysql_env(monkeypatch, mysql_port="3307")

    cfg = AppConfig.from_env()

    assert cfg.db_backend == "mysql"
    assert cfg.mysql_host == "127.0.0.1"
    assert cfg.mysql_port == 3307
    assert cfg.mysql_user == "root"
    assert cfg.mysql_password == "pw"
    assert cfg.mysql_database == "plate_recognition"


def test_config_mysql_backend_requires_mysql_password(monkeypatch):
    set_mysql_env(monkeypatch)
    monkeypatch.delenv("MYSQL_PASSWORD", raising=False)

    try:
        AppConfig.from_env()
    except ValueError as exc:
        assert "MYSQL_PASSWORD" in str(exc)
    else:
        raise AssertionError("expected missing MySQL password to fail")


def test_config_rejects_unknown_database_backend(monkeypatch):
    clear_database_env(monkeypatch)
    monkeypatch.setenv("DB_BACKEND", "oracle")

    with pytest.raises(ValueError, match="DB_BACKEND"):
        AppConfig.from_env()
