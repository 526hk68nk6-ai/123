import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AppConfig:
    secret_key: str
    upload_folder: Path
    detect_model_path: Path
    rec_model_path: Path
    font_path: Path
    allowed_extensions: frozenset[str]
    db_backend: str = "sqlite"
    sqlite_path: Path = Path("data/app.db")
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_database: str = "plate_recognition"

    @classmethod
    def from_env(cls) -> "AppConfig":
        load_dotenv()

        def required(name: str) -> str:
            value = os.getenv(name, "").strip()
            if not value:
                raise ValueError(f"{name} is required")
            return value

        def optional_path(name: str, default: str) -> Path:
            value = os.getenv(name, "").strip()
            return Path(value or default)

        db_backend = os.getenv("DB_BACKEND", "sqlite").strip().lower() or "sqlite"
        if db_backend not in {"sqlite", "mysql"}:
            raise ValueError("DB_BACKEND must be sqlite or mysql")

        mysql_host = os.getenv("MYSQL_HOST", "127.0.0.1").strip() or "127.0.0.1"
        mysql_user = os.getenv("MYSQL_USER", "root").strip() or "root"
        mysql_password = os.getenv("MYSQL_PASSWORD", "").strip()
        mysql_database = (
            os.getenv("MYSQL_DATABASE", "plate_recognition").strip()
            or "plate_recognition"
        )
        mysql_port = 3306
        if db_backend == "mysql":
            try:
                mysql_port = int(os.getenv("MYSQL_PORT", "3306").strip())
            except ValueError as exc:
                raise ValueError("MYSQL_PORT must be an integer") from exc

            mysql_host = required("MYSQL_HOST")
            mysql_user = required("MYSQL_USER")
            mysql_password = required("MYSQL_PASSWORD")
            mysql_database = required("MYSQL_DATABASE")

        return cls(
            secret_key=os.getenv("FLASK_SECRET_KEY", "").strip()
            or "local-teaching-secret",
            upload_folder=optional_path("UPLOAD_FOLDER", "static/uploads"),
            detect_model_path=optional_path(
                "DETECT_MODEL_PATH",
                "vendor/Chinese_license_plate_detection_recognition/weights/plate_detect.onnx",
            ),
            rec_model_path=optional_path(
                "REC_MODEL_PATH",
                "vendor/Chinese_license_plate_detection_recognition/weights/plate_rec_color.onnx",
            ),
            font_path=optional_path(
                "FONT_PATH",
                "vendor/Chinese_license_plate_detection_recognition/fonts/platech.ttf",
            ),
            allowed_extensions=frozenset({"jpg", "jpeg", "png"}),
            db_backend=db_backend,
            sqlite_path=optional_path("SQLITE_PATH", "data/app.db"),
            mysql_host=mysql_host,
            mysql_port=mysql_port,
            mysql_user=mysql_user,
            mysql_password=mysql_password,
            mysql_database=mysql_database,
        )
