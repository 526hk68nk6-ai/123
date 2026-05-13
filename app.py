import logging
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, session, url_for

from auth import find_user_by_username, login_required, verify_password
from config import AppConfig
from db import initialize_database
from records import fetch_records, insert_record
from recognition_backend import ChineseLprOnnxRecognizer, RecognitionResult
from upload_utils import allowed_file, safe_upload_name


logger = logging.getLogger(__name__)


def _runtime_path(path: Path) -> Path:
    if path.is_absolute():
        return path.resolve()
    return (Path.cwd() / path).resolve()


def _is_static_upload_folder(app: Flask, upload_folder: Path) -> bool:
    if app.static_folder is None:
        return False
    return upload_folder.resolve() == (Path(app.static_folder) / "uploads").resolve()


def _image_references(app: Flask, upload_folder: Path, filename: str) -> tuple[str, str | None]:
    if _is_static_upload_folder(app, upload_folder):
        image_path = str(Path("static/uploads") / filename).replace("\\", "/")
        return image_path, url_for("static", filename=f"uploads/{filename}")

    image_path = str((upload_folder / filename).resolve()).replace("\\", "/")
    return image_path, None


def create_app(
    config: AppConfig | None = None,
    recognizer: object | None = None,
) -> Flask:
    if config is None:
        config = AppConfig.from_env()

    app = Flask(
        __name__,
        template_folder=str(_runtime_path(Path("templates"))),
        static_folder=str(_runtime_path(Path("static"))),
    )
    app.secret_key = config.secret_key
    app.config["APP_CONFIG"] = config
    app.config["RECOGNIZER"] = (
        ChineseLprOnnxRecognizer(config) if recognizer is None else recognizer
    )

    upload_folder = _runtime_path(config.upload_folder)
    upload_folder.mkdir(parents=True, exist_ok=True)
    initialize_database(config)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            try:
                user = find_user_by_username(config, username)
            except Exception:
                logger.exception("User lookup failed")
                flash("数据库连接失败，请检查数据库配置")
                return render_template("login.html")

            if user and verify_password(password, user["password_hash"]):
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                return redirect(url_for("index"))

            flash("账号或密码错误")
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/", methods=["GET", "POST"])
    @login_required
    def index():
        result = None
        image_url = None
        if request.method == "POST":
            file = request.files.get("image")
            if not file or not file.filename:
                flash("请选择图片")
                return render_template("upload.html")

            if not allowed_file(file.filename, config.allowed_extensions):
                flash("只支持 jpg、jpeg、png 图片")
                return render_template("upload.html")

            filename = safe_upload_name(file.filename)
            save_path = upload_folder / filename
            file.save(save_path)

            recognizer = app.config["RECOGNIZER"]
            result = recognizer.recognize_image(str(save_path))
            image_path, image_url = _image_references(app, upload_folder, filename)

            try:
                insert_record(
                    config,
                    user_id=session.get("user_id"),
                    result=result,
                    image_filename=filename,
                    image_path=image_path,
                )
            except Exception:
                logger.exception("Saving recognition record failed")
                flash("识别完成，但写入数据库失败，请检查数据库")

        return render_template("upload.html", result=result, image_url=image_url)

    @app.route("/records")
    @login_required
    def records_page():
        try:
            records = fetch_records(config)
        except Exception:
            logger.exception("Fetching recognition records failed")
            flash("数据库连接失败，请检查数据库配置")
            records = []
        return render_template("records.html", records=records)

    @app.errorhandler(500)
    def internal_error(_error):
        return (
            render_template(
                "upload.html",
                result=RecognitionResult.error("系统错误，请查看控制台日志"),
            ),
            500,
        )

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
