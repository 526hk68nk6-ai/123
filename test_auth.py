from werkzeug.security import generate_password_hash

import auth
from auth import find_user_by_username, login_required, verify_password


def test_verify_password_accepts_valid_hash():
    password_hash = generate_password_hash("Admin@123456")

    assert verify_password("Admin@123456", password_hash)


def test_verify_password_rejects_wrong_password():
    password_hash = generate_password_hash("Admin@123456")

    assert not verify_password("wrong", password_hash)


def test_login_required_redirects_without_session(app_with_secret):
    @app_with_secret.route("/login")
    def login():
        return "login"

    @app_with_secret.route("/protected")
    @login_required
    def protected():
        return "ok"

    response = app_with_secret.test_client().get("/protected")

    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_find_user_by_username_fetches_user(monkeypatch):
    config = object()
    fake_user = {"id": 1, "username": "admin", "password_hash": "hash"}
    captured = {}

    def fake_fetch_one(received_config, sql, params):
        captured["config"] = received_config
        captured["sql"] = sql
        captured["params"] = params
        return fake_user

    monkeypatch.setattr(auth, "fetch_one", fake_fetch_one)

    user = find_user_by_username(config, "admin")

    assert user is fake_user
    assert captured["config"] is config
    assert "WHERE username = %s" in captured["sql"]
    assert captured["params"] == ("admin",)
