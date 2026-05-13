from collections.abc import Callable
from functools import wraps
from typing import Any

from flask import redirect, session, url_for
from werkzeug.security import check_password_hash

from config import AppConfig
from db import fetch_one


def verify_password(password: str, password_hash: str) -> bool:
    return check_password_hash(password_hash, password)


def find_user_by_username(config: AppConfig, username: str) -> dict[str, Any] | None:
    return fetch_one(
        config,
        "SELECT id, username, password_hash FROM users WHERE username = %s",
        (username,),
    )


def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(view)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped
