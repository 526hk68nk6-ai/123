from collections.abc import Iterator
from contextlib import contextmanager
import sqlite3
from typing import Any

import pymysql
from pymysql.cursors import DictCursor

from config import AppConfig


DEFAULT_ADMIN_PASSWORD_HASH = (
    "pbkdf2:sha256:1000000$SKsApwT6Mu2e0UIp$"
    "b9a6a75febf27fc4ee4056cb4d429f074064d3c7bf970dda959057661a0b5dc0"
)


@contextmanager
def get_connection(config: AppConfig) -> Iterator[Any]:
    if config.db_backend == "sqlite":
        config.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(config.sqlite_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
    else:
        connection = pymysql.connect(
            host=config.mysql_host,
            port=config.mysql_port,
            user=config.mysql_user,
            password=config.mysql_password,
            database=config.mysql_database,
            charset="utf8mb4",
            cursorclass=DictCursor,
            autocommit=False,
        )

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


@contextmanager
def open_cursor(connection: Any) -> Iterator[Any]:
    cursor = connection.cursor()
    try:
        yield cursor
    finally:
        close = getattr(cursor, "close", None)
        if close is not None:
            close()


def prepare_sql(config: AppConfig, sql: str) -> str:
    if config.db_backend == "sqlite":
        return sql.replace("%s", "?")
    return sql


def row_to_dict(row: Any) -> dict[str, Any]:
    return dict(row)


def fetch_one(config: AppConfig, sql: str, params: tuple[Any, ...]) -> dict[str, Any] | None:
    with get_connection(config) as connection:
        with open_cursor(connection) as cursor:
            cursor.execute(prepare_sql(config, sql), params)
            row = cursor.fetchone()
            return row_to_dict(row) if row is not None else None


def fetch_all(config: AppConfig, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with get_connection(config) as connection:
        with open_cursor(connection) as cursor:
            cursor.execute(prepare_sql(config, sql), params)
            return [row_to_dict(row) for row in cursor.fetchall()]


def execute(config: AppConfig, sql: str, params: tuple[Any, ...]) -> int:
    with get_connection(config) as connection:
        with open_cursor(connection) as cursor:
            cursor.execute(prepare_sql(config, sql), params)
            return int(cursor.lastrowid or 0)


def initialize_database(config: AppConfig) -> None:
    if config.db_backend != "sqlite":
        return

    with get_connection(config) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              username TEXT NOT NULL UNIQUE,
              password_hash TEXT NOT NULL,
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS recognition_records (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              user_id INTEGER NULL,
              plate_number TEXT NULL,
              confidence REAL NULL,
              image_filename TEXT NOT NULL,
              image_path TEXT NOT NULL,
              status TEXT NOT NULL,
              error_message TEXT NULL,
              recognized_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_recognized_at
            ON recognition_records (recognized_at)
            """
        )
        connection.execute(
            """
            INSERT INTO users (username, password_hash)
            VALUES (?, ?)
            ON CONFLICT(username) DO NOTHING
            """,
            ("admin", DEFAULT_ADMIN_PASSWORD_HASH),
        )
