import importlib.util
import re
from pathlib import Path

from werkzeug.security import check_password_hash


ROOT = Path(__file__).resolve().parents[1]
SETUP_SQL = ROOT / "scripts" / "setup.sql"
HASH_SCRIPT = ROOT / "scripts" / "make_password_hash.py"
ADMIN_PASSWORD = "Admin@123456"


def load_hash_script():
    spec = importlib.util.spec_from_file_location("make_password_hash", HASH_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)
    return module


def test_setup_sql_contains_schema_and_admin_seed():
    text = SETUP_SQL.read_text(encoding="utf-8")

    expected_fragments = [
        "CREATE DATABASE IF NOT EXISTS plate_recognition",
        "DEFAULT CHARACTER SET utf8mb4",
        "DEFAULT COLLATE utf8mb4_unicode_ci",
        "CREATE TABLE IF NOT EXISTS users",
        "CREATE TABLE IF NOT EXISTS recognition_records",
        "CONSTRAINT fk_records_user",
        "FOREIGN KEY (user_id) REFERENCES users(id)",
        "ON DELETE SET NULL",
        "ON DUPLICATE KEY UPDATE username = username",
    ]

    for fragment in expected_fragments:
        assert fragment in text

    assert text.count("ENGINE=InnoDB") == 2


def test_setup_sql_admin_hash_matches_default_password():
    text = SETUP_SQL.read_text(encoding="utf-8")

    match = re.search(r"VALUES\s*\(\s*'admin'\s*,\s*'([^']+)'\s*\)", text)

    assert match is not None
    assert check_password_hash(match.group(1), ADMIN_PASSWORD)


def test_make_password_hash_creates_verifiable_hash():
    module = load_hash_script()

    password_hash = module.make_password_hash(ADMIN_PASSWORD)

    assert password_hash.startswith("pbkdf2:sha256:")
    assert check_password_hash(password_hash, ADMIN_PASSWORD)
