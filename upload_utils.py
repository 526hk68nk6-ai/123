from collections.abc import Set as AbstractSet
from pathlib import Path
from uuid import uuid4

from werkzeug.utils import secure_filename


ALLOWED_EXTENSIONS = frozenset({"jpg", "jpeg", "png"})


def allowed_file(
    filename: str, allowed_extensions: AbstractSet[str] | None = None
) -> bool:
    if not filename or "." not in filename:
        return False
    base, extension = filename.rsplit(".", 1)
    if not base or not extension:
        return False
    allowed = ALLOWED_EXTENSIONS if allowed_extensions is None else allowed_extensions
    extension = extension.lower()
    return extension in allowed


def safe_upload_name(filename: str) -> str:
    extension = Path(filename).suffix.lower()
    base = secure_filename(Path(filename).stem) or "upload"
    return f"{uuid4().hex}_{base}{extension}"
