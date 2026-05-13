import getpass

from werkzeug.security import generate_password_hash


HASH_METHOD = "pbkdf2:sha256"


def make_password_hash(password: str) -> str:
    return generate_password_hash(password, method=HASH_METHOD)


if __name__ == "__main__":
    password = getpass.getpass("Password to hash: ")
    print(make_password_hash(password))
