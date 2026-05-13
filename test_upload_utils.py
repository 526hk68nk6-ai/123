from upload_utils import ALLOWED_EXTENSIONS, allowed_file, safe_upload_name


def test_allowed_file_accepts_supported_images():
    assert allowed_file("car.jpg")
    assert allowed_file("car.jpeg")
    assert allowed_file("car.png")
    assert allowed_file("CAR.PNG")


def test_allowed_extensions_default_is_immutable():
    assert isinstance(ALLOWED_EXTENSIONS, frozenset)


def test_allowed_file_rejects_unsupported_or_empty_names():
    assert not allowed_file("")
    assert not allowed_file(".jpg")
    assert not allowed_file("car.gif")
    assert not allowed_file("car")
    assert not allowed_file("car.jpg.exe")


def test_allowed_file_rejects_when_custom_allowed_extensions_is_empty():
    assert not allowed_file("car.jpg", allowed_extensions=set())


def test_allowed_file_accepts_immutable_custom_extensions():
    assert allowed_file("car.jpg", allowed_extensions=frozenset({"jpg"}))


def test_safe_upload_name_keeps_extension_and_adds_prefix():
    name = safe_upload_name("粤B12345.png")

    assert name.endswith(".png")
    assert "粤" not in name
    assert len(name) > len(".png")


def test_safe_upload_name_lowercases_extension():
    name = safe_upload_name("car.PNG")

    assert name.endswith(".png")
