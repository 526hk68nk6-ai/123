from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_required_text(relative_path: str) -> str:
    path = ROOT / relative_path
    assert path.exists(), f"{relative_path} should exist"
    return path.read_text(encoding="utf-8")


def test_readme_contains_required_setup_and_attribution_details():
    text = read_required_text("README.md")

    expected_fragments = [
        "车牌识别系统",
        "GPL-3.0",
        "Python 3.10-3.12",
        "https://github.com/we0091234/Chinese_license_plate_detection_recognition",
        "670b765c09fff11850a7b1c542787ad66c24ae50",
        "python --version",
        "python -m venv .venv",
        ".venv\\Scripts\\activate",
        "python -m pip install --upgrade pip",
        "python -m pip install -r requirements.txt",
        "upstream clone alone does not include the generated ONNX files",
        "mysql -u root -p < scripts/setup.sql",
        "mysql.exe",
        "MySQL root password, not the app login password",
        ".env MySQL credentials are separate from the web login",
        "admin / Admin@123456",
        "python app.py",
        "http://127.0.0.1:5000",
        "weights/plate_detect.onnx",
        "weights/plate_detect.onnx.data",
        "weights/plate_rec_color.onnx",
        "weights/plate_rec_color.onnx.data",
        "UPLOAD_FOLDER is static/uploads",
        "python -m pytest -v",
        "python -m pytest -q",
        "python -m py_compile",
    ]

    for fragment in expected_fragments:
        assert fragment in text


def test_notice_contains_upstream_commit_and_local_changes_reference():
    text = read_required_text("NOTICE.md")

    expected_fragments = [
        "https://github.com/we0091234/Chinese_license_plate_detection_recognition",
        "670b765c09fff11850a7b1c542787ad66c24ae50",
        "GPL-3.0",
        "ONNX recognition helper logic from onnx_infer.py",
        "vendor/Chinese_license_plate_detection_recognition/LOCAL_CHANGES.md",
    ]

    for fragment in expected_fragments:
        assert fragment in text


def test_license_contains_full_gpl3_text_markers():
    text = read_required_text("LICENSE")

    assert "GNU GENERAL PUBLIC LICENSE" in text
    assert "Version 3, 29 June 2007" in text
    assert "END OF TERMS AND CONDITIONS" in text
    assert len(text.splitlines()) > 500


def test_documented_onnx_files_and_sidecars_exist():
    paths = [
        ROOT
        / "vendor"
        / "Chinese_license_plate_detection_recognition"
        / "weights"
        / "plate_detect.onnx",
        ROOT
        / "vendor"
        / "Chinese_license_plate_detection_recognition"
        / "weights"
        / "plate_detect.onnx.data",
        ROOT
        / "vendor"
        / "Chinese_license_plate_detection_recognition"
        / "weights"
        / "plate_rec_color.onnx",
        ROOT
        / "vendor"
        / "Chinese_license_plate_detection_recognition"
        / "weights"
        / "plate_rec_color.onnx.data",
    ]

    for path in paths:
        assert path.exists(), f"{path.relative_to(ROOT)} should exist"


def test_offline_package_scripts_and_docs_exist():
    required_paths = [
        "scripts/build_offline.ps1",
        "启动系统.bat",
        "使用说明.txt",
    ]

    for relative_path in required_paths:
        assert (ROOT / relative_path).exists(), f"{relative_path} should exist"

    readme = read_required_text("README.md")
    expected_readme_fragments = [
        "SQLite",
        "默认不需要 MySQL",
        "scripts/build_offline.ps1",
        "dist/车牌识别系统",
        "目标电脑不需要安装 Python、MySQL，也不需要联网下载依赖",
    ]
    for fragment in expected_readme_fragments:
        assert fragment in readme

    usage = read_required_text("使用说明.txt")
    expected_usage_fragments = [
        "启动系统.bat",
        "http://127.0.0.1:5000",
        "admin / Admin@123456",
        "data\\app.db",
        "static\\uploads",
    ]
    for fragment in expected_usage_fragments:
        assert fragment in usage

    build_script = read_required_text("scripts/build_offline.ps1")
    expected_script_fragments = [
        "[string]$PythonExe",
        "& $PythonExe -m PyInstaller",
        "$AppName",
        "[char]0x8F66",
        "requirements-build.txt",
    ]
    for fragment in expected_script_fragments:
        assert fragment in build_script


def test_source_offline_package_scripts_and_docs_exist():
    required_paths = [
        "scripts/build_source_offline.ps1",
        "源码版启动系统.bat",
        "使用说明-源码版.txt",
    ]

    for relative_path in required_paths:
        assert (ROOT / relative_path).exists(), f"{relative_path} should exist"

    readme = read_required_text("README.md")
    expected_readme_fragments = [
        "源码离线包",
        "wheelhouse",
        "源码版启动系统.bat",
        "dist/车牌识别系统-源码版.zip",
        "Python 3.10、3.11、3.12",
    ]
    for fragment in expected_readme_fragments:
        assert fragment in readme

    usage = read_required_text("使用说明-源码版.txt")
    expected_usage_fragments = [
        "源码版启动系统.bat",
        "python --version",
        "wheelhouse",
        "http://127.0.0.1:5000",
        "admin / Admin@123456",
        "data\\app.db",
    ]
    for fragment in expected_usage_fragments:
        assert fragment in usage

    build_script = read_required_text("scripts/build_source_offline.ps1")
    expected_script_fragments = [
        "$PythonVersions",
        "--python-version",
        "--platform",
        "win_amd64",
        "wheelhouse",
        "$StartScriptName",
        "[char]0x6E90",
        "$LASTEXITCODE",
        "pip download failed",
    ]
    for fragment in expected_script_fragments:
        assert fragment in build_script
