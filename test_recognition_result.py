import logging
import sys
from pathlib import Path

import numpy as np
import pytest

from config import AppConfig
from recognition_backend import ChineseLprOnnxRecognizer, RecognitionResult, choose_best_result
import recognition_backend.chinese_lpr_onnx as chinese_lpr_onnx


def make_config(
    *,
    detect_model_path: Path = Path("missing-detect.onnx"),
    rec_model_path: Path = Path("missing-rec.onnx"),
) -> AppConfig:
    return AppConfig(
        secret_key="test-secret",
        mysql_host="localhost",
        mysql_port=3306,
        mysql_user="root",
        mysql_password="password",
        mysql_database="plate_recognition",
        upload_folder=Path("uploads"),
        detect_model_path=detect_model_path,
        rec_model_path=rec_model_path,
        font_path=Path("font.ttf"),
        allowed_extensions=frozenset({"jpg", "jpeg", "png"}),
    )


def test_choose_best_result_returns_no_plate_for_empty_list():
    result = choose_best_result([])

    assert result.status == "no_plate"
    assert result.plate_number is None
    assert result.confidence is None


def test_choose_best_result_picks_highest_confidence():
    raw_results = [
        {"plate_no": "粤B11111", "detect_conf": 0.70, "plate_color": "蓝色"},
        {"plate_no": "粤B99999", "detect_conf": 0.95, "plate_color": "绿色"},
    ]

    result = choose_best_result(raw_results)

    assert result.status == "success"
    assert result.plate_number == "粤B99999"
    assert result.confidence == 0.95
    assert result.plate_color == "绿色"


def test_choose_best_result_treats_invalid_confidence_as_zero():
    raw_results = [
        {"plate_no": "粤B11111", "detect_conf": "bad", "plate_color": "蓝色"},
        {"plate_no": "粤B22222", "confidence": 0.5, "plate_color": "黄色"},
    ]

    result = choose_best_result(raw_results)

    assert result.status == "success"
    assert result.plate_number == "粤B22222"
    assert result.confidence == 0.5


def test_choose_best_result_normalizes_missing_plate_color_to_none():
    raw_results = [{"plate_no": "粤B11111", "detect_conf": 0.7, "plate_color": ""}]

    result = choose_best_result(raw_results)

    assert result.status == "success"
    assert result.plate_color is None


def test_choose_best_result_normalizes_empty_plate_number_to_none():
    raw_results = [{"plate_no": "", "detect_conf": 0.9}]

    result = choose_best_result(raw_results)

    assert result.status == "no_plate"
    assert result.plate_number is None
    assert result.confidence is None


def test_choose_best_result_filters_invalid_plate_before_selecting_max_score():
    raw_results = [
        {"plate_no": "", "detect_conf": 0.99, "plate_color": "蓝色"},
        {"plate_no": "粤B12345", "detect_conf": 0.51, "plate_color": "绿色"},
    ]

    result = choose_best_result(raw_results)

    assert result.status == "success"
    assert result.plate_number == "粤B12345"
    assert result.confidence == 0.51
    assert result.plate_color == "绿色"


def test_attach_detection_scores_preserves_confidence_for_best_result():
    raw_results = [
        {"plate_no": "粤B11111"},
        {"plate_no": "粤B99999"},
        {"plate_no": "粤B22222", "confidence": 0.1},
    ]
    outputs = [
        [0, 0, 0, 0, 0.4],
        [0, 0, 0, 0, "0.95"],
    ]

    enriched = chinese_lpr_onnx.attach_detection_scores(raw_results, outputs)
    result = choose_best_result(enriched)

    assert raw_results[0] == {"plate_no": "粤B11111"}
    assert enriched == [
        {"plate_no": "粤B11111", "detect_conf": 0.4},
        {"plate_no": "粤B99999", "detect_conf": 0.95},
        {"plate_no": "粤B22222", "confidence": 0.1},
    ]
    assert result.status == "success"
    assert result.plate_number == "粤B99999"
    assert result.confidence == 0.95


def test_resolve_project_path_anchors_relative_paths_to_project_root():
    relative_path = Path("models/detect.onnx")
    absolute_path = Path.cwd().resolve() / "detect.onnx"

    assert chinese_lpr_onnx._resolve_project_path(absolute_path) == absolute_path
    assert (
        chinese_lpr_onnx._resolve_project_path(relative_path)
        == (chinese_lpr_onnx.PROJECT_ROOT / relative_path).resolve()
    )


def test_read_image_supports_unicode_directory_paths(tmp_path):
    image_dir = tmp_path / "车牌识别系统"
    image_dir.mkdir()
    image_path = image_dir / "single_blue.jpg"
    image = np.zeros((12, 16, 3), dtype=np.uint8)
    success, encoded = chinese_lpr_onnx.cv2.imencode(".jpg", image)
    assert success
    image_path.write_bytes(encoded.tobytes())

    loaded = chinese_lpr_onnx.read_image(str(image_path))

    assert loaded is not None
    assert loaded.shape == image.shape


def test_load_upstream_module_missing_file_does_not_mutate_sys_path(monkeypatch, tmp_path):
    upstream_dir = tmp_path / "upstream"
    upstream_dir.mkdir()
    recognizer = ChineseLprOnnxRecognizer(make_config())
    original_sys_path = list(sys.path)

    monkeypatch.setattr(chinese_lpr_onnx, "UPSTREAM_DIR", upstream_dir)

    with pytest.raises(FileNotFoundError, match="onnx_infer.py"):
        recognizer._load_upstream_module()

    assert sys.path == original_sys_path


def test_recognize_image_logs_unexpected_exception(monkeypatch, caplog):
    recognizer = ChineseLprOnnxRecognizer(make_config())

    def fail_load_upstream_module():
        raise RuntimeError("boom")

    monkeypatch.setattr(chinese_lpr_onnx, "read_image", lambda image_path: object())
    monkeypatch.setattr(recognizer, "_load_upstream_module", fail_load_upstream_module)
    caplog.set_level(logging.ERROR, logger=chinese_lpr_onnx.__name__)

    result = recognizer.recognize_image("readable.jpg")

    assert result.status == "error"
    assert result.error_message == "boom"
    assert "License plate recognition failed" in caplog.text


def test_recognize_image_returns_read_error_before_loading_dependencies(monkeypatch):
    recognizer = ChineseLprOnnxRecognizer(make_config())
    calls = {"load_upstream": False, "session_pair": False}

    def fake_load_upstream_module():
        calls["load_upstream"] = True
        return object()

    def fake_session_pair():
        calls["session_pair"] = True
        return object(), object()

    monkeypatch.setattr(chinese_lpr_onnx, "read_image", lambda image_path: None)
    monkeypatch.setattr(recognizer, "_load_upstream_module", fake_load_upstream_module)
    monkeypatch.setattr(recognizer, "_session_pair", fake_session_pair)

    result = recognizer.recognize_image("unreadable.jpg")

    assert result.status == "error"
    assert result.error_message == "图片读取失败"
    assert calls == {"load_upstream": False, "session_pair": False}


def test_recognition_result_error_factory():
    result = RecognitionResult.error("模型文件不存在")

    assert result.status == "error"
    assert result.error_message == "模型文件不存在"
