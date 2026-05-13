import copy
import importlib.util
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime

from config import AppConfig
from recognition_backend.result import RecognitionResult


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = PROJECT_ROOT / "vendor/Chinese_license_plate_detection_recognition"


def _resolve_project_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def read_image(image_path: str) -> Any | None:
    try:
        data = np.fromfile(image_path, dtype=np.uint8)
    except (OSError, ValueError):
        return None

    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def attach_detection_scores(raw_results: list[dict[str, Any]], outputs: Any) -> list[dict[str, Any]]:
    enriched_results = [dict(item) for item in raw_results]
    for result, output in zip(enriched_results, outputs):
        result["detect_conf"] = float(output[4])
    return enriched_results


def choose_best_result(raw_results: list[dict[str, Any]]) -> RecognitionResult:
    if not raw_results:
        return RecognitionResult.no_plate()

    def score(item: dict[str, Any]) -> float:
        value = item.get("detect_conf", item.get("confidence", 0.0))
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    candidates = [item for item in raw_results if item.get("plate_no")]
    if not candidates:
        return RecognitionResult.no_plate()

    best = max(candidates, key=score)
    return RecognitionResult(
        status="success",
        plate_number=best.get("plate_no"),
        confidence=round(score(best), 4),
        plate_color=best.get("plate_color") or None,
    )


class ChineseLprOnnxRecognizer:
    def __init__(self, config: AppConfig):
        self.config = config
        self._onnx_infer: Any | None = None
        self._session_detect: onnxruntime.InferenceSession | None = None
        self._session_rec: onnxruntime.InferenceSession | None = None

    def _load_upstream_module(self) -> Any:
        if self._onnx_infer is not None:
            return self._onnx_infer

        if not UPSTREAM_DIR.exists():
            raise FileNotFoundError(f"upstream project not found: {UPSTREAM_DIR}")

        module_path = UPSTREAM_DIR / "onnx_infer.py"
        if not module_path.exists():
            raise FileNotFoundError(f"upstream module not found: {module_path}")

        spec = importlib.util.spec_from_file_location("chinese_lpr_upstream_onnx_infer", module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"could not load upstream module: {module_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._onnx_infer = module
        return self._onnx_infer

    def _session_pair(self) -> tuple[onnxruntime.InferenceSession, onnxruntime.InferenceSession]:
        if self._session_detect is None or self._session_rec is None:
            detect_model_path = _resolve_project_path(self.config.detect_model_path)
            rec_model_path = _resolve_project_path(self.config.rec_model_path)
            if not detect_model_path.exists():
                raise FileNotFoundError(f"detect model not found: {detect_model_path}")
            if not rec_model_path.exists():
                raise FileNotFoundError(f"recognition model not found: {rec_model_path}")

            providers = ["CPUExecutionProvider"]
            self._session_detect = onnxruntime.InferenceSession(
                str(detect_model_path),
                providers=providers,
            )
            self._session_rec = onnxruntime.InferenceSession(
                str(rec_model_path),
                providers=providers,
            )
        assert self._session_detect is not None
        assert self._session_rec is not None
        return self._session_detect, self._session_rec

    def recognize_image(self, image_path: str) -> RecognitionResult:
        try:
            img = read_image(image_path)
            if img is None:
                return RecognitionResult.error("图片读取失败")

            onnx_infer = self._load_upstream_module()
            session_detect, session_rec = self._session_pair()

            img0 = copy.deepcopy(img)
            img_size = (640, 640)
            prepared, ratio, left, top = onnx_infer.detect_pre_precessing(img, img_size)
            y_onnx = session_detect.run(
                [session_detect.get_outputs()[0].name],
                {session_detect.get_inputs()[0].name: prepared},
            )[0]
            outputs = onnx_infer.post_precessing(y_onnx, ratio, left, top)
            raw_results = onnx_infer.rec_plate(outputs, img0, session_rec)
            scored_results = attach_detection_scores(raw_results, outputs)
            return choose_best_result(scored_results)
        except Exception as exc:
            logger.exception("License plate recognition failed")
            return RecognitionResult.error(str(exc))
