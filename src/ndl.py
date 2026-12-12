"""Japanese OCR with NDLOCR-Lite (National Diet Library, Japan; CC BY 4.0).

The upstream code is vendored unmodified in third_party/ndlocr_lite; its ONNX models are
downloaded at Docker build time (docker/fetch_ndlocr_models.py) into NDLOCR_MODEL_DIR.
"""
from __future__ import annotations

import functools
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from PIL import Image

VENDOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "third_party", "ndlocr_lite")
MODEL_DIR = os.environ.get("NDLOCR_MODEL_DIR", "/opt/ndlocr-models")
DET = "deim-s-1024x1024-261124.onnx"
REC30 = "parseq-ndl-24x256-30-tiny-499epoch-261124.onnx"
REC50 = "parseq-ndl-24x384-50-tiny-278epoch-261124.onnx"
REC100 = "parseq-ndl-24x768-100-tiny-153epoch-261124.onnx"
TABLE_CLASS = 15  # block_table in config/ndl.yaml


@dataclass
class NdlResult:
    text: str
    markdown: str
    confidence: float | None
    vertical: bool          # most detected lines are vertical
    line_count: int


@dataclass
class Layout:
    arr: np.ndarray
    detections: list

    @property
    def has_table(self) -> bool:
        return any(d["class_index"] == TABLE_CLASS for d in self.detections)


class _CachedDetector:
    """Hands precomputed detections to the upstream pipeline so layout runs only once."""

    def __init__(self, det, detections):
        self._det, self._detections = det, detections

    def detect(self, _img):
        return self._detections

    def __getattr__(self, name):
        return getattr(self._det, name)


_models = None
_lock = threading.Lock()


def available() -> bool:
    return os.path.isfile(os.path.join(MODEL_DIR, DET))


def _load(threads: int):
    global _models
    with _lock:
        if _models is None:
            if VENDOR not in sys.path:
                sys.path.insert(0, VENDOR)
            import onnxruntime as ort
            import ocr as ndl_ocr  # vendored NDLOCR-Lite module (not src.ocr)

            args = SimpleNamespace(
                det_weights=os.path.join(MODEL_DIR, DET),
                det_classes=os.path.join(VENDOR, "config", "ndl.yaml"),
                det_score_threshold=0.2, det_conf_threshold=0.25, det_iou_threshold=0.2,
                det_overlap_threshold=0.9,
                rec_weights=os.path.join(MODEL_DIR, REC100),
                rec_classes=os.path.join(VENDOR, "config", "NDLmoji.yaml"),
                device="cpu", enable_tcy=False,
            )
            # Upstream lets the detector use every host core, and ONNX Runtime's memory arena
            # keeps growing with each new line width. While the sessions are created, hand out
            # options that use the cores this run has and no arena (no measurable slowdown).
            real_options = ort.SessionOptions

            def options():
                o = real_options()
                o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
                o.enable_cpu_mem_arena = False
                return o

            ort.SessionOptions = options
            try:
                det = ndl_ocr.get_detector(args)
                rec30 = ndl_ocr.get_recognizer(args, os.path.join(MODEL_DIR, REC30))
                rec50 = ndl_ocr.get_recognizer(args, os.path.join(MODEL_DIR, REC50))
                rec100 = ndl_ocr.get_recognizer(args, os.path.join(MODEL_DIR, REC100))
            finally:
                ort.SessionOptions = real_options
            # Upstream recognizes lines in a thread pool sized by the host's CPU count, which on
            # a shared cloud host is far more than the cores this run is allotted.
            ndl_ocr.ThreadPoolExecutor = functools.partial(ThreadPoolExecutor,
                                                           max_workers=max(1, threads))
            _models = (ndl_ocr, det, rec30, rec50, rec100)
        return _models


def layout(image: Image.Image, threads: int = 1) -> Layout:
    _, det, *_ = _load(threads)
    arr = np.asarray(image.convert("RGB"))
    return Layout(arr, det.detect(arr))


def read_page(lay: Layout, threads: int = 1) -> NdlResult:
    """Full OCR of the page; lines come back in NDLOCR-Lite's reading order."""
    ndl_ocr, det, rec30, rec50, rec100 = _load(threads)
    out = ndl_ocr._run_ocr_on_image_array(_CachedDetector(det, lay.detections), rec30, rec50,
                                          rec100, "page.png", lay.arr, outputpath="",
                                          save_viz=False)
    lines = out["json_lines"]
    total = sum(len(l["text"]) for l in lines)
    conf = (round(sum(float(l["confidence"]) * len(l["text"]) for l in lines) / total, 3)
            if total else None)
    n = out["line_count"]
    text = "\n".join(l for l in out["text"].split("\n") if l.strip())
    return NdlResult(text=text, markdown=out["markdown_text"].strip() + "\n", confidence=conf,
                     vertical=n > 0 and out["vertical_line_count"] * 2 > n, line_count=n)
