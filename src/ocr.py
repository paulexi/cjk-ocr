"""OCR of one page image: RapidOCR (PP-OCRv6) for horizontal text, Tesseract *_vert for vertical."""
from __future__ import annotations

import os
import statistics
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import lang as langmod
from . import ndl
from .layout import (Box, columns_text, columns_to_markdown, find_tables, group_columns,
                     group_rows, is_cjk, is_vertical, quad_to_box, rows_to_markdown,
                     rows_to_text, skew_angle)

TESS_VERT = {"ja": "jpn_vert", "zh-Hant": "chi_tra_vert", "zh-Hans": "chi_sim_vert"}
TESSDATA = os.environ.get("TESSDATA_PREFIX")
DET_MAX_SIDE = int(os.environ.get("OCR_DET_MAX_SIDE", "1280"))


def _threads() -> int:
    if os.environ.get("OCR_THREADS"):
        return max(1, int(os.environ["OCR_THREADS"]))
    mem = os.environ.get("ACTOR_MEMORY_MBYTES") or os.environ.get("APIFY_MEMORY_MBYTES")
    if mem:  # Apify allots 1 CPU core per 4 GB of memory
        return max(1, int(int(mem) / 4096 + 0.5))
    return max(1, min(4, os.cpu_count() or 1))


@dataclass
class PageResult:
    orientation: str | None = None       # "horizontal" | "vertical"
    language: str | None = None
    text: str = ""
    markdown: str | None = None
    tables_csv: list[str] = field(default_factory=list)
    confidence: float | None = None
    engine: str = ""


_engine = None
_vert_engine = None
_lock = threading.Lock()
LINE_CLS = os.environ.get("OCR_LINE_CLS", "0") == "1"
VERT_REC_MODEL = os.environ.get("OCR_VERT_REC_MODEL")  # e.g. PP-OCRv6 medium rec (ONNX)
VERT_REC_KEYS = os.environ.get("OCR_VERT_REC_KEYS")


def vert_engine():
    """Recognizer for vertical columns: a larger PP-OCR model when one is configured."""
    global _vert_engine
    if not VERT_REC_MODEL:
        return engine()
    with _lock:
        if _vert_engine is None:
            from rapidocr import RapidOCR
            n = _threads()
            _vert_engine = RapidOCR(params={
                "Global.log_level": "error",
                "Rec.model_path": VERT_REC_MODEL,
                "Rec.rec_keys_path": VERT_REC_KEYS,
                "EngineConfig.onnxruntime.intra_op_num_threads": n,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            })
        return _vert_engine


def engine():
    global _engine
    with _lock:
        if _engine is None:
            from rapidocr import RapidOCR
            n = _threads()
            _engine = RapidOCR(params={
                "Global.log_level": "error",
                "Det.limit_type": "max",
                "Det.limit_side_len": DET_MAX_SIDE,
                "Det.use_dilation": False,  # keeps adjacent table cells apart
                "EngineConfig.onnxruntime.intra_op_num_threads": n,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            })
        return _engine


def _detect(img: np.ndarray):
    """Run detection only. Returns (crops, det_res, op_record) in RapidOCR's internal format."""
    eng = engine()
    pre, op = eng.preprocess_img(img)
    try:
        crops, det = eng.detect_and_crop(pre, op)
    except Exception:  # RapidOCRError: nothing detected
        return [], None, op
    return crops, det, op


def _recognize(img: np.ndarray, crops, det, op, use_cls: bool = LINE_CLS, rec_engine=None):
    eng = engine()
    if use_cls:
        imgs, cls = eng.cls_and_rotate(crops)
    else:  # the 0/180 line classifier flips upright lines of clean scans (and turned columns)
        from rapidocr.ch_ppocr_cls import TextClsOutput
        imgs, cls = crops, TextClsOutput()
    rec = (rec_engine or eng).recognize_txt(imgs)
    out = eng.build_final_output(img, det, cls, rec, crops, op)
    if out.boxes is None or out.txts is None:
        return [], []
    return list(out.boxes), [(t, float(s)) for t, s in zip(out.txts, out.scores)]


def _tesseract_vertical(img: Image.Image, lang: str) -> tuple[str, float | None]:
    model = TESS_VERT[lang]
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "page.png")
        img.save(p)
        cmd = ["tesseract", p, "stdout", "-l", model, "--psm", "5",
               "-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=0"]
        if TESSDATA:
            cmd[1:1] = ["--tessdata-dir", TESSDATA]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"tesseract failed: {r.stderr.strip()[:200]}")
    return parse_tsv(r.stdout)


def parse_tsv(tsv: str) -> tuple[str, float | None]:
    """Tesseract TSV -> text (one line per text line, CJK without spurious spaces), mean conf."""
    lines: dict[tuple, list[str]] = {}
    order: list[tuple] = []
    confs = []
    for row in tsv.splitlines()[1:]:
        f = row.split("\t")
        if len(f) < 12 or f[0] != "5":
            continue
        word = f[11].strip()
        if not word:
            continue
        key = (int(f[2]), int(f[3]), int(f[4]))  # block, paragraph, line
        if key not in lines:
            lines[key] = []
            order.append(key)
        lines[key].append(word)
        try:
            c = float(f[10])
            if c >= 0:
                confs.append(c)
        except ValueError:
            pass
    out = []
    prev_block = None
    for key in order:
        words = lines[key]
        s = words[0]
        for w in words[1:]:
            s = s + w if (is_cjk(s[-1]) or is_cjk(w[0])) else s + " " + w
        if prev_block is not None and key[:2] != prev_block:
            out.append("")
        out.append(s)
        prev_block = key[:2]
    conf = round(statistics.mean(confs) / 100, 3) if confs else None
    return "\n".join(out), conf


def ocr_page(image: Image.Image, language_hint: str = "auto", want_tables: bool = True,
             want_markdown: bool = False, fix_script: bool = True) -> PageResult:
    arr = np.asarray(image)[:, :, ::-1].copy()  # RGB -> BGR for OpenCV-based pipeline
    crops, det, op = _detect(arr)
    res = PageResult()
    if det is None or det.boxes is None or len(det.boxes) == 0:
        return res
    sizes = []
    for q in det.boxes:
        xs, ys = [p[0] for p in q], [p[1] for p in q]
        sizes.append((max(xs) - min(xs), max(ys) - min(ys)))
    hint = None if language_hint in (None, "", "auto") else language_hint

    if is_vertical(sizes):
        res.orientation = "vertical"
        res.engine = "tesseract"
        if ndl.available() and hint in (None, "ja"):
            # NDLOCR-Lite reads Japanese far better than jpn_vert. A few lines read by PP-OCR
            # tell Japanese (kana) from Chinese, which goes on to Tesseract's chi_*_vert models.
            if hint == "ja" or _sample_is_japanese(crops):
                return _ndl_result(res, ndl.layout(image, _threads()), want_markdown)
            text, conf = "", None
            if VERT_ZH == "ppocr":
                return _ppocr_vertical(res, arr, crops, det, op, hint, want_markdown, fix_script)
        elif hint and hint != "ja" and VERT_ZH == "ppocr":
            return _ppocr_vertical(res, arr, crops, det, op, hint, want_markdown, fix_script)
        elif hint:
            text, conf = _tesseract_vertical(image, hint)
        else:
            text, conf = _tesseract_vertical(image, "ja")  # kana show up clearly
        if hint:
            res.language, res.text, res.confidence = hint, text, conf
        elif langmod.kana_ratio(text) > 0.05:
            res.language, res.text, res.confidence = "ja", text, conf
        else:
            text, conf = _tesseract_vertical(image, "zh-Hant")
            if langmod.looks_traditional(text) or langmod.han_count(text) < 2:
                res.language, res.text, res.confidence = "zh-Hant", text, conf
            else:
                t2, c2 = _tesseract_vertical(image, "zh-Hans")
                res.language, res.text, res.confidence = "zh-Hans", t2, c2
        if langmod.han_count(res.text) == 0 and not res.text.strip():
            res.language = None
        if want_markdown:
            res.markdown = columns_to_markdown(res.text.split("\n\n"))
        return res

    res.orientation = "horizontal"
    if ndl.available() and hint in (None, "ja") and (hint == "ja" or _sample_is_japanese(crops)):
        # Japanese text pages go to NDLOCR-Lite. Pages whose layout has a table stay with
        # PP-OCR, whose rows give the CSV and keep text, markdown and CSV consistent.
        lay = ndl.layout(image, _threads())
        if not (want_tables and lay.has_table):
            _ndl_result(res, lay, want_markdown)
            if res.text.strip():
                return res
            res = PageResult(orientation="horizontal")  # nothing read: fall back to PP-OCR

    res.engine = "rapidocr"
    quads, txt_scores = _recognize(arr, crops, det, op)
    boxes = [quad_to_box(q, t, s) for q, (t, s) in zip(quads, txt_scores) if t.strip()]
    if not boxes:
        return res
    res.language = hint or langmod.detect("".join(b.text for b in boxes))
    if fix_script:
        for b in boxes:
            b.text = langmod.normalize_script(b.text, res.language)
    rows = group_rows(boxes, skew_angle(quads))
    res.text = rows_to_text(rows)
    total = sum(len(b.text) for b in boxes)
    res.confidence = round(sum(b.score * len(b.text) for b in boxes) / max(1, total), 3)
    tables = find_tables(rows) if (want_tables or want_markdown) else []
    if want_tables:
        res.tables_csv = [t.csv() for t in tables]
    if want_markdown:
        res.markdown = rows_to_markdown(rows, tables)
    return res


VERT_ZH = os.environ.get("OCR_VERTICAL_ZH", "ppocr")  # "tesseract": previous behaviour


def _ppocr_vertical(res: PageResult, arr, crops, det, op, hint, want_markdown: bool,
                    fix_script: bool) -> PageResult:
    """Vertical Chinese: PP-OCR reads each column (crops taller than wide are turned 90 degrees
    before recognition); columns are ordered right to left."""
    res.engine = "rapidocr"
    quads, txt_scores = _recognize(arr, crops, det, op, use_cls=False, rec_engine=vert_engine())
    keep = [i for i, (t, _) in enumerate(txt_scores) if t.strip()]
    if not keep:
        return res
    quads = [quads[i] for i in keep]
    texts = [txt_scores[i][0] for i in keep]
    scores = [txt_scores[i][1] for i in keep]
    res.language = hint or langmod.detect("".join(texts))
    if fix_script:
        texts = [langmod.normalize_script(t, res.language) for t in texts]
    res.text = columns_text(group_columns(quads, texts, scores))
    total = sum(len(t) for t in texts)
    res.confidence = round(sum(s * len(t) for t, s in zip(texts, scores)) / max(1, total), 3)
    if want_markdown:
        res.markdown = columns_to_markdown(res.text.split("\n\n"))
    return res


SAMPLE_BOXES = 5


def _sample_is_japanese(crops) -> bool:
    """Recognize the longest few text boxes with PP-OCR and look for kana."""
    if not crops:
        return False
    sample = sorted(crops, key=lambda c: max(c.shape[:2]), reverse=True)[:SAMPLE_BOXES]
    eng = engine()
    try:
        imgs, _ = eng.cls_and_rotate(sample)
        txts = eng.recognize_txt(imgs).txts or ()
    except Exception:
        return False
    return langmod.kana_ratio("".join(txts)) > 0.05


def _ndl_result(res: PageResult, lay, want_markdown: bool) -> PageResult:
    r = ndl.read_page(lay, _threads())
    res.engine = "ndlocr-lite"
    res.language = "ja" if r.text.strip() else None
    res.text, res.confidence = r.text, r.confidence
    res.markdown = r.markdown if want_markdown else None
    return res


def warmup():
    """Load models (used at Docker build time and at start)."""
    img = Image.new("RGB", (400, 100), "white")
    t = time.time()
    ocr_page(img)
    return time.time() - t
