"""Web demo (Gradio): try the CJK Document OCR pipeline on one file.

Files are processed in memory and are not stored or logged by this app.
"""
from __future__ import annotations

import os
import time

import gradio as gr

from src import ocr
from src.documents import DocumentError, iter_pages

MAX_BYTES = 10 * 1024 * 1024   # 10 MB per upload
MAX_PAGES = 3                  # pages per PDF/TIFF in this demo

APIFY_URL = "https://apify.com/domiq/cjk-document-ocr"
BENCH_URL = "https://github.com/paulexi/cjk-ocr-benchmark"

EXAMPLES = [
    ["examples/vertical_zh_woodblock.jpg", "auto", True],
    ["examples/vertical_ja_1908.jpg", "auto", True],
    ["examples/table_zh.jpg", "auto", True],
]

LANG_CHOICES = [("Detect automatically", "auto"), ("Traditional Chinese", "zh-Hant"),
                ("Simplified Chinese", "zh-Hans"), ("Japanese", "ja")]


def run(path: str | None, language: str, want_tables: bool):
    if not path:
        raise gr.Error("Upload an image or a PDF first.")
    if os.path.getsize(path) > MAX_BYTES:
        raise gr.Error("This demo accepts files up to 10 MB.")
    with open(path, "rb") as f:
        content = f.read()
    try:
        total, pages = iter_pages(content, MAX_PAGES)
    except DocumentError as e:
        raise gr.Error(str(e)) from None

    t0 = time.time()
    texts, tables, info = [], [], []
    try:
        for page in pages:
            if page.text_layer is not None:
                texts.append(page.text_layer)
                info.append(f"page {page.number}: PDF text layer")
                continue
            r = ocr.ocr_page(page.image, language_hint=language, want_tables=want_tables)
            texts.append(r.text)
            tables.extend(r.tables_csv)
            info.append(f"page {page.number}: {r.orientation or '-'}, {r.language or '-'}")
    except DocumentError as e:
        raise gr.Error(str(e)) from None

    summary = "; ".join(info) + f" — {time.time() - t0:.1f} s"
    if total > MAX_PAGES:
        summary += f" (demo reads the first {MAX_PAGES} of {total} pages)"
    sep = "\n\n" + "─" * 20 + "\n\n"
    tables_text = sep.join(tables) if tables else "(no table found)"
    return summary, sep.join(texts), tables_text


INTRO = f"""
# CJK Document OCR — vertical text & tables

Upload a scanned page in **Traditional Chinese, Simplified Chinese or Japanese**. Vertical pages
(直書 / 縦書き) are read column by column from right to left; tables come back as CSV.
Runs on CPU with open-source engines only (PP-OCRv6 via RapidOCR, and NDLOCR-Lite for Japanese).

**Many files, an API, or an AI agent?** The same pipeline runs as a hosted
[Apify Actor]({APIFY_URL}) (US$6 per 1,000 pages; Apify's free plan includes US$5 a month).
Accuracy against other tools: [public benchmark]({BENCH_URL}).
"""

FOOTER = f"""
**Privacy.** The app runs where you started it (for example your own Google Colab runtime). It
processes your file in memory and does not store, log or send it anywhere. Do not upload documents
you are not allowed to process.

**Limits of this demo.** One file at a time, up to 10 MB and the first {MAX_PAGES} pages. On a
2-core CPU a page takes about 3–40 s.

**Licenses.** App code: Apache-2.0. Third-party engines and models keep their own licenses
(see NOTICE.md); the NDLOCR-Lite layout model is also subject to the DINOv3 License, which prohibits
some end uses (for example military, weapons, espionage). Sample pages are public domain.

*Disclosure: this demo and the paid Apify Actor are made by the same publisher (Domiq Data). The
code was written with an AI assistant (Claude) and reviewed against the benchmark.*
"""

with gr.Blocks(title="CJK Document OCR — vertical text & tables", analytics_enabled=False,
               delete_cache=(600, 600)) as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column():
            file_in = gr.File(label="Image or PDF (up to 10 MB)", type="filepath",
                              file_types=[".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff",
                                          ".bmp", ".gif", ".pdf"])
            lang_in = gr.Dropdown(LANG_CHOICES, value="auto", label="Language")
            tables_in = gr.Checkbox(value=True, label="Extract tables as CSV")
            btn = gr.Button("Read text", variant="primary")
            gr.Examples(EXAMPLES, inputs=[file_in, lang_in, tables_in], label="Sample pages")
        with gr.Column():
            info_out = gr.Textbox(label="Detected", lines=1)
            text_out = gr.Textbox(label="Text (reading order)", lines=18, buttons=["copy"])
            tables_out = gr.Textbox(label="Tables (CSV)", lines=6, buttons=["copy"])
    gr.Markdown(FOOTER)
    btn.click(run, inputs=[file_in, lang_in, tables_in], outputs=[info_out, text_out, tables_out],
              concurrency_limit=1, api_visibility="undocumented")

def launch(**kwargs):
    """Load the models, then start the web UI (inline in Colab/Jupyter).

    No public share link by default: in Colab the app is shown through Colab's own connection,
    so uploads go only to your runtime. Pass share=True to get a temporary public gradio.live URL.
    """
    kwargs.setdefault("share", False)
    ocr.warmup()
    return demo.queue(max_size=10).launch(footer_links=["gradio"], **kwargs)


if __name__ == "__main__":
    launch(server_name="0.0.0.0", server_port=7860)
