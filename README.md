# CJK Document OCR — vertical text & tables

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/paulexi/cjk-ocr/blob/main/demo.ipynb)

OCR for scanned **Traditional Chinese, Simplified Chinese and Japanese** pages. Vertical pages
(直書 / 縦書き) are read column by column from right to left; tables are rebuilt as CSV; language
and orientation are detected per page. CPU only, open-source engines only.

This is the pipeline behind the hosted [CJK Document OCR Actor on Apify](https://apify.com/domiq/cjk-document-ocr)
(same OCR code; the Actor adds batch input, PDF handling at scale, an API and pay-per-page billing).

## Try it

- **In the browser, nothing to install:** open the notebook in Colab (button above) and choose
  *Runtime → Run all*. It installs the packages and downloads the models (about a minute), reads a
  sample page, then shows an upload button for your own image or PDF. Everything runs in your own
  Colab runtime, on your own Google account's free quota.
- **Locally:**

  ```bash
  git clone https://github.com/paulexi/cjk-ocr && cd cjk-ocr
  pip install -r requirements.txt
  sh setup_models.sh            # prints the environment variables to set
  python app.py                 # web app on http://localhost:7860
  ```

- **From Python:**

  ```python
  from PIL import Image
  from src.ocr import ocr_page
  r = ocr_page(Image.open("page.jpg").convert("RGB"))
  print(r.orientation, r.language, r.text, r.tables_csv)
  ```

## How it works

- Text detection: PP-OCRv6 small detector ([RapidOCR](https://github.com/RapidAI/RapidOCR)). If most
  detected regions are tall and narrow, the page is vertical.
- Japanese pages (decided by the share of kana in a few sample lines) go to
  [NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite) by the National Diet Library, Japan, which
  handles layout, reading order and recognition.
- Vertical Chinese: each column is recognised with the PP-OCRv6 medium model, and columns are ordered
  right to left using their true width and the page's skew.
- Horizontal text and tables: PP-OCRv6 recognition; lines and table cells are rebuilt from the box
  positions; tables are emitted as CSV.
- Traditional vs Simplified Chinese is detected per page, and stray characters from the wrong
  script are corrected (OpenCC tables).

## Accuracy

Measured on a public benchmark that we maintain, with pages we chose:
[paulexi/cjk-ocr-benchmark](https://github.com/paulexi/cjk-ocr-benchmark). On 11 real public-domain
scans the overall character error rate is 6.1% (first 7 pages) and 17.0% (4 held-out pages);
PaddleOCR-VL 1.8 is more accurate (2.1% and 5.2%) but needs a GPU or minutes per page on CPU.
Missing punctuation between columns of old letterpress books is the largest remaining error.

## Files

- `src/` — the OCR pipeline (`ocr.py` entry point `ocr_page`, `layout.py` reading order and tables,
  `lang.py` language and script, `ndl.py` NDLOCR-Lite wrapper, `documents.py` image/PDF pages).
- `app.py` — Gradio web demo for running locally; `demo.ipynb` — Colab notebook.
- `scripts/` — download NDLOCR-Lite's code and models, the PP-OCRv6 medium model and the sample
  pages, each pinned and checked by SHA256 (`setup_models.sh` runs them all).

## Licenses

- This repository's code: Apache-2.0 (`LICENSE`).
- NDLOCR-Lite (downloaded unmodified into `third_party/ndlocr_lite`): CC BY 4.0, © National Diet
  Library, Japan. Its layout model's backbone is distilled from Meta DINOv3 and is subject to the
  DINOv3 License (included with the download as `LICENCE_DEPENDENCIES`), which restricts some end
  uses (for example military, weapons, espionage).
- Other components and models: see `NOTICE.md`.
- Sample pages: public-domain scans from Wikisource (資治通鑑, Song-dynasty woodblock print in
  四部叢刊; 新渡戶稻造『武士道』, 櫻井鷗村 translation, 1908) and a synthetic table page from the
  benchmark.

*Disclosure: published by Domiq Data, which also sells the hosted Apify Actor. The code was written
with an AI assistant (Claude).*
