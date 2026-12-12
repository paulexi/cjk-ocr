#!/bin/sh
# Download the NDLOCR-Lite code, the models and the sample pages (pinned, SHA256-verified).
set -e
cd "$(dirname "$0")"
python scripts/fetch_ndlocr_code.py third_party/ndlocr_lite
mkdir -p models/ndlocr models/ppocr
python scripts/fetch_ndlocr_models.py models/ndlocr
python scripts/fetch_ppocr_models.py models/ppocr
python scripts/fetch_examples.py examples
echo "Done. Set these before running:"
echo "  export NDLOCR_MODEL_DIR=$PWD/models/ndlocr"
echo "  export OCR_VERT_REC_MODEL=$PWD/models/ppocr/inference.onnx OCR_VERT_REC_KEYS=$PWD/models/ppocr/dict.txt"
