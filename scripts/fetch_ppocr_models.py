"""Download the pinned PP-OCRv6 medium recognition model (ONNX) and verify SHA256.

Used for vertical Chinese columns. Source: https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx
(PaddlePaddle, Apache-2.0), pinned to one revision. Writes inference.onnx and dict.txt (the
character list from inference.yml, one character per line, as RapidOCR's rec_keys_path expects).
Run at Docker build time: python fetch_ppocr_models.py DEST_DIR
"""
import hashlib
import os
import sys
import urllib.request

import yaml

REPO = "PaddlePaddle/PP-OCRv6_medium_rec_onnx"
REVISION = "50c7eacafc52fa7bcf4194e8cd08e46f8558504b"
FILES = {
    "inference.onnx": "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba",
    "inference.yml": "991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129",
}


def fetch(name: str, sha: str) -> bytes:
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
    data = urllib.request.urlopen(url, timeout=600).read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        sys.exit(f"{name}: sha256 mismatch ({got})")
    return data


def main(dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    onnx = fetch("inference.onnx", FILES["inference.onnx"])
    with open(os.path.join(dest, "inference.onnx"), "wb") as f:
        f.write(onnx)
    cfg = yaml.safe_load(fetch("inference.yml", FILES["inference.yml"]))
    chars = cfg["PostProcess"]["character_dict"]
    with open(os.path.join(dest, "dict.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(chars) + "\n")
    print("PP-OCRv6 medium rec ok", len(onnx), "bytes,", len(chars), "characters")


if __name__ == "__main__":
    main(sys.argv[1])
