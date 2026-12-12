"""Download pinned NDLOCR-Lite ONNX models and verify SHA256 (run at Docker build time).

Source: https://github.com/ndl-lab/ndlocr-lite (National Diet Library, Japan; CC BY 4.0).
The layout model's backbone is distilled from Meta DINOv3 and is also subject to the
DINOv3 License (copy in third_party/ndlocr_lite/LICENCE_DEPENDENCIES).
"""
import hashlib
import sys
import urllib.request

COMMIT = "339d8e458774f8f63b833135df16ccae500eb04a"
MODELS = {
    "deim-s-1024x1024-261124.onnx":
        "f9a41c8453dd687f370bee199fd6d47ecf583cc14f1d839a0b416db39b356e8c",
    "parseq-ndl-24x256-30-tiny-499epoch-261124.onnx":
        "063ec5b3201bce79d56c3ad73b5726cf76ec6a82f42e11a89466ae683755296c",
    "parseq-ndl-24x384-50-tiny-278epoch-261124.onnx":
        "d3dd9e7733aeff5c9f50687c7da6e8d01915a0bf07cfbefe1d9ac58241c61471",
    "parseq-ndl-24x768-100-tiny-153epoch-261124.onnx":
        "06462b0dbd5b0b8508545c8c3d485cf20dbf4ffa652fe145e69c9e7457080602",
}


def main(dest: str) -> None:
    for name, sha in MODELS.items():
        url = f"https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/{COMMIT}/src/model/{name}"
        data = urllib.request.urlopen(url, timeout=300).read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            sys.exit(f"{name}: sha256 mismatch ({got})")
        with open(f"{dest}/{name}", "wb") as f:
            f.write(data)
        print(name, "ok", len(data))


if __name__ == "__main__":
    main(sys.argv[1])
