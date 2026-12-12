"""Download the sample pages shown in the demo and verify SHA256 (run at Docker build time).

From https://github.com/paulexi/cjk-ocr-benchmark (pages and data CC0; the scans are public domain):
a Song-dynasty woodblock print of 資治通鑑 (四部叢刊), 新渡戶稻造『武士道』(櫻井鷗村 tr., 1908),
and a synthetic table page.
"""
import hashlib
import os
import sys
import urllib.request

COMMIT = "c4cda86d97cdfa4573ae95cba40f321b8fadf8d8"
FILES = {
    "vertical_zh_woodblock.jpg": ("real_scans/images/rs_tw_vc_00_scan.jpg",
                                  "5e137b501d2d8b3aad014a5138c7921b8ade58f502ee50d3e399da7a682924c7"),
    "vertical_ja_1908.jpg": ("real_scans/images/rs_jp_v_00_scan.jpg",
                             "b6fe629c1a3706acc696f2a8995a14f2c7714d1bbcc2c5c4c3bf1323c6c7bac0"),
    "table_zh.jpg": ("images/tw_table_00_scan.jpg",
                     "ab4f019d2bc4b9cbd2d31dcde07a5680581eb0c3363112c8ba10435279bdbb1e"),
}


def main(dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    for name, (path, sha) in FILES.items():
        url = f"https://raw.githubusercontent.com/paulexi/cjk-ocr-benchmark/{COMMIT}/{path}"
        data = urllib.request.urlopen(url, timeout=120).read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            sys.exit(f"{name}: sha256 mismatch ({got})")
        with open(os.path.join(dest, name), "wb") as f:
            f.write(data)
        print("ok", name)


if __name__ == "__main__":
    main(sys.argv[1])
