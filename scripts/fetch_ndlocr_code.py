"""Download the NDLOCR-Lite code used by this app and verify SHA256 (run at Docker build time).

Source: https://github.com/ndl-lab/ndlocr-lite (National Diet Library, Japan; CC BY 4.0), one pinned
commit, unmodified. Only the modules needed to read one page image are fetched (layout detection,
reading order, line recognition, configs) plus the upstream licence files. The upstream file
`LICENCE_DEPENDENCEIES` (sic) is saved as `LICENCE_DEPENDENCIES`; it includes the DINOv3 License.
"""
import hashlib
import os
import sys
import urllib.request

COMMIT = "339d8e458774f8f63b833135df16ccae500eb04a"
FILES = {
    "LICENCE": "12538e73c4a1e05fc0c0b75d9d4de657f139d94ebc5f44b03a84cc1f793358f0",
    "LICENCE_DEPENDENCIES": "73bf4bb88c77c302c00e7c237460beff4c63219c73c7521dab0f2f79dca324e6",
    "config/NDLmoji.yaml": "f6ad5a2de444b495155866af811cf1a98309dcae3225db802767ea531a2dc529",
    "config/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "config/ndl.yaml": "0cd4579df29f448b1032e2d60ba3e2c168cae4da5a6b67ce2df52d0db01027a2",
    "deim.py": "6f762c8d09c96dcf850e264b4ec65916cfcad218e5306ba5c16abfdcc6441063",
    "model_download.py": "8a6b34dba98b62276e8f39fb75659ce8de803655831bda30f23a25e748ea6df7",
    "ndl_parser.py": "a2856189343ab23b187fdf5912516df46fa83827b65ad84044747953e4af3bf1",
    "ocr.py": "7047db17eba6b88405d3be23e57bedf98d37cbffee869d20acd48b7b7b133555",
    "parseq.py": "4137f12ad73f605085fda30d51c1c145561f87214c5fffef7bdc200929671492",
    "pdf_output_utils.py": "13fd2c79eff54f9423cb79d4d6a5cf43acb08157a23bca0c8ca3dab8532f570a",
    "reading_order/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "reading_order/order/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "reading_order/order/parse_xml.py": "53d360a425f413196764912cfda869136ec178a38b68f79ceff01cc81b19ce8d",
    "reading_order/order/reorder.py": "10f70501a54d1b84a0c87668aa80ac91eaf0b9c139393823578170617816ab5e",
    "reading_order/order/smooth_order.py": "e65da8b03e989d850c1dfaa391c6b5bd158de5c8a3caddfa4ba59ef86b1feab3",
    "reading_order/order/warichu_block.py": "50a31488e86c338078b366c0d506584949fbbbb7970e0cc2cb58069c883a3012",
    "reading_order/order/wrap_dataset.py": "57e3f2e9c4fe2bb4bf7ac96416634509b5f1f76911f59e178d65e1f93986eada",
    "reading_order/utils/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "reading_order/utils/file.py": "8a8f27d3babe228417421a94914e5df953c7384935475e43411281c061f89e87",
    "reading_order/utils/logger.py": "b4b18f9d7a3a7cc84ee34568622c30d721d418d571129430b5ecd2a7a6d9aee0",
    "reading_order/utils/time.py": "38936d312df9298d82196eaefd54c67fd1cfa68fdb51421669bc99bd211d6eeb",
    "reading_order/utils/xml.py": "4f2660326e3d3f20aa8ea94544ade6d6041ec11731fb5feca6c66e8289bb9efa",
    "reading_order/xy_cut/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "reading_order/xy_cut/block_xy_cut.py": "5c5790d0a85beff5c1a1246e0369daa9a15a12f50e312f1e9b0e332d74b34f94",
    "reading_order/xy_cut/eval.py": "c424b8954ef844b44bb0067487b15d29c841abbec8aaa14a3adf41d2dc09fa60",
    "version.py": "6481bdb3d1ac27e6ca648c5b6711a905467b38eaa3dc853f30e9ef2f9539ff4e"
}
UPSTREAM = {"LICENCE": "LICENCE", "LICENCE_DEPENDENCIES": "LICENCE_DEPENDENCEIES"}


def main(dest: str) -> None:
    for rel, sha in FILES.items():
        up = UPSTREAM.get(rel, "src/" + rel)
        url = f"https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/{COMMIT}/{up}"
        data = urllib.request.urlopen(url, timeout=120).read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            sys.exit(f"{rel}: sha256 mismatch ({got})")
        path = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        print("ok", rel)


if __name__ == "__main__":
    main(sys.argv[1])
