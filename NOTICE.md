# Third-party components

| Component | License | Use |
|---|---|---|
| [RapidOCR](https://github.com/RapidAI/RapidOCR) 3.10 incl. bundled PP-OCRv6 small det/rec and PP-OCR cls ONNX models ([PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)) | Apache-2.0 | Text detection, horizontal recognition |
| [PP-OCRv6 medium rec ONNX](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx) (PaddlePaddle, revision 50c7eac, SHA256-pinned) | Apache-2.0 | Vertical Chinese recognition |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT | Model inference |
| [Gradio](https://github.com/gradio-app/gradio) | Apache-2.0 | Web interface of this demo |
| [OpenCC](https://github.com/yichen0831/opencc-python) (opencc-python-reimplemented) | Apache-2.0 | Traditional/Simplified detection and correction |
| [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) / PDFium | Apache-2.0 / BSD-3-Clause | PDF text layer and rendering |
| [Pillow](https://github.com/python-pillow/Pillow) | MIT-CMU | Image decoding |
| [OpenCV](https://github.com/opencv/opencv-python) (headless) | Apache-2.0 / MIT | Image processing (via RapidOCR) |
| [NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite) by the National Diet Library, Japan (commit 339d8e4; unmodified subset of the code in `third_party/ndlocr_lite`, ONNX models SHA256-pinned) | CC BY 4.0 | Japanese layout detection, reading order and recognition |
| NDLOCR-Lite layout model backbone (ViT-Tiny distilled from [Meta DINOv3](https://github.com/facebookresearch/dinov3)) | DINOv3 License (full text in `third_party/ndlocr_lite/LICENCE_DEPENDENCIES`) | Part of the NDLOCR-Lite layout model |
| [PyYAML](https://github.com/yaml/pyyaml) / [lxml](https://github.com/lxml/lxml) / [tqdm](https://github.com/tqdm/tqdm) / [NetworkX](https://github.com/networkx/networkx) | MIT / BSD-3-Clause / MPL-2.0 and MIT / BSD-3-Clause | NDLOCR-Lite dependencies |
