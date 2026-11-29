import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

pytest.importorskip("torch")
pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")


def test_export_matches_torch(tmp_path):
    from scrabble import export_onnx

    out = tmp_path / "cnn_ocr.onnx"
    ckpt = os.path.join(ROOT, "models", "cnn_checkpoint", "cnn_ocr.pt")
    info = export_onnx.export(ckpt, str(out))
    assert len(info["alphabet"]) == 28
    meta = json.loads((tmp_path / "cnn_ocr.json").read_text())
    assert meta["input"]["shape"][1:] == [1, 32, 32]

    manifest = os.path.join(ROOT, "webdata", "cnn_manifest_flat.jsonl")
    report = export_onnx.verify(ckpt, str(out), manifest, limit=64)
    assert report["argmax_agreement"] == 1.0
    assert report["max_abs_logit_diff"] < 1e-3
