"""Export the tile-OCR CNN to ONNX for on-device inference (ONNX Runtime).

Produces two files next to each other:

* ``cnn_ocr.onnx``: input ``input`` float32 ``[N, 1, S, S]`` (S = image size,
  32 by default), output ``logits`` float32 ``[N, len(alphabet)]``. The batch
  dimension is dynamic so the app can classify all 225 cells in one call.
* ``cnn_ocr.json``: what the app needs to reproduce the Python preprocessing
  and to decode the output (alphabet, image size, normalisation).

Preprocessing to reproduce on device (see ``cnn_ocr.tensor_from_array``):
grayscale (ITU-R 601-2 luma, as PIL ``convert("L")``), resize to S×S with
bilinear filtering, scale to [0, 1], then ``(x - 0.5) / 0.5``.

Usage::

    python -m scrabble.export_onnx \
        --checkpoint models/cnn_checkpoint/cnn_ocr.pt \
        --out mobile/assets/models/cnn_ocr.onnx \
        --verify-manifest webdata/cnn_manifest_flat.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

OPSET = 17


def export(checkpoint: str, out_path: str) -> Dict[str, Any]:
    import torch

    from . import cnn_ocr

    model, meta = cnn_ocr.load_checkpoint(checkpoint, device="cpu")
    image_size = int(meta.get("config", {}).get("image_size", 32))
    alphabet: List[str] = list(meta["alphabet"])

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    dummy = torch.zeros(1, 1, image_size, image_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        out_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=OPSET,
        dynamo=False,
    )

    info = {
        "format": "onnx",
        "opset": OPSET,
        "input": {"name": "input", "shape": ["batch", 1, image_size, image_size], "dtype": "float32"},
        "output": {"name": "logits", "shape": ["batch", len(alphabet)], "dtype": "float32"},
        "alphabet": alphabet,
        "alphabet_notes": "'.' = empty cell, 'A'-'Z' = letter tile, '?' = blank tile",
        "preprocess": {
            "grayscale": "ITU-R 601-2 luma: L = (299*R + 587*G + 114*B) / 1000",
            "resize": {"width": image_size, "height": image_size, "filter": "bilinear"},
            "scale": 1.0 / 255.0,
            "mean": 0.5,
            "std": 0.5,
        },
        "postprocess": "softmax(logits) then argmax; reject below the app's min confidence",
        "source_checkpoint": os.path.basename(checkpoint),
    }
    meta_path = str(Path(out_path).with_suffix(".json"))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return info


def _load_samples(manifest: str, limit: Optional[int]) -> List[Dict[str, str]]:
    base = Path(manifest).resolve().parent
    out = []
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            p = Path(rec["path"])
            if not p.exists():
                # Manifests store absolute paths from the author's machine:
                # fall back to <manifest dir>/<parent dir>/<file name>.
                p = base / p.parent.name / p.name
            if p.exists():
                out.append({"path": str(p), "label": rec["label"]})
            if limit and len(out) >= limit:
                break
    return out


def verify(checkpoint: str, onnx_path: str, manifest: str, limit: Optional[int] = None) -> Dict[str, Any]:
    """Compare PyTorch and ONNX Runtime on real labelled crops."""
    import onnxruntime as ort
    import torch
    from PIL import Image

    from . import cnn_ocr

    model, meta = cnn_ocr.load_checkpoint(checkpoint, device="cpu")
    alphabet = list(meta["alphabet"])
    image_size = int(meta.get("config", {}).get("image_size", 32))
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    samples = _load_samples(manifest, limit)
    if not samples:
        raise SystemExit(f"no readable samples in {manifest}")

    batch = []
    for s in samples:
        img = np.array(Image.open(s["path"]).convert("RGB"))[:, :, ::-1]  # BGR like cv2
        batch.append(cnn_ocr.tensor_from_array(np.ascontiguousarray(img), image_size=image_size))
    x = torch.cat(batch, dim=0)
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(["logits"], {"input": x.numpy()})[0]

    labels = [cnn_ocr.normalize_label(s["label"]) or s["label"] for s in samples]
    pred_ref = [alphabet[i] for i in ref.argmax(1)]
    pred_onnx = [alphabet[i] for i in got.argmax(1)]
    return {
        "samples": len(samples),
        "max_abs_logit_diff": float(np.abs(ref - got).max()),
        "argmax_agreement": float(np.mean([a == b for a, b in zip(pred_ref, pred_onnx)])),
        "torch_accuracy": float(np.mean([p == l for p, l in zip(pred_ref, labels)])),
        "onnx_accuracy": float(np.mean([p == l for p, l in zip(pred_onnx, labels)])),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Export the tile CNN to ONNX")
    p.add_argument("--checkpoint", default="models/cnn_checkpoint/cnn_ocr.pt")
    p.add_argument("--out", default="mobile/assets/models/cnn_ocr.onnx")
    p.add_argument("--verify-manifest", default=None, help="labelled crops to compare torch vs onnx")
    p.add_argument("--verify-limit", type=int, default=None)
    args = p.parse_args(argv)

    info = export(args.checkpoint, args.out)
    print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes), {len(info['alphabet'])} classes")
    if args.verify_manifest:
        report = verify(args.checkpoint, args.out, args.verify_manifest, args.verify_limit)
        print(json.dumps(report, indent=2))
        if report["argmax_agreement"] < 1.0 or report["max_abs_logit_diff"] > 1e-3:
            print("ONNX output diverges from PyTorch")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
