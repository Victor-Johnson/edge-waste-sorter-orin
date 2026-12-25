"""Convert the static ONNX detector to FP16 weights for the in-browser demo.

Needs onnxconverter-common: uv run --with onnxconverter-common python host/export/export_browser_fp16.py
Inputs and outputs stay float32, so callers do not change.
"""

import hashlib
from pathlib import Path

import onnx
from onnxconverter_common import float16

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "exports/02_yolo26m_best_static640_opset17.onnx"
OUTPUT = ROOT / "exports/02_yolo26m_best_browser_fp16.onnx"


def main() -> None:
    model = float16.convert_float_to_float16(onnx.load(SOURCE), keep_io_types=True)
    # The converter leaves stale float32 annotations around Resize; the runtime infers them.
    del model.graph.value_info[:]
    onnx.checker.check_model(model)
    onnx.save(model, OUTPUT)
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    print(f"{OUTPUT.name}: {OUTPUT.stat().st_size / 2**20:.1f} MiB, sha256 {digest}")


if __name__ == "__main__":
    main()
