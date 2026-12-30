# Website

The project page at [edge.victorjohnson.dev](https://edge.victorjohnson.dev). React, TypeScript and Vite, served as static files by Nginx. No model runs on the server.

From the repository root (only Docker is needed):

```bash
make site-up      # http://127.0.0.1:8080
make site-test    # TypeScript tests, including parity with the Python decoder
make site-check
```

**Numbers.** Everything in `src/data/` is generated from saved results by `make site-data`. Do not edit those files by hand. The wall of item photos comes from `scripts/build_item_wall.py`, which needs the WaRP-D photos and saved predictions, and stops if its counts differ from the published study. `scripts/build_sample_photos.py` copies the five photos visitors can try, and accepts only photos that did not help choose the threshold. The replay also needs the saved prediction tape in `benchmarks/runs/policy/`, which is not in Git.

**In-browser detector.** Build the FP16 model, copy it to `web/public/model/detector-fp16.onnx`, then start the site with the detector on:

```bash
uv run --with onnxconverter-common python host/export/export_browser_fp16.py
mkdir -p web/public/model && cp exports/02_yolo26m_best_browser_fp16.onnx web/public/model/detector-fp16.onnx
make site-up VITE_DETECTOR=on
```

It uses WebGPU when the browser supports 16-bit shaders, otherwise WebAssembly. `src/detector/decode.ts` mirrors `edge/pipeline/decode.py`; change them together.
