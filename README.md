# When should a waste sorter ask for help?

An AI that looks at recycling and says what each piece is made of. It sorts what it is sure about and asks a person about the rest. It runs on a Jetson Orin Nano, a computer small enough to sit beside the belt, and I measured how sure it needs to be.

**[See it working at edge.victorjohnson.dev](https://edge.victorjohnson.dev)**

![The project page: photos of all 774 test items, split by a line you can drag](web/screenshot.jpg)

## What I found

| Question | Answer |
| --- | --- |
| How much can it sort alone? | 40% of 774 labelled items in held-out photos, with 1 of those 308 in the wrong material |
| What is its main weakness? | Missing items. It never noticed 23% of them |
| Can its confidence be trusted? | Only after calibration, which cut the average gap from 11 points to 3 |
| Did it survive export? | Yes. mAP50-95 is 0.462 on the desktop and 0.470 as TensorRT FP16 on the Jetson (different evaluator versions) |
| How fast is it really? | 21 ms for the model alone, 91 ms per frame once video and tracking are included |
| What broke? | The tracker gave one bottle two IDs, so it was sent to a person and also suggested for plastic |

[EVIDENCE.md](EVIDENCE.md) has the method, limits and commands behind every number.

## How it works

```text
video -> YOLO26m on TensorRT FP16 -> BoT-SORT tracking -> decision policy -> sort, or ask a person
```

- `edge/` runs on the Jetson: inference, tracking, policy, hash-checked startup and a private dashboard.
- `scripts/` has the benchmarks and the [risk study](scripts/evaluate_routing_risk.py), whose [protocol](configs/risk_study.yaml) was committed before it was run.
- `web/` is the public page. Its interactive demo runs the detector in the visitor's browser.

## Run it

```bash
uv sync
make test
make site-up                                      # website on http://127.0.0.1:8080
make dashboard SOURCE=... MODEL=...               # live dashboard on http://127.0.0.1:8000
```

The weights, dataset and videos are not in this repository. `make help` lists everything else.

## What it doesn't prove

Nothing is physically sorted, and it has only run on recorded video. The risk study uses single photos, while the Jetson policy watches several frames. There are few glass and metal items in the test photos (38 and 47). There is no INT8 result yet.

## Credits and licence

The detector was trained in a five-person university project. The Jetson deployment, tracking, policy, measurements and website are my follow-on work. Photos come from the [WaRP dataset](https://github.com/AIRI-Institute/WaRP) (listed as CC0 on Kaggle), and belt footage from [Peter Hanzo on Pexels](https://www.pexels.com/video/people-working-in-sorting-plastic-bottles-13662401/). Licensed under [AGPL-3.0](LICENSE), following Ultralytics YOLO.
