"""Cut the held-out labelled items out of their photos for the website's item wall.

Reads the saved predictions, so the model is not run again. Fails if the items disagree with
the published risk study at any threshold.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.pipeline import risk
from scripts.evaluate_routing_risk import MATERIALS

TILE, LARGE, COLUMNS = 56, 260, 36


def held_out_items(tape: dict, study: dict, protocol: dict, classes: list[str], lanes: list[str]):
    records = tape["records"]
    groups = [risk.capture_group(r["image"], protocol["group_minutes"]) for r in records]
    calibration = risk.split_groups(groups, protocol["calibration_fraction"], protocol["seed"])
    weights = np.array(study["logistic_weights"]["intercept_then_weights"])
    items = []
    for record, group in zip(records, groups):
        if group in calibration:
            continue
        truth_boxes = np.array(record["truth_boxes"]).reshape(-1, 4)
        scores = np.array(record["scores"]).reshape(-1, len(lanes))
        summed = risk.material_scores(scores, lanes, MATERIALS)
        found = {}
        matches = risk.match(np.array(record["boxes"]).reshape(-1, 4), truth_boxes, protocol["match_iou"])
        for row, by_material, (truth, _) in zip(scores, summed, matches):
            if truth is None:
                continue
            features = risk.logit(np.array([[row.max(), by_material.max() / by_material.sum()]]))
            found[truth] = {"sure": float(risk.predict_logistic(weights, features)[0]),
                            "said": MATERIALS[int(by_material.argmax())],
                            "class": classes[int(row.argmax())]}
        for index, (label, box) in enumerate(zip(record["truth"], truth_boxes)):
            items.append({"image": record["image"], "box": box, "is": label, **found.get(index, {})})
    return sorted(items, key=lambda i: (-i.get("sure", -1), i["image"], i["box"][0]))


def check(items: list[dict], curve: list[dict]) -> None:
    for point in curve:
        routed = [i for i in items if i.get("sure", -1) >= point["threshold"]]
        right = sum(i["said"] == i["is"] for i in routed)
        if (right, len(routed) - right) != (point["correct"], point["wrong"]):
            raise ValueError(f"Items disagree with the study at {point['threshold']}")


def crop(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """A square around the item, moved inside the photo rather than padded."""
    height, width = image.shape[:2]
    side = int(min(max(box[2] - box[0], box[3] - box[1]) * 1.1, height, width))
    x = int(np.clip((box[0] + box[2] - side) / 2, 0, width - side))
    y = int(np.clip((box[1] + box[3] - side) / 2, 0, height - side))
    return image[y:y + side, x:x + side]


def main() -> None:
    protocol = yaml.safe_load((ROOT / "configs/risk_study.yaml").read_text())
    classes = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())["lanes"]
    names = [n for n in (ROOT / "data/Warp-D/classes.txt").read_text().split("\n") if n.strip()]
    study = json.loads((ROOT / "benchmarks/results/routing_risk.json").read_text())
    tape = json.loads((ROOT / "benchmarks/runs/routing_risk/predictions.json").read_text())
    items = held_out_items(tape, study, protocol, names, [classes[n] for n in names])
    check(items, study["methods"]["calibrated"]["heldout_curve"])

    out = ROOT / "web/public/items"
    out.mkdir(parents=True, exist_ok=True)
    sheet = np.zeros((-(-len(items) // COLUMNS) * TILE, COLUMNS * TILE, 3), np.uint8)
    photos = {}
    for index, item in enumerate(items):
        if item["image"] not in photos:
            photos[item["image"]] = cv2.imread(str(ROOT / "data/Warp-D" / protocol["split"] / "images" / item["image"]))
        cut = crop(photos[item["image"]], item["box"])
        y, x = divmod(index, COLUMNS)
        sheet[y * TILE:(y + 1) * TILE, x * TILE:(x + 1) * TILE] = cv2.resize(cut, (TILE, TILE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"{index}.webp"), cv2.resize(cut, (LARGE, LARGE), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_WEBP_QUALITY, 60])
    cv2.imwrite(str(out / "sheet.webp"), sheet, [cv2.IMWRITE_WEBP_QUALITY, 62])
    rows = [[MATERIALS.index(i["is"])] + ([round(i["sure"], 5), MATERIALS.index(i["said"]), i["class"]]
                                          if "sure" in i else []) for i in items]
    (ROOT / "web/src/data/items.json").write_text(json.dumps(
        {"materials": MATERIALS, "columns": COLUMNS, "items": rows}, separators=(",", ":")) + "\n")
    print(f"{len(items)} items agree with the study at every threshold")


if __name__ == "__main__":
    main()
