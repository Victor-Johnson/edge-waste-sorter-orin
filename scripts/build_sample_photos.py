"""Copy a few held-out test photos to the website for visitors to run the model on.

The photos are unedited, so the browser sees what the study saw. Refuses any photo that helped
choose the threshold, and prints what the study recorded for each one.
"""

import json
import shutil
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_item_wall import held_out_items

PHOTOS = {
    "easy": "POSAD_1_12-Sep_11-09-35.jpg",
    "cans": "POSAD_1_12-Sep_16-29-25.jpg",
    "glass": "prepared_data_all_MGS_20-Oct_00-55-13.jpg",
    "pile": "prepared_data_all_MGS-27-Oct_16-16-38.jpg",
    "mistake": "POSAD_1_12-Sep_20-30-09.jpg",
}


def main() -> None:
    protocol = yaml.safe_load((ROOT / "configs/risk_study.yaml").read_text())
    lanes = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())["lanes"]
    names = [n for n in (ROOT / "data/Warp-D/classes.txt").read_text().split("\n") if n.strip()]
    study = json.loads((ROOT / "benchmarks/results/routing_risk.json").read_text())
    tape = json.loads((ROOT / "benchmarks/runs/routing_risk/predictions.json").read_text())
    threshold = json.loads((ROOT / "web/src/data/study.json").read_text())["chosen"]
    items = held_out_items(tape, study, protocol, names, [lanes[n] for n in names])
    out = ROOT / "web/public/samples"
    for name, photo in PHOTOS.items():
        inside = [i for i in items if i["image"] == photo]
        if not inside:
            raise ValueError(f"{photo} is not a held-out photo with labelled items")
        source = ROOT / "data/Warp-D" / protocol["split"] / "images" / photo
        shutil.copyfile(source, out / f"{name}.jpg")
        small = cv2.resize(cv2.imread(str(source)), (320, 180), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"{name}-small.webp"), small, [cv2.IMWRITE_WEBP_QUALITY, 70])
        alone = [i for i in inside if i.get("sure", -1) >= threshold]
        wrong = sum(i["said"] != i["is"] for i in alone)
        missed = sum("sure" not in i for i in inside)
        print(f"{name}: {len(inside)} labelled, {len(alone)} sorted alone, {wrong} wrong, {missed} missed")


if __name__ == "__main__":
    main()
