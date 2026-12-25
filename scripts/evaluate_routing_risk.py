"""Measure route-or-review risk on labelled WaRP-D stills, following configs/risk_study.yaml."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.pipeline import risk
from edge.pipeline.class_contract import validate_class_order
from edge.pipeline.decode import decode, letterbox

MATERIALS = ["plastic", "carton", "glass", "metal"]
THRESHOLDS = np.round(np.arange(0.10, 0.991, 0.01), 2)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_detector(protocol: dict, lanes: list[str], model: Path, provider: str) -> dict:
    import cv2
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    session = ort.InferenceSession(str(model), providers=[provider])
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"{provider} is unavailable")
    images = sorted((ROOT / "data/Warp-D" / protocol["split"] / "images").iterdir())
    records = []
    for path in images:
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        tensor, scale, left, top = letterbox(image)
        output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
        boxes, scores = decode(output, scale, left, top, width, height,
                               floor=protocol["detection_floor"], nms_iou=protocol["nms_iou"])
        label = path.parents[1] / "labels" / f"{path.stem}.txt"
        rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
        truth = np.array([[float(v) for v in row[1:5]] for row in rows]).reshape(-1, 4)
        truth_boxes = np.concatenate([truth[:, :2] - truth[:, 2:] / 2,
                                      truth[:, :2] + truth[:, 2:] / 2], 1)
        truth_boxes *= [width, height, width, height]
        records.append({"image": path.name, "boxes": boxes.round(2).tolist(),
                        "scores": scores.round(5).tolist(),
                        "truth": [lanes[int(row[0])] for row in rows],
                        "truth_boxes": truth_boxes.round(2).tolist()})
    return {"model_sha256": sha256(model), "provider": provider, "records": records}


def flatten(records: list[dict], lanes: list[str], protocol: dict) -> dict:
    """One row per proposed box, plus labelled-object counts per image."""
    rows = {key: [] for key in ("image", "top", "sum", "share", "pred_top", "pred_sum",
                                "truth", "duplicate")}
    for index, record in enumerate(records):
        boxes = np.array(record["boxes"]).reshape(-1, 4)
        scores = np.array(record["scores"]).reshape(-1, len(lanes))
        summed = risk.material_scores(scores, lanes, MATERIALS)
        matches = risk.match(boxes, np.array(record["truth_boxes"]).reshape(-1, 4),
                             protocol["match_iou"])
        for row, by_material, (truth, duplicate) in zip(scores, summed, matches):
            rows["image"].append(index)
            rows["top"].append(row.max())
            rows["sum"].append(min(by_material.max(), 1.0))
            rows["share"].append(by_material.max() / by_material.sum())
            rows["pred_top"].append(lanes[int(row.argmax())])
            rows["pred_sum"].append(MATERIALS[int(by_material.argmax())])
            rows["truth"].append(None if truth is None else record["truth"][truth])
            rows["duplicate"].append(duplicate)
    return {key: np.array(value, dtype=object if key == "truth" else None)
            for key, value in rows.items()}


def analyse(tape: dict, lanes: list[str], protocol: dict) -> dict:
    records = tape["records"]
    image_group = [risk.capture_group(r["image"], protocol["group_minutes"]) for r in records]
    calibration = risk.split_groups(image_group, protocol["calibration_fraction"], protocol["seed"])
    names = sorted(set(image_group))
    group_of_image = np.array([names.index(g) for g in image_group])
    in_calibration = np.array([name in calibration for name in names])
    labelled = np.zeros(len(names))
    np.add.at(labelled, group_of_image, [len(r["truth"]) for r in records])

    rows = flatten(records, lanes, protocol)
    group = group_of_image[rows["image"]]
    cal = in_calibration[group]
    outcomes = {rule: np.array([risk.outcome(p, t, d) for p, t, d in
                                zip(rows[f"pred_{rule}"], rows["truth"], rows["duplicate"])])
                for rule in ("top", "sum")}
    features = np.column_stack([risk.logit(rows["top"].astype(float)),
                                risk.logit(rows["share"].astype(float))])
    target = (outcomes["sum"] == risk.CORRECT).astype(float)
    weights = risk.fit_logistic(features[cal], target[cal])
    calibrated = risk.predict_logistic(weights, features)
    # Inside the calibration half, score each box with a fit that never saw its group.
    cal_groups = np.flatnonzero(in_calibration)
    fold = np.full(len(names), -1)
    fold[np.random.default_rng(protocol["seed"]).permutation(cal_groups)] = (
        np.arange(len(cal_groups)) % protocol["folds"])
    crossfit = calibrated.copy()
    for k in range(protocol["folds"]):
        held = cal & (fold[group] == k)
        fitted = risk.fit_logistic(features[cal & ~held], target[cal & ~held])
        crossfit[held] = risk.predict_logistic(fitted, features[held])

    methods = {"max_class_score": (rows["top"].astype(float), "top"),
               "material_sum": (rows["sum"].astype(float), "sum"),
               "calibrated": (crossfit, "sum")}

    def curve(score, rule, side: np.ndarray):
        chosen = side[group]
        members = np.flatnonzero(side)
        local = np.searchsorted(members, group[chosen])
        table = risk.count_table(score[chosen], outcomes[rule][chosen], local,
                                 len(members), THRESHOLDS)
        return (table.sum(0), risk.rates(table.sum(0), labelled[side].sum()),
                risk.bootstrap_rates(table, labelled[side], protocol["bootstrap_samples"],
                                     protocol["seed"]))

    def number(value):
        return None if np.isnan(value) else round(float(value), 5)

    report = {}
    for name, (score, rule) in methods.items():
        counts, point, boot = curve(score, rule, in_calibration)
        wrong_upper = np.nanquantile(boot["wrong_material_rate"],
                                     protocol["upper_bound_quantile"], axis=0)
        index = risk.choose_threshold(THRESHOLDS, point["wrong_material_rate"], wrong_upper,
                                      counts[:, :2].sum(1),
                                      protocol["target_wrong_material_rate"],
                                      protocol["min_routed_items"])
        held_counts, held, held_boot = curve(score, rule, ~in_calibration)
        points = []
        for i, threshold in enumerate(THRESHOLDS):
            entry = {"threshold": float(threshold),
                     **dict(zip(("correct", "wrong", "background", "duplicate"),
                                held_counts[i].astype(int).tolist()))}
            for metric, values in held.items():
                samples = held_boot[metric][:, i]
                interval = (np.nanquantile(samples, [0.025, 0.975])
                            if np.isfinite(samples).any() else [np.nan, np.nan])
                entry[metric] = number(values[i])
                entry[f"{metric}_ci95"] = [number(v) for v in interval]
            points.append(entry)
        held_rows = ~cal
        report[name] = {
            "chosen_threshold": None if index is None else float(THRESHOLDS[index]),
            "calibration_at_choice": None if index is None else {
                "coverage": number(point["coverage"][index]),
                "wrong_material_rate": number(point["wrong_material_rate"][index]),
                "upper_bound": number(wrong_upper[index])},
            "calibration_error_heldout": round(risk.calibration_error(
                score[held_rows], (outcomes[rule][held_rows] == risk.CORRECT).astype(float)), 4),
            "heldout_curve": points}

    per_material = {}
    held_truth = [t for r, g in zip(records, group_of_image) if not in_calibration[g] for t in r["truth"]]
    for name, (score, rule) in methods.items():
        cutoff = report[name]["chosen_threshold"]
        table = {}
        for material in MATERIALS:
            here = ~cal & (rows["truth"] == material)
            routed = here & (score >= (cutoff if cutoff is not None else np.inf))
            table[material] = {"labelled": held_truth.count(material), "detected": int(here.sum()),
                               "routed_to": {m: int((routed & (rows[f"pred_{rule}"] == m)).sum())
                                             for m in MATERIALS}}
        per_material[name] = table
    return {
        "scope": "Single labelled stills, one frame per decision. Not the live multi-frame policy.",
        "images": {"calibration": int(in_calibration[group_of_image].sum()),
                   "heldout": int((~in_calibration[group_of_image]).sum())},
        "capture_groups": {"calibration": int(in_calibration.sum()),
                           "heldout": int((~in_calibration).sum())},
        "heldout_labelled": len(held_truth),
        "heldout_missed_objects": len(held_truth) - int((~cal & (rows["truth"] != None)).sum()),  # noqa: E711
        "always_plastic_wrong_rate": round(1 - held_truth.count("plastic") / len(held_truth), 5),
        "logistic_weights": {"features": ["logit(top class score)", "logit(material share)"],
                             "intercept_then_weights": weights.round(6).tolist()},
        "methods": report, "heldout_by_material": per_material}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="configs/risk_study.yaml")
    parser.add_argument("--tape", default="benchmarks/runs/routing_risk/predictions.json")
    parser.add_argument("--out", default="benchmarks/results/routing_risk.json")
    parser.add_argument("--provider", default="CUDAExecutionProvider")
    parser.add_argument("--reuse-tape", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    protocol_path = ROOT / args.protocol
    protocol = yaml.safe_load(protocol_path.read_text())
    classes = validate_class_order(ROOT / "data/Warp-D/classes.txt", ROOT / "configs/class_order.yaml")
    lane_map = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())["lanes"]
    lanes = [lane_map[name] for name in classes]
    model, tape_path = ROOT / protocol["model"], ROOT / args.tape
    if args.reuse_tape:
        tape = json.loads(tape_path.read_text())
        if tape["model_sha256"] != sha256(model):
            raise ValueError("Saved predictions came from a different model")
    else:
        tape = run_detector(protocol, lanes, model, args.provider)
        tape_path.parent.mkdir(parents=True, exist_ok=True)
        tape_path.write_text(json.dumps(tape))
    result = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "model": model.name,
              "model_sha256": tape["model_sha256"], "protocol_sha256": sha256(protocol_path),
              "predictions_sha256": sha256(tape_path), "protocol": protocol,
              **analyse(tape, lanes, protocol)}
    out = ROOT / args.out
    out.write_text(json.dumps(result, indent=1) + "\n")
    if args.mlflow:
        from edge.tracking import log_record
        print("MLflow run", log_record(result, out, "routing_risk"))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
