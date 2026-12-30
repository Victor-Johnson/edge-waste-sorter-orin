"""Copy the numbers the website shows out of benchmarks/results, so none are typed by hand."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
OUT = ROOT / "web/src/data"


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def write_replay() -> None:
    """Saved Jetson boxes and policy-v1 outcomes for the belt clip, per frame."""
    tape = [json.loads(line) for line in (ROOT / "benchmarks/runs/policy/real_motion.jsonl")
            .read_text().splitlines()]
    sweep = json.loads((ROOT / "benchmarks/runs/policy/real_motion_sweep.json").read_text())
    policy = next(p for p in sweep["policies"] if p["threshold"] == 0.55)
    frames: dict[int, list] = {}
    for row in tape:
        frames.setdefault(row["frame_id"], []).append(
            [row["track_id"], *(round(v) for v in row["bbox_xyxy"])])
    replay = {"fps": 30, "frames": frames, "decisions": sorted(
        ({"id": d["track_id"], "frame": d["decision_frame"], "lane": d["lane"],
          "reason": d["reason"], "class": d["class"]} for d in policy["decisions"]),
        key=lambda d: d["frame"])}
    (OUT / "replay.json").write_text(json.dumps(replay, separators=(",", ":")) + "\n")


def comparison(risk: dict) -> dict:
    """Each method at its own threshold, plus the tracker and model-size experiments."""
    def at_choice(name: str) -> dict:
        method = risk["methods"][name]
        point = next(p for p in method["heldout_curve"] if p["threshold"] == method["chosen_threshold"])
        return {"gap": round(method["calibration_error_heldout"] * 100 + 1e-9, 1),
                "sorted": point["correct"] + point["wrong"], "wrong": point["wrong"]}

    full, small = load("val_onnx"), load("val_browser_fp16")
    return {
        "rules": {name: at_choice(name) for name in ("max_class_score", "material_sum", "calibrated")},
        "fps": {"default": load("jetson_tracker_profile")["end_to_end_fps"],
                "noMotion": load("jetson_tracker_no_gmc")["end_to_end_fps"]},
        "model": {name: {"mb": round((ROOT / "exports" / Path(run["model"]).name).stat().st_size / 1e6),
                         "map": round(run["mAP50_95"], 3)} for name, run in (("full", full), ("half", small))},
    }


def main() -> None:
    risk = load("routing_risk")
    method = risk["methods"]["calibrated"]
    chosen = method["chosen_threshold"]
    raw = risk["methods"]["max_class_score"]
    raw_point = next(p for p in raw["heldout_curve"] if p["threshold"] == raw["chosen_threshold"])
    study = {
        "labelled": risk["heldout_labelled"], "missed": risk["heldout_missed_objects"],
        "images": risk["images"], "captureGroups": risk["capture_groups"],
        "target": risk["protocol"]["target_wrong_material_rate"],
        "chosen": chosen, "alwaysPlasticWrong": risk["always_plastic_wrong_rate"],
        "weights": risk["logistic_weights"]["intercept_then_weights"],
        "floor": risk["protocol"]["detection_floor"], "nmsIou": risk["protocol"]["nms_iou"],
        "calibrationError": {"raw": raw["calibration_error_heldout"],
                             "calibrated": method["calibration_error_heldout"]},
        "rawCoverageAtItsChoice": raw_point["coverage"],
        "materials": [{"name": name, "labelled": row["labelled"], "detected": row["detected"],
                       "routed": sum(row["routed_to"].values()), "right": row["routed_to"][name]}
                      for name, row in risk["heldout_by_material"]["calibrated"].items()],
        "curve": [{"t": p["threshold"], "correct": p["correct"], "wrong": p["wrong"],
                   "unlabelled": p["background"] + p["duplicate"], "coverage": p["coverage"],
                   "rate": p["wrong_material_rate"], "ci": p["wrong_material_rate_ci95"]}
                  for p in method["heldout_curve"] if p["correct"] + p["wrong"] >= 50],
    }
    engine = load("jetson_fp16_trtexec")
    engine = engine.get("metrics", engine)
    plain, tracked = load("jetson_replay_fp16_predict_pair"), load("jetson_replay_fp16_track")
    timing = {"engineMs": round(engine["latency_mean_ms"], 1),
              "videoMs": plain["pipeline_ms"]["mean"], "videoFps": plain["end_to_end_fps"],
              "trackedMs": tracked["pipeline_ms"]["mean"], "trackedFps": tracked["end_to_end_fps"],
              "gmcMs": load("jetson_tracker_profile")["gmc_ms"]["mean"],
              "trackerMs": load("jetson_tracker_profile")["tracker_update_ms"]["mean"],
              "trackerNoGmcMs": load("jetson_tracker_no_gmc")["tracker_update_ms"]["mean"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "study.json").write_text(json.dumps(study, indent=1) + "\n")
    (OUT / "timing.json").write_text(json.dumps(timing, indent=1) + "\n")
    (OUT / "compare.json").write_text(json.dumps(comparison(risk), indent=1) + "\n")
    write_replay()
    print(json.dumps(timing), study["materials"], len(study["curve"]))


if __name__ == "__main__":
    main()
