"""Pure logic for the route-or-review study: matching, splitting, calibration, curves."""

from __future__ import annotations

import re

import numpy as np

from .decode import iou_matrix

CORRECT, WRONG, BACKGROUND, DUPLICATE = "correct", "wrong", "background", "duplicate"
_STAMP = re.compile(r"(\d{1,2}-[A-Z][a-z]{2})_(\d{2})-(\d{2})-(\d{2})")


def capture_group(filename: str, minutes: int) -> str:
    """Date plus time window. Camera name is ignored: two cameras watch one belt."""
    found = _STAMP.search(filename)
    if not found:
        raise ValueError(f"No capture time in {filename!r}")
    date, hour, minute, _ = found.groups()
    return f"{date}/{(int(hour) * 60 + int(minute)) // minutes:04d}"


def split_groups(groups: list[str], fraction: float, seed: int) -> set[str]:
    """Return the calibration groups, filled to a fraction of images in seeded order."""
    names, counts = np.unique(groups, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(names))
    chosen, total = set(), 0
    for index in order:
        if total >= fraction * len(groups):
            break
        chosen.add(str(names[index]))
        total += int(counts[index])
    return chosen


def material_scores(scores: np.ndarray, lanes: list[str], materials: list[str]) -> np.ndarray:
    """Sum the class scores that belong to each material."""
    table = np.array([[lane == material for lane in lanes] for material in materials], float)
    return scores @ table.T


def match(boxes: np.ndarray, truth_boxes: np.ndarray, threshold: float):
    """Greedy one-to-one match in score order. Returns (truth index or None, duplicate)."""
    overlaps = iou_matrix(boxes, truth_boxes)
    used: set[int] = set()
    results = []
    for row in overlaps:
        candidates = [j for j in np.argsort(-row, kind="stable") if row[j] >= threshold]
        free = next((int(j) for j in candidates if int(j) not in used), None)
        if free is not None:
            used.add(free)
        results.append((free, free is None and bool(candidates)))
    return results


def outcome(predicted: str, truth: str | None, duplicate: bool) -> str:
    if truth is None:
        return DUPLICATE if duplicate else BACKGROUND
    return CORRECT if predicted == truth else WRONG


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1e-2, steps: int = 50) -> np.ndarray:
    """Newton logistic regression; the first weight is the unpenalised intercept."""
    design = np.column_stack([np.ones(len(x)), x])
    weights = np.zeros(design.shape[1])
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-design @ weights))
        gradient = design.T @ (p - y) + penalty @ weights
        hessian = (design * (p * (1 - p))[:, None]).T @ design + penalty
        step = np.linalg.solve(hessian + np.eye(len(weights)) * 1e-9, gradient)
        weights -= step
        if np.abs(step).max() < 1e-9:
            break
    return weights


def predict_logistic(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(weights[0] + x @ weights[1:])))


def calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    order = np.argsort(p, kind="stable")
    return float(sum(len(part) * abs(p[part].mean() - y[part].mean())
                     for part in np.array_split(order, bins) if len(part)) / len(p))


def count_table(score: np.ndarray, outcomes: np.ndarray, group_index: np.ndarray,
                groups: int, thresholds: np.ndarray) -> np.ndarray:
    """Routed counts shaped [group, threshold, (correct, wrong, background, duplicate)]."""
    table = np.zeros((groups, len(thresholds), 4))
    for column, name in enumerate((CORRECT, WRONG, BACKGROUND, DUPLICATE)):
        chosen = outcomes == name
        routed = score[chosen, None] >= thresholds[None]
        np.add.at(table[:, :, column], group_index[chosen], routed)
    return table


def rates(counts: np.ndarray, labelled: np.ndarray | float) -> dict[str, np.ndarray]:
    """Rates from [..., threshold, 4] counts; empty denominators become NaN."""
    correct, wrong = counts[..., 0], counts[..., 1]
    routes = counts.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"coverage": (correct + wrong) / labelled,
                "wrong_material_rate": wrong / (correct + wrong),
                "bad_route_rate": (routes - correct) / routes}


def bootstrap_rates(table: np.ndarray, labelled_by_group: np.ndarray, samples: int, seed: int):
    """Resample capture groups with replacement."""
    rng = np.random.default_rng(seed)
    n = len(table)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=samples).astype(float)
    counts = np.tensordot(weights, table, axes=(1, 0))
    return rates(counts, (weights @ labelled_by_group)[:, None])


def choose_threshold(thresholds, point, upper, routed, target: float, minimum: int):
    """Lowest threshold from which every stricter supported one also meets the target."""
    best = None
    for index in range(len(thresholds) - 1, -1, -1):
        if routed[index] < minimum:
            continue
        if not (point[index] <= target and upper[index] <= target):
            break
        best = index
    return best
