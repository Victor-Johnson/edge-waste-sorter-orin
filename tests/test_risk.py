import numpy as np
import pytest

from edge.pipeline import risk
from edge.pipeline.decode import decode, letterbox


def test_capture_groups_ignore_camera_and_keep_window_together():
    a = risk.capture_group("Monitoring_photo_test_25-Mar_11-31-02.jpg", 10)
    b = risk.capture_group("Monitoring_photo_2_test_25-Mar_11-39-59.jpg", 10)
    assert a == b != risk.capture_group("Monitoring_photo_test_25-Mar_11-40-00.jpg", 10)
    with pytest.raises(ValueError):
        risk.capture_group("no-time.jpg", 10)


def test_split_is_deterministic_and_reaches_fraction():
    groups = [f"g{i // 3}" for i in range(60)]
    chosen = risk.split_groups(groups, 0.5, 1)
    assert chosen == risk.split_groups(groups, 0.5, 1)
    assert 30 <= sum(g in chosen for g in groups) < 33


def test_matching_counts_duplicate_and_background():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], float)
    truth = np.array([[0, 0, 10, 10]], float)
    assert risk.match(boxes, truth, 0.5) == [(0, False), (None, True), (None, False)]
    assert risk.outcome("glass", "plastic", False) == risk.WRONG
    assert risk.outcome("plastic", "plastic", False) == risk.CORRECT
    assert risk.outcome("plastic", None, True) == risk.DUPLICATE
    assert risk.outcome("plastic", None, False) == risk.BACKGROUND


def test_match_with_no_labels():
    assert risk.match(np.array([[0, 0, 1, 1.]]), np.zeros((0, 4)), 0.5) == [(None, False)]


def test_rates_hand_worked():
    score = np.array([0.9, 0.8, 0.7, 0.3])
    outcomes = np.array([risk.CORRECT, risk.WRONG, risk.BACKGROUND, risk.CORRECT])
    table = risk.count_table(score, outcomes, np.array([0, 0, 1, 1]), 2, np.array([0.5, 0.95]))
    result = risk.rates(table.sum(0), 5)
    assert result["coverage"][0] == pytest.approx(2 / 5)
    assert result["wrong_material_rate"][0] == pytest.approx(1 / 2)
    assert result["bad_route_rate"][0] == pytest.approx(2 / 3)
    assert np.isnan(result["wrong_material_rate"][1])


def test_threshold_requires_every_stricter_one_to_pass():
    t = np.array([0.1, 0.2, 0.3, 0.4])
    point = np.array([0.01, 0.05, 0.01, 0.0])
    assert risk.choose_threshold(t, point, point, np.full(4, 99), 0.02, 50) == 2
    assert risk.choose_threshold(t, point, point + 1, np.full(4, 99), 0.02, 50) is None


def test_logistic_recovers_direction_and_calibrates():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 1))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.5 + 2 * x[:, 0])))).astype(float)
    weights = risk.fit_logistic(x, y)
    assert weights == pytest.approx([0.5, 2], abs=0.2)
    assert risk.calibration_error(risk.predict_logistic(weights, x), y) < 0.03


def test_material_scores_sum_classes():
    got = risk.material_scores(np.array([[0.4, 0.3, 0.5]]), ["plastic", "plastic", "glass"],
                               ["plastic", "glass"])
    assert got[0].tolist() == pytest.approx([0.7, 0.5])


def test_decode_undoes_letterbox_and_suppresses_overlap():
    _, scale, left, top = letterbox(np.zeros((1280, 720, 3), np.uint8))
    assert (scale, left, top) == (0.5, 140, 0)
    output = np.zeros((1, 6, 3), np.float32)
    output[0, :, 0] = [320, 320, 100, 100, 0.9, 0]
    output[0, :, 1] = [322, 320, 100, 100, 0, 0.8]
    output[0, :, 2] = [200, 100, 20, 20, 0.05, 0]
    boxes, scores = decode(output, scale, left, top, 720, 1280, floor=0.1, nms_iou=0.5)
    assert boxes.tolist() == [[260, 540, 460, 740]]
    assert scores[0, 0] == pytest.approx(0.9)
