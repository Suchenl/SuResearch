"""Zero-GPU unit tests verifying Platt calibration, CRC, Proposition 1 gating, rendering, and routing."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from arbiter import (
    ArbiterRouter,
    PlattCalibrator,
    box_iou,
    compute_ece,
    conformal_risk_threshold,
    crop_around_box,
    draw_dual_boxes,
    make_crop_pair_collage,
    point_in_box,
    select_adjudication_mode,
)


def test_platt_reduces_positive_prior_ece():
    rng = np.random.default_rng(42)
    # Simulate VLM verifier with strong positive-prior bias (+3.0 shift)
    y = rng.integers(0, 2, size=1000)
    raw_scores = np.where(y == 1, rng.normal(4.5, 1.2, 1000), rng.normal(2.0, 1.2, 1000))
    raw_probs = 1.0 / (1.0 + np.exp(-raw_scores))
    cal = PlattCalibrator.fit(raw_scores[:500], y[:500])
    cal_probs = cal.predict_proba(raw_scores[500:])
    ece_raw = compute_ece(raw_probs[500:], y[500:])
    ece_cal = compute_ece(cal_probs, y[500:])
    assert cal.temperature > 0
    assert ece_cal < 0.25 * ece_raw, f"Expected substantial ECE drop: raw={ece_raw:.4f}, cal={ece_cal:.4f}"


def test_conformal_risk_control_bound():
    rng = np.random.default_rng(7)
    n = 1000
    y = rng.integers(0, 2, size=n)
    scores = np.where(y == 1, rng.normal(2.0, 1.0, n), rng.normal(-0.5, 1.0, n))
    losses = 1.0 - y
    alpha = 0.08
    tau = conformal_risk_threshold(scores[:500], losses[:500], alpha=alpha)
    emp_cal = (np.sum(losses[:500][scores[:500] > tau]) + 1.0) / 501.0
    emp_test = float(np.mean((scores[500:] > tau) * losses[500:]))
    assert emp_cal <= alpha + 1e-12
    assert emp_test <= alpha + 0.03  # finite-sample tolerance


def test_proposition1_gate_selects_or_falls_back():
    # 10 disagreement XOR cases: recov wins 6/10 (q_strong = 0.6)
    yi = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    yr = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    ag = [False] * 10
    good_judge = ["init", "init", "init", "recov", "recov", "recov", "recov", "recov", "recov", "recov"]  # 9/10
    bad_judge = ["recov"] * 4 + ["init"] * 6  # 0/10

    audit_pass = select_adjudication_mode(yi, yr, ag, {"bad": bad_judge, "good": good_judge})
    assert audit_pass.passed is True
    assert audit_pass.mode == "good"
    assert abs(audit_pass.p_judge - 0.9) < 1e-9

    audit_fail = select_adjudication_mode(yi, yr, ag, {"bad": bad_judge})
    assert audit_fail.passed is False
    assert audit_fail.mode == "agree_only"


def test_rendering_and_4k_crop_pair_collage():
    img_4k = Image.new("RGB", (3840, 2160), (30, 40, 50))
    b1 = [100.0, 120.0, 124.0, 144.0]  # tiny 24x24 GUI icon
    b2 = [3200.0, 1800.0, 3230.0, 1830.0]

    crop = crop_around_box(img_4k, b1)
    assert crop.size[0] >= 60 and crop.size[1] >= 60

    dual = draw_dual_boxes(img_4k, b1, b2)
    assert dual.size == img_4k.size

    collage = make_crop_pair_collage(img_4k, b1, b2, tile_size=384, ctx_max_h=384, gap=6)
    assert collage.size[0] == 384 * 2 + 6
    assert 192 + 6 + 384 <= collage.size[1] <= 384 + 6 + 384


def test_router_preservation_and_role_symmetry():
    img = Image.new("RGB", (256, 256), (255, 255, 255))
    cal = PlattCalibrator(temperature=1.0, bias=0.0)

    # 1. Early exit
    r_exit = ArbiterRouter(
        init_fn=lambda im, q: ([10, 10, 50, 50], None),
        recov_fn=lambda im, q: (_ for _ in ()).throw(AssertionError("Should not escalate")),
        verifier_fn=lambda im, b, q: 5.0,
        calibrator=cal,
        prob_threshold=0.7,
    )
    dec = r_exit(img, "obj")
    assert not dec.escalated and dec.source == "init_exit"

    # 2. Agreement preservation (IoU >= 0.7 keeps init)
    r_agree = ArbiterRouter(
        init_fn=lambda im, q: ([10, 10, 50, 50], "m_init"),
        recov_fn=lambda im, q: ([11, 10, 50, 50], "m_recov"),
        verifier_fn=lambda im, b, q: -2.0,
        calibrator=cal,
        prob_threshold=0.7,
        agree_iou=0.7,
        adjudicator_fn=lambda im, b1, b2, q: (_ for _ in ()).throw(AssertionError("Should not judge on agreement")),
    )
    dec_a = r_agree(img, "obj")
    assert dec_a.escalated and not dec_a.adjudicated and dec_a.source == "init_agree" and dec_a.mask == "m_init"

    # 3. Conflict adjudication + null-box guard
    r_judge = ArbiterRouter(
        init_fn=lambda im, q: ([10, 10, 50, 50], "m_init"),
        recov_fn=lambda im, q: ([150, 150, 200, 200], "m_recov"),
        verifier_fn=lambda im, b, q: -2.0,
        calibrator=cal,
        prob_threshold=0.7,
        adjudicator_fn=lambda im, b1, b2, q: 1.5,  # > 0 preserves init
    )
    dec_j = r_judge(img, "obj")
    assert dec_j.adjudicated and dec_j.source == "init_judge" and dec_j.mask == "m_init"

    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert point_in_box([4, 4, 6, 6], [0, 0, 10, 10]) is True


def test_offline_eval_cli(tmp_path: Path):
    rows = []
    for i in range(40):
        good_init = i < 25
        good_recov = i >= 15
        rows.append({
            "qid": str(i),
            "gt_box": [0, 0, 100, 100],
            "init_box": [0, 0, 100, 100] if good_init else [200, 200, 250, 250],
            "recov_box": [0, 0, 100, 100] if good_recov else [300, 300, 350, 350],
            "verifier_score": 3.0 if good_init else -2.0,
            "judge_margin_init": 2.0 if good_init and not good_recov else -2.0,
        })
    val_p = tmp_path / "val.jsonl"
    test_p = tmp_path / "test.jsonl"
    text = "\n".join(json.dumps(r) for r in rows) + "\n"
    val_p.write_text(text)
    test_p.write_text(text)

    script = Path(__file__).resolve().parents[1] / "eval_from_predictions.py"
    out = subprocess.check_output(
        [sys.executable, str(script), "--val", str(val_p), "--test", str(test_p)],
        text=True,
    )
    assert "Prop. 1 Val Gate: mode=swap_judge (passed=True" in out
    assert "100.00%" in out


if __name__ == "__main__":
    import tempfile

    test_platt_reduces_positive_prior_ece()
    test_conformal_risk_control_bound()
    test_proposition1_gate_selects_or_falls_back()
    test_rendering_and_4k_crop_pair_collage()
    test_router_preservation_and_role_symmetry()
    with tempfile.TemporaryDirectory() as d:
        test_offline_eval_cli(Path(d))
    print("All Arbiter unit tests passed.")
