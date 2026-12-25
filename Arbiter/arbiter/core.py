"""Core Arbiter algorithms: Platt calibration, finite-sample CRC, Proposition 1 gating, and routing."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Sequence

import numpy as np
from PIL import Image


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def box_iou(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> float:
    """Compute IoU between two `[x1, y1, x2, y2]` boxes."""
    if not a or not b:
        return 0.0
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def point_in_box(pred_box: Optional[Sequence[float]], gt_box: Optional[Sequence[float]]) -> bool:
    """Return True iff the center point of `pred_box` lies inside `gt_box` (ScreenSpot-Pro metric)."""
    if not pred_box or not gt_box:
        return False
    cx = 0.5 * (float(pred_box[0]) + float(pred_box[2]))
    cy = 0.5 * (float(pred_box[1]) + float(pred_box[3]))
    return (float(gt_box[0]) <= cx <= float(gt_box[2])) and (float(gt_box[1]) <= cy <= float(gt_box[3]))


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


@dataclass
class PlattCalibrator:
    """2-parameter Platt scaling: ``p_hat = sigmoid(s / T + b)`` with ``T > 0``.

    Removes the strong positive-prior bias of frozen VLM Yes/No verifiers while
    preserving monotone score ranking.
    """

    temperature: float = 1.0
    bias: float = 0.0

    def predict_proba(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        return _sigmoid(s / self.temperature + self.bias)

    def predict_one(self, score: float) -> float:
        z = max(-60.0, min(60.0, float(score) / self.temperature + self.bias))
        return 1.0 / (1.0 + math.exp(-z))

    @classmethod
    def fit(
        cls,
        scores: Sequence[float],
        labels: Sequence[int],
        l2: float = 1e-3,
        max_iter: int = 200,
    ) -> "PlattCalibrator":
        """Fit ``(T, b)`` via damped Newton with backtracking line search."""
        s = np.clip(np.asarray(scores, dtype=np.float64), -30.0, 30.0)
        y = np.asarray(labels, dtype=np.float64)

        def nll(a_val: float, b_val: float) -> float:
            z = np.clip(a_val * s + b_val, -60.0, 60.0)
            return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * (a_val * a_val + b_val * b_val))

        a, b = 0.2, 0.0
        cur_loss = nll(a, b)
        for _ in range(max_iter):
            z = np.clip(a * s + b, -60.0, 60.0)
            p = _sigmoid(z)
            err = p - y
            ga = float(np.mean(err * s)) + l2 * a
            gb = float(np.mean(err)) + l2 * b
            w = np.clip(p * (1.0 - p), 1e-6, 0.25)
            h11 = float(np.mean(w * s * s)) + l2 + 1e-6
            h12 = float(np.mean(w * s))
            h22 = float(np.mean(w)) + l2 + 1e-6
            det = h11 * h22 - h12 * h12
            if det <= 1e-12:
                break
            da = (h22 * ga - h12 * gb) / det
            db = (-h12 * ga + h11 * gb) / det
            step = 1.0
            improved = False
            while step >= 1e-4:
                a_try = max(1e-3, a - step * da)
                b_try = b - step * db
                loss_try = nll(a_try, b_try)
                if loss_try <= cur_loss + 1e-12:
                    if abs(a_try - a) < 1e-7 and abs(b_try - b) < 1e-7:
                        return cls(temperature=1.0 / a_try, bias=b_try)
                    a, b, cur_loss = a_try, b_try, loss_try
                    improved = True
                    break
                step *= 0.5
            if not improved:
                break
        return cls(temperature=1.0 / a, bias=b)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"temperature": self.temperature, "bias": self.bias}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "PlattCalibrator":
        data = json.loads(Path(path).read_text())
        return cls(temperature=float(data["temperature"]), bias=float(data["bias"]))


def conformal_risk_threshold(
    cal_scores: Iterable[float],
    cal_losses: Iterable[float],
    alpha: float,
) -> float:
    """Finite-sample Conformal Risk Control (Eq. 3 in the paper).

    Returns the smallest threshold ``tau`` such that
    ``(sum_i 1[s_i > tau] * loss_i + 1) / (n + 1) <= alpha``,
    bounding the unconditional joint false-accept risk ``E[1[s > tau] * loss] <= alpha``
    for any bounded loss ``loss in [0, 1]`` (e.g., ``1 - 1[IoU >= 0.5]`` or ``1 - gIoU``).
    """
    s = np.asarray(list(cal_scores), dtype=np.float64)
    losses = np.asarray(list(cal_losses), dtype=np.float64)
    n = len(s)
    if n == 0:
        return float("inf")
    for tau in np.sort(np.unique(s)):
        risk_sum = float(np.sum(losses[s > tau]))
        if (risk_sum + 1.0) / (n + 1.0) <= alpha:
            return float(tau)
    return float(np.max(s) + 1e-6)


@dataclass
class Proposition1Audit:
    """Validation audit result for Proposition 1 adjudication gating."""

    mode: str
    passed: bool
    n_disagree_xor: int
    q_strong: float
    p_judge: float
    delta_overall: float


def select_adjudication_mode(
    val_y_init: Sequence[int],
    val_y_recov: Sequence[int],
    val_agree: Sequence[bool],
    candidate_judge_choices: Dict[str, Sequence[str]],
) -> Proposition1Audit:
    """Proposition 1 validation gate: select the highest-utility judge mode that strictly beats blind overwrite.

    For each candidate judge mode (mapping each query to ``"init"`` or ``"recov"``),
    computes ``p_judge`` vs. ``q_strong`` on disagreement one-sided conflicts
    ``D_xor cap A^c`` and overall gain ``Delta`` over blind overwriting.
    If no candidate strictly beats blind overwriting, falls back to ``mode="agree_only"``.
    """
    yi = np.asarray(val_y_init, dtype=np.int32)
    yr = np.asarray(val_y_recov, dtype=np.int32)
    ag = np.asarray(val_agree, dtype=bool)
    n = len(yi)
    xor_disag = (yi != yr) & (~ag)
    n_dx = int(np.sum(xor_disag))
    q_strong = float(np.mean(yr[xor_disag])) if n_dx > 0 else 0.0

    best = Proposition1Audit(
        mode="agree_only",
        passed=False,
        n_disagree_xor=n_dx,
        q_strong=q_strong,
        p_judge=q_strong,
        delta_overall=0.0,
    )
    blind_acc = float(np.mean(yr)) if n > 0 else 0.0

    for mode, choices in candidate_judge_choices.items():
        ch = np.asarray(list(choices))
        pick_init = ag | (ch == "init")
        y_sel = np.where(pick_init, yi, yr)
        p_j = float(np.mean(y_sel[xor_disag])) if n_dx > 0 else 0.0
        delta = (float(np.mean(y_sel)) - blind_acc) if n > 0 else 0.0
        if (p_j > q_strong) and (delta > best.delta_overall):
            best = Proposition1Audit(
                mode=mode,
                passed=True,
                n_disagree_xor=n_dx,
                q_strong=q_strong,
                p_judge=p_j,
                delta_overall=delta,
            )
    return best


@dataclass
class ArbiterDecision:
    """Single-query output from `ArbiterRouter`."""

    box_xyxy: Optional[list[float]]
    mask: object | None
    source: str  # "init_exit" | "init_agree" | "init_nonempty" | "recov_nonempty" | "init_judge" | "recov_judge" | "recov_fallback"
    escalated: bool
    adjudicated: bool
    calibrated_prob: float
    raw_score: float
    margin_init: Optional[float] = None


class ArbiterRouter:
    """Role-symmetric preservation-first grounding cascade (supports Setting A and Setting B).

    - **Setting A (offline small -> large)**: ``init_fn`` is a compact specialist (e.g., 4B),
      ``recov_fn`` is a generalist (e.g., 32B + SAM2.1-L or API).
    - **Setting B (online warm-KV large -> small)**: ``init_fn`` is an always-on generalist,
      ``recov_fn`` is a compact specialist tool called on demand.

    Stage 1 verifies ``init_fn`` via decoding-free dual-view log-odds and exits early if
    calibrated confidence exceeds ``prob_threshold``.
    Stage 2 invokes ``recov_fn``, preserves ``init_fn`` on box agreement (``IoU >= agree_iou``)
    or when ``recov_fn`` emits an empty box, and resolves disagreements via swap-averaged
    pairwise adjudication when enabled by the Proposition 1 validation gate.
    """

    def __init__(
        self,
        init_fn: Callable[[Image.Image, str], tuple[Optional[list[float]], object | None]],
        recov_fn: Callable[[Image.Image, str], tuple[Optional[list[float]], object | None]],
        verifier_fn: Callable[[Image.Image, Sequence[float], str], float],
        calibrator: PlattCalibrator,
        prob_threshold: float = 0.72,
        agree_iou: float = 0.70,
        adjudicator_fn: Optional[Callable[[Image.Image, Sequence[float], Sequence[float], str], float]] = None,
        enable_judge: bool = True,
    ):
        self.init_fn = init_fn
        self.recov_fn = recov_fn
        self.verifier_fn = verifier_fn
        self.calibrator = calibrator
        self.prob_threshold = prob_threshold
        self.agree_iou = agree_iou
        self.adjudicator_fn = adjudicator_fn
        self.enable_judge = enable_judge

    def __call__(self, image: Image.Image, expr: str) -> ArbiterDecision:
        init_box, init_mask = self.init_fn(image, expr)
        if not init_box:
            raw_s, prob = -30.0, 0.0
        else:
            raw_s = float(self.verifier_fn(image, init_box, expr))
            prob = self.calibrator.predict_one(raw_s)

        # Stage 1: Early exit on calibrated high confidence
        if init_box and prob > self.prob_threshold:
            return ArbiterDecision(
                box_xyxy=list(init_box),
                mask=init_mask,
                source="init_exit",
                escalated=False,
                adjudicated=False,
                calibrated_prob=prob,
                raw_score=raw_s,
            )

        # Stage 2: Selective recovery + preservation-first adjudication
        recov_box, recov_mask = self.recov_fn(image, expr)

        # Null-box guard: always preserve the non-empty prediction
        if init_box and not recov_box:
            return ArbiterDecision(list(init_box), init_mask, "init_nonempty", True, False, prob, raw_s)
        if recov_box and not init_box:
            return ArbiterDecision(list(recov_box), recov_mask, "recov_nonempty", True, False, prob, raw_s)
        if not init_box and not recov_box:
            return ArbiterDecision(None, None, "init_exit", True, False, prob, raw_s)

        # Agreement preservation (IoU >= 0.7)
        if box_iou(init_box, recov_box) >= self.agree_iou:
            return ArbiterDecision(list(init_box), init_mask, "init_agree", True, False, prob, raw_s)

        # Disagreement: apply validated pairwise judge or fall back to agreement-only
        if self.enable_judge and self.adjudicator_fn is not None:
            m_init = float(self.adjudicator_fn(image, init_box, recov_box, expr))
            if m_init > 0.0:
                return ArbiterDecision(list(init_box), init_mask, "init_judge", True, True, prob, raw_s, m_init)
            return ArbiterDecision(list(recov_box), recov_mask, "recov_judge", True, True, prob, raw_s, m_init)

        return ArbiterDecision(list(recov_box), recov_mask, "recov_fallback", True, False, prob, raw_s)
