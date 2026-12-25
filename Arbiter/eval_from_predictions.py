#!/usr/bin/env python3
"""Offline evaluation & reproduction script from precomputed model predictions (JSONL).

Given validation and test JSONL files where each row contains:
  {
    "qid": "...",
    "init_box": [x1, y1, x2, y2] | null,
    "recov_box": [x1, y1, x2, y2] | null,
    "gt_box": [x1, y1, x2, y2],
    "verifier_score": float,          # Stage-1 dual-view log-odds s
    "judge_margin_init": float | null # Stage-2 swap-averaged margin (>0 keeps init)
  }

Fits 2-parameter Platt scaling on `val`, runs the Proposition 1 validation gate,
computes ECE & finite-sample CRC thresholds, and reports held-out `test` metrics
across budgets with exact two-sided McNemar p-values against blind overwriting.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from arbiter.core import (
    PlattCalibrator,
    box_iou,
    compute_ece,
    conformal_risk_threshold,
    point_in_box,
    select_adjudication_mode,
)


def read_jsonl(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def score_hit(pred_box, gt_box, metric: str) -> int:
    if metric == "pin_box":
        return int(point_in_box(pred_box, gt_box))
    thr = 0.9 if metric == "r09" else 0.5
    return int(box_iou(pred_box, gt_box) >= thr)


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact sum_{i=0..k} C(n, i) * 0.5^n * 2
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_tail)


def evaluate_policy(
    rows: Sequence[Dict],
    probs: np.ndarray,
    tau: float,
    metric: str,
    agree_iou: float,
    use_judge: bool,
) -> Dict[str, float]:
    n = len(rows)
    hits_blind = np.zeros(n, dtype=np.int32)
    hits_arbiter = np.zeros(n, dtype=np.int32)
    escalated = 0

    for i, r in enumerate(rows):
        ib, rb, gt = r.get("init_box"), r.get("recov_box"), r["gt_box"]
        hi = score_hit(ib, gt, metric)
        hr = score_hit(rb, gt, metric)

        if ib and probs[i] > tau:
            hits_blind[i] = hi
            hits_arbiter[i] = hi
            continue

        escalated += 1
        hits_blind[i] = hr

        # Preservation-first Stage 2
        if ib and not rb:
            keep_init = True
        elif rb and not ib:
            keep_init = False
        elif not ib and not rb:
            keep_init = True
        elif box_iou(ib, rb) >= agree_iou:
            keep_init = True
        elif use_judge and r.get("judge_margin_init") is not None:
            keep_init = float(r["judge_margin_init"]) > 0.0
        else:
            keep_init = False

        hits_arbiter[i] = hi if keep_init else hr

    wins = int(np.sum((hits_arbiter == 1) & (hits_blind == 0)))
    losses = int(np.sum((hits_arbiter == 0) & (hits_blind == 1)))
    return {
        "call_rate": 100.0 * escalated / max(n, 1),
        "blind": 100.0 * float(np.mean(hits_blind)),
        "arbiter": 100.0 * float(np.mean(hits_arbiter)),
        "delta": 100.0 * float(np.mean(hits_arbiter - hits_blind)),
        "mcnemar_p": exact_mcnemar_p(wins, losses),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Arbiter offline from prediction JSONLs.")
    ap.add_argument("--val", type=Path, required=True, help="Validation split JSONL.")
    ap.add_argument("--test", type=Path, required=True, help="Held-out test split JSONL.")
    ap.add_argument("--metric", choices=("r05", "r09", "pin_box"), default="r05")
    ap.add_argument("--agree-iou", type=float, default=0.70)
    ap.add_argument("--budgets", default="0.20,0.50,1.00")
    ap.add_argument("--crc-alpha", type=float, default=0.08)
    args = ap.parse_args()

    val_rows = read_jsonl(args.val)
    test_rows = read_jsonl(args.test)

    val_scores = np.array([float(r["verifier_score"]) for r in val_rows], dtype=np.float64)
    val_yi = np.array([score_hit(r.get("init_box"), r["gt_box"], args.metric) for r in val_rows], dtype=np.int32)
    val_yr = np.array([score_hit(r.get("recov_box"), r["gt_box"], args.metric) for r in val_rows], dtype=np.int32)
    val_ag = np.array([box_iou(r.get("init_box"), r.get("recov_box")) >= args.agree_iou for r in val_rows], dtype=bool)

    cal = PlattCalibrator.fit(val_scores, val_yi)
    val_probs = cal.predict_proba(val_scores)

    test_scores = np.array([float(r["verifier_score"]) for r in test_rows], dtype=np.float64)
    test_yi = np.array([score_hit(r.get("init_box"), r["gt_box"], args.metric) for r in test_rows], dtype=np.int32)
    test_yr = np.array([score_hit(r.get("recov_box"), r["gt_box"], args.metric) for r in test_rows], dtype=np.int32)
    test_probs = cal.predict_proba(test_scores)

    # Proposition 1 validation gate
    val_choices = [
        "init" if (r.get("judge_margin_init") is not None and float(r["judge_margin_init"]) > 0.0) else "recov"
        for r in val_rows
    ]
    audit = select_adjudication_mode(val_yi, val_yr, val_ag, {"swap_judge": val_choices})

    # CRC threshold on raw scores
    crc_tau = conformal_risk_threshold(val_scores, 1.0 - val_yi, alpha=args.crc_alpha)
    test_crc_risk = float(np.mean((test_scores > crc_tau) * (1.0 - test_yi)))

    print(f"Platt: T={cal.temperature:.4f}, b={cal.bias:.4f} | Test ECE={compute_ece(test_probs, test_yi):.4f}")
    print(f"Standalone Test: Init={100*np.mean(test_yi):.2f}%, Recov={100*np.mean(test_yr):.2f}%, "
          f"Union={100*np.mean(np.maximum(test_yi, test_yr)):.2f}%")
    print(f"Prop. 1 Val Gate: mode={audit.mode} (passed={audit.passed}, q_strong={100*audit.q_strong:.1f}%, "
          f"p_judge={100*audit.p_judge:.1f}%, n_disag_xor={audit.n_disagree_xor})")
    print(f"CRC (alpha={args.crc_alpha:.2f}): tau={crc_tau:.3f}, test empirical risk={test_crc_risk:.4f}")
    print("-" * 74)
    print(f"{'Budget':>8} | {'Calls%':>7} | {'Blind%':>7} | {'Arbiter%':>8} | {'Delta':>7} | {'McNemar p':>10}")
    for b_str in args.budgets.split(","):
        rho = float(b_str.strip())
        tau = float("inf") if rho >= 1.0 else float(np.quantile(val_probs, rho))
        res = evaluate_policy(test_rows, test_probs, tau, args.metric, args.agree_iou, use_judge=audit.passed)
        print(f"{100*rho:7.1f}% | {res['call_rate']:6.2f}% | {res['blind']:6.2f}% | "
              f"{res['arbiter']:7.2f}% | {res['delta']:+6.2f} | {res['mcnemar_p']:10.2e}")


if __name__ == "__main__":
    main()
