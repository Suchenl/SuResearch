# Arbiter: Preventing Destructive Escalation in Visual Grounding via Preservation-First Selection

Official lightweight code release accompanying **Arbiter: Preventing Destructive Escalation in Visual Grounding via Preservation-First Selection**.

## Overview

Compact visual grounding specialists (2B–4B) and frontier VLM generalists (32B / API) exhibit **non-nested** capabilities: each solves substantial subsets where the other fails. Standard *overwrite-first* cascades discard accurate initial localizations as escalation budgets grow (*destructive escalation*).

**Arbiter** is a **weight-frozen, role-symmetric, preservation-first** selection framework separating *when to request an alternative* from *whom to trust on conflicts*:

1. **Stage 1 (Calibrated Dual-View Gating):** Single-prefill (decoding-free) Yes/No log-odds readout over full-image and 2.5× context-crop views, calibrated via 2-parameter **Platt scaling** (cutting ECE $\sim 10\times$) with **Conformal Risk Control (CRC)**.
2. **Stage 2 (Preservation-First Adjudication):** Preserves the initial prediction on box agreement ($\text{IoU} \ge 0.7$) or empty recovery, and resolves disagreements via **slot-swapped 1-forward pairwise judging** (full-frame or $\le 1280$-token **3-panel crop-pair collage** for 4K GUIs) gated by **Proposition 1** on validation data.
3. **Role Symmetry:** Works identically in **Setting A** (offline small specialist $\to$ large generalist) and **Setting B** (online warm-KV generalist $\to$ compact specialist tool).

## Repository Layout

```text
Arbiter/
├── arbiter/
│   ├── core.py        # PlattCalibrator, CRC threshold, Prop. 1 gate, ArbiterRouter (Setting A & B)
│   ├── render.py      # Full + 2.5x crop views, dual-box overlays, 4K 3-panel crop-pair collage
│   ├── prompts.py     # Exact paper prompts and 12 Yes/No + 1/2 single-token readout vocabularies
│   └── backends.py    # 1-forward prefill VLM wrappers (Transformers-compatible, e.g. Qwen3-VL / InternVL3)
├── eval_from_predictions.py  # Offline reproduction: ECE, CRC, Prop. 1 gate, budget curve, McNemar p-values
├── tests/test_arbiter.py     # Zero-GPU unit tests covering all core components
└── pyproject.toml
```

## Quickstart

```bash
pip install -e .                 # core (numpy + pillow)
# pip install -e ".[vlm]"        # optional: torch + transformers for live VLM backends
python tests/test_arbiter.py     # run zero-GPU unit tests
```

### Minimal Python Usage

```python
from PIL import Image
from arbiter import ArbiterRouter, PlattCalibrator
from arbiter.backends import DualViewVerifier, SlotSwappedAdjudicator

# Plug in any frozen HF VLM (e.g., Qwen3-VL-4B / 32B) and two candidate predictors:
verifier = DualViewVerifier(vlm_model, vlm_processor)
adjudicator = SlotSwappedAdjudicator(judge_model, judge_processor, mode="full")  # or "crop_pair" for 4K GUI

calibrator = PlattCalibrator.fit(val_scores, val_labels)
router = ArbiterRouter(
    init_fn=fast_specialist_fn,    # Setting A: small -> large (swap roles for Setting B)
    recov_fn=slow_generalist_fn,
    verifier_fn=verifier,
    calibrator=calibrator,
    prob_threshold=0.72,           # or val-frozen quantile / CRC threshold
    agree_iou=0.70,
    adjudicator_fn=adjudicator,
    enable_judge=True,             # gated by select_adjudication_mode() on val
)

decision = router(Image.open("example.jpg").convert("RGB"), "the dark-hued nightstand")
print(decision.source, decision.box_xyxy, decision.calibrated_prob)
```

### Offline Evaluation from Precomputed Predictions

```bash
python eval_from_predictions.py \
  --val path/to/val_predictions.jsonl \
  --test path/to/test_predictions.jsonl \
  --metric r05 \
  --budgets 0.20,0.50,1.00
```

## Citation

```bibtex
@article{chen2026arbiter,
  title   = {Arbiter: Preventing Destructive Escalation in Visual Grounding via Preservation-First Selection},
  author  = {Chen, Yuzhuo and Hong, Haoqin and Ji, Chaonan and Luo, Shipeng and Song, Mengru and Noda, Takeshi and Mei, Bingyin and Liu, Kaiqi and Huang, Jun and Ma, Zehua and Zhang, Weiming},
  journal = {arXiv preprint arXiv:2612.34290},
  year    = {2026}
}
```

## License

Released under the [MIT + NO CLAUDE License (MITNC-1.0)](../LICENSE) (`LicenseRef-MITNC-1.0`).
