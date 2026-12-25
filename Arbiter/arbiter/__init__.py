"""Arbiter: Preservation-first selection for visual grounding cascades."""
from .core import (
    ArbiterDecision,
    ArbiterRouter,
    PlattCalibrator,
    Proposition1Audit,
    box_iou,
    compute_ece,
    conformal_risk_threshold,
    point_in_box,
    select_adjudication_mode,
)
from .prompts import (
    ONE_TOKEN_VARIANTS,
    PROMPT_CROP,
    PROMPT_FULL,
    PROMPT_PAIRWISE,
    TWO_TOKEN_VARIANTS,
    YES_TOKEN_VARIANTS,
    NO_TOKEN_VARIANTS,
)
from .render import (
    crop_around_box,
    draw_dual_boxes,
    draw_outer_box,
    draw_single_box,
    make_crop_pair_collage,
)

__all__ = [
    "ArbiterDecision",
    "ArbiterRouter",
    "PlattCalibrator",
    "Proposition1Audit",
    "box_iou",
    "compute_ece",
    "conformal_risk_threshold",
    "point_in_box",
    "select_adjudication_mode",
    "YES_TOKEN_VARIANTS",
    "NO_TOKEN_VARIANTS",
    "ONE_TOKEN_VARIANTS",
    "TWO_TOKEN_VARIANTS",
    "PROMPT_FULL",
    "PROMPT_CROP",
    "PROMPT_PAIRWISE",
    "crop_around_box",
    "draw_single_box",
    "draw_dual_boxes",
    "draw_outer_box",
    "make_crop_pair_collage",
]
