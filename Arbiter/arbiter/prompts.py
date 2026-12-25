"""Exact prompt templates and single-token readout vocabularies used in Arbiter."""
from __future__ import annotations

from typing import Tuple

# 12 Yes/No lexical variants (with and without leading space) for 1-forward readout
YES_TOKEN_VARIANTS: Tuple[str, ...] = ("Yes", "yes", "YES", " Yes", " yes", " YES")
NO_TOKEN_VARIANTS: Tuple[str, ...] = ("No", "no", "NO", " No", " no", " NO")

# Pairwise slot choice variants ('1' = red box, '2' = blue box)
ONE_TOKEN_VARIANTS: Tuple[str, ...] = ("1", " 1")
TWO_TOKEN_VARIANTS: Tuple[str, ...] = ("2", " 2")

# Stage 1: Dual-view semantic verification prompts
PROMPT_FULL = (
    'Look at the red bounding box in the image. Does this red box tightly and accurately '
    'enclose the exact object described by "{expr}"? Answer only Yes or No.'
)

PROMPT_CROP = (
    'This is a zoomed-in crop around a candidate red bounding box. Does the red box tightly '
    'and accurately enclose "{expr}"? Answer only Yes or No.'
)

# Stage 2: Slot-swapped pairwise adjudication prompt (used for both full-frame & 3-panel collage)
PROMPT_PAIRWISE = (
    'Two candidate bounding boxes are drawn on the image for the target "{expr}": '
    'Box 1 is RED, and Box 2 is BLUE. Which box more accurately and tightly matches '
    'the target? Answer only 1 or 2.'
)


def collect_single_token_ids(tokenizer, variants: Tuple[str, ...]) -> list[int]:
    """Return deduplicated single-token IDs from `tokenizer` matching `variants`."""
    ids = sorted({
        toks[0]
        for text in variants
        for toks in [tokenizer.encode(text, add_special_tokens=False)]
        if len(toks) == 1
    })
    if not ids:
        raise ValueError(f"Tokenizer has no single-token IDs for variants: {variants}")
    return ids


def yes_no_token_ids(tokenizer) -> Tuple[list[int], list[int]]:
    """Collect single-token IDs for the 12 Yes/No variants."""
    return (
        collect_single_token_ids(tokenizer, YES_TOKEN_VARIANTS),
        collect_single_token_ids(tokenizer, NO_TOKEN_VARIANTS),
    )


def one_two_token_ids(tokenizer) -> Tuple[list[int], list[int]]:
    """Collect single-token IDs for '1'/'2' pairwise choice variants."""
    return (
        collect_single_token_ids(tokenizer, ONE_TOKEN_VARIANTS),
        collect_single_token_ids(tokenizer, TWO_TOKEN_VARIANTS),
    )
