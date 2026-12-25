"""Decoding-free 1-forward VLM backend wrappers for HuggingFace Transformers VLMs."""
from __future__ import annotations

from typing import Sequence

from PIL import Image

from .prompts import PROMPT_CROP, PROMPT_FULL, PROMPT_PAIRWISE, one_two_token_ids, yes_no_token_ids
from .render import crop_around_box, draw_dual_boxes, draw_single_box, make_crop_pair_collage


class OneForwardVLM:
    """Shared single-prefill next-token log-odds readout (no autoregressive decoding).

    Works with any HuggingFace multimodal model supporting ``processor.apply_chat_template``
    and returning next-token ``logits`` (e.g., Qwen3-VL, Qwen3.5, InternVL3).
    """

    def __init__(self, model, processor, device=None):
        import torch

        self._torch = torch
        self.model = model
        self.processor = processor
        self.device = device or next(model.parameters()).device

    def log_odds(
        self,
        image: Image.Image,
        prompt: str,
        pos_ids: list[int],
        neg_ids: list[int],
    ) -> float:
        torch = self._torch
        messages = [{
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model(**inputs, use_cache=False)
            logits = out.logits[0, -1].float()
            pos = torch.logsumexp(logits[pos_ids], dim=0)
            neg = torch.logsumexp(logits[neg_ids], dim=0)
        return float((pos - neg).item())


class DualViewVerifier(OneForwardVLM):
    """Stage-1 dual-view (full image + 2.5x context crop) 1-forward Yes/No verifier."""

    def __init__(self, model, processor, device=None, crop_scale: float = 2.5):
        super().__init__(model, processor, device)
        self.yes_ids, self.no_ids = yes_no_token_ids(processor.tokenizer)
        self.crop_scale = crop_scale

    def score_views(self, image: Image.Image, box_xyxy: Sequence[float], expr: str) -> dict[str, float]:
        s_full = self.log_odds(
            draw_single_box(image, box_xyxy, "red"),
            PROMPT_FULL.format(expr=expr),
            self.yes_ids,
            self.no_ids,
        )
        s_crop = self.log_odds(
            crop_around_box(image, box_xyxy, scale=self.crop_scale),
            PROMPT_CROP.format(expr=expr),
            self.yes_ids,
            self.no_ids,
        )
        return {"s_full": s_full, "s_crop": s_crop, "s_avg": 0.5 * (s_full + s_crop)}

    def __call__(self, image: Image.Image, box_xyxy: Sequence[float], expr: str) -> float:
        return self.score_views(image, box_xyxy, expr)["s_avg"]


class SlotSwappedAdjudicator(OneForwardVLM):
    """Stage-2 slot-swapped pairwise judge supporting full-frame and 4K 3-panel crop-pair modes.

    Returns ``m_init = 0.5 * (m(init, recov) - m(recov, init))`` where ``m_init > 0`` preserves
    the initial candidate (Eq. 4 in the paper).
    """

    def __init__(self, model, processor, device=None, mode: str = "full"):
        super().__init__(model, processor, device)
        if mode not in ("full", "crop_pair"):
            raise ValueError("mode must be 'full' or 'crop_pair'")
        self.mode = mode
        self.one_ids, self.two_ids = one_two_token_ids(processor.tokenizer)

    def _render(self, image: Image.Image, b1: Sequence[float], b2: Sequence[float]) -> Image.Image:
        if self.mode == "crop_pair":
            return make_crop_pair_collage(image, b1, b2)
        return draw_dual_boxes(image, b1, b2)

    def __call__(
        self,
        image: Image.Image,
        box_init: Sequence[float],
        box_recov: Sequence[float],
        expr: str,
    ) -> float:
        prompt = PROMPT_PAIRWISE.format(expr=expr)
        # Pass A: Box 1 (red) = init, Box 2 (blue) = recov -> log P(1) - log P(2)
        m_ab = self.log_odds(self._render(image, box_init, box_recov), prompt, self.one_ids, self.two_ids)
        # Pass B: Box 1 (red) = recov, Box 2 (blue) = init -> log P(1) - log P(2)
        m_ba = self.log_odds(self._render(image, box_recov, box_init), prompt, self.one_ids, self.two_ids)
        return 0.5 * (m_ab - m_ba)
