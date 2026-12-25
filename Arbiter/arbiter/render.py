"""Visual rendering utilities: dual-view overlays, slot-swapped pairs, and 4K 3-panel collages."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw


def draw_single_box(
    image: Image.Image,
    box_xyxy: Sequence[float],
    color: str | Tuple[int, int, int] = "red",
) -> Image.Image:
    """Draw a single bounding box on a copy of `image`."""
    vis = image.copy()
    w, h = vis.size
    stroke = max(3, min(w, h) // 160)
    ImageDraw.Draw(vis).rectangle([float(c) for c in box_xyxy], outline=color, width=stroke)
    return vis


def draw_dual_boxes(
    image: Image.Image,
    box1_xyxy: Sequence[float],
    box2_xyxy: Sequence[float],
) -> Image.Image:
    """Draw Box 1 (RED) and Box 2 (BLUE) on a single full-frame image for pairwise judging."""
    vis = image.copy()
    w, h = vis.size
    stroke = max(3, min(w, h) // 160)
    draw = ImageDraw.Draw(vis)
    draw.rectangle([float(c) for c in box1_xyxy], outline="red", width=stroke)
    draw.rectangle([float(c) for c in box2_xyxy], outline="blue", width=stroke)
    return vis


def draw_outer_box(
    draw: ImageDraw.ImageDraw,
    box_xyxy: Sequence[float],
    color: Tuple[int, int, int],
    width: int = 3,
    pad: int = 3,
    img_w: int = 99999,
    img_h: int = 99999,
) -> None:
    """Draw an outward-padded border so tiny targets (e.g. 4K GUI icons) are never occluded."""
    x1 = max(0, int(round(box_xyxy[0])) - pad)
    y1 = max(0, int(round(box_xyxy[1])) - pad)
    x2 = min(img_w - 1, int(round(box_xyxy[2])) + pad)
    y2 = min(img_h - 1, int(round(box_xyxy[3])) + pad)
    for k in range(width):
        draw.rectangle(
            [max(0, x1 - k), max(0, y1 - k), min(img_w - 1, x2 + k), min(img_h - 1, y2 + k)],
            outline=color,
        )


def crop_around_box(
    image: Image.Image,
    box_xyxy: Sequence[float],
    scale: float = 2.5,
    min_side: int = 128,
) -> Image.Image:
    """Crop a `scale`x context window around `box_xyxy` and overlay the red candidate box."""
    w, h = image.size
    x1, y1, x2, y2 = (float(c) for c in box_xyxy)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    cw, ch = max(float(min_side), bw * scale), max(float(min_side), bh * scale)
    lx1 = max(0, int(round(cx - cw / 2.0)))
    ly1 = max(0, int(round(cy - ch / 2.0)))
    lx2 = min(w, int(round(cx + cw / 2.0)))
    ly2 = min(h, int(round(cy + ch / 2.0)))
    crop = image.crop((lx1, ly1, max(lx1 + 2, lx2), max(ly1 + 2, ly2)))
    rel_box = [x1 - lx1, y1 - ly1, x2 - lx1, y2 - ly1]
    return draw_single_box(crop, rel_box, color="red")


def _crop_square_around(
    image: Image.Image,
    box_xyxy: Sequence[float],
    side: float,
) -> Tuple[Image.Image, list[float]]:
    w, h = image.size
    cx = 0.5 * (box_xyxy[0] + box_xyxy[2])
    cy = 0.5 * (box_xyxy[1] + box_xyxy[3])
    half = 0.5 * side
    x1, y1 = int(round(cx - half)), int(round(cy - half))
    x2, y2 = int(round(cx + half)), int(round(cy + half))
    cw, ch = max(1, x2 - x1), max(1, y2 - y1)
    canvas = Image.new("RGB", (cw, ch), (128, 128, 128))
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(w, x2), min(h, y2)
    if sx2 > sx1 and sy2 > sy1:
        canvas.paste(image.crop((sx1, sy1, sx2, sy2)), (sx1 - x1, sy1 - y1))
    rel = [box_xyxy[0] - x1, box_xyxy[1] - y1, box_xyxy[2] - x1, box_xyxy[3] - y1]
    return canvas, rel


def make_crop_pair_collage(
    image: Image.Image,
    box1_xyxy: Sequence[float],
    box2_xyxy: Sequence[float],
    tile_size: int = 384,
    ctx_max_h: int = 384,
    gap: int = 6,
) -> Image.Image:
    """Build the <= 1280-token 3-panel crop-pair collage for high-resolution (e.g. 4K GUI) judging.

    Layout:
      - Top: global context thumbnail with outward red (1) and blue (2) markers.
      - Bottom-left: native-resolution crop around Candidate 1 (RED outward border).
      - Bottom-right: native-resolution crop around Candidate 2 (BLUE outward border).

    Both crops share an identical source scale so slot-swapping swaps `(box1, box2)`
    across position, color, and identity simultaneously.
    """
    w0, h0 = image.size
    max_b = max(
        box1_xyxy[2] - box1_xyxy[0],
        box1_xyxy[3] - box1_xyxy[1],
        box2_xyxy[2] - box2_xyxy[0],
        box2_xyxy[3] - box2_xyxy[1],
        16.0,
    )
    side = float(np.clip(3.2 * max_b, 192.0, min(float(max(w0, h0)), 768.0)))
    side = max(side, max_b * 1.35)

    c1, r1 = _crop_square_around(image, box1_xyxy, side)
    c2, r2 = _crop_square_around(image, box2_xyxy, side)
    s1, s2 = tile_size / c1.size[0], tile_size / c2.size[0]
    c1 = c1.resize((tile_size, tile_size), Image.BICUBIC)
    c2 = c2.resize((tile_size, tile_size), Image.BICUBIC)
    draw_outer_box(ImageDraw.Draw(c1), [v * s1 for v in r1], (255, 0, 0), width=3, pad=3, img_w=tile_size, img_h=tile_size)
    draw_outer_box(ImageDraw.Draw(c2), [v * s2 for v in r2], (0, 90, 255), width=3, pad=3, img_w=tile_size, img_h=tile_size)

    tot_w = 2 * tile_size
    top_h = max(192, min(ctx_max_h, int(round(tot_w * h0 / max(w0, 1)))))
    ctx = image.resize((tot_w, top_h), Image.BICUBIC)
    sx, sy = tot_w / max(w0, 1), top_h / max(h0, 1)
    dc = ImageDraw.Draw(ctx)
    draw_outer_box(dc, [box1_xyxy[0] * sx, box1_xyxy[1] * sy, box1_xyxy[2] * sx, box1_xyxy[3] * sy],
                   (255, 0, 0), width=2, pad=2, img_w=tot_w, img_h=top_h)
    draw_outer_box(dc, [box2_xyxy[0] * sx, box2_xyxy[1] * sy, box2_xyxy[2] * sx, box2_xyxy[3] * sy],
                   (0, 90, 255), width=2, pad=2, img_w=tot_w, img_h=top_h)

    canvas = Image.new("RGB", (tot_w + gap, top_h + gap + tile_size), (240, 240, 240))
    canvas.paste(ctx, (0, 0))
    canvas.paste(c1, (0, top_h + gap))
    canvas.paste(c2, (tile_size + gap, top_h + gap))
    return canvas
