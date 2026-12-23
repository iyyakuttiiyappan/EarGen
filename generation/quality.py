"""
generation/quality.py
Heuristics for promoting single, clear ear generations.
"""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
from PIL import Image


def _to_rgb_array(image) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def strengthen_prompt(base_prompt: str, prompt_prefix: str = "", prompt_suffix: str = "") -> str:
    parts = []
    for piece in [prompt_prefix, base_prompt, prompt_suffix]:
        text = str(piece or "").strip().strip(",")
        if text:
            parts.append(text)
    return ", ".join(parts)


def single_ear_visual_metrics(image) -> Dict[str, float]:
    """
    Score how much an image looks like one centered, sharp structure instead of
    multiple fused structures. This is intentionally heuristic and is only used
    as one term in candidate selection.
    """
    arr = _to_rgb_array(image)
    h, w = arr.shape[:2]
    img_area = float(h * w)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())

    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    grad_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)

    if float(grad_mag.max()) > 0:
        grad_u8 = cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(grad_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        mask = np.zeros_like(gray)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    min_area = max(32.0, img_area * 0.01)
    component_ids = [idx for idx in range(1, n_labels) if float(stats[idx, cv2.CC_STAT_AREA]) >= min_area]
    num_large_components = len(component_ids)

    if component_ids:
        largest_idx = max(component_ids, key=lambda idx: float(stats[idx, cv2.CC_STAT_AREA]))
        x = float(stats[largest_idx, cv2.CC_STAT_LEFT])
        y = float(stats[largest_idx, cv2.CC_STAT_TOP])
        bw = float(stats[largest_idx, cv2.CC_STAT_WIDTH])
        bh = float(stats[largest_idx, cv2.CC_STAT_HEIGHT])
        area = float(stats[largest_idx, cv2.CC_STAT_AREA])
        cx, cy = centroids[largest_idx]
        cx = float(cx)
        cy = float(cy)
    else:
        x = y = 0.0
        bw = bh = 0.0
        area = 0.0
        cx = w / 2.0
        cy = h / 2.0

    diag_dist = np.sqrt(((cx - (w / 2.0)) / max(1.0, w / 2.0)) ** 2 + ((cy - (h / 2.0)) / max(1.0, h / 2.0)) ** 2)
    centrality_score = float(max(0.0, 1.0 - (diag_dist / 1.4143)))

    area_ratio = area / img_area if img_area > 0 else 0.0
    fill_score = float(max(0.0, 1.0 - abs(area_ratio - 0.28) / 0.28))

    bbox_ratio = (bw * bh) / img_area if img_area > 0 else 0.0
    bbox_score = float(max(0.0, 1.0 - abs(bbox_ratio - 0.45) / 0.45))
    aspect_ratio = (bw / max(1.0, bh)) if bh > 0 else 0.0
    aspect_score = float(max(0.0, 1.0 - abs(aspect_ratio - 0.65) / 0.65))

    col_profile = mask.mean(axis=0).astype(np.float32)
    if float(col_profile.max()) > 0:
        col_profile = cv2.GaussianBlur(col_profile.reshape(1, -1), (1, 9), 0).reshape(-1)
        peak_threshold = 0.35 * float(col_profile.max())
        min_sep = max(4, int(round(w * 0.08)))
        horizontal_peak_count = 0
        last_peak = -min_sep
        for idx in range(1, len(col_profile) - 1):
            if col_profile[idx] < peak_threshold:
                continue
            if col_profile[idx] >= col_profile[idx - 1] and col_profile[idx] > col_profile[idx + 1] and (idx - last_peak) >= min_sep:
                horizontal_peak_count += 1
                last_peak = idx
        if horizontal_peak_count == 0:
            horizontal_peak_count = 1
    else:
        horizontal_peak_count = 0
    peak_score = float(np.exp(-abs(horizontal_peak_count - 1))) if horizontal_peak_count > 0 else 0.0

    edges = cv2.Canny(gray, 64, 192)
    edge_density = float(edges.mean() / 255.0)
    edge_score = float(max(0.0, 1.0 - abs(edge_density - 0.09) / 0.09))

    sharpness_score = float(np.clip(np.log1p(lap_var) / 5.0, 0.0, 1.0))
    component_score = float(np.exp(-abs(num_large_components - 1)))

    composite_score = (
        0.20 * component_score
        + 0.18 * peak_score
        + 0.15 * centrality_score
        + 0.12 * fill_score
        + 0.07 * bbox_score
        + 0.18 * aspect_score
        + 0.07 * sharpness_score
        + 0.03 * edge_score
    )
    composite_score = float(np.clip(composite_score, 0.0, 1.0))

    return {
        "single_ear_score": composite_score,
        "component_score": component_score,
        "num_large_components": float(num_large_components),
        "centrality_score": centrality_score,
        "fill_score": fill_score,
        "bbox_score": bbox_score,
        "aspect_score": aspect_score,
        "aspect_ratio": aspect_ratio,
        "horizontal_peak_count": float(horizontal_peak_count),
        "peak_score": peak_score,
        "sharpness_score": sharpness_score,
        "edge_score": edge_score,
        "edge_density": edge_density,
        "laplacian_variance": lap_var,
        "largest_component_area_ratio": area_ratio,
        "largest_component_bbox_ratio": bbox_ratio,
        "largest_component_left": x / max(1.0, float(w)),
        "largest_component_top": y / max(1.0, float(h)),
    }
