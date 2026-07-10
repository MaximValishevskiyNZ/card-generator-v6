#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Palette Dither GUI — Floyd–Steinberg + 650px + rare colors + edge modes

Функции:
- загрузка JPG/PNG;
- уменьшение до 650 px по ширине по умолчанию;
- настройка количества цветов;
- пиксельное уменьшение результата;
- разнообразная палитра;
- замена последних N цветов палитры на редкие цвета изображения;
- быстрый Floyd–Steinberg через Pillow;
- выбор режима краёв:
    * Без эффекта
    * Чуть неровный край
    * Испаряющиеся (по умолчанию)
    * Тающие
- сохранение PNG/JPG.

Зависимости:
    pip install pillow numpy

Запуск:
    python palette_dither_gui_floyd_edge_modes.py
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image


TARGET_WIDTH = 650
EdgeMode = Literal["Без эффекта", "Чуть неровный край", "Испаряющиеся", "Тающие"]


@dataclass
class ProcessResult:
    image: Image.Image
    palette: np.ndarray
    output_size: tuple[int, int]
    pixel_scale: int
    rare_replaced: int
    resized_to_width: bool
    edge_mode: str


def normalize_image(img: Image.Image) -> Image.Image:
    if img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, img).convert("RGB")
    return img.convert("RGB")


def resize_to_target_width(img: Image.Image, enabled: bool, target_width: int = TARGET_WIDTH) -> Image.Image:
    source = normalize_image(img)
    if not enabled or source.width <= target_width:
        return source
    new_h = max(1, round(source.height * (target_width / source.width)))
    return source.resize((target_width, new_h), Image.Resampling.LANCZOS)


def resize_for_pixel_scale(img: Image.Image, pixel_scale: int) -> Image.Image:
    pixel_scale = max(1, int(pixel_scale))
    source = normalize_image(img)
    if pixel_scale == 1:
        return source
    w, h = source.size
    return source.resize((max(1, w // pixel_scale), max(1, h // pixel_scale)), Image.Resampling.LANCZOS)


def prepare_working_image(img: Image.Image, resize_650: bool, pixel_scale: int) -> Image.Image:
    img = resize_to_target_width(img, enabled=resize_650, target_width=TARGET_WIDTH)
    img = resize_for_pixel_scale(img, pixel_scale=pixel_scale)
    return img


def rgb_to_lab_approx(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32) / 255.0
    mask = rgb > 0.04045
    rgb = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

    x = rgb[:, 0] * 0.4124564 + rgb[:, 1] * 0.3575761 + rgb[:, 2] * 0.1804375
    y = rgb[:, 0] * 0.2126729 + rgb[:, 1] * 0.7151522 + rgb[:, 2] * 0.0721750
    z = rgb[:, 0] * 0.0193339 + rgb[:, 1] * 0.1191920 + rgb[:, 2] * 0.9503041

    x /= 0.95047
    z /= 1.08883

    xyz = np.stack([x, y, z], axis=1)
    eps = 216 / 24389
    kappa = 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)

    lab = np.empty_like(f)
    lab[:, 0] = 116 * f[:, 1] - 16
    lab[:, 1] = 500 * (f[:, 0] - f[:, 1])
    lab[:, 2] = 200 * (f[:, 1] - f[:, 2])
    return lab


def unique_colors_from_image(img: Image.Image, max_side: int = 900) -> tuple[np.ndarray, np.ndarray]:
    source = normalize_image(img)
    if max(source.size) > max_side:
        source = source.copy()
        source.thumbnail((max_side, max_side), Image.Resampling.BOX)

    arr = np.asarray(source, dtype=np.uint8).reshape(-1, 3)
    quant_step = 4
    arr_q = (arr // quant_step) * quant_step
    colors, counts = np.unique(arr_q, axis=0, return_counts=True)
    return colors.astype(np.uint8), counts.astype(np.int64)


def select_diverse_colors(colors: np.ndarray, counts: np.ndarray, n_colors: int) -> np.ndarray:
    if len(colors) <= n_colors:
        return colors.astype(np.uint8)

    max_candidates = max(512, min(4096, n_colors * 384))
    if len(colors) > max_candidates:
        top_idx = np.argpartition(counts, -max_candidates)[-max_candidates:]
        colors = colors[top_idx]
        counts = counts[top_idx]

    lab = rgb_to_lab_approx(colors)
    freq = counts.astype(np.float32)
    freq /= max(float(freq.max()), 1.0)

    selected: list[int] = []
    first = int(np.argmax(counts))
    selected.append(first)

    min_dist2 = np.sum((lab - lab[first]) ** 2, axis=1)

    for _ in range(1, n_colors):
        score = min_dist2 * (0.25 + 0.75 * np.sqrt(freq))
        score[selected] = -1
        idx = int(np.argmax(score))
        selected.append(idx)
        new_dist2 = np.sum((lab - lab[idx]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, new_dist2)

    return colors[selected].astype(np.uint8)


def select_rare_colors(
    colors: np.ndarray,
    counts: np.ndarray,
    n_rare: int,
    existing_palette: np.ndarray,
) -> np.ndarray:
    n_rare = int(max(0, n_rare))
    if n_rare == 0 or len(colors) == 0:
        return np.empty((0, 3), dtype=np.uint8)

    n_rare = min(n_rare, len(colors))
    pool_size = min(len(colors), max(256, n_rare * 128))
    rare_idx = np.argpartition(counts, pool_size - 1)[:pool_size]

    rare_colors = colors[rare_idx]
    rare_counts = counts[rare_idx]

    lab = rgb_to_lab_approx(rare_colors)
    existing_lab = (
        rgb_to_lab_approx(existing_palette.astype(np.uint8))
        if len(existing_palette)
        else np.empty((0, 3), dtype=np.float32)
    )

    if len(existing_lab):
        diff = lab[:, None, :] - existing_lab[None, :, :]
        min_dist2 = np.min(np.sum(diff * diff, axis=2), axis=1)
    else:
        min_dist2 = np.full(len(rare_colors), 1e9, dtype=np.float32)

    c = rare_counts.astype(np.float32)
    rarity = 1.0 / np.sqrt(c + 1.0)
    rarity /= max(float(rarity.max()), 1.0)

    selected: list[int] = []
    for _ in range(n_rare):
        score = min_dist2 * (0.35 + 0.65 * rarity)
        if selected:
            score[selected] = -1
        idx = int(np.argmax(score))
        selected.append(idx)
        new_dist2 = np.sum((lab - lab[idx]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, new_dist2)

    return rare_colors[selected].astype(np.uint8)


def sort_palette(palette: np.ndarray) -> np.ndarray:
    if len(palette) == 0:
        return palette.astype(np.uint8)
    lab = rgb_to_lab_approx(palette.astype(np.uint8))
    order = np.lexsort((lab[:, 2], lab[:, 1], lab[:, 0]))
    return palette[order].astype(np.uint8)


def extract_palette(
    img: Image.Image,
    n_colors: int,
    use_rare_replacement: bool,
    rare_replace_count: int,
) -> tuple[np.ndarray, int]:
    n_colors = int(max(2, min(256, n_colors)))
    colors, counts = unique_colors_from_image(img)

    if len(colors) <= n_colors:
        return colors.astype(np.uint8), 0

    base_palette = select_diverse_colors(colors, counts, n_colors)

    if not use_rare_replacement:
        return sort_palette(base_palette), 0

    rare_replace_count = int(max(0, min(rare_replace_count, n_colors - 1)))
    if rare_replace_count == 0:
        return sort_palette(base_palette), 0

    stable_count = n_colors - rare_replace_count
    stable_palette = base_palette[:stable_count]

    rare_palette = select_rare_colors(
        colors=colors,
        counts=counts,
        n_rare=rare_replace_count,
        existing_palette=stable_palette,
    )

    final_palette = np.vstack([stable_palette, rare_palette]).astype(np.uint8)

    _, unique_idx = np.unique(final_palette, axis=0, return_index=True)
    final_palette = final_palette[np.sort(unique_idx)]

    if len(final_palette) < n_colors:
        filler = select_diverse_colors(colors, counts, n_colors)
        for c in filler:
            if len(final_palette) >= n_colors:
                break
            if not np.any(np.all(final_palette == c, axis=1)):
                final_palette = np.vstack([final_palette, c])

    return sort_palette(final_palette[:n_colors]), min(rare_replace_count, len(rare_palette))


def palette_to_pil_palette(palette: np.ndarray) -> list[int]:
    pal = palette.astype(np.uint8).reshape(-1).tolist()
    pal += [0] * (768 - len(pal))
    return pal[:768]


def make_palette_image(palette: np.ndarray) -> Image.Image:
    pal_img = Image.new("P", (1, 1))
    pal_img.putpalette(palette_to_pil_palette(palette))
    return pal_img


def dither_floyd_steinberg_fast(img: Image.Image, palette: np.ndarray) -> Image.Image:
    source = normalize_image(img)
    pal_img = make_palette_image(palette)
    return source.quantize(palette=pal_img, dither=Image.Dither.FLOYDSTEINBERG).convert("RGB")


def stable_seed_for_image(img: Image.Image) -> int:
    sample = img.copy()
    sample.thumbnail((64, 64), Image.Resampling.BOX)
    payload = sample.tobytes() + str(img.size).encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def smooth_random_1d(values: np.ndarray, passes: int = 4) -> np.ndarray:
    out = values.astype(np.float32)
    for _ in range(passes):
        out = (np.roll(out, 1) + out * 2.0 + np.roll(out, -1)) / 4.0
    return out


def build_edge_depths(w: int, h: int, max_depth: int, min_depth: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    top = smooth_random_1d(rng.integers(min_depth, max_depth + 1, size=w), passes=5).round().astype(np.int32)
    bottom = smooth_random_1d(rng.integers(min_depth, max_depth + 1, size=w), passes=5).round().astype(np.int32)
    left = smooth_random_1d(rng.integers(min_depth, max_depth + 1, size=h), passes=5).round().astype(np.int32)
    right = smooth_random_1d(rng.integers(min_depth, max_depth + 1, size=h), passes=5).round().astype(np.int32)
    return top, bottom, left, right


def apply_subtle_irregular_edge(img: Image.Image) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    h, w = arr.shape[:2]

    if w < 8 or h < 8:
        return rgba

    seed = stable_seed_for_image(rgba)
    max_depth = max(1, min(4, round(min(w, h) * 0.008)))
    min_depth = 1
    top, bottom, left, right = build_edge_depths(w, h, max_depth, min_depth, seed)

    alpha = arr[:, :, 3]

    for x in range(w):
        d = int(top[x])
        if d > 0:
            alpha[:d, x] = 0
        d = int(bottom[x])
        if d > 0:
            alpha[h - d:, x] = 0

    for y in range(h):
        d = int(left[y])
        if d > 0:
            alpha[y, :d] = 0
        d = int(right[y])
        if d > 0:
            alpha[y, w - d:] = 0

    # Few extra little chips so the edge is not perfectly uniform.
    rng = np.random.default_rng(seed + 17)
    yy, xx = np.indices((h, w))
    dist = np.minimum.reduce([xx, yy, w - 1 - xx, h - 1 - yy])
    mask = (dist <= max_depth) & (rng.random((h, w)) < 0.015)
    alpha[mask] = 0

    arr[:, :, 3] = alpha
    return Image.fromarray(arr, mode="RGBA")


def apply_evaporating_edges(img: Image.Image) -> Image.Image:
    """
    More delicate than the previous ragged edge:
    a transparent noisy falloff near the border, with sparse disappearing pixels.
    """
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    h, w = arr.shape[:2]

    if w < 8 or h < 8:
        return rgba

    seed = stable_seed_for_image(rgba)
    max_depth = max(4, min(18, round(min(w, h) * 0.03)))
    min_depth = max(2, max_depth // 4)
    top, bottom, left, right = build_edge_depths(w, h, max_depth, min_depth, seed)

    yy, xx = np.indices((h, w))
    dist_top = yy - top[np.newaxis, :]
    dist_bottom = (h - 1 - yy) - bottom[np.newaxis, :]
    dist_left = xx - left[:, np.newaxis]
    dist_right = (w - 1 - xx) - right[:, np.newaxis]
    dist_inside = np.minimum.reduce([dist_top, dist_bottom, dist_left, dist_right]).astype(np.float32)

    alpha = arr[:, :, 3].astype(np.float32)
    rng = np.random.default_rng(seed + 29)

    # Transparent outside the irregular border.
    alpha[dist_inside < 0] = 0

    # Inside the border, fade gradually and dissolve.
    fade_zone = (dist_inside >= 0) & (dist_inside < max_depth)
    fade = np.clip((dist_inside / max_depth), 0.0, 1.0)

    # Low-frequency noise.
    noise = rng.random((h, w)).astype(np.float32)
    for _ in range(2):
        noise = (noise + np.roll(noise, 1, 0) + np.roll(noise, -1, 0) + np.roll(noise, 1, 1) + np.roll(noise, -1, 1)) / 5.0

    alpha[fade_zone] *= (0.18 + 0.82 * fade[fade_zone])
    dissolve_prob = np.clip((1.0 - fade) * 0.22 + (0.5 - noise) * 0.12, 0.0, 0.4)
    holes = fade_zone & (rng.random((h, w)) < dissolve_prob)
    alpha[holes] *= 0.0

    arr[:, :, 3] = alpha.clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def apply_melting_edges(img: Image.Image) -> Image.Image:
    """
    Softest mode: transparent melting/fading edge with thicker irregular falloff.
    """
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    h, w = arr.shape[:2]

    if w < 8 or h < 8:
        return rgba

    seed = stable_seed_for_image(rgba)
    max_depth = max(6, min(28, round(min(w, h) * 0.05)))
    min_depth = max(2, max_depth // 5)
    top, bottom, left, right = build_edge_depths(w, h, max_depth, min_depth, seed)

    yy, xx = np.indices((h, w))
    dist_top = yy - top[np.newaxis, :]
    dist_bottom = (h - 1 - yy) - bottom[np.newaxis, :]
    dist_left = xx - left[:, np.newaxis]
    dist_right = (w - 1 - xx) - right[:, np.newaxis]
    dist_inside = np.minimum.reduce([dist_top, dist_bottom, dist_left, dist_right]).astype(np.float32)

    alpha = arr[:, :, 3].astype(np.float32)
    rng = np.random.default_rng(seed + 43)

    # Outside -> fully transparent.
    alpha[dist_inside < 0] = 0

    # Thick soft fade inside.
    melt_zone = (dist_inside >= 0) & (dist_inside < max_depth)
    t = np.clip(dist_inside / max_depth, 0.0, 1.0)
    # Ease curve for smoother "melting".
    smooth = t * t * (3.0 - 2.0 * t)

    noise = rng.random((h, w)).astype(np.float32)
    for _ in range(3):
        noise = (noise + np.roll(noise, 1, 0) + np.roll(noise, -1, 0) + np.roll(noise, 1, 1) + np.roll(noise, -1, 1)) / 5.0

    alpha[melt_zone] *= (0.05 + 0.95 * smooth[melt_zone])

    # Slight organic variation in alpha, but not harsh cutouts.
    var = np.clip((noise - 0.5) * 0.18, -0.12, 0.12)
    alpha[melt_zone] *= np.clip(1.0 + var[melt_zone], 0.0, 1.0)

    arr[:, :, 3] = alpha.clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def apply_edge_mode(img: Image.Image, mode: EdgeMode) -> Image.Image:
    if mode == "Без эффекта":
        return img.convert("RGBA")
    if mode == "Чуть неровный край":
        return apply_subtle_irregular_edge(img)
    if mode == "Тающие":
        return apply_melting_edges(img)
    return apply_evaporating_edges(img)


def process_image(
    img: Image.Image,
    n_colors: int = 8,
    resize_650: bool = True,
    pixel_scale: int = 1,
    use_rare_replacement: bool = True,
    rare_replace_count: int = 4,
    edge_mode: EdgeMode = "Чуть неровный край",
) -> ProcessResult:
    working_img = prepare_working_image(
        img=img,
        resize_650=resize_650,
        pixel_scale=pixel_scale,
    )

    palette, rare_replaced = extract_palette(
        working_img,
        n_colors=n_colors,
        use_rare_replacement=use_rare_replacement,
        rare_replace_count=rare_replace_count,
    )

    result_img = dither_floyd_steinberg_fast(working_img, palette)
    result_img = apply_edge_mode(result_img, edge_mode)

    return ProcessResult(
        image=result_img,
        palette=palette.astype(np.uint8),
        output_size=result_img.size,
        pixel_scale=max(1, int(pixel_scale)),
        rare_replaced=rare_replaced,
        resized_to_width=resize_650 and normalize_image(img).width > TARGET_WIDTH,
        edge_mode=edge_mode,
    )
