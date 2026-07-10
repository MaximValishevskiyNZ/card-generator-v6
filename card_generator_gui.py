#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json, math, random, re, time
import tkinter as tk
from dataclasses import dataclass, field, asdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont, ImageTk

from image_filter_defaults import process_image

WIDTH = 750
HEIGHT = 1280

BAYER_8 = [
    [0, 48, 12, 60, 3, 51, 15, 63],
    [32, 16, 44, 28, 35, 19, 47, 31],
    [8, 56, 4, 52, 11, 59, 7, 55],
    [40, 24, 36, 20, 43, 27, 39, 23],
    [2, 50, 14, 62, 1, 49, 13, 61],
    [34, 18, 46, 30, 33, 17, 45, 29],
    [10, 58, 6, 54, 9, 57, 5, 53],
    [42, 26, 38, 22, 41, 25, 37, 21],
]

PALETTES = {
    "cyan":   [(103, 199, 193), (84, 188, 185), (127, 212, 205)],
    "warm":   [(245, 181, 65), (247, 143, 82), (232, 166, 91)],
    "pink":   [(229, 146, 190), (218, 132, 176), (236, 165, 204)],
    "mixed":  [(164, 142, 234), (239, 126, 103), (145, 194, 123), (242, 188, 63)],
    "pastel": [(120, 204, 198), (235, 158, 197), (246, 183, 83), (154, 199, 136)],
}

CARD_PAPER_VARIANTS = [
    (252, 251, 248),
    (248, 246, 239),
    (244, 247, 242),
    (246, 243, 247),
    (250, 247, 241),
    (241, 246, 248),
]

ASSETS_DIR = Path(__file__).parent / "processed_images"
ASSETS_DIR.mkdir(exist_ok=True)
IMAGE_DISPLAY_WIDTH = 606

@dataclass
class RenderSettings:
    width: int = WIDTH
    height: int = HEIGHT
    seed: int = 1207
    palette: str = "pastel"
    font_regular: str = "Kurland-Regular.otf"
    font_bold: str = ""
    font_italic: str = ""
    font_bold_italic: str = ""
    font_size: int = 25
    heading_scale: float = 1.25
    tracking: int = 50
    line_spacing: int = 18
    paragraph_spacing: int = 28
    bullet_indent: int = 42
    bullet_gap: int = 16
    image_gap: int = 24
    margin_left: int = 72
    margin_right: int = 72
    margin_top: int = 120
    margin_bottom: int = 110
    text_color: tuple[int, int, int] = (24, 24, 24)

@dataclass
class Token:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False

@dataclass
class Block:
    kind: str
    tokens: list[Token] = field(default_factory=list)
    level: int = 0
    path: str = ""

@dataclass
class LaidLine:
    tokens: list[Token]
    x: int
    y: int
    font_size: int
    kind: str

@dataclass
class LaidImage:
    path: str
    x: int
    y: int
    width: int
    height: int

@dataclass
class LaidDivider:
    x: int
    y: int
    width: int


def ensure_settings_types(settings: RenderSettings) -> RenderSettings:
    if isinstance(settings.text_color, list):
        settings.text_color = tuple(settings.text_color)
    return settings

def clamp(v: float, lo: float, hi: float) -> int:
    return int(max(lo, min(hi, v)))

def extra_tracking_px(tracking: int) -> float:
    return tracking / 10.0

def load_font(path: str, size: int):
    candidates = []
    if path:
        candidates += [Path(path), Path(__file__).parent / path]
    candidates += [Path(__file__).parent / "Kurland-Regular.otf"]
    for p in candidates:
        try:
            if p.exists():
                return ImageFont.truetype(str(p), size=size)
        except Exception:
            pass
    return ImageFont.load_default()

def font_for(token: Token, settings: RenderSettings, size: int):
    if token.bold and token.italic and settings.font_bold_italic:
        return load_font(settings.font_bold_italic, size)
    if token.bold and settings.font_bold:
        return load_font(settings.font_bold, size)
    if token.italic and settings.font_italic:
        return load_font(settings.font_italic, size)
    return load_font(settings.font_regular, size)

def text_width(draw, text: str, font, tracking_px: float) -> float:
    if not text: return 0
    total = 0.0
    for i, ch in enumerate(text):
        box = draw.textbbox((0, 0), ch, font=font)
        total += box[2] - box[0]
        if i < len(text) - 1:
            total += tracking_px
    return total

def token_width(draw, token: Token, settings: RenderSettings, font_size: int) -> float:
    return text_width(draw, token.text, font_for(token, settings, font_size), extra_tracking_px(settings.tracking))

def draw_tracked_text(draw, xy, token: Token, settings: RenderSettings, font_size: int):
    x, y = xy
    font = font_for(token, settings, font_size)
    tracking_px = extra_tracking_px(settings.tracking)
    for ch in token.text:
        draw.text((x, y), ch, font=font, fill=settings.text_color)
        box = draw.textbbox((0, 0), ch, font=font)
        x += (box[2] - box[0]) + tracking_px

def parse_inline_markdown(s: str) -> list[Token]:
    tokens = []
    i = 0
    current = []
    bold = italic = code = False
    def flush():
        nonlocal current
        if current:
            tokens.append(Token("".join(current), bold=bold, italic=italic, code=code))
            current = []
    while i < len(s):
        if s.startswith("**", i):
            flush(); bold = not bold; i += 2
        elif s[i] == "`":
            flush(); code = not code; i += 1
        elif s[i] in ("*", "_"):
            flush(); italic = not italic; i += 1
        else:
            current.append(s[i]); i += 1
    flush()
    return tokens

def parse_markdown(md: str) -> list[Block]:
    blocks = []
    lines = md.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for raw in lines:
        stripped = raw.rstrip()
        s = stripped.strip()
        if not s:
            blocks.append(Block("spacer"))
            continue
        m = re.match(r"^(#{1,3})\s+(.+)$", s)
        if m:
            blocks.append(Block("heading", parse_inline_markdown(m.group(2)), level=len(m.group(1))))
            continue
        m = re.match(r"^[-*]\s+(.+)$", s)
        if m:
            blocks.append(Block("bullet", parse_inline_markdown(m.group(1))))
            continue
        m = re.match(r"^!\[[^\]]*\]\((.+?)\)$", s)
        if m:
            blocks.append(Block("image", path=m.group(1).strip()))
            continue
        blocks.append(Block("paragraph", parse_inline_markdown(stripped)))
    return blocks

def split_token_by_word(token: Token) -> list[Token]:
    parts = re.findall(r"\S+|\s+", token.text)
    return [Token(p, token.bold, token.italic, token.code) for p in parts]

def wrap_tokens(draw, tokens, settings, font_size, max_width, first_indent=0, rest_indent=0):
    words = []
    for t in tokens:
        words.extend(split_token_by_word(t))
    lines = []
    current = []
    current_w = 0.0
    line_no = 0
    def available_width():
        return max_width - (first_indent if line_no == 0 else rest_indent)
    for word in words:
        if not current and word.text.isspace():
            continue
        w = token_width(draw, word, settings, font_size)
        if current and current_w + w > available_width():
            while current and current[-1].text.isspace():
                current.pop()
            lines.append(current)
            line_no += 1
            current, current_w = [], 0.0
            if word.text.isspace():
                continue
        if not current and w > available_width():
            chunk = ""
            for ch in word.text:
                test = Token(chunk + ch, word.bold, word.italic, word.code)
                if chunk and token_width(draw, test, settings, font_size) > available_width():
                    lines.append([Token(chunk, word.bold, word.italic, word.code)])
                    line_no += 1
                    chunk = ch
                else:
                    chunk += ch
            if chunk:
                current = [Token(chunk, word.bold, word.italic, word.code)]
                current_w = token_width(draw, current[0], settings, font_size)
        else:
            current.append(word)
            current_w += w
    if current:
        while current and current[-1].text.isspace():
            current.pop()
        if current:
            lines.append(current)
    return lines

def resolve_image_path(path_text: str) -> Path:
    p = Path(path_text)
    if p.exists():
        return p
    p2 = Path(__file__).parent / path_text
    return p2

def layout_markdown(md: str, settings: RenderSettings):
    tmp = Image.new("RGB", (settings.width, settings.height), "white")
    draw = ImageDraw.Draw(tmp)
    content_w = settings.width - settings.margin_left - settings.margin_right
    page_h_limit = settings.height - settings.margin_bottom
    pages = [[]]
    y = settings.margin_top
    def new_page():
        nonlocal y
        pages.append([])
        y = settings.margin_top
    blocks = parse_markdown(md)
    for block in blocks:
        if block.kind == "spacer":
            y += max(settings.paragraph_spacing // 2, 8)
            if y > page_h_limit:
                new_page()
            continue
        if block.kind == "image":
            p = resolve_image_path(block.path)
            if p.exists():
                try:
                    with Image.open(p) as im:
                        iw, ih = im.size
                    rw = min(IMAGE_DISPLAY_WIDTH, content_w)
                    rh = max(1, int(round(ih * (rw / max(1, iw)))))
                    divider_h = 22
                    if y + rh + divider_h > page_h_limit:
                        new_page()
                    x = settings.margin_left + max(0, (content_w - rw) // 2)
                    pages[-1].append(LaidImage(str(p), x, y, rw, rh))
                    y += rh + max(10, settings.image_gap // 2)
                    pages[-1].append(LaidDivider(x, y, rw))
                    y += divider_h + settings.image_gap
                except Exception:
                    pass
            continue
        if block.kind == "heading":
            size = max(8, int(settings.font_size * settings.heading_scale))
            line_h = size + settings.line_spacing + 6
            para_gap = settings.paragraph_spacing
            indent_first = indent_rest = 0
        elif block.kind == "bullet":
            size = settings.font_size
            line_h = size + settings.line_spacing
            para_gap = settings.paragraph_spacing // 2
            indent_first = indent_rest = settings.bullet_indent
        else:
            size = settings.font_size
            line_h = size + settings.line_spacing
            para_gap = 0
            indent_first = indent_rest = 0
        lines = wrap_tokens(draw, block.tokens, settings, size, content_w, indent_first, rest_indent)
        if not lines:
            y += line_h
            continue
        for idx, line in enumerate(lines):
            if y + line_h > page_h_limit:
                new_page()
            x = settings.margin_left + (indent_first if idx == 0 else indent_rest)
            pages[-1].append(LaidLine(line, x, y, size, block.kind))
            y += line_h
        y += para_gap
        if y > page_h_limit:
            new_page()
    if pages and not pages[-1]:
        pages.pop()
    return pages or [[]]

def irregular_edge_points(rng, start, end, steps, amp):
    sx, sy = start; ex, ey = end
    dx, dy = ex - sx, ey - sy
    length = math.hypot(dx, dy)
    nx, ny = -dy / length, dx / length
    phase1, phase2 = rng.random() * math.tau, rng.random() * math.tau
    freq1, freq2 = rng.uniform(1.0, 2.4), rng.uniform(4.0, 8.0)
    pts = []
    for i in range(steps + 1):
        t = i / steps
        x, y = sx + dx * t, sy + dy * t
        wobble = math.sin(t * math.tau * freq1 + phase1) * amp + math.sin(t * math.tau * freq2 + phase2) * amp * 0.28 + rng.uniform(-amp * 0.10, amp * 0.10)
        pts.append((x + nx * wobble, y + ny * wobble))
    return pts


def draw_wobbly_border(draw, rng, w, h):
    margin = rng.uniform(30, 40)
    amp = rng.uniform(0.9, 2.6)
    left, top = margin + rng.uniform(-3, 3), margin + rng.uniform(-3, 3)
    right, bottom = w - margin + rng.uniform(-3, 3), h - margin + rng.uniform(-3, 3)
    pts = []
    pts += irregular_edge_points(rng, (left, top), (right, top), 70, amp)[:-1]
    pts += irregular_edge_points(rng, (right, top), (right, bottom), 125, amp)[:-1]
    pts += irregular_edge_points(rng, (right, bottom), (left, bottom), 70, amp)[:-1]
    pts += irregular_edge_points(rng, (left, bottom), (left, top), 125, amp)[:-1]
    pts.append(pts[0])
    draw.line(pts, fill=(17, 17, 17), width=rng.choice([3, 3, 4]), joint="curve")

def density_at(x, y, blobs):
    v = 0.0
    for cx, cy, radius, weight in blobs:
        d2 = ((x - cx) ** 2 + (y - cy) ** 2) / (radius * radius)
        v += weight * math.exp(-d2 * 1.72)
    return max(0.0, min(1.0, (v - 0.34) / 0.78))

def cloud_center(rng, anchor, w, h):
    zones = {
        "tl": (55, 250, 45, 250), "tr": (w - 260, w - 65, 55, 300),
        "ml": (45, 250, h * 0.32, h * 0.62), "mr": (w - 270, w - 55, h * 0.28, h * 0.62),
        "bl": (55, 275, h - 330, h - 75), "br": (w - 360, w - 60, h - 330, h - 70),
        "tm": (w * 0.32, w * 0.68, 60, 250), "bm": (w * 0.32, w * 0.70, h - 300, h - 70),
    }
    x0, x1, y0, y1 = zones[anchor]
    return rng.uniform(x0, x1), rng.uniform(y0, y1)

def draw_ordered_bayer_cloud(draw, rng, center, color, size, grid):
    cx, cy = center
    blobs = []
    for _ in range(rng.randint(6, 11)):
        angle = rng.random() * math.tau
        dist = rng.uniform(0, size * 0.72)
        bx = cx + math.cos(angle) * dist * rng.uniform(0.6, 1.55)
        by = cy + math.sin(angle) * dist * rng.uniform(0.45, 1.10)
        r = rng.uniform(size * 0.22, size * 0.52)
        blobs.append((bx, by, r, rng.uniform(0.75, 1.25)))
    for _ in range(rng.randint(1, 3)):
        angle = rng.random() * math.tau
        dist = rng.uniform(size * 0.10, size * 0.62)
        bx = cx + math.cos(angle) * dist
        by = cy + math.sin(angle) * dist
        r = rng.uniform(size * 0.18, size * 0.38)
        blobs.append((bx, by, r, -rng.uniform(0.75, 1.15)))
    pad = size * 1.65
    x0, x1 = max(20, int(cx - pad)), min(WIDTH - 20, int(cx + pad))
    y0, y1 = max(20, int(cy - pad)), min(HEIGHT - 20, int(cy + pad))
    ox, oy = rng.randint(0, 7), rng.randint(0, 7)
    mark = max(3, int(grid * rng.uniform(0.34, 0.43)))
    stroke = rng.choice([1, 1, 2])
    for gy, y in enumerate(range(y0, y1, grid)):
        for gx, x in enumerate(range(x0, x1, grid)):
            d = density_at(x, y, blobs)
            if d <= 0:
                continue
            threshold = (BAYER_8[(gy + oy) % 8][(gx + ox) % 8] + 0.5) / 64.0
            if threshold < d * 0.88:
                jx, jy = rng.uniform(-0.55, 0.55), rng.uniform(-0.55, 0.55)
                draw.line((x - mark + jx, y - mark + jy, x + mark + jx, y + mark + jy), fill=color, width=stroke)
                draw.line((x - mark + jx, y + mark + jy, x + mark + jx, y - mark + jy), fill=color, width=stroke)

def draw_scratch_marks(draw, rng):
    for _ in range(rng.randint(3, 6)):
        if rng.random() < 0.55:
            x = rng.choice([rng.uniform(80, 260), rng.uniform(WIDTH - 270, WIDTH - 120)])
            y = rng.uniform(170, HEIGHT - 180)
        else:
            x = rng.uniform(160, WIDTH - 160)
            y = rng.choice([rng.uniform(110, 270), rng.uniform(HEIGHT - 270, HEIGHT - 120)])
        n = rng.randint(2, 4)
        angle = rng.uniform(-0.85, -0.35)
        for i in range(n):
            length = rng.uniform(12, 28)
            dx, dy = math.cos(angle) * length, math.sin(angle) * length
            px = x + i * rng.uniform(7, 13) + rng.uniform(-2, 2)
            py = y + i * rng.uniform(7, 13) + rng.uniform(-2, 2)
            draw.line((px, py, px + dx, py + dy), fill=(28, 28, 28), width=rng.choice([1, 2]))

def draw_wobbly_separator(draw: ImageDraw.ImageDraw, seed: int, x: int, y: int, width: int) -> None:
    rng = random.Random(seed)
    pts = []
    amp = rng.uniform(1.5, 4.2)
    phase1 = rng.random() * math.tau
    phase2 = rng.random() * math.tau
    f1 = rng.uniform(1.0, 2.0)
    f2 = rng.uniform(5.0, 8.0)
    steps = 90
    for i in range(steps + 1):
        t = i / steps
        px = x + width * t
        py = y + math.sin(t * math.tau * f1 + phase1) * amp
        py += math.sin(t * math.tau * f2 + phase2) * amp * 0.35
        py += rng.uniform(-0.8, 0.8)
        pts.append((px, py))
    draw.line(pts, fill=(22, 22, 22), width=rng.choice([2, 2, 3]))
    for _ in range(rng.randint(7, 13)):
        px = rng.uniform(x + 10, x + width - 10)
        py = y + rng.uniform(-7, 7)
        ln = rng.uniform(7, 18)
        a = rng.uniform(-0.6, 0.6)
        draw.line((px, py, px + math.cos(a) * ln, py + math.sin(a) * ln), fill=(22, 22, 22), width=1)



def generate_background(seed: int, settings: RenderSettings) -> Image.Image:
    rng = random.Random(seed)
    paper = rng.choice(CARD_PAPER_VARIANTS)
    img = Image.new("RGB", (settings.width, settings.height), paper)
    draw = ImageDraw.Draw(img)
    pix = img.load()
    for _ in range(settings.width * settings.height // 120):
        x = rng.randrange(settings.width); y = rng.randrange(settings.height)
        delta = rng.choice([-3, -2, 2, 3]); r, g2, b = pix[x, y]
        pix[x, y] = (clamp(r + delta, 0, 255), clamp(g2 + delta, 0, 255), clamp(b + delta, 0, 255))
    draw_scratch_marks(draw, rng)
    draw_wobbly_border(draw, rng, settings.width, settings.height)
    return img

def _rects_overlap(a, b) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

def collect_exclusion_rects(items, settings: RenderSettings):
    rects = []
    tmp = Image.new("RGB", (settings.width, settings.height), "white")
    draw = ImageDraw.Draw(tmp)
    for item in items:
        if isinstance(item, LaidLine):
            x = item.x
            y0 = item.y - 4
            y1 = item.y + item.font_size + settings.line_spacing // 2 + 4
            for token in item.tokens:
                w = token_width(draw, token, settings, item.font_size)
                if token.text.strip():
                    rects.append((int(x - 4), int(y0), int(x + w + 4), int(y1)))
                x += w
        elif isinstance(item, LaidImage):
            rects.append((item.x - 4, item.y - 4, item.x + item.width + 4, item.y + item.height + 4))
        elif isinstance(item, LaidDivider):
            rects.append((item.x - 2, item.y - 8, item.x + item.width + 2, item.y + 8))
    return rects

def draw_clouds_overlay(draw, seed: int, settings: RenderSettings, exclusion_rects):
    rng = random.Random(seed ^ 0x55AA11)
    colors = PALETTES.get(settings.palette, PALETTES["pastel"])
    anchors = ["tl", "tr", "ml", "mr", "bl", "br", "tm", "bm"]
    rng.shuffle(anchors)
    cloud_count = rng.randint(3, 5)
    one_color = rng.random() < 0.48
    dominant = rng.choice(colors)

    for anchor in anchors[:cloud_count]:
        color = dominant if one_color else rng.choice(colors)
        size = rng.uniform(70, 175)
        if anchor in ("tl", "tr", "bl", "br"):
            size *= rng.uniform(1.0, 1.45)
        center = cloud_center(rng, anchor, settings.width, settings.height)
        pad = size * 1.65
        rect = (int(center[0] - pad), int(center[1] - pad), int(center[0] + pad), int(center[1] + pad))
        if any(_rects_overlap(rect, ex) for ex in exclusion_rects):
            continue
        draw_ordered_bayer_cloud(draw, rng, center, color, size, rng.choice([8, 9, 10, 11]))


def render_pages(markdown_text: str, settings: RenderSettings) -> list[Image.Image]:
    settings = ensure_settings_types(settings)
    pages_layout = layout_markdown(markdown_text, settings)
    rendered = []
    image_cache = {}
    for page_i, items in enumerate(pages_layout):
        img = generate_background(settings.seed + page_i * 9973, settings).convert("RGBA")
        # First pass: images
        for item in items:
            if isinstance(item, LaidImage):
                p = resolve_image_path(item.path)
                if p.exists():
                    if str(p) not in image_cache:
                        with Image.open(p) as im:
                            image_cache[str(p)] = im.convert("RGBA").copy()
                    source = image_cache[str(p)]
                    thumb = source.resize((item.width, item.height), Image.Resampling.NEAREST)
                    img.alpha_composite(thumb, (item.x, item.y))
        draw = ImageDraw.Draw(img)
        # Divider pass
        for item in items:
            if isinstance(item, LaidDivider):
                draw_wobbly_separator(draw, settings.seed + page_i * 9973 + item.y, item.x, item.y, item.width)
        # Bullets
        for item in items:
            if isinstance(item, LaidLine) and item.kind == "bullet":
                bullet_x = settings.margin_left + settings.bullet_indent - settings.bullet_gap - 14
                bullet_y = item.y + item.font_size * 0.48
                draw.ellipse((bullet_x, bullet_y, bullet_x + 5, bullet_y + 5), fill=settings.text_color)
        # Text pass
        for item in items:
            if isinstance(item, LaidLine):
                x = item.x
                for token in item.tokens:
                    draw_tracked_text(draw, (int(x), item.y), token, settings, item.font_size)
                    x += token_width(draw, token, settings, item.font_size)
        # Clouds last, but not over text/images/dividers
        exclusion_rects = collect_exclusion_rects(items, settings)
        draw_clouds_overlay(draw, settings.seed + page_i * 9973, settings, exclusion_rects)
        rendered.append(img.convert("RGBA"))
    return rendered

class CardGeneratorGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Генератор карточек")
        self.geometry("1360x900")
        self.minsize(1160, 780)
        self.preview_image_tk = None
        self.rendered_pages = []
        self.current_page = tk.IntVar(value=0)
        self.vars = {
            "seed": tk.IntVar(value=1207), "palette": tk.StringVar(value="pastel"),
            "font_regular": tk.StringVar(value="Kurland-Regular.otf"), "font_bold": tk.StringVar(value=""),
            "font_italic": tk.StringVar(value=""), "font_bold_italic": tk.StringVar(value=""),
            "font_size": tk.IntVar(value=25), "heading_scale": tk.DoubleVar(value=1.25),
            "tracking": tk.IntVar(value=50), "line_spacing": tk.IntVar(value=18),
            "paragraph_spacing": tk.IntVar(value=28), "margin_left": tk.IntVar(value=72),
            "margin_right": tk.IntVar(value=72), "margin_top": tk.IntVar(value=120),
            "margin_bottom": tk.IntVar(value=110),
        }
        self._build_ui()
        self._schedule_preview()

    def _build_ui(self):
        root = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        root.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(root, padding=10)
        right = ttk.Frame(root, padding=10)
        root.add(left, weight=0); root.add(right, weight=1)

        toolbar = ttk.Frame(left)
        toolbar.pack(fill=tk.X)
        ttk.Button(toolbar, text="Вставить из буфера", command=self.paste_text).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Добавить изображение…", command=self.add_images).pack(side=tk.LEFT, padx=4)
        ttk.Button(toolbar, text="Сохранить настройки…", command=self.save_settings).pack(side=tk.LEFT, padx=4)
        ttk.Button(toolbar, text="Загрузить настройки…", command=self.load_settings).pack(side=tk.LEFT)

        ttk.Label(left, text="Markdown-текст").pack(anchor="w", pady=(8,0))
        self.text = tk.Text(left, width=58, height=24, wrap="word", undo=True, autoseparators=True, maxundo=-1)
        self.text.pack(fill=tk.BOTH, expand=True, pady=(4, 10))
        self.text.insert("1.0", "# Заголовок\nОбычная строка после одного Enter.\n\n- Список\n- **Жирный** и *курсив*\n")
        self._bind_text_widget(self.text)
        self._make_context_menu()

        settings = ttk.Notebook(left)
        settings.pack(fill=tk.X)

        tab_type = ttk.Frame(settings, padding=8)
        tab_layout = ttk.Frame(settings, padding=8)
        tab_card = ttk.Frame(settings, padding=8)
        settings.add(tab_type, text="Шрифт")
        settings.add(tab_layout, text="Отступы")
        settings.add(tab_card, text="Карточка")

        self._font_row(tab_type, "Regular", "font_regular", 0)
        self._font_row(tab_type, "Bold", "font_bold", 1)
        self._font_row(tab_type, "Italic", "font_italic", 2)
        self._font_row(tab_type, "Bold Italic", "font_bold_italic", 3)
        self._spin(tab_type, "Размер", "font_size", 8, 96, 4)
        self._spin(tab_type, "Кёрнинг / tracking", "tracking", -50, 200, 5)
        self._spin(tab_type, "Интерлиньяж", "line_spacing", 0, 80, 6)
        self._spin(tab_type, "Отступ после абзаца", "paragraph_spacing", 0, 120, 7)
        self._float_spin(tab_type, "Масштаб заголовков", "heading_scale", 0.8, 2.2, 8)

        self._spin(tab_layout, "Слева", "margin_left", 40, 260, 0)
        self._spin(tab_layout, "Справа", "margin_right", 40, 260, 1)
        self._spin(tab_layout, "Сверху", "margin_top", 60, 360, 2)
        self._spin(tab_layout, "Снизу", "margin_bottom", 60, 320, 3)

        ttk.Label(tab_card, text="Палитра облачков").grid(row=0, column=0, sticky="w", pady=3)
        palette = ttk.Combobox(tab_card, textvariable=self.vars["palette"], values=sorted(PALETTES.keys()), state="readonly", width=16)
        palette.grid(row=0, column=1, sticky="ew", pady=3)
        palette.bind("<<ComboboxSelected>>", lambda e: self._schedule_preview())
        self._spin(tab_card, "Seed", "seed", 0, 999999999, 1)

        buttons = ttk.Frame(left)
        buttons.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(buttons, text="Обновить предпросмотр", command=self.update_preview).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Сохранить PNG…", command=self.save_pngs).pack(side=tk.LEFT, padx=6)

        nav = ttk.Frame(right)
        nav.pack(fill=tk.X)
        ttk.Button(nav, text="←", width=4, command=self.prev_page).pack(side=tk.LEFT)
        ttk.Button(nav, text="→", width=4, command=self.next_page).pack(side=tk.LEFT, padx=4)
        self.page_label = ttk.Label(nav, text="Страница 1 / 1")
        self.page_label.pack(side=tk.LEFT, padx=8)

        self.canvas = tk.Canvas(right, bg="#eeeeee", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.canvas.bind("<Configure>", lambda e: self._show_current_page())

        for v in self.vars.values():
            try: v.trace_add("write", lambda *_: self._schedule_preview())
            except Exception: pass

    def _bind_text_widget(self, widget):
        widget.bind("<<Modified>>", self._on_text_changed)
        widget.bind("<Control-v>", self._on_paste_shortcut)
        widget.bind("<Control-V>", self._on_paste_shortcut)
        widget.bind("<Shift-Insert>", self._on_paste_shortcut)
        widget.bind("<Button-3>", self._show_context_menu)
        widget.bind("<Command-v>", self._on_paste_shortcut)

    def _make_context_menu(self):
        self.context_menu = tk.Menu(self, tearoff=0)
        self.context_menu.add_command(label="Вставить", command=self.paste_text)
        self.context_menu.add_command(label="Добавить изображение…", command=self.add_images)

    def _show_context_menu(self, event):
        try:
            self.context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.context_menu.grab_release()

    def _on_paste_shortcut(self, event=None):
        self.paste_text()
        return "break"

    def paste_text(self):
        try:
            text = self.clipboard_get()
            self.text.insert("insert", text)
            self._schedule_preview()
        except Exception:
            pass

    def _font_row(self, parent, label, var_key, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        entry = ttk.Entry(parent, textvariable=self.vars[var_key], width=34)
        entry.grid(row=row, column=1, sticky="ew", pady=3)
        ttk.Button(parent, text="Выбрать…", command=lambda: self.choose_font(var_key)).grid(row=row, column=2, padx=(4, 0), pady=3)
        parent.columnconfigure(1, weight=1)

    def _spin(self, parent, label, key, frm, to, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        sp = ttk.Spinbox(parent, from_=frm, to=to, textvariable=self.vars[key], width=10, command=self._schedule_preview)
        sp.grid(row=row, column=1, sticky="w", pady=3)
        parent.columnconfigure(1, weight=1)
        sp.bind("<KeyRelease>", lambda e: self._schedule_preview())

    def _float_spin(self, parent, label, key, frm, to, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        sp = ttk.Spinbox(parent, from_=frm, to=to, increment=0.05, textvariable=self.vars[key], width=10, command=self._schedule_preview)
        sp.grid(row=row, column=1, sticky="w", pady=3)
        parent.columnconfigure(1, weight=1)
        sp.bind("<KeyRelease>", lambda e: self._schedule_preview())

    def choose_font(self, key):
        filename = filedialog.askopenfilename(title="Выберите файл шрифта", filetypes=[("Fonts", "*.otf *.ttf *.ttc"), ("All files", "*.*")])
        if filename:
            self.vars[key].set(filename)

    def add_images(self):
        files = filedialog.askopenfilenames(title="Выберите изображения", filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.gif"), ("All files", "*.*")])
        if not files:
            return
        inserted = []
        for file in files:
            try:
                src = Path(file)
                with Image.open(src) as im:
                    result = process_image(
                        im,
                        n_colors=8,
                        resize_650=True,
                        pixel_scale=1,
                        use_rare_replacement=True,
                        rare_replace_count=4,
                        edge_mode="Чуть неровный край",
                    )
                out = ASSETS_DIR / f"{src.stem}_{int(time.time()*1000)}.png"
                result.image.convert("RGBA").save(out, optimize=True)
                inserted.append(f"![]({out.as_posix()})")
            except Exception as exc:
                messagebox.showerror("Ошибка обработки изображения", f"{file}\n{exc}")
                return
        prefix = "\n" if self.text.index("insert linestart") != "1.0" else ""
        self.text.insert("insert", prefix + "\n\n".join(inserted) + "\n")
        self._schedule_preview()

    def settings(self) -> RenderSettings:
        return ensure_settings_types(RenderSettings(seed=int(self.vars["seed"].get()), palette=self.vars["palette"].get(),
            font_regular=self.vars["font_regular"].get(), font_bold=self.vars["font_bold"].get(),
            font_italic=self.vars["font_italic"].get(), font_bold_italic=self.vars["font_bold_italic"].get(),
            font_size=int(self.vars["font_size"].get()), heading_scale=float(self.vars["heading_scale"].get()),
            tracking=int(self.vars["tracking"].get()), line_spacing=int(self.vars["line_spacing"].get()),
            paragraph_spacing=int(self.vars["paragraph_spacing"].get()), margin_left=int(self.vars["margin_left"].get()),
            margin_right=int(self.vars["margin_right"].get()), margin_top=int(self.vars["margin_top"].get()),
            margin_bottom=int(self.vars["margin_bottom"].get())))

    def apply_settings(self, settings: RenderSettings):
        data = asdict(settings)
        for key, var in self.vars.items():
            if key in data:
                var.set(data[key])
        self._schedule_preview()

    def save_settings(self):
        path = filedialog.asksaveasfilename(title="Сохранить настройки", defaultextension=".json", filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if not path: return
        payload = asdict(self.settings())
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        messagebox.showinfo("Готово", "Настройки сохранены.")

    def load_settings(self):
        path = filedialog.askopenfilename(title="Загрузить настройки", filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if not path: return
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        s = self.settings()
        for k, v in payload.items():
            if hasattr(s, k):
                setattr(s, k, v)
        self.apply_settings(s)

    def _on_text_changed(self, event=None):
        self.text.edit_modified(False)
        self._schedule_preview()

    def _schedule_preview(self):
        if hasattr(self, "_preview_after"):
            try: self.after_cancel(self._preview_after)
            except Exception: pass
        self._preview_after = self.after(400, self.update_preview)

    def update_preview(self):
        try:
            md = self.text.get("1.0", "end-1c")
            self.rendered_pages = render_pages(md, self.settings())
            self.current_page.set(min(self.current_page.get(), max(0, len(self.rendered_pages) - 1)))
            self._show_current_page()
        except Exception as exc:
            messagebox.showerror("Ошибка рендера", str(exc))

    def _show_current_page(self):
        if not self.rendered_pages: return
        idx = self.current_page.get()
        img = self.rendered_pages[idx].convert("RGBA")
        cw, ch = max(100, self.canvas.winfo_width()), max(100, self.canvas.winfo_height())
        scale = min(cw / img.width, ch / img.height) * 0.96
        preview = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)
        self.preview_image_tk = ImageTk.PhotoImage(preview)
        self.canvas.delete("all")
        x, y = (cw - preview.width) // 2, (ch - preview.height) // 2
        self.canvas.create_image(x, y, anchor="nw", image=self.preview_image_tk)
        self.page_label.config(text=f"Страница {idx + 1} / {len(self.rendered_pages)}")

    def prev_page(self):
        if self.rendered_pages:
            self.current_page.set(max(0, self.current_page.get() - 1))
            self._show_current_page()

    def next_page(self):
        if self.rendered_pages:
            self.current_page.set(min(len(self.rendered_pages) - 1, self.current_page.get() + 1))
            self._show_current_page()

    def save_pngs(self):
        if not self.rendered_pages:
            self.update_preview()
        out_dir = filedialog.askdirectory(title="Куда сохранить PNG")
        if not out_dir: return
        out = Path(out_dir)
        for i, img in enumerate(self.rendered_pages, start=1):
            img.save(out / f"card_{i:03d}.png", optimize=True)
        messagebox.showinfo("Готово", f"Сохранено карточек: {len(self.rendered_pages)}")

if __name__ == "__main__":
    app = CardGeneratorGUI()
    app.mainloop()
