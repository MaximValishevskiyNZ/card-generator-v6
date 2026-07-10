#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json
from pathlib import Path
from card_generator_gui import RenderSettings, render_pages, ensure_settings_types

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", default="")
    p.add_argument("--text-file", type=Path)
    p.add_argument("--settings-file", type=Path)
    p.add_argument("--out", type=Path, default=Path("cards"))
    args = p.parse_args()

    text = args.text
    if args.text_file:
        text = args.text_file.read_text(encoding="utf-8")

    settings = RenderSettings()
    if args.settings_file:
        payload = json.loads(args.settings_file.read_text(encoding="utf-8"))
        for k, v in payload.items():
            if hasattr(settings, k):
                setattr(settings, k, v)
    settings = ensure_settings_types(settings)

    args.out.mkdir(parents=True, exist_ok=True)
    pages = render_pages(text, settings)
    for i, img in enumerate(pages, start=1):
        path = args.out / f"card_{i:03d}.png"
        img.save(path, optimize=True)
        print(path)

if __name__ == "__main__":
    main()
