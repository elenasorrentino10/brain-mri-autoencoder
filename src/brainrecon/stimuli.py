"""Stimulus images for the fMRI runs.

Two sources are supported:

* ``render_shape``: re-draws the 40 geometric-shape stimuli of OpenNeuro
  ds001506 ("Deep Image Reconstruction", Shen et al. 2019) from the textual
  description in the dataset README (5 shapes x 8 colours). These renders are
  an approximation of the original stimuli, not the original files.
* ``ImageFolder``: loads user-provided images (e.g. the ImageNet stimuli of
  ds001246, which cannot be redistributed) by stimulus name.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COLORS = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "magenta": (255, 0, 255),
    "cyan": (0, 255, 255),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
}
# Order of the colour groups for stimulus IDs 1-40 (README of ds001506).
COLOR_ORDER = ["red", "green", "blue", "yellow", "magenta", "cyan", "white", "black"]
SHAPES = ["square", "smallring", "largering", "+", "X"]
BACKGROUND = (128, 128, 128)


def shape_from_id(stimulus_id: int) -> tuple[str, str]:
    """Return (colour, shape) for a ds001506 geometric stimulus ID (1-40)."""
    if not 1 <= stimulus_id <= 40:
        raise ValueError(f"stimulus_id must be in 1..40, got {stimulus_id}")
    idx = stimulus_id - 1
    return COLOR_ORDER[idx // 5], SHAPES[idx % 5]


def shape_id_from_name(name: str) -> int:
    """'colorExpStim19_yellow_+' -> 19; plain IDs like '19' work too."""
    m = re.match(r"colorExpStim(\d+)", name)
    return int(m.group(1)) if m else int(float(name))


def render_shape(stimulus_id: int, size: int = 64) -> np.ndarray:
    """Render one geometric stimulus as a float32 RGB array in [0, 1]."""
    colour, shape = shape_from_id(stimulus_id)
    scale = 4  # draw large, then downsample for smooth edges
    s = size * scale
    img = Image.new("RGB", (s, s), BACKGROUND)
    d = ImageDraw.Draw(img)
    c = COLORS[colour]
    mid = s / 2
    if shape == "square":
        r = s * 0.25
        d.rectangle([mid - r, mid - r, mid + r, mid + r], fill=c)
    elif shape in ("smallring", "largering"):
        r = s * (0.18 if shape == "smallring" else 0.38)
        w = max(1, int(s * 0.06))
        d.rectangle([mid - r, mid - r, mid + r, mid + r], outline=c, width=w)
    elif shape == "+":
        r, w = s * 0.35, s * 0.07
        d.rectangle([mid - r, mid - w, mid + r, mid + w], fill=c)
        d.rectangle([mid - w, mid - r, mid + w, mid + r], fill=c)
    elif shape == "X":
        r, w = s * 0.32, int(s * 0.13)
        d.line([mid - r, mid - r, mid + r, mid + r], fill=c, width=w)
        d.line([mid - r, mid + r, mid + r, mid - r], fill=c, width=w)
    img = img.resize((size, size), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


class ImageFolder:
    """Look up stimulus images in a folder by file-name prefix.

    ds001246 names its stimuli like ``n01518878_5958``; the matching image file
    is expected to start with that name (e.g. ``n01518878_5958.JPEG``).
    """

    def __init__(self, root: str | Path, size: int = 64):
        self.size = size
        self._files = {}
        for p in sorted(Path(root).rglob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                self._files.setdefault(p.stem, p)

    def __call__(self, name: str) -> np.ndarray:
        path = self._files.get(name)
        if path is None:
            matches = [p for stem, p in self._files.items() if stem.startswith(name)]
            if not matches:
                raise KeyError(f"no image found for stimulus {name!r}")
            path = matches[0]
        img = Image.open(path).convert("RGB").resize((self.size, self.size), Image.LANCZOS)
        return np.asarray(img, dtype=np.float32) / 255.0
