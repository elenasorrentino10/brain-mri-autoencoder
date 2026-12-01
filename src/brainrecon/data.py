"""Turn BIDS fMRI runs into (volume, image) training pairs.

Each fMRI run is a 4D NIfTI file (x, y, z, time) plus an ``events.tsv`` that
says which stimulus was on screen and when. For every volume we look back by
``hrf_delay`` seconds (the blood-oxygen response peaks a few seconds after the
stimulus) and pair the volume with the image that was shown at that time.
Volumes recorded during rest blocks are dropped.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

STIMULUS_EVENT_TYPES = {"1", "2"}  # 1 = presentation, 2 = repetition (same image)


@dataclass
class Event:
    onset: float
    duration: float
    event_type: str
    stimulus: str


def read_events(path: str | Path) -> list[Event]:
    """Read a BIDS events.tsv, keeping only blocks with a visual stimulus."""
    events = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            etype = str(row.get("event_type", "")).strip()
            if etype not in STIMULUS_EVENT_TYPES:
                continue
            name = (row.get("stimulus_name") or "n/a").strip()
            sid = (row.get("stimulus_id") or "n/a").strip()
            events.append(
                Event(float(row["onset"]), float(row["duration"]), etype,
                      name if name != "n/a" else sid)
            )
    return events


def label_volumes(n_volumes: int, tr: float, events: list[Event],
                  hrf_delay: float = 4.0) -> list[int | None]:
    """For each volume return the index of the matching event, or None (rest)."""
    labels: list[int | None] = []
    for i in range(n_volumes):
        t = i * tr + tr / 2 - hrf_delay  # centre of the volume, shifted back
        hit = None
        for k, ev in enumerate(events):
            if ev.onset <= t < ev.onset + ev.duration:
                hit = k
                break
        labels.append(hit)
    return labels


def zscore_over_time(bold: np.ndarray) -> np.ndarray:
    """Per-voxel z-score along the last (time) axis; flat voxels become 0."""
    bold = bold.astype(np.float32)
    mean = bold.mean(axis=-1, keepdims=True)
    std = bold.std(axis=-1, keepdims=True)
    out = np.zeros_like(bold)
    np.divide(bold - mean, std, out=out, where=std > 1e-6)
    return out


def pad_to_multiple(volumes: np.ndarray, multiple: int = 32) -> np.ndarray:
    """Zero-pad the two in-plane axes of (n, x, y, z) to a multiple of ``multiple``."""
    _, x, y, _ = volumes.shape
    px, py = (-x) % multiple, (-y) % multiple
    if px == 0 and py == 0:
        return volumes
    return np.pad(volumes, ((0, 0), (px // 2, px - px // 2), (py // 2, py - py // 2), (0, 0)))


def repetition_time(bold_path: Path, img) -> float:
    """TR from the BIDS sidecar JSON if present, otherwise from the NIfTI header."""
    sidecar = Path(str(bold_path).replace(".nii.gz", ".json").replace(".nii", ".json"))
    if sidecar.exists():
        tr = json.loads(sidecar.read_text()).get("RepetitionTime")
        if tr:
            return float(tr)
    zooms = img.header.get_zooms()
    if len(zooms) < 4 or zooms[3] <= 0:
        raise ValueError(f"cannot find the repetition time for {bold_path}")
    return float(zooms[3])


def pairs_from_run(bold_path: str | Path, events_path: str | Path,
                   stimulus: Callable[[str], np.ndarray], hrf_delay: float = 4.0,
                   block_average: bool = False) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (volumes, images, stimulus names) for one run.

    volumes: (n, x, y, z) float32, z-scored per voxel within the run.
    images:  (n, h, w, 3) float32 in [0, 1].
    With ``block_average`` the volumes of each stimulus block are averaged into
    a single sample (less noise, fewer samples).
    """
    import nibabel as nib

    bold_path = Path(bold_path)
    img = nib.load(str(bold_path))
    bold = zscore_over_time(np.asarray(img.dataobj, dtype=np.float32))
    events = read_events(events_path)
    labels = label_volumes(bold.shape[-1], repetition_time(bold_path, img), events, hrf_delay)

    groups: dict[int, list[int]] = {}
    for vol, ev in enumerate(labels):
        if ev is not None:
            groups.setdefault(ev, []).append(vol)

    vols, imgs, names = [], [], []
    for ev, idx in sorted(groups.items()):
        picture = stimulus(events[ev].stimulus)
        chunks = [bold[..., idx].mean(axis=-1)] if block_average else [bold[..., i] for i in idx]
        for v in chunks:
            vols.append(v)
            imgs.append(picture)
            names.append(events[ev].stimulus)
    if not vols:
        raise ValueError(f"no stimulus volumes found in {bold_path}")
    return np.stack(vols), np.stack(imgs).astype(np.float32), names


def find_runs(bids_root: str | Path, subject: str, session_glob: str) -> list[tuple[Path, Path]]:
    """List (bold, events) file pairs for one subject and a session pattern."""
    root = Path(bids_root) / f"sub-{subject}"
    runs = []
    for events in sorted(root.glob(f"{session_glob}/func/*_events.tsv")):
        stem = str(events)[: -len("_events.tsv")]
        for ext in ("_bold.nii.gz", "_bold.nii"):
            bold = Path(stem + ext)
            if bold.exists():
                runs.append((bold, events))
                break
    return runs


def synthetic_dataset(n: int = 400, size: int = 32, slices: int = 16, noise: float = 0.5,
                      seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A toy stand-in for fMRI data, for tests and the offline demo.

    Each "volume" slice is a colour mix of the stimulus image, shifted and
    scaled differently per slice, plus Gaussian noise. It has nothing to do with
    real brain responses: it only checks that the code can learn a mapping.
    Returns (volumes, images, stimulus_ids).
    """
    from .stimuli import render_shape

    rng = np.random.default_rng(seed)
    library = np.stack([render_shape(i, size) for i in range(1, 41)])
    mix = rng.normal(size=(slices, 3)).astype(np.float32)
    shifts = rng.integers(-3, 4, size=(slices, 2))
    gains = rng.uniform(0.5, 1.5, size=slices).astype(np.float32)

    ids = rng.integers(1, 41, size=n)
    images = library[ids - 1]
    vols = np.empty((n, size, size, slices), dtype=np.float32)
    for z in range(slices):
        base = images @ mix[z]
        base = np.roll(base, tuple(shifts[z]), axis=(1, 2))
        vols[..., z] = gains[z] * base
    vols += noise * rng.normal(size=vols.shape).astype(np.float32)
    vols = (vols - vols.mean(axis=0)) / (vols.std(axis=0) + 1e-6)
    return vols.astype(np.float32), images.astype(np.float32), ids
