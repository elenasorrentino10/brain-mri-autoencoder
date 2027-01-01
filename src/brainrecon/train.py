"""Training and evaluation.

A dataset is an ``.npz`` file with:
  volumes (n, x, y, z) float32, images (n, h, w, 3) float32 in [0, 1],
  labels (n,) stimulus names, groups (n,) block ids used for the split.
Samples from the same block always end up on the same side of the split, so
neighbouring volumes of one block cannot leak from train into test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import metrics
from .data import pad_to_multiple


def load_dataset(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    n = len(d["volumes"])
    d.setdefault("labels", np.arange(n).astype(str))
    d.setdefault("groups", np.arange(n))
    return d


def split_by_group(groups: np.ndarray, test_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    unique = rng.permutation(np.unique(groups))
    n_test = max(1, int(round(len(unique) * test_fraction)))
    test_groups = set(unique[:n_test].tolist())
    test = np.array([g in test_groups for g in groups])
    return np.where(~test)[0], np.where(test)[0]


def match_image_size(images: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize target images to the (padded) volume size the model outputs."""
    if images.shape[1:3] == (height, width):
        return images
    from PIL import Image

    def resize(img):
        u8 = Image.fromarray((img * 255).round().astype(np.uint8))
        return np.asarray(u8.resize((width, height), Image.LANCZOS), dtype=np.float32) / 255.0

    return np.stack([resize(i) for i in images])


def save_figure(true: np.ndarray, pred: np.ndarray, path: Path, n: int = 8,
                baseline: np.ndarray | None = None, result: dict | None = None) -> None:
    """Images seen, reconstructions and (optionally) the mean-image baseline, one column per stimulus.

    With ``result`` (the metrics dict) the title states the SSIM of model and baseline.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    n = min(n, len(true))
    rows = [("seen", true), ("reconstructed", pred)]
    if baseline is not None:
        rows.append(("mean-image baseline", baseline))
    titled = result is not None
    fig, axes = plt.subplots(len(rows), n, figsize=(1.6 * n + 1.4, 1.6 * len(rows) + (0.9 if titled else 0.2)))
    axes = np.atleast_2d(axes).reshape(len(rows), n)
    for r, (name, imgs) in enumerate(rows):
        for i in range(n):
            axes[r, i].imshow(np.clip(imgs[i], 0, 1))
            axes[r, i].set_xticks([])
            axes[r, i].set_yticks([])
            for side in axes[r, i].spines.values():
                side.set_visible(False)
        axes[r, 0].set_ylabel(name.replace(" ", "\n", 1) if len(name) > 14 else name, rotation=0, ha="right",
                              va="center", fontsize=9.5, color="#1f2328" if r < 2 else "#6e7781")
    if titled:
        m, bl = result["model"], result["mean_image_baseline"]
        fig.suptitle(f"From one held-out toy \"scan\", the network redraws the shape: SSIM {m['ssim']:.2f}, "
                     f"against {bl['ssim']:.2f} for the mean image", x=0.01, ha="left", fontsize=11.5,
                     fontweight="bold", color="#1f2328")
        fig.text(0.01, 0.015, f"Synthetic data only ({result['n_test']} test samples, seed 0), much easier than "
                 "real fMRI. No result on real brains is claimed.", fontsize=8, color="#6e7781")
    fig.subplots_adjust(left=0.1, right=0.99, wspace=0.08, hspace=0.08,
                        top=0.86 if titled else 0.98, bottom=0.08 if titled else 0.02)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def train(dataset: dict[str, np.ndarray], out_dir: str | Path, epochs: int = 50,
          batch_size: int = 32, base_filters: int = 64, learning_rate: float = 1e-3,
          test_fraction: float = 0.2, seed: int = 0, patience: int = 10,
          verbose: int = 2) -> dict:
    import keras

    from .model import build_model

    keras.utils.set_random_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    volumes = pad_to_multiple(dataset["volumes"].astype(np.float32))
    images = match_image_size(dataset["images"].astype(np.float32), *volumes.shape[1:3])
    labels = dataset["labels"].astype(str)
    tr, te = split_by_group(dataset["groups"], test_fraction, seed)

    model = build_model(volumes.shape[1:], base_filters=base_filters)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mse")
    history = model.fit(
        volumes[tr], images[tr], validation_split=0.1, epochs=epochs, batch_size=batch_size,
        shuffle=True, verbose=verbose,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=max(1, patience // 2)),
        ],
    )
    model.save(out / "model.keras")

    pred = model.predict(volumes[te], verbose=0)
    baseline = np.broadcast_to(images[tr].mean(axis=0), images[te].shape)
    result = {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "input_shape": list(volumes.shape[1:]),
        "epochs_run": len(history.history["loss"]),
        "model": metrics.report(images[te], pred, labels[te]),
        "mean_image_baseline": metrics.report(images[te], baseline, labels[te]),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    (out / "history.json").write_text(json.dumps(
        {k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=2))
    order = np.unique(labels[te], return_index=True)[1]  # one example per stimulus
    save_figure(images[te][order], pred[order], out / "before_after.png",
                baseline=baseline[order], result=result)
    return result
