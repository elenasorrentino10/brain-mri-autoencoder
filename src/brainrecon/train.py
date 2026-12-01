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


def save_figure(true: np.ndarray, pred: np.ndarray, path: Path, n: int = 8) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n, len(true))
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.6))
    axes = np.atleast_2d(axes).reshape(2, n)
    for i in range(n):
        for row, img in enumerate((true[i], pred[i])):
            axes[row, i].imshow(np.clip(img, 0, 1))
            axes[row, i].axis("off")
    axes[0, 0].set_title("seen", loc="left", fontsize=9)
    axes[1, 0].set_title("reconstructed", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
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
    save_figure(images[te][order], pred[order], out / "before_after.png")
    return result
