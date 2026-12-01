"""Command line: ``brainrecon <command>``.

  synthetic      write a toy dataset (no download needed)
  download       fetch fMRI runs from OpenNeuro (public, CC0)
  build-dataset  turn BIDS runs into a training .npz
  train          train and evaluate, write model + metrics + figure
  serve          start the SageMaker-style HTTP server

Inside the Docker image, ``train`` and ``serve`` with no options use the
SageMaker paths under /opt/ml, so the same image runs locally and on SageMaker.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

SM = Path("/opt/ml")


def _sagemaker_hyperparameters() -> dict:
    path = SM / "input" / "config" / "hyperparameters.json"
    if not path.exists():
        return {}
    return {k.replace("-", "_"): v for k, v in json.loads(path.read_text()).items()}


def cmd_synthetic(a) -> None:
    from .data import synthetic_dataset

    vols, imgs, ids = synthetic_dataset(a.n, a.size, a.slices, a.noise, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, volumes=vols, images=imgs, labels=ids.astype(str),
                        groups=np.arange(len(ids)))
    print(f"wrote {a.out}: volumes {vols.shape}, images {imgs.shape}")


def cmd_download(a) -> None:
    from .openneuro import download

    files = download(a.dataset, a.subject, a.session_prefix, a.out, a.max_runs, a.events_only)
    print(f"{len(files)} files in {a.out}")


def cmd_build(a) -> None:
    from .data import find_runs, pairs_from_run
    from .stimuli import ImageFolder, render_shape, shape_id_from_name

    if a.stimuli == "shapes":
        def stimulus(name: str):
            return render_shape(shape_id_from_name(name), a.image_size)
    else:
        stimulus = ImageFolder(a.stimuli, a.image_size)

    runs = find_runs(a.bids_root, a.subject, a.session_glob)
    if not runs:
        sys.exit(f"no runs found under {a.bids_root}/sub-{a.subject}/{a.session_glob}")
    vols, imgs, labels, groups = [], [], [], []
    for r, (bold, events) in enumerate(runs):
        v, i, names = pairs_from_run(bold, events, stimulus, a.hrf_delay, a.block_average)
        # consecutive samples of the same image (incl. the repetition block) share a group
        block = np.cumsum([0] + [names[k] != names[k - 1] for k in range(1, len(names))])
        vols.append(v)
        imgs.append(i)
        labels += names
        groups.append(r * 10_000 + block)
        print(f"{bold.name}: {len(v)} samples")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, volumes=np.concatenate(vols), images=np.concatenate(imgs),
                        labels=np.array(labels), groups=np.concatenate(groups))
    print(f"wrote {a.out}")


def cmd_train(a) -> None:
    from .train import load_dataset, train

    hp = _sagemaker_hyperparameters() if a.sagemaker else {}
    data = a.data or (str(SM / "input" / "data" / "train" / "dataset.npz") if a.sagemaker else None)
    out = a.out or (str(SM / "model") if a.sagemaker else "runs/latest")
    if a.synthetic:
        from .data import synthetic_dataset

        vols, imgs, ids = synthetic_dataset(seed=a.seed)
        dataset = {"volumes": vols, "images": imgs, "labels": ids.astype(str),
                   "groups": np.arange(len(ids))}
    elif data:
        dataset = load_dataset(data)
    else:
        sys.exit("give --data PATH or --synthetic")
    result = train(
        dataset, out,
        epochs=int(hp.get("epochs", a.epochs)),
        batch_size=int(hp.get("batch_size", a.batch_size)),
        base_filters=int(hp.get("base_filters", a.base_filters)),
        learning_rate=float(hp.get("learning_rate", a.learning_rate)),
        test_fraction=a.test_fraction, seed=a.seed, patience=a.patience,
    )
    print(json.dumps(result, indent=2))


def cmd_serve(a) -> None:
    from .serve import create_app

    model = a.model or str(Path(os.environ.get("SM_MODEL_DIR", SM / "model")) / "model.keras")
    create_app(model).run(host=a.host, port=a.port)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="brainrecon", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synthetic", help="write a toy dataset")
    s.add_argument("--out", default="data/processed/synthetic.npz")
    s.add_argument("--n", type=int, default=400)
    s.add_argument("--size", type=int, default=32)
    s.add_argument("--slices", type=int, default=16)
    s.add_argument("--noise", type=float, default=0.5)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_synthetic)

    s = sub.add_parser("download", help="fetch runs from OpenNeuro")
    s.add_argument("--dataset", default="ds001506")
    s.add_argument("--subject", default="01")
    s.add_argument("--session-prefix", default="ses-perceptionArtificialImage")
    s.add_argument("--out", default="data/raw")
    s.add_argument("--max-runs", type=int, default=None)
    s.add_argument("--events-only", action="store_true", help="skip the large NIfTI files")
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("build-dataset", help="BIDS runs -> training .npz")
    s.add_argument("--bids-root", default="data/raw/ds001506")
    s.add_argument("--subject", default="01")
    s.add_argument("--session-glob", default="ses-perceptionArtificialImage*")
    s.add_argument("--stimuli", default="shapes",
                   help="'shapes' to render the ds001506 geometric stimuli, or a folder of images")
    s.add_argument("--image-size", type=int, default=64)
    s.add_argument("--hrf-delay", type=float, default=4.0, help="seconds")
    s.add_argument("--block-average", action="store_true")
    s.add_argument("--out", default="data/processed/dataset.npz")
    s.set_defaults(func=cmd_build)

    s = sub.add_parser("train", help="train and evaluate")
    s.add_argument("--data")
    s.add_argument("--synthetic", action="store_true", help="use a fresh toy dataset")
    s.add_argument("--sagemaker", action="store_true", help="use /opt/ml paths and hyperparameters")
    s.add_argument("--out")
    s.add_argument("--epochs", type=int, default=50)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--base-filters", type=int, default=64)
    s.add_argument("--learning-rate", type=float, default=1e-3)
    s.add_argument("--test-fraction", type=float, default=0.2)
    s.add_argument("--patience", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("serve", help="start the inference server")
    s.add_argument("--model")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(func=cmd_serve)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
