# brain-mri-autoencoder

[![ci](https://github.com/elenasorrentino10/brain-mri-autoencoder/actions/workflows/ci.yml/badge.svg)](https://github.com/elenasorrentino10/brain-mri-autoencoder/actions/workflows/ci.yml)
![version](https://img.shields.io/badge/version-v0.1-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Trains a CNN to redraw the picture a person was looking at from a single fMRI scan, and packages it in one Docker image that trains and serves locally or on Amazon SageMaker.**
The network is an encoder-decoder with residual connections that maps one fMRI volume to a
64×64 RGB image.

> **Status: v0.1.** Complete and tested for this version: data pipeline, model, metrics,
> HTTP server, Docker image and CI. The only results shown below come from a **synthetic**
> dataset; no result on real fMRI data is claimed yet (see [Limits](#limits)).

![From one held-out toy scan the network redraws the shape: SSIM 0.80 against 0.17 for the mean image](docs/synthetic_before_after.png)

*Synthetic demo, drawn by `brainrecon train --synthetic` (seed 0): images shown, reconstructions from held-out toy "scans", and the mean-image baseline that defines "learning nothing". The images come from a re-run on newer library versions; against the [table below](#results-synthetic-data-only), SSIM (0.80) and identification (1.00) are the same, while MSE is 0.0080 instead of 0.0081 and PSNR 21.0 instead of 20.9 dB: the size of the drift between library versions with the same seed.*

## Where it comes from

This is the cleaned-up, rewritten version of a group project from the 2023-24 machine
learning course (UFS14) at ITS Angelo Rizzoli. The team explored the data and designed the
network in a notebook ([Image-Brain-Reconstuction](THIRD_PARTY_NOTICES.md), Stefano Carobene
and teammates, MIT), then deployed it with the course's SageMaker template. For this repo:

- the Docker, SageMaker and server code was **rewritten from scratch** (the course template
  is AGPL-3.0 and is not included), so the whole repo can be MIT;
- the AWS screenshots, data files and debug code of the class version were left out;
- the data pipeline was rebuilt: the class version paired scans and images without the
  haemodynamic delay and scaled fMRI values as if they were pixels (÷255);
- a real evaluation was added (held-out split by block, baseline, four metrics).

## Key terms

| Term | What it means here |
|---|---|
| **fMRI** | Functional MRI: a 3D scan every few seconds that tracks blood oxygen changes, an indirect and slow proxy of brain activity. |
| **Voxel** | A 3D pixel of the scan. One volume here has tens of thousands of them. |
| **NIfTI / events.tsv** | The standard file format for brain scans / the table of what was on screen and when. |
| **Haemodynamic delay** | Blood flow peaks about 4–6 s after neurons fire, so each image must be paired with a *later* volume. |
| **z-score per voxel** | Rescale each voxel to mean 0 and standard deviation 1 within a run, removing scanner offsets. |
| **Encoder-decoder (autoencoder-style) CNN** | A convolutional network that compresses the input into features and then expands them into an output image. |
| **Skip / residual connections** | Shortcuts that add earlier feature maps to later ones, helping gradients flow and details survive. |
| **Batch normalisation (BN)** | A layer that rescales activations during training for more stable learning. |
| **PSNR / SSIM** | Image-quality metrics: PSNR from pixel error, in dB; SSIM compares structure (edges, contrast), 1 = identical. |
| **Identification accuracy** | Whether a reconstruction is closer to its own image than to another test image; 0.5 is chance. |
| **Group (block) split** | Train/test split that keeps all samples of one stimulus block together, to avoid leakage between near-identical scans. |
| **SageMaker container contract** | AWS's convention for a Docker image that can `train` and `serve` with fixed input and model paths. |

## How it works

```
fMRI run (4D NIfTI) + events.tsv
        │  per-voxel z-score within each run
        │  shift by the haemodynamic delay (default 4 s) and pair each volume
        │  with the image on screen at that time; rest volumes are dropped
        ▼
volume (x, y, slices) ──► encoder: 5 × [conv-BN-conv-BN, max-pool]  (64 → 1024 channels)
                          decoder: 5 × [conv-BN-conv-BN, up-sample] + 2 skip connections
                      ──► RGB image (x, y, 3), sigmoid output, MSE loss, Adam
```

The brain slices are treated as image channels, as in the original project. Height and width
are zero-padded to a multiple of 32, so the same code handles the original 64×64×50 volumes
(ds001246) and the 96×96×76 volumes of ds001506.

**Data.** [OpenNeuro ds001506](https://openneuro.org/datasets/ds001506) (Shen et al., 2019,
CC0) contains sessions where subjects watched 40 geometric shapes (5 shapes × 8 colours). The
dataset README describes them exactly, so `src/brainrecon/stimuli.py` re-draws them: the whole
real-data pipeline is reproducible without any licensed image. Natural-image sessions need the
ImageNet stimuli, which you must obtain yourself; pass their folder with `--stimuli PATH`.

**Evaluation.** Samples from the same stimulus block never sit on both sides of the
train/test split. On the test set we report:

| metric | meaning |
| --- | --- |
| MSE, PSNR | pixel error |
| SSIM | structural similarity (global, grey-scale) |
| identification | for each reconstruction, how often it correlates better with its true image than with another test image (0.5 = chance) |

and the same metrics for a **baseline** that always predicts the mean training image.

## Results (synthetic data only)

The toy dataset (`brainrecon synthetic`) builds 400 "scans" of 32×32×16 voxels: each slice is
a random colour mix of the shape image, shifted and scaled, plus Gaussian noise. It is **much
easier than real fMRI** and only shows that the pipeline learns and evaluates correctly.
`brainrecon train --synthetic --epochs 40 --base-filters 16` (CPU, Keras 3 with the JAX
backend, seed 0; 320 train / 80 test samples):

| | MSE ↓ | PSNR ↑ | SSIM ↑ | identification ↑ |
| --- | --- | --- | --- | --- |
| model | 0.0081 | 20.9 dB | 0.80 | 1.00 |
| mean-image baseline | 0.0384 | 14.2 dB | 0.17 | 0.50 |

Raw numbers: [`docs/synthetic_metrics.json`](docs/synthetic_metrics.json).

**How to read these numbers.** One run, one seed (0), 80 test samples. Identification of 1.00 means every one of the 80 reconstructions was closer to its own image than to the others; on data this clean that is expected and says the pipeline works, not that the method is good. The useful comparison is with the mean-image baseline, which defines what "learning nothing" looks like on each metric. No spread over seeds is reported, and none of these numbers predicts performance on real fMRI.

**What exists, what is partial, what is not claimed.**

| Part | Status |
|---|---|
| Real-data pipeline (download, haemodynamic shift, z-score, block split) | done, tested on the real ds001506 event files |
| Model, four metrics, baseline, HTTP server, Docker, SageMaker contract | done; CI runs `train` → `serve` in Docker |
| Training and results on the real ds001506 scans | planned for v0.2 |
| Visual-cortex masking, ridge-regression baseline | planned |
| Any reconstruction quality on real brains, any clinical use | not claimed |

## Run it

Python 3.10+ with Keras 3. On Linux or macOS use the TensorFlow backend; on Windows,
TensorFlow may fail to install unless long paths are enabled, and the JAX backend works too
(`set KERAS_BACKEND=jax`).

```bash
pip install -e ".[tensorflow,dev]"      # or ".[jax,dev]"
pytest -q                                # 20 tests in 4 files, about a minute on CPU

# 1. synthetic demo, no download
brainrecon train --synthetic --epochs 40 --base-filters 16 --out runs/synthetic

# 2. real data: geometric-shape sessions of ds001506, subject 01
brainrecon download --max-runs 2 --events-only          # quick check, a few KB
brainrecon download                                      # all shape runs, about 3 GB
brainrecon build-dataset --block-average --out data/processed/dataset.npz
brainrecon train --data data/processed/dataset.npz --base-filters 32 --out runs/shapes
```

**Test count.** 20 tests in 4 files: `test_data.py` (10), `test_metrics.py` (4),
`test_model_and_serve.py` (4) and `test_openneuro.py` (2). The model and server tests need Keras
plus a backend, so that file is guarded by `pytest.importorskip("keras")`. Without the
`[tensorflow]` or `[jax]` extra, pytest skips the whole module at collection and reports
`16 passed, 1 skipped`: the "1 skipped" is the module, not a single test. The same happens if
Keras is installed but fails to import, so when you expect 20 and see a skip, run `pytest -rs` to
print the reason. CI installs everything and runs all 20.

Each training run writes `model.keras`, `metrics.json`, `history.json` and `before_after.png`.
`--base-filters 64` gives the original widths (about 47 M parameters on 64×64×50 input: a GPU is advisable).

### Docker (local, no AWS account)

```bash
docker compose run --rm train        # reads data/processed/dataset.npz, writes runs/compose/
docker compose up serve              # http://localhost:8080
curl localhost:8080/ping
curl -H "Accept: image/png" --data-binary @volume.npy localhost:8080/invocations -o out.png
```

`/invocations` takes a `.npy` array, one volume `(x, y, z)` or a batch `(n, x, y, z)`, z-scored
like the training data. It returns `.npy` images, or a PNG of the first one with
`Accept: image/png`.

### Amazon SageMaker (optional)

The image follows the SageMaker container contract: it runs `train` and `serve`, reads
`/opt/ml/input/data/train/dataset.npz` and the hyperparameters (`epochs`, `batch_size`,
`base_filters`, `learning_rate`), and writes the model to `/opt/ml/model`. Push it to your
own ECR repository and point a SageMaker `Estimator` at it. Credentials stay in your AWS
configuration and are never needed by this code. The CI runs the same `train` → `serve` flow
in Docker on every push.

## Limits

- **No real-data result yet.** The pipeline has been tested on synthetic volumes and on the
  real ds001506 event files, but the network has not been trained on the real fMRI scans
  in this version, so we do not know how well it works on them.
- One fMRI volume is a noisy, slow signal. Published methods use many repetitions, selected
  visual-cortex voxels and pretrained image features. This model sees the whole volume and
  learns pixels directly, so on real data expect blurry, colour-level reconstructions at best.
- Models are trained per subject; nothing here transfers across people.
- The shape images are re-drawn from a text description, not the original files.
- Educational project. **Not a medical device and not for any clinical use.**

## Trade-offs

| Choice | What it buys | What it costs |
|---|---|---|
| Whole volume in, slices as channels | simple 2D CNN, no voxel selection needed | ignores 3D structure; most voxels carry no visual signal |
| Pixels as the target, MSE loss | direct, easy to evaluate | blurry outputs; published methods decode pretrained image features instead |
| Keep the team's architecture (up to ~47 M parameters at full width) | faithful to the original project | far more parameters than samples per subject on real data: high overfitting risk |
| Block-wise split | honest test score, no leakage | fewer, larger groups: noisier estimates on small datasets |
| One Docker image for local and SageMaker | same code path everywhere, tested in CI | more packaging work than a notebook |
| Re-drawn shape stimuli | fully reproducible without licensed images | not the original files |

<details>
<summary><b>Why these design choices (deeper dive)</b></summary>

- **Fix the data before the model.** The class version paired scans with images at the same time and scaled fMRI like pixels. Shifting by the haemodynamic delay and z-scoring per voxel are basic neuroimaging hygiene; without them no architecture can learn the right mapping.
- **A baseline and a leakage-safe split first.** Consecutive fMRI volumes of the same block are highly correlated, so a random split inflates scores. Splitting by block and comparing with the mean image are what make any future real-data number credible.
- **Identification as well as pixel metrics.** PSNR and SSIM reward blurry averages; identification asks whether the output carries information specific to the stimulus, which is the question neuroscience papers use.
- **Synthetic data as a unit test for the pipeline.** A toy set with known structure proves that data handling, training and evaluation work end to end before spending GPU time on real scans.
- **Rewrite instead of reuse for the deployment.** The course template is AGPL-3.0; rewriting the container, server and training script keeps the repo MIT and removes AWS-specific debug code, while credit for the network layout stays with the original team.
</details>

## Roadmap

- v0.2: train on the ds001506 shape sessions and report the real metrics against the baseline.
- Mask to visual-cortex voxels; try a ridge-regression baseline.

## References

1. Horikawa, T. & Kamitani, Y. (2017). Generic decoding of seen and imagined objects using
   hierarchical visual features. *Nature Communications*, 8, 15037.
   [doi:10.1038/ncomms15037](https://doi.org/10.1038/ncomms15037). Source of the data used in
   the original team project (OpenNeuro
   [ds001246](https://doi.org/10.18112/openneuro.ds001246.v1.2.1)).
2. Shen, G., Horikawa, T., Majima, K. & Kamitani, Y. (2019). Deep image reconstruction from
   human brain activity. *PLOS Computational Biology*, 15(1), e1006633.
   [doi:10.1371/journal.pcbi.1006633](https://doi.org/10.1371/journal.pcbi.1006633). Source of
   the geometric-shape sessions used here (OpenNeuro
   [ds001506](https://doi.org/10.18112/openneuro.ds001506.v1.3.1)).
3. Shen, G., Horikawa, T., Majima, K. & Kamitani, Y. (2017). Deep image reconstruction from
   human brain activity. *bioRxiv* preprint of reference 2.
   [doi:10.1101/240317](https://doi.org/10.1101/240317).

## How to cite

If you reuse the pipeline, the evaluation or the container (for a talk, a report or a paper), please cite this repository. GitHub's **"Cite this repository"** button (from [`CITATION.cff`](CITATION.cff)) gives APA and BibTeX; the plain form is:

> Sorrentino, E. (2026). *brain-mri-autoencoder* (Version 0.1.0) [Computer software]. https://github.com/elenasorrentino10/brain-mri-autoencoder

```bibtex
@software{sorrentino_brain_mri_autoencoder_2026,
  author  = {Sorrentino, Elena},
  title   = {brain-mri-autoencoder: a residual encoder-decoder CNN that reconstructs seen images from single fMRI volumes, with Docker and SageMaker serving},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/elenasorrentino10/brain-mri-autoencoder}
}
```

The MIT licence already requires attribution: keep the copyright and licence notice when you reuse the code. The network layout also carries the MIT notice of the original team notebook (see below), and the datasets should be cited as in [References](#references).

## Credits and license

Code: MIT, © 2026 Elena Sorrentino. The network layout follows the team notebook by Stefano
Carobene and teammates (MIT). Course: UFS14 machine learning, ITS Angelo Rizzoli, 2023-24. Data:
OpenNeuro ds001506 and ds001246 (CC0) by the Kamitani Lab. Details in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
