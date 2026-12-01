import json

import nibabel as nib
import numpy as np
import pytest

from brainrecon import data
from brainrecon.stimuli import render_shape, shape_from_id, shape_id_from_name

EVENTS = (
    "onset\tduration\tevent_type\tstimulus_id\tstimulus_name\n"
    "0\t8\t-1\tn/a\tn/a\n"
    "8\t8\t1\t19\tn/a\n"
    "16\t8\t1\t2\tn/a\n"
    "24\t8\t2\t2\tn/a\n"
    "32\t8\t-3\tn/a\tn/a\n"
)


def write_run(tmp_path, n_vol=20, tr=2.0, shape=(8, 8, 4)):
    func = tmp_path / "sub-01" / "ses-perceptionArtificialImage01" / "func"
    func.mkdir(parents=True)
    stem = func / "sub-01_ses-perceptionArtificialImage01_task-perception_run-01"
    rng = np.random.default_rng(0)
    bold = rng.normal(100, 5, size=shape + (n_vol,)).astype(np.float32)
    nib.save(nib.Nifti1Image(bold, np.eye(4)), str(stem) + "_bold.nii.gz")
    (func / (stem.name + "_bold.json")).write_text(json.dumps({"RepetitionTime": tr}))
    (func / (stem.name + "_events.tsv")).write_text(EVENTS)
    return stem


def test_read_events_keeps_only_stimulus_blocks(tmp_path):
    p = tmp_path / "e.tsv"
    p.write_text(EVENTS)
    ev = data.read_events(p)
    assert [e.stimulus for e in ev] == ["19", "2", "2"]
    assert [e.event_type for e in ev] == ["1", "1", "2"]


def test_label_volumes_applies_hrf_delay():
    ev = [data.Event(8, 8, "1", "a"), data.Event(16, 8, "1", "b")]
    # TR 2 s, volume i is centred at 2i + 1; with a 4 s delay it looks at 2i - 3.
    labels = data.label_volumes(16, 2.0, ev, hrf_delay=4.0)
    assert labels[5] is None          # 7 s  -> rest
    assert labels[6] == 0             # 9 s  -> "a"
    assert labels[9] == 0             # 15 s -> "a"
    assert labels[10] == 1            # 17 s -> "b"
    assert labels[14] is None         # 25 s -> after the last event


def test_zscore_handles_flat_voxels():
    x = np.ones((2, 2, 1, 10), dtype=np.float32)
    x[0, 0, 0] = np.arange(10)
    z = data.zscore_over_time(x)
    assert np.allclose(z[1, 1, 0], 0)
    assert abs(z[0, 0, 0].mean()) < 1e-5 and abs(z[0, 0, 0].std() - 1) < 1e-4


def test_pad_to_multiple():
    v = np.zeros((3, 50, 64, 7), dtype=np.float32)
    assert data.pad_to_multiple(v).shape == (3, 64, 64, 7)


def test_pairs_from_run_end_to_end(tmp_path):
    write_run(tmp_path)
    runs = data.find_runs(tmp_path, "01", "ses-perceptionArtificialImage*")
    assert len(runs) == 1
    vols, imgs, names = data.pairs_from_run(*runs[0], lambda s: render_shape(int(s), 16))
    assert vols.shape[1:] == (8, 8, 4) and imgs.shape[1:] == (16, 16, 3)
    assert len(vols) == len(imgs) == len(names) == 12   # 3 blocks x 4 volumes
    assert set(names) == {"19", "2"}

    avg, _, avg_names = data.pairs_from_run(*runs[0], lambda s: render_shape(int(s), 16),
                                            block_average=True)
    assert len(avg) == 3 and avg_names == ["19", "2", "2"]


REAL_EVENTS = (  # header and rows copied from ds001506 sub-01 ArtificialImage01 run-01
    "onset\tduration\tevent_type\tstimulus_id\tstimulus_name\tcategory_index\timage_index\tresponse_time\n"
    "0\t32\t-1\tn/a\tn/a\tn/a\tn/a\tn/a\n"
    "32\t8\t1\t19\tcolorExpStim19_yellow_+\t19\t19\tn/a\n"
    "40\t8\t1\t2\tcolorExpStim02_red_smallring\t2\t2\tn/a\n"
)


def test_real_event_names_map_to_shapes(tmp_path):
    p = tmp_path / "e.tsv"
    p.write_text(REAL_EVENTS)
    ids = [shape_id_from_name(e.stimulus) for e in data.read_events(p)]
    assert ids == [19, 2]
    assert [shape_from_id(i) for i in ids] == [("yellow", "+"), ("red", "smallring")]


def test_shape_ids_follow_dataset_readme():
    assert shape_from_id(1) == ("red", "square")
    assert shape_from_id(19) == ("yellow", "+")
    assert shape_from_id(40) == ("black", "X")
    with pytest.raises(ValueError):
        shape_from_id(0)


def test_render_shape_range_and_colour():
    img = render_shape(1, 32)
    assert img.shape == (32, 32, 3) and img.min() >= 0 and img.max() <= 1
    centre = img[16, 16]
    assert centre[0] > 0.9 and centre[1] < 0.1 and centre[2] < 0.1   # red square


def test_synthetic_dataset_is_deterministic():
    a = data.synthetic_dataset(n=20, seed=3)
    b = data.synthetic_dataset(n=20, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert a[0].shape == (20, 32, 32, 16) and a[1].shape == (20, 32, 32, 3)


def test_cli_build_dataset(tmp_path):
    from brainrecon.cli import main
    from brainrecon.train import load_dataset

    write_run(tmp_path)
    out = tmp_path / "ds.npz"
    main(["build-dataset", "--bids-root", str(tmp_path), "--image-size", "16", "--out", str(out)])
    d = load_dataset(out)
    assert d["volumes"].shape == (12, 8, 8, 4) and d["images"].shape == (12, 16, 16, 3)
    # The repetition block (same image, right after) joins the previous block's group.
    assert len(set(d["groups"].tolist())) == 2
