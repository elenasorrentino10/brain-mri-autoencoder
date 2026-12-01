import io
import json

import numpy as np
import pytest

keras = pytest.importorskip("keras")

from brainrecon.data import synthetic_dataset  # noqa: E402
from brainrecon.model import build_model  # noqa: E402
from brainrecon.train import train  # noqa: E402


def test_original_layout_shapes():
    m = build_model((64, 64, 50), base_filters=64)
    assert m.input_shape == (None, 64, 64, 50)
    assert m.output_shape == (None, 64, 64, 3)
    assert sum(isinstance(l, keras.layers.Add) for l in m.layers) == 2


def test_rejects_sizes_not_multiple_of_32():
    with pytest.raises(ValueError):
        build_model((50, 64, 10), base_filters=2)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    vols, imgs, ids = synthetic_dataset(n=60, slices=4, seed=1)
    ds = {"volumes": vols, "images": imgs, "labels": ids.astype(str), "groups": np.arange(60)}
    result = train(ds, out, epochs=2, batch_size=16, base_filters=4, verbose=0)
    return out, result


def test_train_writes_outputs(trained):
    out, result = trained
    for name in ("model.keras", "metrics.json", "history.json", "before_after.png"):
        assert (out / name).exists()
    saved = json.loads((out / "metrics.json").read_text())
    assert saved["n_train"] + saved["n_test"] == 60
    assert set(saved["model"]) == {"mse", "psnr", "ssim", "identification"}


def test_server_contract(trained):
    from brainrecon.serve import create_app

    out, _ = trained
    client = create_app(out / "model.keras").test_client()
    assert client.get("/ping").status_code == 200

    vol = np.zeros((32, 32, 4), dtype=np.float32)
    buf = io.BytesIO()
    np.save(buf, vol)
    r = client.post("/invocations", data=buf.getvalue())
    assert r.status_code == 200
    pred = np.load(io.BytesIO(r.data))
    assert pred.shape == (1, 32, 32, 3)

    r = client.post("/invocations", data=buf.getvalue(), headers={"Accept": "image/png"})
    assert r.status_code == 200 and r.data[:4] == b"\x89PNG"

    assert client.post("/invocations", data=b"not npy").status_code == 400
    bad = io.BytesIO()
    np.save(bad, np.zeros((32, 32, 9), dtype=np.float32))
    assert client.post("/invocations", data=bad.getvalue()).status_code == 400
