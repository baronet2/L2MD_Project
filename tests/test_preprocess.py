import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from celebaflow.data import CelebA64
from celebaflow.preprocess import preprocess


def make_tiny_celeba(d):
    with zipfile.ZipFile(d / "img_align_celeba.zip", "w") as z:
        for f in ["000001.jpg", "000002.jpg"]:
            buf = io.BytesIO()
            Image.new("RGB", (178, 218), (200, 100, 50)).save(buf, "JPEG")
            z.writestr("img_align_celeba/" + f, buf.getvalue())
    (d / "list_attr_celeba.txt").write_text("2\nBlond_Hair Male\n000001.jpg 1 1\n000002.jpg -1 1\n")
    (d / "list_eval_partition.txt").write_text("000001.jpg 0\n000002.jpg 2\n")


def test_preprocess_tiny(tmp_path):
    make_tiny_celeba(tmp_path)
    preprocess(tmp_path, tmp_path / "c.npz")
    d = np.load(tmp_path / "c.npz")
    assert d["images"].shape == (2, 64, 64, 3)
    assert d["attrs"].tolist() == [[True, True], [False, True]]
    assert d["split"].tolist() == [0, 2]


def test_pair_agrees_missing_cache(tmp_path):
    make_tiny_celeba(tmp_path)
    preprocess(tmp_path, tmp_path / "c.npz")
    ds = CelebA64(tmp_path / "c.npz", "all")
    with pytest.raises(FileNotFoundError, match="--cache"):
        ds.pair_agrees("blond_male")
