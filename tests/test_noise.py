import os

import numpy as np
from PIL import Image

from conftest import run_script


def image_files(root):
    out = []
    for d, _dirs, names in os.walk(root):
        for n in names:
            if n.lower().endswith(".png"):
                out.append(os.path.relpath(os.path.join(d, n), root))
    return sorted(out)


def test_noise_set_mirrors_names_folders_and_sizes(synthetic_png, tmp_path):
    out = tmp_path / "noise"
    r = run_script("make_noise_control.py", synthetic_png, "--out", out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert image_files(out) == image_files(synthetic_png)
    for rel in image_files(out):
        assert Image.open(out / rel).size == Image.open(synthetic_png / rel).size
    assert not (out / "series.json").exists()          # only images are mirrored


def test_noise_has_no_structure(synthetic_png, tmp_path):
    out = tmp_path / "noise"
    run_script("make_noise_control.py", synthetic_png, "--out", out)
    a = np.asarray(Image.open(out / "MR_1_SYN_SAG" / "slice_0000.png"), dtype=np.float32)
    assert abs(np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1]) < 0.05


def test_same_seed_same_noise_different_seed_different_noise(synthetic_png, tmp_path):
    for name, seed in (("a", 7), ("b", 7), ("c", 8)):
        run_script("make_noise_control.py", synthetic_png, "--out", tmp_path / name, "--seed", seed)
    rel = os.path.join("MR_1_SYN_SAG", "slice_0000.png")
    a, b, c = (np.asarray(Image.open(tmp_path / n / rel)) for n in "abc")
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_refuses_to_write_inside_the_source(synthetic_png):
    r = run_script("make_noise_control.py", synthetic_png, "--out", synthetic_png / "noise")
    assert r.returncode == 2
    assert "inside" in r.stdout
    assert not (synthetic_png / "noise").exists()


def test_source_without_images_is_an_error(tmp_path):
    (tmp_path / "src").mkdir()
    r = run_script("make_noise_control.py", tmp_path / "src", "--out", tmp_path / "dst")
    assert r.returncode == 2
    assert "no images" in r.stdout
