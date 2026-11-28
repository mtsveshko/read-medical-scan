import numpy as np
import pytest

import series_sanity
from conftest import run_script


@pytest.fixture(scope="module")
def noise_png(tmp_path_factory, synthetic_png):
    out = tmp_path_factory.mktemp("noise")
    r = run_script("make_noise_control.py", synthetic_png, "--out", out)
    assert r.returncode == 0, r.stdout + r.stderr
    return out


def test_real_series_is_usable(synthetic_png):
    r = run_script("series_sanity.py", synthetic_png / "MR_1_SYN_SAG")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "VERDICT: consistent with a real" in r.stdout


def test_noise_series_is_rejected(noise_png):
    r = run_script("series_sanity.py", noise_png / "MR_1_SYN_SAG")
    assert r.returncode == 2
    assert "VERDICT: NOT A USABLE IMAGING SERIES" in r.stdout


def test_measure_separates_structure_from_noise():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:96, 0:96]
    real = [np.where((xx - 48) ** 2 + (yy - 48) ** 2 < (30 - k) ** 2, 200.0, 5.0)
            + rng.normal(0, 3, (96, 96)) for k in range(6)]
    noise = [rng.integers(0, 256, (96, 96)).astype(np.float32) for _ in range(6)]
    good, bad = series_sanity.measure(real), series_sanity.measure(noise)
    assert good["verdict"] == "usable" and good["neighbour_corr"] > 0.8
    assert bad["verdict"] == "not_usable" and abs(bad["neighbour_corr"]) < 0.05
    assert len(bad["reasons"]) == 3


def test_shuffled_unrelated_frames_fail_on_interslice_correlation():
    """Smooth images that have nothing to do with each other are not one stack."""
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:96, 0:96]
    frames = []
    for _ in range(6):
        cx, cy, r = rng.integers(15, 80), rng.integers(15, 80), rng.integers(6, 12)
        frames.append(np.where((xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2, 220.0, 10.0))
    m = series_sanity.measure(frames)
    assert m["neighbour_corr"] > 0.5
    assert m["verdict"] == "not_usable"
    assert any("unrelated" in reason for reason in m["reasons"])


def test_single_image_does_not_crash_and_says_what_it_cannot_assess(synthetic_png):
    r = run_script("series_sanity.py", synthetic_png / "DX_4_SYN_DX")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "single image" in r.stdout
    assert series_sanity.measure([np.zeros((8, 8))])["interslice_corr"] is None


def test_dicom_input_mode(synthetic_study):
    r = run_script("series_sanity.py", "--dicom", synthetic_study, "--series", "syn_cor")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "slices: 10" in r.stdout


def test_unknown_series_name_lists_what_exists(synthetic_study):
    r = run_script("series_sanity.py", "--dicom", synthetic_study, "--series", "nope")
    assert r.returncode == 1
    assert "SYN_SAG" in r.stdout
    assert "Traceback" not in r.stderr


def test_empty_folder_is_an_error_not_a_verdict(tmp_path):
    r = run_script("series_sanity.py", tmp_path)
    assert r.returncode == 1
    assert "no images" in r.stdout
