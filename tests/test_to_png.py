import json
import os

import numpy as np
from PIL import Image

from conftest import run_script

FOLDERS = {"MR_1_SYN_SAG": 12, "MR_2_SYN_COR": 10, "CT_3_SYN_AX_CT": 8, "DX_4_SYN_DX": 1}


def pngs(folder):
    return sorted(p for p in os.listdir(folder) if p.endswith(".png"))


def test_one_png_per_slice_and_one_mosaic_per_series(synthetic_png):
    for folder, n in FOLDERS.items():
        assert len(pngs(synthetic_png / folder)) == n
        assert (synthetic_png / ("MOSAIC_%s.png" % folder)).is_file()


def test_series_json_uses_paths_relative_to_the_output_folder(synthetic_png):
    manifest = json.loads((synthetic_png / "series.json").read_text(encoding="utf-8"))
    assert len(manifest) == 4
    for row in manifest:
        assert not os.path.isabs(row["dir"])
        assert (synthetic_png / row["dir"]).is_dir()
        assert (synthetic_png / row["mosaic"]).is_file()
        assert row["decode_failures"] == 0
    planes = {row["description"]: row["plane"] for row in manifest}
    assert planes["SYN_COR"] == "coronal"


def test_images_are_windowed_not_black(synthetic_png):
    for folder in FOLDERS:
        first = synthetic_png / folder / pngs(synthetic_png / folder)[0]
        assert np.asarray(Image.open(first)).std() > 5


def test_slices_are_written_in_anatomical_order(synthetic_png):
    """Neighbouring PNGs must be neighbouring slices: adjacent frames correlate
    better than frames far apart."""
    folder = synthetic_png / "MR_1_SYN_SAG"
    stack = [np.asarray(Image.open(folder / p), dtype=np.float32) for p in pngs(folder)]

    def corr(a, b):
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    near = np.mean([corr(stack[i], stack[i + 1]) for i in range(len(stack) - 1)])
    far = np.mean([corr(stack[i], stack[i + 6]) for i in range(len(stack) - 6)])
    assert near > far


def make_series_undecodable(folder):
    """Rewrite a series as 'JPEG-LS compressed' with a corrupt stream: what a
    compressed clinic export looks like to a reader that cannot decode it."""
    import pydicom
    from pydicom.encaps import encapsulate
    from pydicom.uid import JPEGLSLossless
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        ds = pydicom.dcmread(path)
        ds.file_meta.TransferSyntaxUID = JPEGLSLossless
        ds.PixelData = encapsulate([b"\x00\x01not a jpeg-ls stream\x02\x03" * 8])
        ds.save_as(path, enforce_file_format=True)


def test_decode_failure_is_reported_not_swallowed(tmp_path):
    import make_synthetic_study
    make_synthetic_study.build(str(tmp_path / "s"))
    make_series_undecodable(tmp_path / "s" / "study" / "COR")
    r = run_script("dicom_to_png.py", tmp_path / "s", "--out", tmp_path / "o")
    assert r.returncode == 3, r.stdout + r.stderr
    assert "10 slice(s) could not be decoded" in r.stdout
    assert "JPEG-LS" in r.stdout                       # says which compression it is
    manifest = json.loads((tmp_path / "o" / "series.json").read_text(encoding="utf-8"))
    failures = {row["description"]: row["decode_failures"] for row in manifest}
    assert failures == {"SYN_SAG": 0, "SYN_COR": 10, "SYN_AX_CT": 0, "SYN_DX": 0}
    assert len(pngs(tmp_path / "o" / "MR_1_SYN_SAG")) == 12      # the rest still written


def test_paths_with_spaces_and_non_latin_letters(tmp_path):
    import make_synthetic_study

    # Folder names with a space and letters from several scripts (accented Latin,
    # Greek, CJK), built from code points so this file stays ASCII.
    def word(*points):
        return "".join(chr(p) for p in points)

    root = tmp_path / (word(0xE9, 0x74, 0xFC, 0x64, 0x65) + " " + word(0x3B1, 0x3B2, 0x3B3))
    src, dst = root / word(0x5165, 0x529B), root / (word(0x51FA, 0x529B) + " 1")
    make_synthetic_study.build(str(src))
    r = run_script("dicom_to_png.py", src, "--out", dst)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(pngs(dst / "MR_1_SYN_SAG")) == 12


def test_no_images_found_is_exit_code_2(tmp_path):
    r = run_script("dicom_to_png.py", tmp_path, "--out", tmp_path / "o")
    assert r.returncode == 2
    assert "no DICOM images found" in r.stdout
