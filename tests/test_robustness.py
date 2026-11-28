"""Inputs a real clinic disc throws at the tools. None of them may be read
silently as if nothing were wrong, and none may end in a traceback."""
import json
import os
import shutil

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.uid import generate_uid

import dicomlib
import make_synthetic_study
import series_sanity
from conftest import run_script


def pngs(folder):
    return sorted(p for p in os.listdir(folder) if p.endswith(".png"))


def series_files(root, name):
    study = dicomlib.load_study(str(root))
    return [s for s in study.series if s.description == name][0].files


@pytest.fixture
def study(tmp_path):
    make_synthetic_study.build(str(tmp_path / "s"))
    return tmp_path / "s"


# ---- files that are damaged, missing or odd

def test_truncated_dicom_is_reported_as_unreadable_not_as_clutter(study):
    victim = series_files(study, "SYN_SAG")[5]
    data = open(victim, "rb").read()
    open(victim, "wb").write(data[:400])
    r = run_script("dicom_inventory.py", study)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "unreadable DICOM files: 1" in r.stdout
    assert os.path.basename(victim) in r.stdout
    r = run_script("dicom_to_png.py", study, "--out", study.parent / "o")
    assert r.returncode == 3
    assert "unreadable DICOM files: 1" in r.stdout


def test_a_gap_in_the_stack_is_flagged_everywhere(study, tmp_path):
    for path in series_files(study, "SYN_SAG")[4:7]:
        os.remove(path)
    out = tmp_path / "inv.json"
    r = run_script("dicom_inventory.py", study, "--json", out)
    assert "IRREGULAR SPACING" in r.stdout
    row = [x for x in json.loads(out.read_text(encoding="utf-8"))["series"]
           if x["description"] == "SYN_SAG"][0]
    assert row["spacing"] == "irregular"
    assert row["step_mm"] == 4.0 and row["step_max_mm"] == 16.0
    r = run_script("series_sanity.py", "--dicom", study, "--series", "SYN_SAG")
    assert r.returncode == 2
    assert "irregular" in r.stdout
    r = run_script("dicom_to_png.py", study, "--out", tmp_path / "o")
    manifest = json.loads((tmp_path / "o" / "series.json").read_text(encoding="utf-8"))
    assert [x for x in manifest if x["description"] == "SYN_SAG"][0]["spacing"] == "irregular"
    assert "IRREGULAR SPACING" in r.stdout


def test_regular_series_is_called_regular(study, tmp_path):
    out = tmp_path / "inv.json"
    run_script("dicom_inventory.py", study, "--json", out)
    rows = {x["description"]: x for x in json.loads(out.read_text(encoding="utf-8"))["series"]}
    assert rows["SYN_SAG"]["spacing"] == "regular"
    assert rows["SYN_DX"]["spacing"] == "n/a"


def test_series_mixing_planes_is_mixed_with_no_step(study):
    files = series_files(study, "SYN_SAG")
    for path in files[:4]:                               # a localizer: several planes, one series
        ds = pydicom.dcmread(path)
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
        ds.save_as(path, enforce_file_format=True)
    sag = [s for s in dicomlib.load_study(str(study)).series if s.description == "SYN_SAG"][0]
    assert sag.plane == "mixed"
    assert sag.step_mm is None


def test_two_images_per_position_do_not_give_a_zero_step(study):
    for path in series_files(study, "SYN_SAG"):          # second echo at every position
        ds = pydicom.dcmread(path)
        ds.SOPInstanceUID = generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.EchoTime = "80"
        ds.save_as(path[:-4] + "_e2.dcm", enforce_file_format=True)
    sag = [s for s in dicomlib.load_study(str(study)).series if s.description == "SYN_SAG"][0]
    assert len(sag.datasets) == 24
    assert sag.step_mm == pytest.approx(4.0, abs=0.01)
    assert sag.repeated_positions is True


def test_colour_multiframe_file_is_converted_not_fatal(study, tmp_path):
    ds = pydicom.dcmread(series_files(study, "SYN_DX")[0])
    ds.SOPInstanceUID = generate_uid()
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.SeriesInstanceUID = generate_uid()
    ds.SeriesNumber, ds.SeriesDescription, ds.Modality = 9, "SYN_CLIP", "US"
    ds.Rows, ds.Columns, ds.NumberOfFrames = 32, 40, 5
    ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PlanarConfiguration = 3, "RGB", 0
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 8, 8, 7
    clip = np.random.default_rng(0).integers(0, 256, (5, 32, 40, 3), dtype=np.uint8)
    ds.PixelData = clip.tobytes()
    ds.save_as(str(study / "study" / "clip.dcm"), enforce_file_format=True)
    r = run_script("dicom_to_png.py", study, "--out", tmp_path / "o")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Traceback" not in r.stderr
    assert len(pngs(tmp_path / "o" / "US_9_SYN_CLIP")) == 5


def test_a_read_error_is_not_blamed_on_compression(study, tmp_path):
    victim = series_files(study, "SYN_COR")[0]
    data = open(victim, "rb").read()
    open(victim, "wb").write(data[:-4000])               # cut inside the pixel data
    r = run_script("dicom_to_png.py", study, "--out", tmp_path / "o")
    assert r.returncode == 3
    assert "1 slice(s) could not be decoded" in r.stdout
    assert "pip install" not in r.stdout
    assert "Traceback" not in r.stderr


def test_missing_decoder_message_leads_with_the_fix(study, monkeypatch):
    from pydicom.uid import JPEGLSLossless
    ds = pydicom.dcmread(series_files(study, "SYN_COR")[0])
    ds.file_meta.TransferSyntaxUID = JPEGLSLossless

    def boom(self):
        raise RuntimeError("Unable to decompress pixel data because all plugins are missing "
                           "dependencies:\n\tplugin-a - requires x")

    monkeypatch.setattr(pydicom.Dataset, "pixel_array", property(boom))
    with pytest.raises(dicomlib.DecodeError) as e:
        dicomlib.pixels(ds)
    assert "pip install pylibjpeg" in str(e.value)
    assert "\n" not in str(e.value)


def test_files_without_a_file_meta_header_still_convert(study, tmp_path):
    for path in series_files(study, "SYN_SAG"):
        ds = pydicom.dcmread(path)
        ds.file_meta = pydicom.dataset.FileMetaDataset()
        ds.save_as(path, implicit_vr=True, little_endian=True, enforce_file_format=False)
    r = run_script("dicom_to_png.py", study, "--out", tmp_path / "o")
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(pngs(tmp_path / "o" / "MR_1_SYN_SAG")) == 12


def test_burned_in_annotation_is_flagged(study, tmp_path):
    path = series_files(study, "SYN_DX")[0]
    ds = pydicom.dcmread(path)
    ds.BurnedInAnnotation = "YES"
    ds.save_as(path, enforce_file_format=True)
    r = run_script("dicom_to_png.py", study, "--out", tmp_path / "o")
    assert "burned into the pixels" in r.stdout
    manifest = json.loads((tmp_path / "o" / "series.json").read_text(encoding="utf-8"))
    flags = {x["description"]: x["burned_in_annotation"] for x in manifest}
    assert flags["SYN_DX"] is True and flags["SYN_SAG"] is False


# ---- output handling

def test_rerun_into_the_same_folder_leaves_no_stale_slices(study, tmp_path):
    out = tmp_path / "o"
    run_script("dicom_to_png.py", study, "--out", out)
    assert len(pngs(out / "MR_1_SYN_SAG")) == 12
    r = run_script("dicom_to_png.py", study, "--out", out, "--max-slices", 4)
    assert r.returncode == 0, r.stdout + r.stderr
    manifest = json.loads((out / "series.json").read_text(encoding="utf-8"))
    written = [x for x in manifest if x["description"] == "SYN_SAG"][0]["png_written"]
    assert len(pngs(out / "MR_1_SYN_SAG")) == written == 4
    assert "replaced" in r.stdout


def test_other_files_in_the_output_folder_are_left_alone(study, tmp_path):
    out = tmp_path / "o"
    run_script("dicom_to_png.py", study, "--out", out)
    (out / "MR_1_SYN_SAG" / "my_notes.png").write_bytes(b"keep me")
    run_script("dicom_to_png.py", study, "--out", out)
    assert (out / "MR_1_SYN_SAG" / "my_notes.png").read_bytes() == b"keep me"


def test_two_studies_in_one_folder_are_kept_apart(tmp_path):
    make_synthetic_study.build(str(tmp_path / "in" / "a"), seed=1)
    make_synthetic_study.build(str(tmp_path / "in" / "b"), seed=2)
    r = run_script("dicom_inventory.py", tmp_path / "in")
    assert "studies: 2" in r.stdout
    r = run_script("dicom_to_png.py", tmp_path / "in", "--out", tmp_path / "o")
    assert r.returncode == 0, r.stdout + r.stderr
    manifest = json.loads((tmp_path / "o" / "series.json").read_text(encoding="utf-8"))
    assert sorted({x["study"] for x in manifest}) == [1, 2]
    folders = sorted(x["dir"] for x in manifest if x["description"] == "SYN_SAG")
    assert folders == ["S1_MR_1_SYN_SAG", "S2_MR_1_SYN_SAG"]


def test_single_study_keeps_plain_folder_names(study, tmp_path):
    run_script("dicom_to_png.py", study, "--out", tmp_path / "o")
    manifest = json.loads((tmp_path / "o" / "series.json").read_text(encoding="utf-8"))
    assert {x["study"] for x in manifest} == {1}
    assert "MR_1_SYN_SAG" in {x["dir"] for x in manifest}


@pytest.mark.parametrize("script, args", [
    ("dicom_inventory.py", []),
])
def test_json_goes_into_a_folder_that_does_not_exist_yet(study, tmp_path, script, args):
    out = tmp_path / "new" / "deeper" / "result.json"
    r = run_script(script, study, *args, "--json", out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.is_file()


def test_output_path_that_cannot_be_a_folder_is_a_clear_error(study, tmp_path):
    blocker = tmp_path / "taken"
    blocker.write_text("a file, not a folder", encoding="utf-8")
    r = run_script("dicom_to_png.py", study, "--out", blocker)
    assert r.returncode == 2
    assert "ERROR" in r.stdout and "Traceback" not in r.stderr


def test_negative_slice_cap_is_rejected(study, tmp_path):
    r = run_script("dicom_to_png.py", study, "--out", tmp_path / "o", "--max-slices", -1)
    assert r.returncode == 2


# ---- the sanity check

def test_noise_frames_hidden_in_a_real_stack_are_caught(synthetic_png, tmp_path):
    work = tmp_path / "sag"
    shutil.copytree(synthetic_png / "MR_1_SYN_SAG", work)
    rng = np.random.default_rng(5)
    for name in ("slice_0003.png", "slice_0007.png", "slice_0008.png"):
        Image.fromarray(rng.integers(0, 256, (128, 128), dtype=np.uint8)).save(work / name)
    r = run_script("series_sanity.py", work)
    assert r.returncode == 2, r.stdout
    for name in ("slice_0003.png", "slice_0007.png", "slice_0008.png"):
        assert name in r.stdout


def test_a_blank_frame_is_caught(synthetic_png, tmp_path):
    work = tmp_path / "sag"
    shutil.copytree(synthetic_png / "MR_1_SYN_SAG", work)
    Image.fromarray(np.zeros((128, 128), dtype=np.uint8)).save(work / "slice_0005.png")
    r = run_script("series_sanity.py", work)
    assert r.returncode == 2
    assert "slice_0005.png" in r.stdout and "blank" in r.stdout


def test_a_smooth_gradient_is_not_called_noise():
    ramp = np.tile(np.linspace(0, 255, 128, dtype=np.float32), (128, 1))
    m = series_sanity.measure([ramp, ramp, ramp])
    assert m["verdict"] == "usable", m["reasons"]


def test_sanity_on_an_undecodable_dicom_series_is_an_error_not_a_traceback(study):
    from test_to_png import make_series_undecodable
    make_series_undecodable(study / "study" / "COR")
    r = run_script("series_sanity.py", "--dicom", study, "--series", "SYN_COR")
    assert r.returncode == 1
    assert "10 of 10 slice(s) could not be decoded" in r.stdout
    assert "Traceback" not in r.stderr


def test_ambiguous_series_name_asks_instead_of_picking_one(study):
    r = run_script("series_sanity.py", "--dicom", study, "--series", "SYN")
    assert r.returncode == 1
    assert "more than one series" in r.stdout and "SYN_COR" in r.stdout


def test_dicom_folder_that_does_not_exist_is_named(tmp_path):
    r = run_script("series_sanity.py", "--dicom", tmp_path / "absent", "--series", "x")
    assert r.returncode == 1
    assert "not a folder" in r.stdout


# ---- privacy and the control set

def test_inventory_hides_sex_age_and_institution_by_default(study, tmp_path):
    out = tmp_path / "inv.json"
    r = run_script("dicom_inventory.py", study, "--json", out)
    for secret in ("SYNTHETIC CLINIC", "000Y"):
        assert secret not in r.stdout
        assert secret not in out.read_text(encoding="utf-8")
    shown = run_script("dicom_inventory.py", study, "--show-patient").stdout
    assert "SYNTHETIC CLINIC" in shown and "000Y" in shown


def test_noise_control_refuses_a_folder_that_already_has_files(synthetic_png, tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    real = out / "slice_0000.png"
    shutil.copy(synthetic_png / "MR_1_SYN_SAG" / "slice_0000.png", real)
    before = real.read_bytes()
    r = run_script("make_noise_control.py", synthetic_png, "--out", out)
    assert r.returncode == 2
    assert "not empty" in r.stdout
    assert real.read_bytes() == before


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive file systems")
def test_noise_control_inside_check_ignores_letter_case(synthetic_png):
    inside = str(synthetic_png).upper() + os.sep + "noise"
    r = run_script("make_noise_control.py", synthetic_png, "--out", inside)
    assert r.returncode == 2
    assert not (synthetic_png / "noise").exists()


def test_synthetic_study_prints_on_a_narrow_console_encoding(tmp_path):
    name = "".join(chr(p) for p in (0x3B1, 0x3B2, 0x3B3))
    r = run_script("make_synthetic_study.py", "--out", tmp_path / name,
                   env={"PYTHONIOENCODING": "cp1252"})
    assert r.returncode == 0, r.stderr
