import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset

import dicomlib
import make_synthetic_study


def by_name(study):
    return {s.description: s for s in study.series}


def test_planes_come_from_geometry(synthetic_study):
    s = by_name(dicomlib.load_study(str(synthetic_study)))
    assert s["SYN_SAG"].plane == "sagittal"
    assert s["SYN_COR"].plane == "coronal"
    assert s["SYN_AX_CT"].plane == "axial"
    assert s["SYN_DX"].plane == "unknown"


def test_slices_sorted_along_the_plane_normal(synthetic_study):
    sag = by_name(dicomlib.load_study(str(synthetic_study)))["SYN_SAG"]
    pos = [dicomlib.slice_position(d) for d in sag.datasets]
    steps = np.diff(pos)
    assert np.all(steps > 0)
    assert np.allclose(steps, 4.0, atol=0.01)
    assert sag.step_mm == pytest.approx(4.0, abs=0.01)


def test_file_name_order_is_not_slice_order(synthetic_study):
    """The fixture must actually exercise sorting: names are shuffled on disk."""
    sag = by_name(dicomlib.load_study(str(synthetic_study)))["SYN_SAG"]
    assert sag.files != sorted(sag.files)


def test_duplicate_export_is_counted_not_doubled(tmp_path):
    make_synthetic_study.build(str(tmp_path), seed=0, duplicate=True)
    study = dicomlib.load_study(str(tmp_path))
    assert study.duplicates == 31
    assert sum(len(s.datasets) for s in study.series) == 31


def test_non_dicom_files_are_skipped_and_counted(synthetic_study):
    study = dicomlib.load_study(str(synthetic_study))
    assert study.skipped_files >= 2


def test_series_without_geometry_sorts_by_instance_number():
    frames = []
    for n in (3, 1, 2):
        d = Dataset()
        d.InstanceNumber = n
        frames.append(d)
    ordered = sorted(frames, key=dicomlib.slice_position)
    assert [int(d.InstanceNumber) for d in ordered] == [1, 2, 3]
    assert dicomlib.plane_of(frames[0]) == "unknown"


def test_oblique_plane_is_named_oblique():
    d = Dataset()
    c = np.cos(np.radians(40.0))
    s = np.sin(np.radians(40.0))
    d.ImageOrientationPatient = [c, s, 0.0, 0.0, 0.0, -1.0]
    assert dicomlib.plane_of(d) == "oblique"


def test_unreadable_pixels_give_one_printable_line(synthetic_study, monkeypatch):
    sag = by_name(dicomlib.load_study(str(synthetic_study), with_pixels=True))["SYN_SAG"]

    def boom(self):
        # the shape of a real library error: a headline, then more lines
        raise RuntimeError("The number of bytes of pixel data is less than expected:\n"
                           "\tdetail one\n\tdetail two")

    monkeypatch.setattr(pydicom.Dataset, "pixel_array", property(boom))
    with pytest.raises(dicomlib.DecodeError) as e:
        dicomlib.pixels(sag.datasets[0])
    message = str(e.value)
    assert "could not be read" in message
    assert "\n" not in message and "\t" not in message      # one printable line
    assert "detail two" not in message
    assert "pip install" not in message                     # not a decoder problem


def test_ct_soft_window_maps_air_to_black_and_tissue_to_mid_grey(synthetic_study):
    ct = by_name(dicomlib.load_study(str(synthetic_study), with_pixels=True))["SYN_AX_CT"]
    ds = ct.datasets[len(ct.datasets) // 2]
    arr = dicomlib.pixels(ds)
    img = dicomlib.window_uint8(ds, arr, "soft")
    assert img.dtype == np.uint8
    assert img[2, 2] == 0                       # corner is air
    tissue = img[np.isclose(arr, 40.0)]
    assert tissue.size > 0
    assert 100 <= int(np.median(tissue)) <= 160


def test_unknown_window_preset_is_rejected(synthetic_study):
    ct = by_name(dicomlib.load_study(str(synthetic_study), with_pixels=True))["SYN_AX_CT"]
    ds = ct.datasets[0]
    with pytest.raises(ValueError):
        dicomlib.window_uint8(ds, dicomlib.pixels(ds), "sharp")
