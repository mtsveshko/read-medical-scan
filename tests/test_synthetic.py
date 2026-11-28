import numpy as np

import dicomlib
import make_synthetic_study

EXPECTED = {"SYN_SAG": 12, "SYN_COR": 10, "SYN_AX_CT": 8, "SYN_DX": 1}


def test_four_series_with_expected_frame_counts(synthetic_study):
    study = dicomlib.load_study(str(synthetic_study))
    assert {s.description: len(s.datasets) for s in study.series} == EXPECTED


def test_same_seed_gives_same_pixels(tmp_path):
    make_synthetic_study.build(str(tmp_path / "a"), seed=3)
    make_synthetic_study.build(str(tmp_path / "b"), seed=3)
    a = dicomlib.load_study(str(tmp_path / "a"), with_pixels=True)
    b = dicomlib.load_study(str(tmp_path / "b"), with_pixels=True)
    for sa, sb in zip(sorted(a.series, key=lambda s: s.description),
                      sorted(b.series, key=lambda s: s.description)):
        for da, db in zip(sa.datasets, sb.datasets):
            assert np.array_equal(da.pixel_array, db.pixel_array)


def test_synthetic_patient_is_obviously_fake(synthetic_study):
    study = dicomlib.load_study(str(synthetic_study))
    assert all(str(s.datasets[0].PatientName) == "SYNTHETIC^PHANTOM" for s in study.series)
