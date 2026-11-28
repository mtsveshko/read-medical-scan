import json

from conftest import run_script


def test_inventory_lists_every_series_with_plane_and_count(synthetic_study, tmp_path):
    out = tmp_path / "inv.json"
    r = run_script("dicom_inventory.py", synthetic_study, "--json", out)
    assert r.returncode == 0, r.stderr
    rows = {row["description"]: row for row in json.loads(out.read_text(encoding="utf-8"))["series"]}
    assert {k: v["slices"] for k, v in rows.items()} == {
        "SYN_SAG": 12, "SYN_COR": 10, "SYN_AX_CT": 8, "SYN_DX": 1}
    assert rows["SYN_SAG"]["plane"] == "sagittal"
    assert rows["SYN_SAG"]["step_mm"] == 4.0
    assert rows["SYN_DX"]["plane"] == "unknown"
    for name in rows:
        assert name in r.stdout


def test_inventory_reports_skipped_files_and_duplicates(tmp_path):
    import make_synthetic_study
    make_synthetic_study.build(str(tmp_path / "s"), duplicate=True)
    r = run_script("dicom_inventory.py", tmp_path / "s")
    assert r.returncode == 0, r.stderr
    assert "duplicates skipped: 31" in r.stdout
    assert "non-DICOM files skipped: 4" in r.stdout


def test_inventory_hides_patient_identity_by_default(synthetic_study, tmp_path):
    out = tmp_path / "inv.json"
    r = run_script("dicom_inventory.py", synthetic_study, "--json", out)
    saved = out.read_text(encoding="utf-8")
    for secret in ("SYNTHETIC^PHANTOM", "SYN001"):        # patient name and patient ID
        assert secret not in r.stdout
        assert secret not in saved
    assert "patient" not in saved


def test_inventory_hides_exam_date_and_identifiers_by_default(synthetic_study, tmp_path):
    """A study date or a DICOM UID pasted into a chat or an issue points at one
    exam of one person just as well as a name does."""
    out = tmp_path / "inv.json"
    r = run_script("dicom_inventory.py", synthetic_study, "--json", out)
    saved = out.read_text(encoding="utf-8")
    for text in (r.stdout, saved):
        assert "20000101" not in text                 # StudyDate of the synthetic study
        assert "1.2.826." not in text                 # any generated study/series UID
    assert "uid" not in saved.lower()
    assert "study_date" not in saved


def test_inventory_shows_patient_identity_when_asked(synthetic_study, tmp_path):
    out = tmp_path / "inv.json"
    r = run_script("dicom_inventory.py", synthetic_study, "--show-patient", "--json", out)
    assert "SYNTHETIC^PHANTOM" in r.stdout
    assert "20000101" in r.stdout
    assert "study_date" in out.read_text(encoding="utf-8")


def test_series_json_carries_no_identifiers(synthetic_png):
    saved = (synthetic_png / "series.json").read_text(encoding="utf-8")
    assert "uid" not in saved.lower()
    assert "1.2.826." not in saved


def test_inventory_on_empty_folder_fails_clearly(tmp_path):
    r = run_script("dicom_inventory.py", tmp_path)
    assert r.returncode == 2
    assert "no DICOM images found" in r.stdout
    assert "Traceback" not in r.stderr
