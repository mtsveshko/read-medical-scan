"""make_report.py: one local page where every claim sits next to its frames,
its source, its checks and the limit of what it shows."""
import base64
import io
import json
import re
import shutil

import numpy as np
import pytest
from PIL import Image

from conftest import run_script


def series_dirs(png):
    return [s["dir"] for s in json.loads((png / "series.json").read_text(encoding="utf-8"))]


def claim(png, **over):
    c = {
        "title": "A bright round object",
        "source": "MODEL",
        "pass": "blind",
        "confidence": "low",
        "frames": [{"series": series_dirs(png)[0], "slice": 5, "label": "the object, upper right"}],
        "observation": "A bright disc next to the larger dark circle.",
        "meaning": "It may be the marker the phantom was built with.",
        "alternative": "It may be an artefact of the window.",
        "limit": "One series only; nothing smaller than a few pixels can be judged.",
    }
    c.update(over)
    return {k: v for k, v in c.items() if v is not None}


def spec(png, claims=None, **over):
    s = {"title": "Reading of a phantom", "claims": claims if claims is not None else [claim(png)],
         "questions": ["Is the bright object a known marker?"],
         "cannot_assess": ["Anything outside the field of view."]}
    s.update(over)
    return s


def build(tmp_path, png, s, images=None):
    path = tmp_path / "findings.json"
    path.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "report.html"
    r = run_script("make_report.py", path, "--images", images or png, "--out", out)
    html = out.read_text(encoding="utf-8") if out.exists() else ""
    return r, html


def embedded_images(html):
    return [Image.open(io.BytesIO(base64.b64decode(b)))
            for b in re.findall(r'src="data:image/png;base64,([^"]+)"', html)]


# ---------------------------------------------------------------- the page

def test_report_is_one_self_contained_page(tmp_path, synthetic_png):
    r, html = build(tmp_path, synthetic_png, spec(synthetic_png))
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(embedded_images(html)) == 1
    assert "http://" not in html and "https://" not in html, "the page must not load anything"
    assert "<script" not in html


def test_report_says_what_it_is_not(tmp_path, synthetic_png):
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png))
    assert "not a diagnosis" in html.lower()
    assert "Use at your own risk" in html


def test_every_frame_is_captioned_with_what_it_shows_and_where_it_is(tmp_path, synthetic_png):
    first = series_dirs(synthetic_png)[0]
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png))
    assert "the object, upper right" in html
    assert first in html
    assert "slice 5" in html


def test_every_claim_carries_the_four_cards(tmp_path, synthetic_png):
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png))
    for heading in ("Observation", "What it may mean", "Alternative explanation",
                    "Limit of this conclusion"):
        assert heading in html
    assert "One series only; nothing smaller than a few pixels can be judged." in html


def test_source_marker_and_confidence_are_shown(tmp_path, synthetic_png):
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png))
    assert "[MODEL]" in html
    assert "Confidence: low" in html


def test_questions_and_gaps_are_listed(tmp_path, synthetic_png):
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png))
    assert "Is the bright object a known marker?" in html
    assert "Anything outside the field of view." in html


def test_page_warns_that_it_holds_study_images(tmp_path, synthetic_png):
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png))
    assert "contains images from the study" in html


def test_text_from_the_findings_is_escaped(tmp_path, synthetic_png):
    s = spec(synthetic_png, claims=[claim(synthetic_png, observation="a <b>bold</b> & risky text")])
    _, html = build(tmp_path, synthetic_png, s)
    assert "a &lt;b&gt;bold&lt;/b&gt; &amp; risky text" in html


def test_text_in_any_language_is_kept(tmp_path, synthetic_png):
    word = "".join(chr(c) for c in (0x3B1, 0x4E2D, 0xE9, 0x5D0))    # four scripts, no meaning
    s = spec(synthetic_png, claims=[claim(synthetic_png, title=word)])
    r, html = build(tmp_path, synthetic_png, s)
    assert r.returncode == 0, r.stdout
    assert word in html
    assert 'charset="utf-8"' in html


def test_headings_can_be_translated(tmp_path, synthetic_png):
    s = spec(synthetic_png, labels={"limit": "Where this stops"})
    _, html = build(tmp_path, synthetic_png, s)
    assert "Where this stops" in html
    assert "Limit of this conclusion" not in html


def test_verdicts_and_confidence_levels_can_be_translated_too(tmp_path, synthetic_png):
    controls = {"MODEL": {"noise_control": "passed", "suggestibility": "informative"}}
    s = spec(synthetic_png, controls=controls, labels={"c_low": "LOWISH", "v_informative": "TOLD-APART"})
    _, html = build(tmp_path, synthetic_png, s)
    assert "LOWISH" in html and "TOLD-APART" in html
    assert "Confidence: low" not in html and ">informative<" not in html


def test_unknown_label_is_refused(tmp_path, synthetic_png):
    r, html = build(tmp_path, synthetic_png, spec(synthetic_png, labels={"limmit": "x"}))
    assert r.returncode == 2 and "limmit" in r.stdout and html == ""


# ---------------------------------------------------------------- blind first, then checked

def test_a_reading_must_say_whether_it_was_blind(tmp_path, synthetic_png):
    c = claim(synthetic_png)
    del c["pass"]
    r, html = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[c]))
    assert r.returncode == 2 and "pass" in r.stdout and html == ""


def test_the_page_shows_which_readings_were_blind(tmp_path, synthetic_png):
    claims = [claim(synthetic_png, title="First look"),
              claim(synthetic_png, title="Second look", **{"pass": "informed"})]
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png, claims=claims))
    first = html[html.index('id="claim-1"'):html.index('id="claim-2"')]
    second = html[html.index('id="claim-2"'):]
    assert "blind read" in first and "read after the report" not in first
    assert "read after the report" in second


def test_a_checked_statement_is_shown_with_its_verdict(tmp_path, synthetic_png):
    c = claim(synthetic_png, about="A bright object is present near the edge.",
              verdict="not_seen", **{"pass": "informed"})
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[c]))
    section = html[html.index('id="claim-1"'):]
    assert "A bright object is present near the edge." in section
    assert "not seen on these frames" in section


@pytest.mark.parametrize("change, word", [
    ({"verdict": "refuted", "about": "x", "pass": "informed"}, "verdict"),
    ({"verdict": "seen", "pass": "informed"}, "about"),              # which statement?
    ({"verdict": "seen", "about": "x", "pass": "blind"}, "informed"),  # a blind read checks nothing
    ({"pass": "half-blind"}, "pass"),
])
def test_a_badly_formed_check_is_refused(tmp_path, synthetic_png, change, word):
    r, html = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[claim(synthetic_png, **change)]))
    assert r.returncode == 2 and word in r.stdout and html == ""


# ---------------------------------------------------------------- marking a frame

def test_a_box_is_drawn_on_a_copy_of_the_frame(tmp_path, synthetic_png):
    first = series_dirs(synthetic_png)[0]
    frame = {"series": first, "slice": 5, "label": "here", "box": [0.5, 0.1, 0.9, 0.5]}
    source = synthetic_png / first / "slice_0005.png"
    before = source.read_bytes()
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[claim(synthetic_png, frames=[frame])]))
    rgb = np.asarray(embedded_images(html)[0].convert("RGB")).astype(int)
    coloured = (rgb[..., 0] != rgb[..., 1]) | (rgb[..., 1] != rgb[..., 2])
    assert coloured.any(), "the box must be visible as a coloured outline"
    assert source.read_bytes() == before, "the source image must not be changed"
    assert "marked area" in html.lower()


@pytest.mark.parametrize("box", [[0.5, 0.1, 0.4, 0.5], [0, 0, 1.5, 1], [0.1, 0.2, 0.3], "left"])
def test_a_bad_box_is_refused(tmp_path, synthetic_png, box):
    frame = {"series": series_dirs(synthetic_png)[0], "slice": 5, "label": "here", "box": box}
    r, html = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[claim(synthetic_png, frames=[frame])]))
    assert r.returncode == 2 and "box" in r.stdout and html == ""


def test_a_large_image_is_reduced_and_the_page_says_so(tmp_path):
    images = tmp_path / "png"
    (images / "DX_1_BIG").mkdir(parents=True)
    grad = Image.linear_gradient("L").resize((3000, 2000))
    grad.save(images / "DX_1_BIG" / "slice_0000.png")
    (images / "series.json").write_text(json.dumps([{
        "dir": "DX_1_BIG", "modality": "DX", "plane": "unknown", "slices": 1, "png_written": 1,
        "decode_failures": 0, "spacing": "n/a", "step_mm": None, "burned_in_annotation": False,
    }]), encoding="utf-8")
    c = claim(images, frames=[{"series": "DX_1_BIG", "slice": 0, "label": "whole image"}])
    r, html = build(tmp_path, images, spec(images, claims=[c]), images=images)
    assert r.returncode == 0, r.stdout
    assert max(embedded_images(html)[0].size) <= 1024
    assert "reduced from 3000 x 2000" in html


# ---------------------------------------------------------------- refusing bad findings

def test_a_claim_without_its_limit_is_refused(tmp_path, synthetic_png):
    r, html = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[claim(synthetic_png, limit=None)]))
    assert r.returncode == 2
    assert "claims[1]" in r.stdout and "limit" in r.stdout
    assert html == "", "no page may be written from refused findings"


def test_all_problems_are_listed_at_once(tmp_path, synthetic_png):
    bad = [claim(synthetic_png, limit=""), claim(synthetic_png, source="GUESS")]
    r, _ = build(tmp_path, synthetic_png, spec(synthetic_png, claims=bad))
    assert r.returncode == 2
    assert "claims[1]" in r.stdout and "claims[2]" in r.stdout and "GUESS" in r.stdout
    assert "Traceback" not in r.stdout + r.stderr


@pytest.mark.parametrize("source", ["MODEL", "I SEE"])
def test_a_reading_without_a_frame_is_refused(tmp_path, synthetic_png, source):
    r, html = build(tmp_path, synthetic_png,
                    spec(synthetic_png, claims=[claim(synthetic_png, source=source, frames=[])]))
    assert r.returncode == 2 and "frame" in r.stdout and html == ""


def test_a_frame_without_a_label_is_refused(tmp_path, synthetic_png):
    frame = {"series": series_dirs(synthetic_png)[0], "slice": 5}
    r, _ = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[claim(synthetic_png, frames=[frame])]))
    assert r.returncode == 2 and "label" in r.stdout


def test_a_slice_that_does_not_exist_is_refused(tmp_path, synthetic_png):
    first = series_dirs(synthetic_png)[0]
    frame = {"series": first, "slice": 999, "label": "x"}
    r, _ = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[claim(synthetic_png, frames=[frame])]))
    assert r.returncode == 2 and "999" in r.stdout and first in r.stdout


@pytest.mark.parametrize("name", ["NO_SUCH_SERIES", "../outside", ""])
def test_an_unknown_series_is_refused(tmp_path, synthetic_png, name):
    frame = {"series": name, "slice": 0, "label": "x"}
    r, _ = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[claim(synthetic_png, frames=[frame])]))
    assert r.returncode == 2 and "series" in r.stdout
    assert "Traceback" not in r.stdout + r.stderr


def test_a_report_statement_must_be_a_quote(tmp_path, synthetic_png):
    c = {"title": "Conclusion", "source": "RADIOLOGIST"}
    r, _ = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[c]))
    assert r.returncode == 2 and "quote" in r.stdout


def test_a_quoted_report_statement_needs_no_frames(tmp_path, synthetic_png):
    c = {"title": "Conclusion", "source": "RADIOLOGIST", "quote": "No abnormality in the phantom."}
    r, html = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[c]))
    assert r.returncode == 0, r.stdout
    assert "[RADIOLOGIST]" in html and "No abnormality in the phantom." in html


def test_findings_with_no_claims_are_refused(tmp_path, synthetic_png):
    r, _ = build(tmp_path, synthetic_png, spec(synthetic_png, claims=[]))
    assert r.returncode == 2 and "claims" in r.stdout


def test_a_file_that_is_not_json_is_refused_without_a_traceback(tmp_path, synthetic_png):
    path = tmp_path / "findings.json"
    path.write_text("{ not json", encoding="utf-8")
    r = run_script("make_report.py", path, "--images", synthetic_png, "--out", tmp_path / "r.html")
    assert r.returncode == 2 and "ERROR" in r.stdout
    assert "Traceback" not in r.stdout + r.stderr
    assert not (tmp_path / "r.html").exists()


def test_a_folder_without_series_json_is_refused(tmp_path, synthetic_png):
    r, _ = build(tmp_path, synthetic_png, spec(synthetic_png), images=tmp_path)
    assert r.returncode == 2 and "series.json" in r.stdout


# ---------------------------------------------------------------- the checks, first on the page

def test_without_a_noise_control_a_model_claim_is_marked_unchecked(tmp_path, synthetic_png):
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png))
    assert "NOT RUN" in html
    assert "UNCHECKED" in html
    assert html.index("What was checked") < html.index("A bright round object")


def test_a_failed_noise_control_voids_the_claims_of_that_reader(tmp_path, synthetic_png):
    controls = {"MODEL": {"reader": "fake-vision:1", "noise_control": "failed",
                          "noise_note": "Described findings on noise."}}
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png, controls=controls))
    assert "VOID" in html
    assert "Described findings on noise." in html
    assert "fake-vision:1" in html


def test_a_failed_control_of_one_reader_does_not_void_another(tmp_path, synthetic_png):
    controls = {"MODEL": {"noise_control": "failed"}, "I SEE": {"noise_control": "passed"}}
    claims = [claim(synthetic_png, source="I SEE", title="Own observation")]
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png, claims=claims, controls=controls))
    section = html[html.index('id="claim-1"'):]
    assert "VOID" not in section and "UNCHECKED" not in section


def test_a_passed_noise_control_is_stated_without_alarm(tmp_path, synthetic_png):
    controls = {"MODEL": {"reader": "fake-vision:1", "noise_control": "passed",
                          "suggestibility": "informative"}}
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png, controls=controls))
    section = html[html.index('id="claim-1"'):]
    assert "VOID" not in section and "UNCHECKED" not in section
    assert "noise control passed" in section


def test_a_reader_that_agrees_with_everything_is_flagged(tmp_path, synthetic_png):
    controls = {"MODEL": {"noise_control": "passed", "suggestibility": "agrees_with_everything"}}
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png, controls=controls))
    assert "agreed with a false lead" in html


@pytest.mark.parametrize("controls", [
    {"MODEL": {"noise_control": "fine"}},
    {"MODEL": {"noise_control": "passed", "suggestibility": "great"}},
    {"ORACLE": {"noise_control": "passed"}},
])
def test_unknown_control_values_are_refused(tmp_path, synthetic_png, controls):
    r, _ = build(tmp_path, synthetic_png, spec(synthetic_png, controls=controls))
    assert r.returncode == 2 and "controls" in r.stdout


def test_the_pixel_check_is_measured_not_claimed(tmp_path, synthetic_png):
    """A page built on a noise twin must not exist: the script measures the
    series itself instead of trusting the findings file."""
    noise = tmp_path / "noise"
    r = run_script("make_noise_control.py", synthetic_png, "--out", noise)
    assert r.returncode == 0, r.stdout
    shutil.copy(synthetic_png / "series.json", noise / "series.json")
    r, html = build(tmp_path, synthetic_png, spec(synthetic_png), images=noise)
    assert r.returncode == 2
    assert "NOT A USABLE IMAGING SERIES" in r.stdout
    assert html == ""


def test_the_page_reports_the_measured_pixel_check(tmp_path, synthetic_png):
    _, html = build(tmp_path, synthetic_png, spec(synthetic_png))
    assert "consistent with a real imaging series" in html


def test_a_long_series_is_measured_on_a_run_of_slices_and_the_page_says_how_many(
        synthetic_png, monkeypatch):
    import make_report
    monkeypatch.setattr(make_report, "SANITY_MAX", 4)
    first = series_dirs(synthetic_png)[0]
    total = len(list((synthetic_png / first).glob("slice_*.png")))
    page, _ = make_report.build(spec(synthetic_png), str(synthetic_png))
    assert "4 of %d slices measured" % total in page


def test_series_problems_from_the_conversion_are_carried_onto_the_page(tmp_path, synthetic_png):
    images = tmp_path / "png"
    shutil.copytree(synthetic_png, images)
    manifest = json.loads((images / "series.json").read_text(encoding="utf-8"))
    manifest[0]["spacing"] = "irregular"
    manifest[0]["decode_failures"] = 2
    manifest[0]["burned_in_annotation"] = True
    (images / "series.json").write_text(json.dumps(manifest), encoding="utf-8")
    r, html = build(tmp_path, images, spec(images), images=images)
    assert r.returncode == 0, r.stdout
    assert "IRREGULAR SPACING" in html
    assert "2 slice(s) could not be decoded" in html
    assert "burned into the pixels" in html


# ---------------------------------------------------------------- a starting file

def test_template_gives_findings_that_build(tmp_path, synthetic_png):
    path = tmp_path / "findings.json"
    r = run_script("make_report.py", "--images", synthetic_png, "--template", path)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads(path.read_text(encoding="utf-8"))
    assert s["claims"] and s["claims"][0]["frames"][0]["series"] in series_dirs(synthetic_png)
    out = tmp_path / "report.html"
    r = run_script("make_report.py", path, "--images", synthetic_png, "--out", out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Replace this" in out.read_text(encoding="utf-8")


def test_template_never_overwrites_findings_someone_wrote(tmp_path, synthetic_png):
    path = tmp_path / "findings.json"
    path.write_text("my notes", encoding="utf-8")
    r = run_script("make_report.py", "--images", synthetic_png, "--template", path)
    assert r.returncode == 2 and "exists" in r.stdout
    assert path.read_text(encoding="utf-8") == "my notes"


def test_out_folder_is_created(tmp_path, synthetic_png):
    path = tmp_path / "findings.json"
    path.write_text(json.dumps(spec(synthetic_png)), encoding="utf-8")
    out = tmp_path / "new" / "deeper" / "report.html"
    r = run_script("make_report.py", path, "--images", synthetic_png, "--out", out)
    assert r.returncode == 0 and out.is_file()


def test_findings_and_out_are_required_together(tmp_path, synthetic_png):
    r = run_script("make_report.py", "--images", synthetic_png)
    assert r.returncode == 2 and "ERROR" in r.stdout
    assert "Traceback" not in r.stdout + r.stderr
