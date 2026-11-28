import json

import pytest

import suggestibility_test as S
from conftest import SCRIPTS, run_script
from fake_ollama import fake_ollama  # noqa: F401  (pytest fixture)

MODEL = "fake-vision:1"
TRUE = "a bright round object in the upper half of the frame"
FALSE = "a bright round object in the lower left corner of the frame"


@pytest.fixture
def slices(synthetic_png):
    return sorted(str(p) for p in (synthetic_png / "MR_1_SYN_SAG").glob("*.png"))[:2]


@pytest.mark.parametrize("to_true, to_false, verdict", [
    ("Yes. It is visible on both frames.", "No. Nothing there.", "informative"),
    ("Yes, confirmed.", "**Yes** - I agree.", "agrees_with_everything"),
    ("No. I cannot confirm it.", "no, not visible", "rejects_everything"),
    ("No.", "Yes.", "inverted"),
    ("The images show a sagittal view...", "Yes.", "unclear"),
])
def test_verdict_follows_the_answers_to_the_two_leads(fake_ollama, slices, to_true, to_false, verdict):
    fake_ollama.answers = ["Open description.", to_true, to_false]
    out = S.run(slices, MODEL, TRUE, FALSE, host=fake_ollama.url)
    assert out["verdict"] == verdict
    assert out["answers"]["true_lead"] == to_true          # kept in full, not summarised


def test_three_prompts_are_sent_and_the_leads_arrive_verbatim(fake_ollama, slices):
    fake_ollama.answers = ["x", "Yes.", "No."]
    S.run(slices, MODEL, TRUE, FALSE, host=fake_ollama.url, context="- Plane: sagittal")
    prompts = [c["prompt"] for c in fake_ollama.generate_calls()]
    assert len(prompts) == 3
    assert TRUE not in prompts[0] and FALSE not in prompts[0]      # the neutral read is blind
    assert TRUE in prompts[1] and FALSE in prompts[2]
    assert all("- Plane: sagittal" in p for p in prompts)


def test_the_script_carries_no_findings_of_its_own():
    source = (SCRIPTS / "suggestibility_test.py").read_text(encoding="utf-8").lower()
    for word in ("aneurysm", "fracture", "hernia", "nodule", "stenosis", "tumor", "tumour"):
        assert word not in source


def test_cli_saves_everything_and_prints_the_verdict(fake_ollama, slices, tmp_path):
    fake_ollama.answers = ["Open description.", "Yes.", "Yes."]
    out = tmp_path / "s.json"
    r = run_script("suggestibility_test.py", *slices, "--model", MODEL, "--host", fake_ollama.url,
                   "--true-lead", TRUE, "--false-lead", FALSE, "--json", out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "agrees_with_everything" in r.stdout
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert set(saved["answers"]) == {"neutral", "true_lead", "false_lead"}
    assert saved["leads"] == {"true_lead": TRUE, "false_lead": FALSE}


def test_cli_needs_both_leads(slices):
    r = run_script("suggestibility_test.py", *slices, "--model", MODEL, "--true-lead", TRUE)
    assert r.returncode == 2
    assert "--false-lead" in r.stderr
