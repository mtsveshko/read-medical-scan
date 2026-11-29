"""The documents must describe the tools that exist, with the flags they have."""
import re
import shlex
import subprocess
import sys

import pytest

from conftest import REPO, SCRIPTS, run_script

README = REPO / "README.md"
SKILL = REPO / "skills" / "read-medical-scan" / "SKILL.md"
PITFALLS = REPO / "docs" / "pitfalls.md"
DOCS = [README, SKILL, PITFALLS, REPO / "CONTRIBUTING.md", REPO / "docs" / "results" / "README.md",
        REPO / "docs" / "prereg-template.md"]

USER_SCRIPTS = sorted(p.name for p in SCRIPTS.glob("*.py") if p.name != "dicomlib.py")


def code_lines(path):
    """Lines inside fenced code blocks, with backslash continuations joined."""
    out, inside, pending = [], False, ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("```"):
            inside = not inside
            pending = ""
        elif inside:
            pending += line.strip()
            if pending.endswith("\\"):
                pending = pending[:-1] + " "
                continue
            out.append(pending)
            pending = ""
    return out


def commands(path):
    """(script name, full line) for every command line that runs one of our scripts."""
    found = []
    for line in code_lines(path):
        m = re.search(r"([\w-]+\.py)", line)
        if m and line.startswith(("python", "$PY")):
            found.append((m.group(1), line))
    return found


@pytest.fixture(scope="module")
def help_text():
    return {name: run_script(name, "--help").stdout for name in USER_SCRIPTS}


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_document_exists(doc):
    assert doc.is_file()


@pytest.mark.parametrize("doc", [README, SKILL], ids=lambda p: p.name)
def test_documented_commands_use_real_scripts_and_real_flags(doc, help_text):
    cmds = commands(doc)
    assert cmds, "no commands found in %s" % doc.name
    for script, line in cmds:
        assert script in help_text, "%s mentions a script that does not exist: %s" % (doc.name, script)
        for flag in re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", line):
            assert flag in help_text[script], "%s: %s has no flag %s" % (doc.name, script, flag)


def test_every_script_is_documented_in_the_skill():
    text = SKILL.read_text(encoding="utf-8")
    for name in USER_SCRIPTS:
        assert name in text, "SKILL.md never mentions " + name


def test_pitfalls_only_point_at_scripts_that_exist():
    for name in set(re.findall(r"`([\w-]+\.py)`", PITFALLS.read_text(encoding="utf-8"))):
        assert (SCRIPTS / name).is_file(), "pitfalls.md points at a missing script: " + name


def test_readme_carries_the_single_responsibility_line():
    assert "Use at your own risk" in README.read_text(encoding="utf-8")


def test_the_stated_aim_is_understanding_and_better_questions_not_a_second_opinion():
    readme = " ".join(README.read_text(encoding="utf-8").split())
    intro = readme[:readme.index("## Start with your own scan")]
    assert "What it is for" in intro
    assert "questions" in intro and "not a second opinion" in intro
    skill = " ".join(SKILL.read_text(encoding="utf-8").split())
    role = skill[skill.index("## What you are here to do"):skill.index("## Who is speaking")]
    assert "not a second opinion" in role and "questions" in role
    for doc in (README, SKILL, REPO / ".claude-plugin" / "plugin.json"):
        text = doc.read_text(encoding="utf-8").lower().replace("not a second opinion", "")
        assert "second opinion" not in text and "second-opinion" not in text, doc.name
        assert "second reader" not in text, doc.name


def test_readme_says_what_the_project_is_not_before_any_instruction():
    text = " ".join(README.read_text(encoding="utf-8").split())
    intro = text[:text.index("## Start with your own scan")]
    assert "Not a medical device" in intro and "not medical advice" in intro
    assert "does not replace a radiologist or your doctor" in intro


def test_skill_has_the_frontmatter_claude_code_needs():
    head = SKILL.read_text(encoding="utf-8").split("---")
    assert head[0] == "" and len(head) >= 3
    assert re.search(r"^name: read-medical-scan$", head[1], re.M)
    assert re.search(r"^description: .{40,}$", head[1], re.M)


def test_readme_starts_from_the_readers_own_scan():
    """The synthetic study is a way to try the tools, not the point of them."""
    text = README.read_text(encoding="utf-8")
    own = text.index("## Start with your own scan")
    synthetic = text.index("## Try it without a scan")
    assert own < synthetic
    assert "make_report.py" in text[own:synthetic]
    assert "<study folder>" in text[own:synthetic]


def test_readme_presents_the_skill_as_working_with_any_assistant():
    text = README.read_text(encoding="utf-8")
    intro = text[:text.index("## Start with your own scan")]
    assert "ChatGPT" in intro and "Claude" in intro
    assert "skill for Claude Code" not in text


@pytest.mark.parametrize("doc", [README, SKILL], ids=lambda p: p.name)
def test_documents_do_not_promise_more_privacy_than_the_scripts_give(doc):
    """The scripts send nothing. A cloud assistant that opens an image does."""
    text = " ".join(doc.read_text(encoding="utf-8").split())      # ignore line wrapping
    assert "goes to its provider" in text or "goes to your provider" in text
    assert "no image leaves the machine" not in text
    assert "Nothing leaves your machine" not in text


def test_try_it_block_runs_end_to_end_without_a_model(tmp_path):
    """Run the README's trial block exactly as printed. Every line succeeds
    except the check of the noise twin, which must reject it; the block ends
    with a report page on disk."""
    text = README.read_text(encoding="utf-8")
    block = re.search(r"## Try it without a scan.*?```bash\n(.*?)```", text, re.S).group(1)
    lines = [l for l in block.splitlines() if l.strip() and not l.strip().startswith("#")]
    assert len(lines) >= 6
    rejected = 0
    for line in lines:
        parts = shlex.split(line)
        assert parts[0] == "python"
        script = REPO / parts[1]
        assert script.is_file(), parts[1]
        r = subprocess.run([sys.executable, str(script), *parts[2:]], cwd=tmp_path,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if script.name == "series_sanity.py" and "work/noise" in line:
            assert r.returncode == 2, "the noise twin must be rejected by series_sanity.py"
            rejected += 1
        else:
            assert r.returncode == 0, line + "\n" + r.stdout + r.stderr
    assert rejected == 1
    assert (tmp_path / "work" / "report.html").is_file()


def test_field_report_form_asks_for_words_not_pictures():
    form = (REPO / ".github" / "ISSUE_TEMPLATE" / "field-report.md").read_text(encoding="utf-8")
    assert "no real patient data" in form
    assert "report page" in form, "the form must say the page with images is not to be attached"
    for question in ("What kind of study", "Which model", "What the checks said",
                     "Where the skill let you down"):
        assert question in form


STORIES = REPO / "docs" / "stories.md"


def test_stories_page_links_out_and_vouches_for_nothing():
    """Stories live on their authors' own pages. Here there is only a link,
    and a link is not an endorsement."""
    text = " ".join(STORIES.read_text(encoding="utf-8").split())
    assert "written by their authors" in text
    assert "not an endorsement" in text
    assert "own study" in text and "not an advertisement" in text
    assert "did not help" in text, "stories of failure must be invited too"
    assert "first request" in text, "a link is removed when its author asks"


def test_readme_and_contributing_point_at_the_stories_page():
    readme = README.read_text(encoding="utf-8")
    assert "## Stories" in readme and "docs/stories.md" in readme
    assert readme.index("## Tell us how it went") < readme.index("## Stories") < readme.index("## License")
    assert "docs/stories.md" in (REPO / "CONTRIBUTING.md").read_text(encoding="utf-8")


def test_story_link_form_asks_whose_story_it_is():
    form = (REPO / ".github" / "ISSUE_TEMPLATE" / "story-link.md").read_text(encoding="utf-8")
    assert "my own study" in form
    assert "no real patient data" in form
    assert "Link" in form


def test_contributing_puts_a_field_report_first():
    text = (REPO / "CONTRIBUTING.md").read_text(encoding="utf-8")
    looking = text[text.index("## What we are looking for"):]
    assert looking.index("How it went on your own scan") < looking.index("A result on another model")


def test_skill_says_what_the_reader_does_before_what_it_must_not():
    text = SKILL.read_text(encoding="utf-8")
    role = text.index("## What you are here to do")
    assert role < text.index("## Step 1") < text.index("## Never")
    assert "independent" in text[role:text.index("## Step 1")]


def test_skill_reads_blind_first_and_checks_statements_second():
    """Describe before you are told anything; then treat every earlier
    description - the report's, the model's, your own - as a claim to test."""
    text = " ".join(SKILL.read_text(encoding="utf-8").split())
    blind, report, check, after = (text.index("## Step %d" % n) for n in (4, 5, 6, 7))
    first = text[blind:report]
    assert "blind" in first.lower()
    assert "before you open the report" in first
    assert "blind_read.md" in first
    second = text[check:after]
    for verdict in ("seen on these frames", "not seen on these frames", "cannot be judged"):
        assert verdict in second
    assert "a claim to test" in second
    assert "not a refutation" in second


def test_skill_lets_the_person_choose_a_frontier_reader_under_the_same_controls():
    """A frontier model may be the reader. It is still shown noise, still read
    blind in a fresh context, and the images leave only if the person says so."""
    text = " ".join(SKILL.read_text(encoding="utf-8").split())
    first = text[text.index("## Step 4"):text.index("## Step 5")]
    assert "frontier model" in first
    assert "fresh context" in first
    assert "make_noise_control.py" in first
    assert "the person decides" in first
    second = text[text.index("## Step 6"):text.index("## Step 7")]
    assert "three fresh contexts" in second


def test_readme_offers_a_local_and_a_frontier_reader():
    text = " ".join(README.read_text(encoding="utf-8").split())
    section = text[text.index("## Asking a model"):text.index("## Try it without a scan")]
    assert "frontier model" in section and "provider" in section
    assert "ask_local_model.py" in section


def test_skill_requires_the_limit_and_honest_controls_on_the_page():
    text = SKILL.read_text(encoding="utf-8")
    page = text[text.index("## Step 9"):]
    assert "make_report.py" in page
    assert "limit" in page
    assert "never write" in page.lower() and "passed" in page
