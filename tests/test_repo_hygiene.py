"""The repository must never carry patient data or machine-specific paths."""
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

FORBIDDEN_SUFFIXES = {
    ".dcm", ".dicom", ".nii", ".zip", ".png", ".jpg", ".jpeg", ".npy", ".pkl", ".pdf",
    ".html", ".htm",        # a report page carries the images of a study inside it
}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".yml", ".yaml", ".json", ".toml", ".cfg", ".ini", ""}

# A home directory followed by an account name, or any Windows drive path:
# both say something about the machine a file was written on.
USER_PATH = re.compile(r"(?i)(?:/users/|/home/)[a-z0-9._-]+|(?<![a-z])[a-z]:\\[^\s\\]")


def tracked_and_untracked_files():
    """Every file git would add: tracked plus untracked-but-not-ignored."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=REPO, capture_output=True, check=True,
    ).stdout.decode("utf-8")
    return [REPO / p for p in out.split("\0") if p]


def test_no_forbidden_file_types():
    # Ignored local outputs are fine; anything git tracks or would add is not.
    bad = [str(p.relative_to(REPO)) for p in tracked_and_untracked_files()
           if p.suffix.lower() in FORBIDDEN_SUFFIXES or p.name.upper() == "DICOMDIR"]
    assert bad == [], "medical data or binary artefacts in the repository: %s" % bad


def test_repository_text_is_plain_ascii():
    """Plain ASCII text only: no smart quotes or other non-ASCII characters."""
    hits = []
    for p in tracked_and_untracked_files():
        if p.suffix.lower() not in TEXT_SUFFIXES or not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for n, line in enumerate(text.splitlines(), 1):
            if not line.isascii():
                hits.append("%s:%d" % (p.relative_to(REPO), n))
    assert hits == [], "non-ASCII text at: %s" % hits


def test_no_absolute_user_paths():
    hits = []
    for p in tracked_and_untracked_files():
        if p.suffix.lower() not in TEXT_SUFFIXES or not p.is_file():
            continue
        if p.resolve() == Path(__file__).resolve():
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if USER_PATH.search(line):
                hits.append("%s:%d" % (p.relative_to(REPO), n))
    assert hits == [], "machine-specific paths: %s" % hits
