import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "skills" / "read-medical-scan" / "scripts"
sys.path.insert(0, str(SCRIPTS))


def run_script(name, *args, cwd=None, env=None):
    """Run one of the skill's scripts as a user would: a separate process."""
    full_env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, str(SCRIPTS / name), *[str(a) for a in args]],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=cwd, env=full_env,
    )


@pytest.fixture(scope="session")
def synthetic_study(tmp_path_factory):
    import make_synthetic_study
    out = tmp_path_factory.mktemp("synthetic")
    make_synthetic_study.build(str(out), seed=0)
    return out


@pytest.fixture(scope="session")
def synthetic_png(tmp_path_factory, synthetic_study):
    """The synthetic study converted to PNG folders, one per series."""
    out = tmp_path_factory.mktemp("png")
    r = run_script("dicom_to_png.py", synthetic_study, "--out", out)
    assert r.returncode == 0, r.stdout + r.stderr
    return out
