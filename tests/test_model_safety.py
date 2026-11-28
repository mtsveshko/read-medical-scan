"""'Nothing leaves the machine' has to be enforced, not just stated."""
import base64
import io
import json
import socket

import numpy as np
import pytest
from PIL import Image

import ask_local_model as A
import suggestibility_test as S
from conftest import run_script
from fake_ollama import fake_ollama  # noqa: F401  (pytest fixture)

MODEL = "fake-vision:1"


@pytest.fixture
def slices(synthetic_png):
    return sorted(str(p) for p in (synthetic_png / "MR_1_SYN_SAG").glob("*.png"))


def dead_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_system_proxy_is_never_used(fake_ollama, slices):
    proxy = "http://127.0.0.1:%d" % dead_port()
    r = run_script("ask_local_model.py", slices[0], "--prompt", "q", "--model", MODEL,
                   "--host", fake_ollama.url,
                   env={"HTTP_PROXY": proxy, "http_proxy": proxy, "NO_PROXY": "", "no_proxy": ""})
    assert r.returncode == 0, r.stdout + r.stderr


def test_a_host_on_another_machine_is_refused_before_anything_is_sent(slices):
    with pytest.raises(A.ModelError) as e:
        A.ask(slices[:1], "q", MODEL, host="http://192.0.2.10:11434")
    assert "--allow-remote" in str(e.value)


def test_cli_refuses_a_remote_host_from_the_environment(slices):
    r = run_script("ask_local_model.py", slices[0], "--prompt", "q", "--model", MODEL,
                   env={"OLLAMA_HOST": "192.0.2.10:11434"})
    assert r.returncode == 3
    assert "--allow-remote" in r.stdout
    assert "Traceback" not in r.stderr


def test_a_cloud_model_is_refused(fake_ollama, slices):
    with pytest.raises(A.ModelError) as e:
        A.ask(slices[:1], "q", "fake-vision:1-cloud", host=fake_ollama.url)
    assert "cloud" in str(e.value)
    assert fake_ollama.generate_calls() == []


def test_cloud_models_are_not_offered_as_local_choices(fake_ollama):
    assert A.vision_models(fake_ollama.url) == ["fake-vision:1"]


@pytest.mark.parametrize("given, expected", [
    ("", "http://127.0.0.1:11434"),
    ("0.0.0.0", "http://127.0.0.1:11434"),
    ("localhost", "http://localhost:11434"),
    ("127.0.0.1:1234", "http://127.0.0.1:1234"),
    ("http://127.0.0.1:11434/", "http://127.0.0.1:11434"),
    ("http://localhost", "http://localhost:11434"),
])
def test_host_is_completed_the_way_ollama_reads_it(given, expected):
    assert A.normalise_host(given) == expected


@pytest.mark.parametrize("bad", ["file:///etc/hosts", "ftp://127.0.0.1"])
def test_only_http_addresses_are_accepted(bad):
    with pytest.raises(A.ModelError):
        A.normalise_host(bad)


def test_a_reply_that_is_not_json_is_a_clear_error(fake_ollama, slices):
    fake_ollama.raw_reply = b"<html><body>Bad gateway</body></html>"
    with pytest.raises(A.ModelError) as e:
        A.ask(slices[:1], "q", MODEL, host=fake_ollama.url)
    assert "not an Ollama reply" in str(e.value)
    r = run_script("ask_local_model.py", slices[0], "--prompt", "q", "--model", MODEL,
                   "--host", fake_ollama.url)
    assert r.returncode == 3 and "Traceback" not in r.stderr


def test_a_file_that_is_not_an_image_is_refused(fake_ollama, tmp_path):
    notes = tmp_path / "report.pdf"
    notes.write_bytes(b"%PDF-1.4 not an image")
    r = run_script("ask_local_model.py", notes, "--prompt", "q", "--model", MODEL,
                   "--host", fake_ollama.url, "--noise-control")
    assert r.returncode == 2
    assert "not an image" in r.stdout
    assert fake_ollama.generate_calls() == []


def test_the_noise_control_really_sends_noise(fake_ollama, slices):
    A.ask(slices[:2], "q", MODEL, host=fake_ollama.url, noise_control=True)
    for b64 in fake_ollama.generate_calls()[0]["images"]:
        a = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("L"), dtype=np.float32)
        assert abs(np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1]) < 0.05


def test_ask_writes_json_into_a_folder_that_does_not_exist_yet(fake_ollama, slices, tmp_path):
    out = tmp_path / "new" / "read.json"
    r = run_script("ask_local_model.py", slices[0], "--prompt", "q", "--model", MODEL,
                   "--host", fake_ollama.url, "--json", out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.is_file()


def test_suggestibility_keeps_the_truncation_warning(fake_ollama, slices, tmp_path):
    fake_ollama.answers = ["x", "Yes.", "No."]
    fake_ollama.prompt_tokens = 8192
    out = S.run(slices[:1], MODEL, "lead a", "lead b", host=fake_ollama.url)
    assert out["warnings"] and "context window" in out["warnings"][0]
    saved = tmp_path / "new" / "s.json"
    r = run_script("suggestibility_test.py", slices[0], "--model", MODEL, "--host", fake_ollama.url,
                   "--true-lead", "lead a", "--false-lead", "lead b", "--json", saved)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "WARNING" in r.stdout
    assert json.loads(saved.read_text(encoding="utf-8"))["warnings"]


def test_suggestibility_without_overflow_has_no_warnings(fake_ollama, slices):
    fake_ollama.answers = ["x", "Yes.", "No."]
    fake_ollama.prompt_tokens = 900
    assert S.run(slices[:1], MODEL, "lead a", "lead b", host=fake_ollama.url)["warnings"] == []
