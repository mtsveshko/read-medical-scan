import base64
import io
import json
import socket

import pytest
from PIL import Image

import ask_local_model as A
from conftest import run_script
from fake_ollama import fake_ollama  # noqa: F401  (pytest fixture)

MODEL = "fake-vision:1"


@pytest.fixture
def slices(synthetic_png):
    folder = synthetic_png / "MR_1_SYN_SAG"
    return sorted(str(p) for p in folder.glob("*.png"))


def test_header_facts_are_stated_before_the_question(fake_ollama, slices):
    fake_ollama.answers = ["I see a bright sphere."]
    out = A.ask(slices[:2], "What do you see?", MODEL, host=fake_ollama.url,
                context="- Plane: sagittal")
    sent = fake_ollama.generate_calls()[0]["prompt"]
    assert sent.index("- Plane: sagittal") < sent.index("What do you see?")
    assert out["answer"] == "I see a bright sphere."
    assert out["image_count"] == 2 and out["noise_control"] is False


def test_default_context_window_grows_with_the_number_of_images(fake_ollama, slices):
    A.ask(slices[:1], "q", MODEL, host=fake_ollama.url)
    A.ask(slices * 3, "q", MODEL, host=fake_ollama.url)          # 36 images
    sizes = [c["options"]["num_ctx"] for c in fake_ollama.generate_calls()]
    assert sizes == [8192, 320 * 36 + 4096]


def test_explicit_context_window_wins(fake_ollama, slices):
    out = A.ask(slices[:1], "q", MODEL, host=fake_ollama.url, num_ctx=32768)
    assert fake_ollama.generate_calls()[0]["options"]["num_ctx"] == 32768
    assert out["num_ctx"] == 32768


def test_noise_control_sends_noise_of_the_same_size_instead_of_the_image(fake_ollama, slices):
    out = A.ask(slices[:3], "q", MODEL, host=fake_ollama.url, noise_control=True)
    sent = fake_ollama.generate_calls()[0]["images"]
    assert out["noise_control"] is True
    assert len(sent) == 3
    for path, b64 in zip(slices, sent):
        original = open(path, "rb").read()
        assert base64.b64decode(b64) != original
        assert Image.open(io.BytesIO(base64.b64decode(b64))).size == Image.open(path).size


def test_real_run_sends_the_files_untouched(fake_ollama, slices):
    A.ask(slices[:1], "q", MODEL, host=fake_ollama.url)
    sent = fake_ollama.generate_calls()[0]["images"][0]
    assert base64.b64decode(sent) == open(slices[0], "rb").read()


def test_a_folder_argument_expands_to_its_images_in_order(synthetic_png):
    files = A.expand_images([str(synthetic_png / "MR_1_SYN_SAG")])
    assert len(files) == 12
    assert files == sorted(files)


def test_model_without_vision_is_refused_before_any_image_is_sent(fake_ollama, slices):
    with pytest.raises(A.ModelError) as e:
        A.ask(slices[:1], "q", "fake-text:1", host=fake_ollama.url)
    assert "vision" in str(e.value)
    assert fake_ollama.generate_calls() == []


def test_unknown_model_error_lists_the_vision_models_that_exist(fake_ollama, slices):
    with pytest.raises(A.ModelError) as e:
        A.ask(slices[:1], "q", "nope:7", host=fake_ollama.url)
    assert "fake-vision:1" in str(e.value)
    assert "fake-text:1" not in str(e.value)


def test_a_full_context_window_is_flagged_as_probable_truncation(fake_ollama, slices):
    fake_ollama.prompt_tokens = 8192
    out = A.ask(slices[:1], "q", MODEL, host=fake_ollama.url)
    assert "context window" in out["warning"]


def test_no_warning_when_the_prompt_fits(fake_ollama, slices):
    fake_ollama.prompt_tokens = 900
    assert "warning" not in A.ask(slices[:1], "q", MODEL, host=fake_ollama.url)


# ---- the command line, as a user runs it

def test_cli_writes_json_and_prints_the_answer(fake_ollama, slices, tmp_path):
    fake_ollama.answers = ["Bright round object, centre."]
    out = tmp_path / "a.json"
    r = run_script("ask_local_model.py", slices[0], "--prompt", "Describe.", "--model", MODEL,
                   "--host", fake_ollama.url, "--json", out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Bright round object" in r.stdout
    assert json.loads(out.read_text(encoding="utf-8"))["answer"] == "Bright round object, centre."


def test_cli_takes_the_model_from_the_environment(fake_ollama, slices):
    r = run_script("ask_local_model.py", slices[0], "--prompt", "q", "--host", fake_ollama.url,
                   env={"SCAN_MODEL": MODEL})
    assert r.returncode == 0, r.stdout + r.stderr


def test_cli_without_a_model_lists_candidates(fake_ollama, slices):
    r = run_script("ask_local_model.py", slices[0], "--prompt", "q", "--host", fake_ollama.url,
                   env={"SCAN_MODEL": ""})
    assert r.returncode == 3
    assert "fake-vision:1" in r.stdout


def test_cli_missing_image_is_exit_code_2(fake_ollama, tmp_path):
    r = run_script("ask_local_model.py", tmp_path / "absent.png", "--prompt", "q",
                   "--model", MODEL, "--host", fake_ollama.url)
    assert r.returncode == 2
    assert "not found" in r.stdout


def test_cli_server_down_is_a_clear_error_not_a_traceback(slices):
    with socket.socket() as s:                    # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    r = run_script("ask_local_model.py", slices[0], "--prompt", "q", "--model", MODEL,
                   "--host", "http://127.0.0.1:%d" % port)
    assert r.returncode == 3
    assert "Ollama" in r.stdout
    assert "Traceback" not in r.stderr
