#!/usr/bin/env python3
"""
ask_local_model.py - send image(s) and a question to a vision model running
locally in Ollama.

Nothing leaves the machine, and the script enforces that rather than assuming
it: system proxies are ignored, a server that is not this machine is refused,
and so is a model that Ollama itself forwards to a cloud service. Pass
--allow-remote only if you have decided the images may leave.

This produces a description to be checked, never a diagnosis. The flags
exist because of specific ways such a read goes wrong:

  --context        Facts the image header already states (modality, plane,
                   sequence, side). A model made to guess them guesses from its
                   training priors and says so with confidence. Keep findings
                   from any report OUT of here unless you deliberately want a
                   non-blind read.
  --noise-control  Sends noise of the same size instead of every image, with
                   the identical prompt. If the answer still describes anatomy,
                   the model is not reading the images.
  --num-ctx        Context window. A long stack silently overflows the default
                   and the earliest images are dropped without any error.

Ask for an open description first ("what do you see?"). A closed clinical
question tends to trigger a normal-report template whatever the pixels show.

Exit codes: 0 ok, 2 bad input (image or output path), 3 server or model problem.

Usage:
  python ask_local_model.py IMAGE_OR_FOLDER [...] --prompt "..." --model NAME
         [--context "..."] [--noise-control] [--num-ctx N] [--json out.json]
         [--host URL] [--allow-remote] [--temperature T] [--system "..."] [--timeout S]

The model can also come from the SCAN_MODEL environment variable, the server
address from OLLAMA_HOST.
"""
import argparse
import base64
import http.client
import io
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_HOST = "http://127.0.0.1:11434"
OLLAMA_PORT = 11434
IMAGE_EXT = (".png", ".jpg", ".jpeg")
TOKENS_PER_IMAGE = 320        # budget used to size the context window
MIN_NUM_CTX = 8192
CLOUD_MODEL = re.compile(r"[:\-]cloud$", re.I)

# No proxy, ever: a request to the local model must not travel through one.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

SYSTEM = (
    "You are assisting a careful reader of medical images. "
    "Describe only what is actually visible in the images. "
    "If the images are unreadable, corrupted, or do not show what the stated study "
    "claims, say that plainly instead of describing anatomy. "
    "Give each observation an explicit confidence (high/moderate/low). "
    "Say what cannot be assessed and why. Never invent measurements. "
    "Do not produce a report template and do not state a diagnosis."
)

CONTEXT_HEADER = "KNOWN FROM THE IMAGE HEADERS (established fact, do not re-derive or contradict):\n"

REMOTE_REFUSAL = ("Images would leave this machine. If that is what you want, pass "
                  "--allow-remote.")


class ModelError(Exception):
    """The server or the model cannot do what was asked."""


def normalise_host(host):
    """Complete an address the way Ollama reads OLLAMA_HOST: no scheme means
    http, no port means 11434, a bind-all address means this machine."""
    host = (host or "").strip().rstrip("/") or DEFAULT_HOST
    if "://" not in host:
        host = "http://" + host
    try:
        parts = urllib.parse.urlsplit(host)
        port = parts.port
    except ValueError as e:
        raise ModelError("cannot read the server address %r: %s" % (host, e)) from e
    if parts.scheme not in ("http", "https"):
        raise ModelError("the server address must start with http:// or https://, got %r" % host)
    name = parts.hostname or "127.0.0.1"
    if name in ("0.0.0.0", "::"):
        name = "127.0.0.1"
    if port is None:
        port = OLLAMA_PORT if parts.scheme == "http" else 443
    if ":" in name:
        name = "[%s]" % name
    return "%s://%s:%d" % (parts.scheme, name, port)


def is_this_machine(host):
    name = (urllib.parse.urlsplit(host).hostname or "").lower()
    return name in ("localhost", "::1") or name.startswith("127.")


def _call(host, path, payload=None, timeout=60):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(host + path, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")[:400]
        except Exception:
            body = ""
        raise ModelError("Ollama at %s answered HTTP %d on %s: %s" % (host, e.code, path, body)) from e
    except (ValueError, http.client.HTTPException) as e:
        raise ModelError("the server at %s sent something that is not an Ollama reply on %s "
                         "(%s). Is this address really Ollama?" % (host, path, type(e).__name__)) from e
    except TimeoutError as e:
        raise ModelError("Ollama at %s did not answer within %d s. A long stack on a slow "
                         "machine can need a larger --timeout." % (host, timeout)) from e
    except (urllib.error.URLError, OSError) as e:
        if "timed out" in str(getattr(e, "reason", e)):
            raise ModelError("Ollama at %s did not answer within %d s. A long stack on a slow "
                             "machine can need a larger --timeout." % (host, timeout)) from e
        raise ModelError("cannot reach Ollama at %s (%s). Is it running? Start it and try again."
                         % (host, getattr(e, "reason", e))) from e


def vision_models(host):
    """Names of installed LOCAL models that advertise the vision capability."""
    out = []
    for m in _call(host, "/api/tags").get("models", []):
        name = m.get("name", "")
        if CLOUD_MODEL.search(name):
            continue
        try:
            info = _call(host, "/api/show", {"model": name})
        except ModelError:
            continue
        if "vision" in (info.get("capabilities") or []) and not _forwards_elsewhere(info):
            out.append(name)
    return out


def _forwards_elsewhere(info):
    return bool(info.get("remote_host") or info.get("remote_model"))


def check_model(host, model, allow_remote=False):
    if CLOUD_MODEL.search(model) and not allow_remote:
        raise ModelError("model %r is a cloud model: Ollama forwards it to a remote service. %s"
                         % (model, REMOTE_REFUSAL))
    try:
        info = _call(host, "/api/show", {"model": model})
    except ModelError as e:
        if "HTTP 404" not in str(e):
            raise
        raise ModelError("model %r is not installed in Ollama at %s. Vision models available: %s"
                         % (model, host, ", ".join(vision_models(host)) or "none")) from e
    if _forwards_elsewhere(info) and not allow_remote:
        raise ModelError("model %r is forwarded by Ollama to a remote service. %s"
                         % (model, REMOTE_REFUSAL))
    caps = info.get("capabilities")
    # /api/tags is not reliable about vision; /api/show is the authority.
    if caps is not None and "vision" not in caps:
        raise ModelError("model %r has no vision capability (it reports: %s) - it would answer "
                         "without seeing the images" % (model, ", ".join(caps) or "none"))


def expand_images(paths):
    """Files stay as given; a folder becomes its images in name order."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            out.extend(os.path.join(p, n) for n in sorted(os.listdir(p))
                       if n.lower().endswith(IMAGE_EXT))
        else:
            out.append(p)
    return out


def check_inputs(images, json_out=""):
    """Problems with the inputs, as a message for the user, or '' when fine.
    Also makes sure the folder for the JSON output exists - before the model
    is asked anything, so an answer is never lost to a missing folder."""
    missing = [p for p in images if not os.path.isfile(p)]
    if missing or not images:
        return "image not found: " + ("; ".join(missing) or "no images in the given folder")
    wrong = [p for p in images if not p.lower().endswith(IMAGE_EXT)]
    if wrong:
        return ("not an image (expected .png, .jpg or .jpeg - convert DICOM with "
                "dicom_to_png.py first): " + "; ".join(wrong))
    if json_out:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
        except OSError as e:
            return "cannot create the folder for --json: %s" % e
    return ""


def _noise_twin(path, rng):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, size=(h, w), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def ask(images, prompt, model, host=DEFAULT_HOST, context="", system=None, num_ctx=0,
        temperature=0.1, noise_control=False, timeout=600, noise_seed=0, allow_remote=False):
    """One question about a set of images. Returns a dict with the answer and
    everything needed to reproduce the call."""
    host = normalise_host(host)
    if not is_this_machine(host) and not allow_remote:
        raise ModelError("the server %s is not this machine. %s" % (host, REMOTE_REFUSAL))
    check_model(host, model, allow_remote)

    if noise_control:
        import numpy as np
        rng = np.random.default_rng(noise_seed)
        blobs = [_noise_twin(p, rng) for p in images]
    else:
        blobs = [open(p, "rb").read() for p in images]

    if not num_ctx:
        num_ctx = max(MIN_NUM_CTX, TOKENS_PER_IMAGE * len(images) + 4096)
    full_prompt = (CONTEXT_HEADER + context.strip() + "\n\n" + prompt) if context.strip() else prompt

    body = _call(host, "/api/generate", {
        "model": model,
        "system": system or SYSTEM,
        "prompt": full_prompt,
        "images": [base64.b64encode(b).decode("ascii") for b in blobs],
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": num_ctx},
    }, timeout=timeout)

    result = {
        "model": model,
        "image_count": len(images),
        "images": [os.path.basename(p) for p in images],
        "noise_control": bool(noise_control),
        "context": context,
        "prompt": prompt,
        "answer": body.get("response", ""),
        "num_ctx": num_ctx,
        "prompt_tokens": body.get("prompt_eval_count"),
    }
    used = result["prompt_tokens"]
    if used is not None and used >= 0.98 * num_ctx:
        result["warning"] = ("the prompt filled the context window (%d of %d tokens): the earliest "
                             "images were probably dropped. Raise --num-ctx or send fewer images."
                             % (used, num_ctx))
    return result


def main():
    ap = argparse.ArgumentParser(description="Ask a local Ollama vision model about image(s).")
    ap.add_argument("images", nargs="+", help="image files and/or folders of images")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--model", default=os.environ.get("SCAN_MODEL", ""))
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", DEFAULT_HOST))
    ap.add_argument("--allow-remote", action="store_true",
                    help="permit a server on another machine or a cloud model: "
                         "the images WILL leave this computer")
    ap.add_argument("--context", default="", help="technical facts from the image header")
    ap.add_argument("--system", default="")
    ap.add_argument("--num-ctx", dest="num_ctx", type=int, default=0,
                    help="context window (default: sized from the number of images)")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--noise-control", action="store_true",
                    help="send same-size noise instead of every image")
    ap.add_argument("--json", dest="json_out", default="")
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    images = expand_images(args.images)
    problem = check_inputs(images, args.json_out)
    if problem:
        print("ERROR: " + problem)
        return 2
    try:
        host = normalise_host(args.host)
        if not args.model:
            if not is_this_machine(host) and not args.allow_remote:
                raise ModelError("the server %s is not this machine. %s" % (host, REMOTE_REFUSAL))
            print("ERROR: no model given. Pass --model or set SCAN_MODEL. "
                  "Vision models in Ollama at %s: %s"
                  % (host, ", ".join(vision_models(host)) or "none"))
            return 3
        result = ask(images, args.prompt, args.model, host=host, context=args.context,
                     system=args.system or None, num_ctx=args.num_ctx,
                     temperature=args.temperature, noise_control=args.noise_control,
                     timeout=args.timeout, allow_remote=args.allow_remote)
    except ModelError as e:
        print("ERROR: %s" % e)
        return 3

    if args.noise_control:
        print("[NOISE CONTROL - the model was shown noise, not the images]")
    print(result["answer"])
    if "warning" in result:
        print("")
        print("WARNING: " + result["warning"])
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
        print("")
        print("WROTE " + args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
