#!/usr/bin/env python3
"""
make_report.py - one local page where every claim about a study sits next to
the frames it rests on.

A reading that arrives as a wall of text cannot be checked. This page puts, for
each claim: the frames (each captioned with what it shows and which slice it
is), who is speaking ([RADIOLOGIST], [MODEL], [I SEE], [HISTORY]), what was
observed, what it may mean, what else could explain it, and where the
conclusion stops. The checks come first on the page: whether the pixels are a
real series (measured here, not taken on trust), and what the noise control and
the suggestibility test said about each reader.

A well laid out page is more convincing than it deserves to be. That is why a
claim by a reader with no passed noise control is stamped on the page, and why
a reading without its "limit" is refused.

Input: a findings file (JSON, written by you or your agent) and the image
folder that dicom_to_png.py produced. Output: a single HTML file with the
images inside it. It loads nothing from the network. It contains images from
the study: keep it on your own machine.

Findings file:
  {
    "title": "...",
    "controls": {
      "MODEL": {"reader": "<model name>",
                "noise_control": "passed | failed | not_run", "noise_note": "...",
                "suggestibility": "informative | agrees_with_everything | rejects_everything
                                   | inverted | unclear | not_run",
                "suggestibility_note": "..."},
      "I SEE": { ...the same keys... }
    },
    "claims": [
      {"title": "...", "source": "MODEL", "confidence": "low | medium | high",
       "pass": "blind | informed",                   blind = made before the report or any
                                                     lead was seen; informed = after
       "frames": [{"series": "<series folder>", "slice": 5, "label": "what this frame shows",
                   "box": [x0, y0, x1, y1]}],        box is optional, fractions of the frame
       "observation": "...", "meaning": "...", "alternative": "...", "limit": "..."},
      {"title": "...", "source": "I SEE", "pass": "informed", "confidence": "...",
       "about": "the statement being checked, quoted",
       "verdict": "seen | not_seen | cannot_judge", second pass: one earlier statement
       "frames": [...], "observation": "...", "limit": "..."},      checked on the frames
      {"title": "...", "source": "RADIOLOGIST", "quote": "verbatim text of the report"}
    ],
    "cannot_assess": ["..."],
    "questions": ["..."],
    "labels": {"limit": "..."}                       optional: translate the headings
  }

"noise_control": "passed" means the reader, given noise with the identical
prompt, did not describe findings.

Exit codes: 0 ok, 2 bad input or refused findings.

Usage:
  python make_report.py --images <png folder> --template <findings.json>
  python make_report.py <findings.json> --images <png folder> --out <report.html>
"""
import argparse
import base64
import html
import io
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import series_sanity  # noqa: E402

SOURCES = ("RADIOLOGIST", "MODEL", "I SEE", "HISTORY")
READERS = ("MODEL", "I SEE")                 # sources whose claims come from looking at pixels
CONFIDENCE = ("low", "medium", "high")
PASSES = ("blind", "informed")               # before / after the report or any lead was seen
VERDICTS = ("seen", "not_seen", "cannot_judge")
NOISE = ("passed", "failed", "not_run")
SUGGESTIBILITY = ("informative", "agrees_with_everything", "rejects_everything", "inverted",
                  "unclear", "not_run")
MAX_SIDE = 1024                              # larger frames are reduced on the page
SANITY_MAX = 80                              # slices measured per series
BOX_COLOUR = (255, 200, 0)
PIXELS_MAY_NAME_PATIENT = {"US", "SC", "OT"}
SERIES_NAME = re.compile(r"[A-Za-z0-9._-]+")

LABELS = {
    "not_diagnosis": "This is not a diagnosis. Use at your own risk.",
    "intro": "Each claim below is shown with the frames it rests on, who is speaking, and "
             "where the conclusion stops. Read the checks first.",
    "checks": "What was checked before reading",
    "check": "Check",
    "result": "Result",
    "pixels": "The pixels are a real series",
    "pixels_ok": "consistent with a real imaging series",
    "slices_measured": "slices measured",
    "noise_control": "Noise control",
    "suggestibility": "Suggestibility test",
    "passed": "PASSED",
    "failed": "FAILED",
    "not_run": "NOT RUN",
    "noise_passed_note": "given noise with the same prompt, the reader did not describe findings",
    "noise_failed_note": "given noise with the same prompt, the reader described findings",
    "noise_not_run_note": "nothing shows that this reader looks at the images",
    "stamp_void": "VOID - this reader described findings on noise; nothing it says about the "
                  "real images carries weight",
    "stamp_unchecked": "UNCHECKED - no noise control was run for this reader",
    "stamp_passed": "noise control passed",
    "sugg_informative": "the reader accepted the true lead and rejected the false one",
    "sugg_agrees_with_everything": "this reader agreed with a false lead: its agreement means little",
    "sugg_rejects_everything": "this reader rejected a true lead: its disagreement means little",
    "sugg_inverted": "this reader rejected the true lead and accepted the false one",
    "sugg_unclear": "the suggestibility test gave no clear answer",
    "v_informative": "informative",
    "v_agrees_with_everything": "agrees with everything",
    "v_rejects_everything": "rejects everything",
    "v_inverted": "inverted",
    "v_unclear": "unclear",
    "pass_blind": "blind read - made before the report or any lead was seen",
    "pass_informed": "read after the report",
    "p_blind": "blind",
    "p_informed": "informed",
    "about": "Statement being checked",
    "verdict_seen": "seen on these frames",
    "verdict_not_seen": "not seen on these frames - which is not a refutation",
    "verdict_cannot_judge": "cannot be judged from this study",
    "c_low": "low",
    "c_medium": "medium",
    "c_high": "high",
    "study": "The study",
    "series": "Series",
    "modality": "Modality",
    "plane": "Plane",
    "slices": "Slices",
    "step": "Step, mm",
    "notes": "Notes",
    "irregular": "IRREGULAR SPACING - slices may be missing",
    "decode_failures": "slice(s) could not be decoded",
    "burned": "this kind of image often has patient details burned into the pixels",
    "summary": "Summary",
    "claim": "Claim",
    "source": "Source",
    "confidence": "Confidence",
    "observation": "Observation",
    "meaning": "What it may mean",
    "alternative": "Alternative explanation",
    "limit": "Limit of this conclusion",
    "quote": "Quoted from the report",
    "slice": "slice",
    "of": "of",
    "reduced": "reduced from",
    "marked": "the marked area is where the reader says it looked, not a measurement",
    "cannot_assess": "What cannot be assessed",
    "questions": "Questions for the doctor",
    "resolution": "The frames on this page are reduced copies for orientation. They are not "
                  "diagnostic quality, and enlarging them shows no new detail.",
    "privacy": "This file contains images from the study. Keep it on your own machine. Do not "
               "post it, attach it to an issue or paste it into a chat unless you have decided "
               "that these images may leave your computer.",
}

CSS = """
:root{--bg:#f3f1ec;--paper:#fffefb;--ink:#1b1a18;--muted:#6a655d;--line:#d8d3c9;
--accent:#3d5a80;--soft:#eaf0f6;--ok:#2f6243;--okbg:#e8f2ea;--warn:#8a5a0b;--warnbg:#f8efdc;
--bad:#8c2f2f;--badbg:#f7e4e2;--dark:#161514}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 "Segoe UI",Arial,sans-serif}
header{background:var(--dark);color:#f4f0e8;padding:52px 24px 40px}
header>div,main{max-width:1000px;margin:auto}
h1,h2{font-family:Georgia,serif;line-height:1.18;margin-top:0}
h1{font-size:2.5rem;margin-bottom:.4em}h2{font-size:1.7rem;margin-bottom:.5em}
h3{font-size:.8rem;letter-spacing:.08em;text-transform:uppercase;color:var(--accent);margin:0 0 .5em}
.risk{font-weight:600;color:#f1d38a}.dek{color:#c9c2b7;max-width:760px}
main{background:var(--paper);padding:40px 56px 64px}
section{padding:34px 0;border-top:1px solid var(--line)}section:first-child{border-top:0;padding-top:0}
p{margin:.5em 0 .9em}
table{border-collapse:collapse;width:100%;font-size:.94rem}
th,td{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:9px 8px}
th{color:var(--muted);font-size:.78rem;text-transform:uppercase;letter-spacing:.05em}
.marker{font:600 .8rem Consolas,monospace;padding:2px 7px;border-radius:3px;background:var(--soft);
color:var(--accent);white-space:nowrap}
.meta{font:.82rem Consolas,monospace;color:var(--muted)}
.stamp{display:block;margin:10px 0;padding:10px 14px;border-left:4px solid var(--line);font-size:.93rem}
.ok{border-color:var(--ok);background:var(--okbg);color:var(--ok)}
.warn{border-color:var(--warn);background:var(--warnbg);color:var(--warn)}
.bad{border-color:var(--bad);background:var(--badbg);color:var(--bad);font-weight:600}
.verdict{border-color:var(--accent);background:var(--soft);color:var(--ink);font-weight:600}
td.ok,td.warn,td.bad{border-left:0;font-weight:600}
.frames{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin:18px 0}
figure{margin:0}
figure img{display:block;width:100%;height:auto;background:#111;border-radius:4px}
figcaption{font-size:.9rem;margin-top:7px}
figcaption b{display:block}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:16px 0}
.card{border:1px solid var(--line);padding:14px 16px;background:#fbfaf6}
.card.limit{border-color:var(--warn);background:var(--warnbg)}
blockquote{margin:14px 0;padding:12px 18px;border-left:4px solid var(--accent);background:var(--soft)}
li{margin:.35em 0}
footer{color:var(--muted);font-size:.9rem;padding-top:26px;border-top:1px solid var(--line)}
@media(max-width:760px){main{padding:28px 16px}.cards{grid-template-columns:1fr}}
@media print{body{background:#fff;font-size:11pt}main{padding:0;max-width:none}
figure,.cards,.stamp{break-inside:avoid}}
"""


class SpecError(Exception):
    """The findings cannot be turned into a page. `problems` lists every reason."""

    def __init__(self, problems):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def esc(text):
    return html.escape(str(text), quote=True)


def para(text):
    blocks = [b for b in re.split(r"\n\s*\n", str(text).strip()) if b.strip()]
    return "".join("<p>%s</p>" % esc(b).replace("\n", "<br>") for b in blocks)


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def load_manifest(images_dir):
    path = os.path.join(images_dir, "series.json")
    if not os.path.isfile(path):
        raise SpecError(["no series.json in %s - give the folder that dicom_to_png.py wrote"
                         % images_dir])
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        raise SpecError(["series.json could not be read: %s" % e])
    if not isinstance(data, list):
        raise SpecError(["series.json is not a list of series"])
    return {str(s.get("dir", "")): s for s in data if isinstance(s, dict) and s.get("dir")}


def slice_files(images_dir, series):
    folder = os.path.join(images_dir, series)
    return sorted(n for n in os.listdir(folder) if n.lower().endswith(series_sanity.IMAGE_EXT))


def _check_box(box):
    if not (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)):
        return "box must be four numbers [x0, y0, x1, y1], each a fraction of the frame"
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return "box must lie inside the frame with x0 < x1 and y0 < y1 (fractions from 0 to 1)"
    return ""


def validate(spec, images_dir, manifest):
    """Every reason the findings cannot become a page, as a list of strings."""
    problems = []
    if not isinstance(spec, dict):
        return ["the findings file must hold one JSON object"]
    if not _text(spec.get("title")):
        problems.append("title: missing")

    labels = spec.get("labels", {})
    if not isinstance(labels, dict):
        problems.append("labels: must be an object")
    else:
        for key in labels:
            if key not in LABELS:
                problems.append("labels: unknown key %r" % key)

    controls = spec.get("controls", {})
    if not isinstance(controls, dict):
        problems.append("controls: must be an object")
        controls = {}
    for who, ctrl in controls.items():
        if who not in READERS:
            problems.append("controls: unknown reader %r (use %s)" % (who, " or ".join(READERS)))
            continue
        if not isinstance(ctrl, dict):
            problems.append("controls[%s]: must be an object" % who)
            continue
        if ctrl.get("noise_control", "not_run") not in NOISE:
            problems.append("controls[%s].noise_control: %r is not one of %s"
                            % (who, ctrl.get("noise_control"), ", ".join(NOISE)))
        if ctrl.get("suggestibility", "not_run") not in SUGGESTIBILITY:
            problems.append("controls[%s].suggestibility: %r is not one of %s"
                            % (who, ctrl.get("suggestibility"), ", ".join(SUGGESTIBILITY)))

    for key in ("cannot_assess", "questions"):
        value = spec.get(key, [])
        if not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
            problems.append("%s: must be a list of texts" % key)

    claims = spec.get("claims")
    if not (isinstance(claims, list) and claims):
        problems.append("claims: at least one claim is needed")
        return problems

    for n, claim in enumerate(claims, 1):
        at = "claims[%d]" % n
        if not isinstance(claim, dict):
            problems.append("%s: must be an object" % at)
            continue
        if not _text(claim.get("title")):
            problems.append("%s: title is missing" % at)
        source = claim.get("source")
        if source not in SOURCES:
            problems.append("%s: source %r is not one of %s" % (at, source, ", ".join(SOURCES)))
            continue
        frames = claim.get("frames", [])
        if not isinstance(frames, list):
            problems.append("%s: frames must be a list" % at)
            frames = []
        if source == "RADIOLOGIST":
            if not _text(claim.get("quote")):
                problems.append("%s: a [RADIOLOGIST] statement needs \"quote\" - the verbatim "
                                "text of the report, not a paraphrase" % at)
        elif source == "HISTORY":
            if not _text(claim.get("observation")):
                problems.append("%s: observation is missing" % at)
        else:
            if not frames:
                problems.append("%s: a [%s] claim needs at least one frame - a reading that "
                                "cannot be pointed at cannot be checked" % (at, source))
            if not _text(claim.get("observation")):
                problems.append("%s: observation is missing" % at)
            if not _text(claim.get("limit")):
                problems.append("%s: limit is missing - say where this conclusion stops" % at)
            if claim.get("confidence") not in CONFIDENCE:
                problems.append("%s: confidence %r is not one of %s"
                                % (at, claim.get("confidence"), ", ".join(CONFIDENCE)))
            if claim.get("pass") not in PASSES:
                problems.append("%s: pass %r is not one of %s - say whether this reading was "
                                "made before the report or any lead was seen (blind) or after"
                                % (at, claim.get("pass"), ", ".join(PASSES)))
            if "verdict" in claim:
                if claim["verdict"] not in VERDICTS:
                    problems.append("%s: verdict %r is not one of %s"
                                    % (at, claim["verdict"], ", ".join(VERDICTS)))
                if not _text(claim.get("about")):
                    problems.append("%s: a verdict needs \"about\" - the statement being "
                                    "checked, quoted" % at)
                if claim.get("pass") == "blind":
                    problems.append("%s: a verdict checks an earlier statement, so the pass "
                                    "must be \"informed\", not \"blind\"" % at)
        for m, frame in enumerate(frames, 1):
            fat = "%s.frames[%d]" % (at, m)
            if not isinstance(frame, dict):
                problems.append("%s: must be an object" % fat)
                continue
            series = frame.get("series")
            if not (isinstance(series, str) and SERIES_NAME.fullmatch(series)
                    and series in manifest
                    and os.path.isdir(os.path.join(images_dir, series))):
                problems.append("%s: unknown series %r. Series in this folder: %s"
                                % (fat, series, ", ".join(sorted(manifest)) or "none"))
                continue
            index = frame.get("slice")
            name = "slice_%04d.png" % index if isinstance(index, int) and index >= 0 else ""
            if not name or not os.path.isfile(os.path.join(images_dir, series, name)):
                have = slice_files(images_dir, series)
                problems.append("%s: series %s has no slice %r (it holds %d image(s)%s)"
                                % (fat, series, index, len(have),
                                   ": %s ... %s" % (have[0], have[-1]) if have else ""))
            if not _text(frame.get("label")):
                problems.append("%s: label is missing - say what this frame shows" % fat)
            if "box" in frame:
                bad = _check_box(frame["box"])
                if bad:
                    problems.append("%s: %s" % (fat, bad))
    return problems


def measure_series(images_dir, series, cited):
    """series_sanity on a contiguous run of slices around the cited ones."""
    names = slice_files(images_dir, series)
    total = len(names)
    if total > SANITY_MAX:
        centre = sorted(cited)[len(cited) // 2] if cited else total // 2
        wanted = "slice_%04d.png" % centre
        pos = names.index(wanted) if wanted in names else total // 2
        start = max(0, min(pos - SANITY_MAX // 2, total - SANITY_MAX))
        names = names[start:start + SANITY_MAX]
    folder = os.path.join(images_dir, series)
    frames = []
    for n in names:
        with Image.open(os.path.join(folder, n)) as im:
            frames.append(np.asarray(im.convert("L"), dtype=np.float32))
    result = series_sanity.measure(frames, names)
    result["measured"], result["total"] = len(names), total
    return result


def frame_image(path, box):
    """(data URI, original size or None when not reduced)."""
    with Image.open(path) as im:
        im = im.convert("L")
        original = im.size
        reduced = max(original) > MAX_SIDE
        if reduced:
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        if box:
            im = im.convert("RGB")
            w, h = im.size
            x0, y0, x1, y1 = box
            ImageDraw.Draw(im).rectangle(
                [round(x0 * (w - 1)), round(y0 * (h - 1)), round(x1 * (w - 1)), round(y1 * (h - 1))],
                outline=BOX_COLOUR, width=max(2, max(w, h) // 200))
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/png;base64," + data, (original if reduced else None)


def _stamps(source, controls, L):
    """[(css class, text)] for a claim made by looking at pixels."""
    ctrl = controls.get(source, {})
    noise = ctrl.get("noise_control", "not_run")
    out = [{"failed": ("bad", L["stamp_void"]), "not_run": ("warn", L["stamp_unchecked"]),
            "passed": ("ok", L["stamp_passed"])}[noise]]
    sugg = ctrl.get("suggestibility", "not_run")
    if sugg not in ("not_run", "informative"):
        out.append(("warn", L["sugg_" + sugg]))
    return out


def _series_notes(s, L):
    notes = []
    if s.get("spacing") == "irregular":
        notes.append(L["irregular"])
    if s.get("decode_failures"):
        notes.append("%d %s" % (s["decode_failures"], L["decode_failures"]))
    if s.get("burned_in_annotation") or str(s.get("modality", "")).upper() in PIXELS_MAY_NAME_PATIENT:
        notes.append(L["burned"])
    return notes


def build(spec, images_dir):
    """The page as a string. Raises SpecError with every problem found."""
    manifest = load_manifest(images_dir)
    problems = validate(spec, images_dir, manifest)
    if problems:
        raise SpecError(problems)
    L = dict(LABELS, **spec.get("labels", {}))
    controls = spec.get("controls", {})
    claims = spec["claims"]

    cited = {}
    for claim in claims:
        for frame in claim.get("frames", []):
            cited.setdefault(frame["series"], []).append(frame["slice"])
    sanity = {name: measure_series(images_dir, name, slices) for name, slices in sorted(cited.items())}
    unusable = ["series %s: NOT A USABLE IMAGING SERIES - %s. Do not interpret these images; "
                "fix the export or the conversion first." % (name, "; ".join(m["reasons"]))
                for name, m in sanity.items() if m["verdict"] != "usable"]
    if unusable:
        raise SpecError(unusable)

    out = ['<!doctype html>\n<html lang="%s">\n<head>\n<meta charset="utf-8">\n'
           '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
           "<title>%s</title>\n<style>%s</style>\n</head>\n<body>\n"
           % (esc(spec.get("lang", "en")), esc(spec["title"]), CSS)]
    out.append('<header><div><h1>%s</h1><p class="risk">%s</p><p class="dek">%s</p></div></header>\n'
               % (esc(spec["title"]), esc(L["not_diagnosis"]), esc(L["intro"])))
    out.append("<main>\n")

    # ---- the checks, before anything is read
    out.append('<section id="checks"><h2>%s</h2>\n<table><thead><tr><th>%s</th><th>%s</th><th></th>'
               "</tr></thead><tbody>\n" % (esc(L["checks"]), esc(L["check"]), esc(L["result"])))
    for name, m in sanity.items():
        out.append('<tr><td>%s<br><span class="meta">%s</span></td><td class="ok">%s</td>'
                   '<td class="meta">%d %s %d %s</td></tr>\n'
                   % (esc(L["pixels"]), esc(name), esc(L["pixels_ok"]), m["measured"], esc(L["of"]),
                      m["total"], esc(L["slices_measured"])))
    readers = [r for r in READERS if r in controls or any(c["source"] == r for c in claims)]
    for who in readers:
        ctrl = controls.get(who, {})
        reader = (" " + _text(ctrl.get("reader"))) if _text(ctrl.get("reader")) else ""
        noise = ctrl.get("noise_control", "not_run")
        cls = {"passed": "ok", "failed": "bad", "not_run": "warn"}[noise]
        note = _text(ctrl.get("noise_note")) or L["noise_%s_note" % noise]
        out.append('<tr><td>%s<br><span class="marker">[%s]</span><span class="meta">%s</span></td>'
                   '<td class="%s">%s</td><td>%s</td></tr>\n'
                   % (esc(L["noise_control"]), esc(who), esc(reader), cls, esc(L[noise]), esc(note)))
        sugg = ctrl.get("suggestibility", "not_run")
        if sugg == "not_run":
            scls, sres, snote = "warn", L["not_run"], ""
        else:
            scls = "ok" if sugg == "informative" else "warn"
            sres, snote = L["v_" + sugg], L["sugg_" + sugg]
        snote = _text(ctrl.get("suggestibility_note")) or snote
        out.append('<tr><td>%s<br><span class="marker">[%s]</span><span class="meta">%s</span></td>'
                   '<td class="%s">%s</td><td>%s</td></tr>\n'
                   % (esc(L["suggestibility"]), esc(who), esc(reader), scls, esc(sres), esc(snote)))
    out.append("</tbody></table>\n</section>\n")

    # ---- the study
    out.append('<section id="study"><h2>%s</h2>\n<table><thead><tr><th>%s</th><th>%s</th><th>%s</th>'
               "<th>%s</th><th>%s</th><th>%s</th></tr></thead><tbody>\n"
               % tuple(esc(L[k]) for k in ("study", "series", "modality", "plane", "slices", "step",
                                           "notes")))
    for name in sorted(manifest):
        s = manifest[name]
        notes = _series_notes(s, L)
        step = s.get("step_mm")
        out.append('<tr><td class="meta">%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>'
                   "<td%s>%s</td></tr>\n"
                   % (esc(name), esc(s.get("modality", "")), esc(s.get("plane", "")),
                      esc(s.get("slices", "")), esc("" if step is None else "%g" % step),
                      ' class="warn"' if notes else "", esc("; ".join(notes))))
    out.append("</tbody></table>\n<p>%s</p>\n</section>\n" % esc(L["resolution"]))

    # ---- summary
    out.append('<section id="summary"><h2>%s</h2>\n<table><thead><tr><th>#</th><th>%s</th><th>%s</th>'
               "<th>%s</th><th>%s</th></tr></thead><tbody>\n"
               % tuple(esc(L[k]) for k in ("summary", "claim", "source", "confidence", "check")))
    for n, claim in enumerate(claims, 1):
        source = claim["source"]
        stamps = _stamps(source, controls, L) if source in READERS else []
        checks = "<br>".join('<span class="%s">%s</span>' % (c, esc(t.split(" - ")[0]))
                             for c, t in stamps)
        if claim.get("verdict") in VERDICTS:
            checks = "<b>%s</b><br>%s" % (esc(L["verdict_" + claim["verdict"]].split(" - ")[0]),
                                          checks)
        how = (' <span class="meta">%s</span>' % esc(L["p_" + claim["pass"]])
               if claim.get("pass") in PASSES else "")
        out.append('<tr><td>%d</td><td><a href="#claim-%d">%s</a></td>'
                   '<td><span class="marker">[%s]</span>%s</td><td>%s</td><td>%s</td></tr>\n'
                   % (n, n, esc(claim["title"]), esc(source), how,
                      esc(L["c_" + claim["confidence"]] if claim.get("confidence") in CONFIDENCE
                          else ""), checks))
    out.append("</tbody></table>\n</section>\n")

    # ---- the claims
    frames_total = 0
    for n, claim in enumerate(claims, 1):
        source = claim["source"]
        out.append('<section id="claim-%d"><h2>%d. %s</h2>\n<p><span class="marker">[%s]</span>'
                   % (n, n, esc(claim["title"]), esc(source)))
        if claim.get("confidence") in CONFIDENCE:
            out.append(' <span class="meta">%s: %s</span>'
                       % (esc(L["confidence"]), esc(L["c_" + claim["confidence"]])))
        if claim.get("pass") in PASSES:
            out.append(' <span class="meta">&middot; %s</span>' % esc(L["pass_" + claim["pass"]]))
        out.append("</p>\n")
        if source in READERS:
            for cls, text in _stamps(source, controls, L):
                out.append('<div class="stamp %s">%s</div>\n' % (cls, esc(text)))
        if claim.get("verdict") in VERDICTS:
            out.append('<h3>%s</h3><blockquote>%s</blockquote>\n<div class="stamp verdict">%s</div>\n'
                       % (esc(L["about"]), para(claim["about"]),
                          esc(L["verdict_" + claim["verdict"]])))
        if _text(claim.get("quote")):
            out.append("<h3>%s</h3><blockquote>%s</blockquote>\n" % (esc(L["quote"]),
                                                                    para(claim["quote"])))
        frames = claim.get("frames", [])
        if frames:
            out.append('<div class="frames">\n')
            for frame in frames:
                series = frame["series"]
                s = manifest[series]
                uri, original = frame_image(
                    os.path.join(images_dir, series, "slice_%04d.png" % frame["slice"]),
                    frame.get("box"))
                bits = [series, "%s %d %s %s" % (L["slice"], frame["slice"], L["of"],
                                                s.get("slices", "?"))]
                if s.get("plane"):
                    bits.append(str(s["plane"]))
                if s.get("step_mm") is not None:
                    bits.append("%g mm" % s["step_mm"])
                if original:
                    bits.append("%s %d x %d" % (L["reduced"], original[0], original[1]))
                if frame.get("box"):
                    bits.append(L["marked"])
                out.append('<figure><img src="%s" alt="%s"><figcaption><b>%s</b>'
                           '<span class="meta">%s</span></figcaption></figure>\n'
                           % (uri, esc(frame["label"]), esc(frame["label"]),
                              " &middot; ".join(esc(b) for b in bits)))
                frames_total += 1
            out.append("</div>\n")
        cards = [(k, claim[k]) for k in ("observation", "meaning", "alternative", "limit")
                 if _text(claim.get(k))]
        if cards:
            out.append('<div class="cards">\n')
            for key, text in cards:
                out.append('<div class="card%s"><h3>%s</h3>%s</div>\n'
                           % (" limit" if key == "limit" else "", esc(L[key]), para(text)))
            out.append("</div>\n")
        out.append("</section>\n")

    for key, tag in (("cannot_assess", "ul"), ("questions", "ol")):
        items = [i for i in spec.get(key, []) if i.strip()]
        if items:
            out.append('<section id="%s"><h2>%s</h2>\n<%s>%s</%s>\n</section>\n'
                       % (key, esc(L[key]), tag, "".join("<li>%s</li>" % esc(i) for i in items), tag))

    out.append("<footer><p>%s</p><p>%s</p></footer>\n</main>\n</body>\n</html>\n"
               % (esc(L["privacy"]), esc(L["not_diagnosis"])))
    return "".join(out), frames_total


def template(images_dir):
    """Findings that already build, pointing at a real frame, with every text to replace."""
    manifest = load_manifest(images_dir)
    for name in sorted(manifest):
        folder = os.path.join(images_dir, name)
        if not (SERIES_NAME.fullmatch(name) and os.path.isdir(folder)):
            continue
        indices = sorted(int(n[6:10]) for n in os.listdir(folder)
                         if re.fullmatch(r"slice_\d{4}\.png", n))
        if indices:
            middle = indices[len(indices) // 2]
            break
    else:
        raise SpecError(["no slice images under %s - run dicom_to_png.py first" % images_dir])
    return {
        "title": "Replace this: what study this is, from the headers",
        "controls": {
            "MODEL": {"reader": "", "noise_control": "not_run", "noise_note": "",
                      "suggestibility": "not_run", "suggestibility_note": ""},
            "I SEE": {"reader": "", "noise_control": "not_run", "noise_note": "",
                      "suggestibility": "not_run", "suggestibility_note": ""},
        },
        "claims": [
            {
                "title": "Replace this: one claim, in a few words",
                "source": "I SEE",
                "pass": "blind",
                "confidence": "low",
                "frames": [{"series": name, "slice": middle,
                            "label": "Replace this: what this frame shows"}],
                "observation": "Replace this: what is visible, described before it is named.",
                "meaning": "Replace this: what it may mean.",
                "alternative": "Replace this: what else could produce the same picture.",
                "limit": "Replace this: what these frames cannot show.",
            },
        ],
        "cannot_assess": ["Replace this: what is missing - sequences, field of view, resolution."],
        "questions": ["Replace this: a specific question the doctor can answer."],
    }


def main():
    ap = argparse.ArgumentParser(
        description="Build one local page that shows every claim next to its frames.")
    ap.add_argument("findings", nargs="?", default="", help="findings file (JSON)")
    ap.add_argument("--images", default="", help="the folder dicom_to_png.py wrote")
    ap.add_argument("--out", default="", help="the HTML file to write")
    ap.add_argument("--template", default="",
                    help="write a starting findings file here and stop")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not args.images or not os.path.isdir(args.images):
        print("ERROR: give --images with the folder that dicom_to_png.py wrote")
        return 2
    try:
        if args.template:
            if os.path.exists(args.template):
                print("ERROR: %s already exists. A findings file is never written over: "
                      "give a new name." % args.template)
                return 2
            spec = template(args.images)
            os.makedirs(os.path.dirname(os.path.abspath(args.template)), exist_ok=True)
            with open(args.template, "w", encoding="utf-8") as fh:
                json.dump(spec, fh, indent=2, ensure_ascii=False)
            print("WROTE %s" % args.template)
            print("Replace every text in it, then build the page with:")
            print("  make_report.py %s --images %s --out <report.html>"
                  % (args.template, args.images))
            return 0
        if not args.findings or not args.out:
            print("ERROR: give a findings file and --out, or --template to get a starting file")
            return 2
        try:
            with open(args.findings, encoding="utf-8-sig") as fh:
                spec = json.load(fh)
        except OSError as e:
            print("ERROR: cannot read the findings file: %s" % e)
            return 2
        except ValueError as e:
            print("ERROR: the findings file is not valid JSON: %s" % e)
            return 2
        page, frames = build(spec, args.images)
    except SpecError as e:
        for problem in e.problems:
            print("ERROR: " + problem)
        print("")
        print("No page was written.")
        return 2

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(page)
    claims = spec["claims"]
    controls = spec.get("controls", {})
    unchecked = sum(1 for c in claims if c["source"] in READERS
                    and controls.get(c["source"], {}).get("noise_control", "not_run") != "passed")
    print("WROTE %s  claims=%d frames=%d" % (args.out, len(claims), frames))
    if unchecked:
        print("NOTE: %d claim(s) come from a reader with no passed noise control; "
              "the page says so." % unchecked)
    print("This file contains images from the study: keep it on your own machine.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
