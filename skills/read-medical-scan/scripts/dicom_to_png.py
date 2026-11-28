#!/usr/bin/env python3
"""
dicom_to_png.py - turn a DICOM study into images a person or a model can read.

Raw DICOM pixels are 12-16 bit; dumped straight to PNG they are a black or
white rectangle. Windowing is what makes a slice readable at all.

Writes, under --out:
  <MODALITY>_<number>_<description>/slice_0000.png ...   in anatomical order
  MOSAIC_<folder>.png                                    the whole stack at a glance
  series.json                                            one record per series

Slices are ordered along the plane normal, duplicate copies are dropped, and a
slice that cannot be read or decoded is counted and reported - never silently
skipped. Slice images left in the output folder by an earlier run are replaced,
so a folder never mixes two runs. With several studies in the input, folder
names get a study prefix (S1_, S2_).

Exit codes: 0 ok, 2 no images found or bad arguments, 3 the output is incomplete.

Usage:
  python dicom_to_png.py <input> --out <dir>
         [--window auto|lung|bone|soft|brain|mediastinum]
         [--max-slices N] [--mosaic-cols N] [--no-individual]
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pydicom
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dicomlib  # noqa: E402

MOSAIC_MAX = 36
OUR_SLICE = re.compile(r"slice_\d{4}\.png")
PIXELS_MAY_NAME_PATIENT = {"US", "SC", "OT"}     # modalities that often burn text into the image


def safe(s, fallback):
    s = str(s or "").strip()
    keep = "".join(ch if (ch.isalnum() and ch.isascii()) or ch in "-_." else "_" for ch in s)
    return keep[:60].strip("_") or fallback


def frames_of(ds, window):
    """Greyscale uint8 image(s) for one dataset (several for multi-frame files)."""
    arr = dicomlib.pixels(ds)
    if int(getattr(ds, "SamplesPerPixel", 1) or 1) > 1:           # colour, one or many frames
        colour = arr if arr.ndim == 4 else [arr]
        return [np.asarray(Image.fromarray(np.clip(f, 0, 255).astype(np.uint8)).convert("L"))
                for f in colour]
    planes = list(arr) if arr.ndim == 3 else [arr]                # multi-frame greyscale
    return [dicomlib.window_uint8(ds, p, window) for p in planes]


def mosaic(thumbs, cols, tile=320):
    cols = max(1, min(cols, len(thumbs)))
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("L", (cols * tile, rows * tile), color=0)
    draw = ImageDraw.Draw(sheet)
    for i, (index, im) in enumerate(thumbs):
        t = im.copy()
        t.thumbnail((tile, tile))
        x0, y0 = (i % cols) * tile, (i // cols) * tile
        sheet.paste(t, (x0 + (tile - t.width) // 2, y0 + (tile - t.height) // 2))
        draw.text((x0 + 4, y0 + 4), str(index), fill=255)
    return sheet


def non_negative(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def main():
    ap = argparse.ArgumentParser(description="Convert a DICOM study to windowed PNG images.")
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", default="auto",
                    choices=["auto"] + sorted(dicomlib.PRESETS),
                    help="auto uses the window stored in the file, else a percentile stretch; "
                         "the named presets are CT windows")
    ap.add_argument("--max-slices", type=non_negative, default=0,
                    help="cap the PNGs written per series (0 = all)")
    ap.add_argument("--mosaic-cols", type=int, default=6)
    ap.add_argument("--no-individual", action="store_true", help="write mosaics only")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not os.path.exists(args.input):
        print("ERROR: path not found: " + args.input)
        return 2
    try:
        os.makedirs(args.out, exist_ok=True)
    except OSError as e:
        print("ERROR: cannot use --out as a folder: %s" % e)
        return 2
    study = dicomlib.load_study(args.input)
    if study.unreadable:
        print("unreadable DICOM files: %d" % len(study.unreadable))
        for p in study.unreadable:
            print("  UNREADABLE: %s" % os.path.relpath(p, args.input))
    if not study.series:
        print("ERROR: no DICOM images found in " + args.input)
        return 2
    if study.duplicates:
        print("NOTE: skipped %d duplicate image(s) (same SOPInstanceUID)" % study.duplicates)

    several_studies = len({s.study for s in study.series}) > 1
    manifest = []
    incomplete = bool(study.unreadable)
    used = set()

    for series in study.series:
        folder = "%s_%s_%s" % (safe(series.modality, "NA"), safe(series.number, "0"),
                               safe(series.description, "series"))
        if several_studies:
            folder = "S%d_%s" % (series.study, folder)
        while folder in used:
            folder += "_"
        used.add(folder)
        sdir = os.path.join(args.out, folder)
        os.makedirs(sdir, exist_ok=True)

        images, failures, first_error = [], 0, ""
        for path in series.files:
            try:
                images.extend(frames_of(pydicom.dcmread(path, force=True), args.window))
            except dicomlib.DecodeError as e:
                failures += 1
                first_error = first_error or str(e)
            except Exception as e:          # one bad file must not cost the whole study
                failures += 1
                first_error = first_error or ("the file could not be converted [%s: %s]" % (
                    type(e).__name__, (str(e).splitlines() or [""])[0][:200]))

        step = 1
        if args.max_slices and len(images) > args.max_slices:
            step = -(-len(images) // args.max_slices)
        written = 0
        if not args.no_individual:
            # Never leave slices of an earlier run (or an earlier study) beside the new ones.
            stale = [n for n in os.listdir(sdir) if OUR_SLICE.fullmatch(n)]
            for n in stale:
                os.remove(os.path.join(sdir, n))
            if stale:
                print("NOTE: replaced %d existing slice image(s) in %s" % (len(stale), folder))
            for i in range(0, len(images), step):
                Image.fromarray(images[i]).save(os.path.join(sdir, "slice_%04d.png" % i))
                written += 1

        mosaic_name = ""
        if images:
            pick = np.linspace(0, len(images) - 1, min(MOSAIC_MAX, len(images))).round().astype(int)
            sheet = mosaic([(int(i), Image.fromarray(images[int(i)])) for i in pick],
                           args.mosaic_cols)
            mosaic_name = "MOSAIC_%s.png" % folder
            sheet.save(os.path.join(args.out, mosaic_name))

        ref = series.datasets[0]
        burned = any(str(getattr(d, "BurnedInAnnotation", "") or "").upper() == "YES"
                     for d in series.datasets)
        manifest.append({       # no UIDs or dates: this file gets shared
            "study": series.study,
            "modality": series.modality,
            "series_number": series.number,
            "description": series.description,
            "body_part": str(getattr(ref, "BodyPartExamined", "") or ""),
            "plane": series.plane,
            "slices": len(series.datasets),
            "png_written": written,
            "decode_failures": failures,
            "rows_cols": [int(getattr(ref, "Rows", 0) or 0), int(getattr(ref, "Columns", 0) or 0)],
            "slice_thickness": str(getattr(ref, "SliceThickness", "") or ""),
            "step_mm": None if series.step_mm is None else round(series.step_mm, 3),
            "step_max_mm": None if series.step_max_mm is None else round(series.step_max_mm, 3),
            "spacing": series.spacing,
            "burned_in_annotation": burned,
            "window": args.window,
            "dir": folder,
            "mosaic": mosaic_name,
        })
        status = "OK  " if not failures else ("PART" if images else "FAIL")
        print("%s %-40s slices=%-4d png=%-4d mosaic=%s" % (
            status, folder, len(series.datasets), written, "yes" if mosaic_name else "no"))
        if failures:
            incomplete = True
            print("WARN %s: %d slice(s) could not be decoded. %s" % (folder, failures, first_error))
        if series.spacing == "irregular":
            print("WARN %s: IRREGULAR SPACING (steps up to %g mm against a usual %g mm) - "
                  "slices may be missing" % (folder, series.step_max_mm, series.step_mm))
        if burned or series.modality.upper() in PIXELS_MAY_NAME_PATIENT:
            print("NOTE %s: this kind of image often has patient details burned into the "
                  "pixels - look before you share it or send it to a model" % folder)

    with open(os.path.join(args.out, "series.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print("")
    print("DONE. series=%d out=%s" % (len(manifest), args.out))
    if incomplete:
        print("INCOMPLETE: some slices are missing from the output - see the lines above.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
