#!/usr/bin/env python3
"""
series_sanity.py - decide whether a stack of images is a real imaging series at
all, by measuring it instead of looking at it.

Why: a vision model handed frames of pure noise can still write "structure X is
intact on all slices, confidence: high". A broken export or conversion can hand
you garbage that looks plausible in a file listing. A few numbers, none of
which need any anatomy, settle it before anyone reads the images:

  neighbour-pixel correlation  real images are locally smooth (~0.9+), noise ~0
  inter-slice correlation      adjacent slices of one body part look alike
  intensity distribution       uniform noise has std ~73.6 (0-255 scale), no skew
  frame by frame               single frames of noise or blank frames hidden in
                               an otherwise real stack
  slice spacing (--dicom)      uneven steps mean slices are missing

Run this BEFORE reading a study, and on any noise control you build. A pass
says the pixels look like real image data. It says nothing about whether the
study is diagnostic or about any finding in it.

Exit codes: 0 usable, 2 not usable, 1 bad input.

Usage:
  python series_sanity.py <folder-of-images>
  python series_sanity.py --dicom <dir> --series "<part of the series description>"
"""
import argparse
import os
import sys

import numpy as np

UNIFORM_STD = 255.0 / np.sqrt(12.0)          # 73.6
MIN_NEIGHBOUR = 0.5
MIN_INTERSLICE = 0.3
IMAGE_EXT = (".png", ".jpg", ".jpeg")


def _corr(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d else 0.0


def _skew(values):
    mean, std = float(values.mean()), float(values.std())
    return float(((values - mean) ** 3).mean() / std ** 3) if std else 0.0


def _looks_like_uniform_noise(neighbour, std, skew, tolerance):
    return (neighbour < MIN_NEIGHBOUR and abs(std - UNIFORM_STD) < 3.0 * tolerance
            and abs(skew) < 0.15 * tolerance)


def measure(stack, names=None):
    """Measure a list of 2-D arrays on a 0-255 scale.

    Returns neighbour_corr, interslice_corr (None for a single image), std, skew,
    noise_frames and blank_frames (indices), verdict ("usable" | "not_usable")
    and reasons. `names` labels the frames in the reasons.
    """
    frames = [np.asarray(f, dtype=np.float32) for f in stack]
    names = list(names) if names else ["frame %d" % i for i in range(len(frames))]
    per_frame = [_corr(f[:, :-1], f[:, 1:]) for f in frames]
    neighbour = float(np.mean(per_frame))
    pairs = [(a, b) for a, b in zip(frames, frames[1:]) if a.shape == b.shape]
    interslice = float(np.mean([_corr(a, b) for a, b in pairs])) if pairs else None
    values = np.concatenate([f.ravel() for f in frames])
    std, skew = float(values.std()), _skew(values)

    # single frames, judged on their own (wider tolerance: one frame is a small sample)
    noise_frames = [i for i, f in enumerate(frames)
                    if _looks_like_uniform_noise(per_frame[i], float(f.std()), _skew(f.ravel()), 2.0)
                    and per_frame[i] < 0.2]
    blank_frames = [i for i, f in enumerate(frames) if float(f.std()) < 1e-6]

    reasons = []
    if neighbour < MIN_NEIGHBOUR:
        reasons.append("no local structure: neighbouring pixels are uncorrelated")
    if interslice is not None and interslice < MIN_INTERSLICE:
        reasons.append("slices are unrelated to each other: this is not one contiguous stack "
                       "(expected only for scouts/localizers with slices far apart)")
    if _looks_like_uniform_noise(neighbour, std, skew, 1.0):
        reasons.append("intensity distribution is indistinguishable from uniform noise")
    if noise_frames and len(noise_frames) < len(frames):
        reasons.append("%d frame(s) look like pure noise: %s"
                       % (len(noise_frames), ", ".join(names[i] for i in noise_frames)))
    if blank_frames and len(frames) > 1:
        reasons.append("%d blank frame(s): %s"
                       % (len(blank_frames), ", ".join(names[i] for i in blank_frames)))
    return {"neighbour_corr": neighbour, "interslice_corr": interslice, "std": std,
            "skew": skew, "noise_frames": noise_frames, "blank_frames": blank_frames,
            "verdict": "not_usable" if reasons else "usable", "reasons": reasons}


def load_images(folder):
    from PIL import Image
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(IMAGE_EXT))
    return [np.asarray(Image.open(os.path.join(folder, n)).convert("L"), dtype=np.float32)
            for n in names], names


def load_dicom(dicom_dir, wanted):
    """Frames of one series, scaled to 0-255 with one window for the whole stack
    so slices stay comparable. Returns (frames, names, series) or raises ValueError
    with a message for the user."""
    import pydicom
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dicomlib
    if not os.path.isdir(dicom_dir):
        raise ValueError("not a folder: " + dicom_dir)
    study = dicomlib.load_study(dicom_dir)
    available = [s.description for s in study.series]
    exact = [s for s in study.series if s.description.lower() == wanted.lower()]
    match = exact or [s for s in study.series if wanted.lower() in s.description.lower()]
    if not match:
        raise ValueError("no series matches %r. Available: %s"
                         % (wanted, ", ".join(available) or "none"))
    if len(match) > 1:
        raise ValueError("more than one series matches %r: %s. Give a longer part of the name."
                         % (wanted, ", ".join(s.description for s in match)))
    series = match[0]
    arrays, failed, first_error = [], 0, ""
    for p in series.files:
        try:
            arrays.append(dicomlib.pixels(pydicom.dcmread(p, force=True)))
        except Exception as e:
            failed += 1
            first_error = first_error or str(e)
    if failed:
        raise ValueError("%d of %d slice(s) could not be decoded. %s"
                         % (failed, len(series.files), first_error))
    allv = np.concatenate([a.ravel() for a in arrays])
    body = allv[allv > allv.min()]
    lo, hi = np.percentile(body if body.size > 1000 else allv, [1.0, 99.0])
    if hi <= lo:
        hi = lo + 1.0
    frames = [np.clip((a - lo) / (hi - lo), 0, 1) * 255.0 for a in arrays]
    return frames, ["slice %d" % i for i in range(len(frames))], series


def main():
    ap = argparse.ArgumentParser(description="Check that a stack of images is a real imaging series.")
    ap.add_argument("path", nargs="?", default="", help="folder of PNG/JPEG slices")
    ap.add_argument("--dicom", default="", help="DICOM folder (use with --series)")
    ap.add_argument("--series", default="", help="part of the series description")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    series = None
    if args.dicom:
        try:
            frames, names, series = load_dicom(args.dicom, args.series)
        except ValueError as e:
            print("ERROR: %s" % e)
            return 1
        label = "%s :: %s" % (args.dicom, series.description)
    elif args.path:
        if not os.path.isdir(args.path):
            print("ERROR: not a folder: " + args.path)
            return 1
        frames, names = load_images(args.path)
        label = args.path
    else:
        print("ERROR: give a folder of images, or --dicom with --series")
        return 1
    if not frames:
        print("ERROR: no images in " + label)
        return 1

    m = measure(frames, names)
    if series is not None and series.spacing == "irregular":
        m["reasons"].append("slice spacing is irregular (steps from %g to %g mm): slices are "
                            "probably missing" % (series.step_min_mm, series.step_max_mm))
        m["verdict"] = "not_usable"

    print("series: %s" % label)
    print("slices: %d" % len(frames))
    print("")
    print("neighbour-pixel correlation : %+.4f   (real image ~ +0.9, noise ~ 0)" % m["neighbour_corr"])
    if m["interslice_corr"] is None:
        print("inter-slice correlation     : n/a       (single image - cannot be assessed)")
    else:
        print("inter-slice correlation     : %+.4f   (adjacent slices ~ +0.7..0.99)" % m["interslice_corr"])
    print("intensity std               : %6.1f    (uniform noise = %.1f)" % (m["std"], UNIFORM_STD))
    print("intensity skew              : %+.3f    (real scans are skewed; noise ~ 0)" % m["skew"])
    print("")
    if m["verdict"] == "not_usable":
        print("VERDICT: NOT A USABLE IMAGING SERIES")
        for reason in m["reasons"]:
            print("  - " + reason)
        print("")
        print("Do not interpret these images. Fix the export or conversion first.")
        return 2
    print("VERDICT: consistent with a real imaging series")
    print("(The pixels look like real image data. This says nothing about whether the")
    print(" study is diagnostic, or about any finding in it. A folder of images cannot")
    print(" show missing slices: use --dicom, or dicom_inventory.py, for that.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
