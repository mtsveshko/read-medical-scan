#!/usr/bin/env python3
"""
make_noise_control.py - build a noise twin of an image set for a control run.

The control only means something if it has the same SHAPE as the real run: the
same folders, the same file names, the same number of frames, the same frame
sizes. Then the only thing that differs between "real" and "control" is whether
there is anything to see.

Give the twin to the same reader (model, agent, yourself) with the identical
prompt. A reader that still describes anatomy is not reading the images, and
nothing it said about the real set carries weight.

Only images are mirrored; no other file is copied.

Usage:
  python make_noise_control.py <image-folder> --out <new-folder> [--seed N]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

IMAGE_EXT = (".png", ".jpg", ".jpeg")


def _inside(child, parent):
    # realpath + normcase: "PNG\noise" is inside "png" on a case-insensitive disk
    child = os.path.normcase(os.path.realpath(child))
    parent = os.path.normcase(os.path.realpath(parent))
    try:
        return os.path.commonpath([child, parent]) == parent
    except ValueError:            # different drives
        return False


def build(src, dst, seed=0):
    """Write the noise twin of src under dst. Returns the number of images written."""
    rng = np.random.default_rng(seed)
    count = 0
    for root, dirs, names in os.walk(src):
        dirs.sort()
        for name in sorted(names):
            if not name.lower().endswith(IMAGE_EXT):
                continue
            with Image.open(os.path.join(root, name)) as im:
                w, h = im.size
                colour = im.mode in ("RGB", "RGBA", "P")
            shape = (h, w, 3) if colour else (h, w)
            # uniform white noise over the full 8-bit range: no structure at any scale
            noise = rng.integers(0, 256, size=shape, dtype=np.uint8)
            out_dir = os.path.join(dst, os.path.relpath(root, src))
            os.makedirs(out_dir, exist_ok=True)
            Image.fromarray(noise).save(os.path.join(out_dir, name))
            count += 1
    return count


def main():
    ap = argparse.ArgumentParser(description="Build a noise twin of an image set for a control run.")
    ap.add_argument("src", help="folder of images (searched recursively)")
    ap.add_argument("--out", required=True, help="new folder for the noise twin")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not os.path.isdir(args.src):
        print("ERROR: not a folder: " + args.src)
        return 2
    if _inside(args.out, args.src) or _inside(args.src, args.out):
        print("ERROR: --out must not be inside the source folder (or contain it): "
              "the control must never mix with the real images.")
        return 2
    if os.path.isdir(args.out) and os.listdir(args.out):
        print("ERROR: --out already exists and is not empty. Noise is never written over "
              "existing files: give a new folder.")
        return 2
    n = build(args.src, args.out, seed=args.seed)
    if n == 0:
        print("ERROR: no images (.png/.jpg) found under " + args.src)
        return 2
    print("WROTE %d noise image(s) under %s" % (n, args.out))
    print("Run series_sanity.py on it: it must be rejected. Then give it to your reader")
    print("with the same prompt you use for the real images.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
