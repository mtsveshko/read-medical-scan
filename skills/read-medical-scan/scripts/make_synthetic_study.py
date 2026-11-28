#!/usr/bin/env python3
"""
make_synthetic_study.py - write a small fake imaging study to try the tools on.

No real patient is involved and there is no anatomy in it: an ellipsoid with
two rods and a small sphere inside, sampled in three planes so the series agree with each
other the way a real study does.

What it contains, on purpose:
  SYN_SAG     MR, sagittal, 12 slices, 4.0 mm step
  SYN_COR     MR, coronal,  10 slices, 5.0 mm step
  SYN_AX_CT   CT, axial,     8 slices, 2.5 mm step, rescale intercept -1024, window in file
  SYN_DX      radiograph, 1 image, no geometry tags
plus the things clinic discs really carry: file names that do not follow slice
order, a DICOMDIR stub, a viewer text file and, with --duplicate, a second copy
of the whole study.

Usage:
  python make_synthetic_study.py --out <dir> [--seed N] [--duplicate]
"""
import argparse
import os
import shutil
import sys

import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

SIZE = 128            # MR/CT matrix
PIXEL_MM = 1.0
SOP_CLASS = {
    "MR": "1.2.840.10008.5.1.4.1.1.4",
    "CT": "1.2.840.10008.5.1.4.1.1.2",
    "DX": "1.2.840.10008.5.1.4.1.1.1.1",
}


def tissue(x, y, z):
    """Material class at patient coordinates (mm): 0 air, 1 body, 2 rod, 3 marker."""
    out = np.zeros(np.broadcast(x, y, z).shape, dtype=np.uint8)
    body = (x / 45.0) ** 2 + (y / 40.0) ** 2 + (z / 60.0) ** 2 <= 1.0
    out[body] = 1
    rod_a = (x + 12.0) ** 2 + y ** 2 <= 14.0 ** 2
    rod_b = (x - 18.0) ** 2 + (y - 8.0) ** 2 <= 8.0 ** 2
    out[body & (rod_a | rod_b)] = 2
    marker = (x - 5.0) ** 2 + (y + 22.0) ** 2 + (z - 10.0) ** 2 <= 6.0 ** 2
    out[body & marker] = 3
    return out


MR_SIGNAL = np.array([8.0, 350.0, 760.0, 980.0])        # arbitrary units
CT_HU = np.array([-1000.0, 40.0, 700.0, 300.0])


def _uid(seed, *parts):
    return generate_uid(entropy_srcs=[str(seed)] + [str(p) for p in parts])


def _dataset(seed, modality, series_name, series_number, index, pixels16):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SOP_CLASS[modality]
    meta.MediaStorageSOPInstanceUID = _uid(seed, series_name, index)
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = _uid("implementation")

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = _uid(seed, "study")
    ds.SeriesInstanceUID = _uid(seed, "series", series_name)
    ds.Modality = modality
    ds.SeriesNumber = series_number
    ds.SeriesDescription = series_name
    ds.BodyPartExamined = "PHANTOM"
    ds.StudyDate = "20000101"
    ds.Manufacturer = "SYNTHETIC"
    ds.PatientName = "SYNTHETIC^PHANTOM"
    ds.PatientID = "SYN001"
    ds.PatientSex = "O"
    ds.PatientAge = "000Y"
    ds.InstitutionName = "SYNTHETIC CLINIC"
    ds.InstanceNumber = index + 1
    ds.Rows, ds.Columns = pixels16.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.PixelData = pixels16.astype(np.uint16).tobytes()
    return ds


def _mr(rng, classes):
    img = MR_SIGNAL[classes] + rng.normal(0.0, 12.0, classes.shape)
    return np.clip(img, 0, 4095)


def build(out_dir, seed=0, duplicate=False):
    """Write the study under out_dir. Returns {"series": {name: frames}, "files": n}."""
    rng = np.random.default_rng(seed)
    main = os.path.join(out_dir, "study")
    os.makedirs(main, exist_ok=True)
    half = SIZE / 2.0
    r, c = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    frames = []      # (dataset, series folder)

    # sagittal MR: rows run head->foot (-Z), columns run front->back (+Y)
    n = 12
    for i in range(n):
        x = (i - (n - 1) / 2.0) * 4.0
        ds = _dataset(seed, "MR", "SYN_SAG", 1, i,
                      _mr(rng, tissue(np.full_like(r, x), (c - half), -(r - half))))
        ds.ImageOrientationPatient = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]
        ds.ImagePositionPatient = [float(x), -half, half]
        ds.PixelSpacing = [PIXEL_MM, PIXEL_MM]
        ds.SliceThickness = "4.0"
        ds.RepetitionTime, ds.EchoTime, ds.MagneticFieldStrength = "1000", "50", "1.0"
        frames.append((ds, "SAG"))

    # coronal MR: rows run head->foot (-Z), columns run right->left (+X)
    n = 10
    for i in range(n):
        y = (i - (n - 1) / 2.0) * 5.0
        ds = _dataset(seed, "MR", "SYN_COR", 2, i,
                      _mr(rng, tissue((c - half), np.full_like(r, y), -(r - half))))
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
        ds.ImagePositionPatient = [-half, float(y), half]
        ds.PixelSpacing = [PIXEL_MM, PIXEL_MM]
        ds.SliceThickness = "5.0"
        ds.RepetitionTime, ds.EchoTime, ds.MagneticFieldStrength = "800", "30", "1.0"
        frames.append((ds, "COR"))

    # axial CT: stored value = HU + 1024
    n = 8
    for i in range(n):
        z = (i - (n - 1) / 2.0) * 2.5
        hu = CT_HU[tissue((c - half), (r - half), np.full_like(r, z))]
        ds = _dataset(seed, "CT", "SYN_AX_CT", 3, i, np.clip(hu + 1024.0, 0, 4095))
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.ImagePositionPatient = [-half, -half, float(z)]
        ds.PixelSpacing = [PIXEL_MM, PIXEL_MM]
        ds.SliceThickness = "2.5"
        ds.RescaleIntercept, ds.RescaleSlope = "-1024", "1"
        ds.WindowCenter, ds.WindowWidth = "40", "400"
        frames.append((ds, "CT"))

    # one radiograph: a projection through the phantom, no geometry tags at all
    big = 256
    rr, cc = np.mgrid[0:big, 0:big].astype(np.float64)
    depth = np.zeros((big, big))
    for y in np.linspace(-40.0, 40.0, 41):
        cls = tissue((cc - big / 2.0) * 0.5, np.full_like(rr, y), -(rr - big / 2.0) * 0.5)
        depth += np.array([0.0, 1.0, 3.0, 1.5])[cls]
    xray = np.clip(depth / depth.max() * 3500.0 + rng.normal(0.0, 15.0, depth.shape), 0, 4095)
    frames.append((_dataset(seed, "DX", "SYN_DX", 4, 0, xray), "DX"))

    # file names deliberately do not follow slice order
    names = rng.permutation(len(frames))
    for (ds, folder), k in zip(frames, names):
        d = os.path.join(main, folder)
        os.makedirs(d, exist_ok=True)
        ds.save_as(os.path.join(d, "IM_%04d.dcm" % int(k)), enforce_file_format=True)

    # the clutter a clinic disc carries
    with open(os.path.join(main, "DICOMDIR"), "wb") as fh:
        fh.write(b"not a real DICOMDIR - present so tools prove they skip it\n")
    with open(os.path.join(main, "viewer.txt"), "w", encoding="utf-8") as fh:
        fh.write("Placeholder for the viewer program shipped on clinic discs.\n")

    if duplicate:
        copy = os.path.join(out_dir, "study_second_copy")
        if os.path.isdir(copy):
            shutil.rmtree(copy)
        shutil.copytree(main, copy)

    counts = {}
    for ds, _folder in frames:
        counts[str(ds.SeriesDescription)] = counts.get(str(ds.SeriesDescription), 0) + 1
    return {"series": counts, "files": len(frames)}


def main():
    ap = argparse.ArgumentParser(description="Write a synthetic imaging study (no real patient data).")
    ap.add_argument("--out", required=True, help="directory to create the study in")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duplicate", action="store_true",
                    help="also write a second copy, as clinic exports often do")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    info = build(args.out, seed=args.seed, duplicate=args.duplicate)
    for name, n in info["series"].items():
        print("%-10s %2d frame(s)" % (name, n))
    print("WROTE %d DICOM files under %s" % (info["files"], args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
