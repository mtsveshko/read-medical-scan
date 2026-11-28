#!/usr/bin/env python3
"""
dicom_inventory.py - list every imaging series under a folder. Headers only.

Run this first. It answers "what is actually on this disc" before anyone -
human or model - starts interpreting pixels: which series exist, in which
plane, how many slices, how thick, how far apart.

The plane is derived from the geometry the scanner wrote, not from the series
label a protocol typed. Duplicate copies of a study are counted once. Damaged
DICOM files are named, and a stack with uneven slice spacing (missing slices)
is flagged.

Patient name, ID, sex, age, institution, the exam date and the DICOM UIDs are
NOT printed or saved unless you pass --show-patient: this output tends to get
pasted into chats, prompts and bug reports.

Exit codes: 0 ok, 2 nothing found or bad arguments, 3 some DICOM files could
not be read (the listing is incomplete).

Usage:
  python dicom_inventory.py <path> [--json out.json] [--show-patient]
"""
import argparse
import json
import os
import sys

from pydicom.multival import MultiValue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dicomlib  # noqa: E402

# Everything that points at one person or one exam. A study date or a DICOM UID
# pasted into a chat identifies an exam as surely as a name does.
PATIENT_TAGS = [
    ("patient_name", "PatientName"),
    ("patient_id", "PatientID"),
    ("patient_sex", "PatientSex"),
    ("patient_age", "PatientAge"),
    ("institution", "InstitutionName"),
    ("study_date", "StudyDate"),
    ("study_uid", "StudyInstanceUID"),
    ("series_uid", "SeriesInstanceUID"),
]


def text(ds, tag):
    v = getattr(ds, tag, None)
    if v is None:
        return ""
    if isinstance(v, (list, tuple, MultiValue)):
        return "/".join(str(x) for x in v)
    return str(v)          # a person name is one value, not a sequence of letters


def number(ds, tag):
    try:
        return float(text(ds, tag).split("/")[0])
    except ValueError:
        return None


def rounded(v):
    return None if v is None else round(v, 3)


def describe(series, show_patient):
    ds = series.datasets[0]
    row = {
        "study": series.study,
        "series_number": series.number,
        "description": series.description,
        "modality": series.modality,
        "body_part": text(ds, "BodyPartExamined"),
        "laterality": text(ds, "Laterality") or text(ds, "ImageLaterality"),
        "plane": series.plane,
        "slices": len(series.datasets),
        "rows": int(getattr(ds, "Rows", 0) or 0),
        "cols": int(getattr(ds, "Columns", 0) or 0),
        "pixel_spacing_mm": text(ds, "PixelSpacing"),
        "thickness_mm": number(ds, "SliceThickness"),
        "step_mm": rounded(series.step_mm),
        "step_min_mm": rounded(series.step_min_mm),
        "step_max_mm": rounded(series.step_max_mm),
        "spacing": series.spacing,
        "repeated_positions": series.repeated_positions,
        "tr_ms": number(ds, "RepetitionTime"),
        "te_ms": number(ds, "EchoTime"),
        "field_strength_t": number(ds, "MagneticFieldStrength"),
        "manufacturer": text(ds, "Manufacturer"),
        "scanner_model": text(ds, "ManufacturerModelName"),
    }
    if show_patient:
        for key, tag in PATIENT_TAGS:
            row[key] = text(ds, tag)
    return row


def fmt(v, unit=""):
    return "?" if v in (None, "") else "%g%s" % (v, unit)


def main():
    ap = argparse.ArgumentParser(description="List every imaging series under a folder (headers only).")
    ap.add_argument("path")
    ap.add_argument("--json", dest="json_out", default="", help="also write the listing as JSON")
    ap.add_argument("--show-patient", action="store_true",
                    help="include patient name, ID, sex, age, institution, exam date and "
                         "DICOM UIDs (hidden by default)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not os.path.exists(args.path):
        print("ERROR: path not found: " + args.path)
        return 2
    if args.json_out:
        try:                         # before the work, not after it
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        except OSError as e:
            print("ERROR: cannot create the folder for --json: %s" % e)
            return 2

    study = dicomlib.load_study(args.path)
    print("non-DICOM files skipped: %d" % study.skipped_files)
    print("duplicates skipped: %d" % study.duplicates)
    print("unreadable DICOM files: %d" % len(study.unreadable))
    for p in study.unreadable:
        print("  UNREADABLE: %s" % os.path.relpath(p, args.path))
    if study.unreadable:
        print("  These look like DICOM images but could not be read (damaged or cut short).")
        print("  The series they belong to are incomplete.")
    if not study.series:
        print("ERROR: no DICOM images found in " + args.path)
        return 2

    rows = [describe(s, args.show_patient) for s in study.series]
    by_study = {}
    for r in rows:
        by_study.setdefault(r["study"], []).append(r)
    print("studies: %d   series: %d   images: %d"
          % (len(by_study), len(rows), sum(r["slices"] for r in rows)))

    for index, group in by_study.items():
        head = group[0]
        print("")
        print("=" * 78)
        print("STUDY %d | %s %s %s" % (index, head["modality"], head["body_part"],
                                      head["laterality"]))
        print("  scanner: %s %s  field: %s" % (head["manufacturer"], head["scanner_model"],
                                              fmt(head["field_strength_t"], " T")))
        if args.show_patient:
            print("  patient: %s | id %s | sex %s | age %s | %s" % (
                head["patient_name"], head["patient_id"], head["patient_sex"],
                head["patient_age"], head["institution"]))
            print("  study date: %s" % (head["study_date"] or "?"))
        for r in group:
            print("  [%3s] %-28s %-2s %-9s n=%-4d %dx%d  thick %s  step %s  TR/TE %s/%s" % (
                r["series_number"] or "?", r["description"][:28], r["modality"], r["plane"],
                r["slices"], r["rows"], r["cols"], fmt(r["thickness_mm"], " mm"),
                fmt(r["step_mm"], " mm"), fmt(r["tr_ms"]), fmt(r["te_ms"])))
            if r["spacing"] == "irregular":
                print("        IRREGULAR SPACING: steps from %s to %s - slices may be missing"
                      % (fmt(r["step_min_mm"], " mm"), fmt(r["step_max_mm"], " mm")))
            if r["plane"] == "mixed":
                print("        several planes in one series (a localizer?): no slice step")
            if r["repeated_positions"]:
                print("        several images share a position (echoes or repeats)")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"skipped_files": study.skipped_files, "duplicates": study.duplicates,
                       "unreadable_files": len(study.unreadable), "series": rows},
                      fh, indent=2, ensure_ascii=False)
        print("")
        print("WROTE " + args.json_out)
    if study.unreadable:
        print("")
        print("INCOMPLETE: %d DICOM file(s) could not be read - see UNREADABLE lines above."
              % len(study.unreadable))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
