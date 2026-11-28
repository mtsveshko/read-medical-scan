"""Shared DICOM handling for the read-medical-scan scripts.

Everything here exists because a naive reader gets it wrong on real clinic
exports:

  * slices sorted by file name, InstanceNumber or Z come out shuffled for any
    plane but axial -> sort by position along the plane normal;
  * the same study shipped twice on one disc doubles every count -> deduplicate
    on SOPInstanceUID;
  * a damaged DICOM file disappears among the non-DICOM clutter -> count it
    separately and name it;
  * a stack with missing slices looks like a normal stack -> report irregular
    spacing;
  * a compressed study with no decoder installed loses slices silently ->
    raise DecodeError that names the fix;
  * raw 12-16 bit pixels dumped to an image are a black rectangle -> window.
"""
import os
from dataclasses import dataclass, field

import numpy as np
import pydicom
from pydicom.dataset import FileMetaDataset
from pydicom.uid import ImplicitVRLittleEndian

NON_DICOM_EXT = {
    ".zip", ".exe", ".chm", ".bat", ".inf", ".txt", ".pdf", ".ini", ".dll",
    ".htm", ".html", ".xml", ".json", ".png", ".jpg", ".jpeg", ".md", ".py",
}
DICOM_EXT = {".dcm", ".dicom", ".ima"}

# CT window presets: (center, width) in Hounsfield units
PRESETS = {
    "lung": (-600.0, 1500.0),
    "bone": (300.0, 1500.0),
    "soft": (40.0, 400.0),
    "brain": (40.0, 80.0),
    "mediastinum": (50.0, 350.0),
}

DECODER_HINT = ("Install the optional decoders and run again: "
                "pip install pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg")


class DecodeError(Exception):
    """Pixel data is present but could not be turned into an image."""


@dataclass
class Series:
    uid: str
    number: str = ""
    description: str = ""
    modality: str = ""
    plane: str = "unknown"          # sagittal | coronal | axial | oblique | mixed | unknown
    datasets: list = field(default_factory=list)
    files: list = field(default_factory=list)
    step_mm: float | None = None    # usual distance between slice positions
    step_min_mm: float | None = None
    step_max_mm: float | None = None
    spacing: str = "n/a"            # regular | irregular | n/a
    repeated_positions: bool = False
    study: int = 1                  # running number of the study it belongs to
    study_uid: str = ""


@dataclass
class Study:
    series: list = field(default_factory=list)
    skipped_files: int = 0          # clutter: not DICOM images at all
    duplicates: int = 0
    unreadable: list = field(default_factory=list)   # DICOM image files that could not be read


def _vector(value, n):
    try:
        v = [float(x) for x in value]
    except (TypeError, ValueError):
        return None
    return np.array(v) if len(v) == n else None


def _normal(ds):
    iop = _vector(getattr(ds, "ImageOrientationPatient", None), 6)
    if iop is None:
        return None
    n = np.cross(iop[:3], iop[3:])
    length = float(np.linalg.norm(n))
    return n / length if length > 0 else None


def plane_of(ds):
    """Plane from the geometry the scanner wrote, not from the series label.

    The slice normal is row x column direction; the patient axis it lies along
    names the plane (X = left-right -> sagittal, Y = front-back -> coronal,
    Z = head-foot -> axial).
    """
    n = _normal(ds)
    if n is None:
        return "unknown"
    axis = int(np.argmax(np.abs(n)))
    if abs(n[axis]) < 0.9:
        return "oblique"
    return ("sagittal", "coronal", "axial")[axis]


def has_geometry(ds):
    return (_normal(ds) is not None
            and _vector(getattr(ds, "ImagePositionPatient", None), 3) is not None)


def slice_position(ds):
    """Position of a slice along its own plane normal, in millimetres.

    Sorting on ImagePositionPatient[2] only works for axial stacks: a sagittal
    series has a constant Z. Projecting onto the normal works for every plane.
    Without geometry (radiographs, scouts) fall back to InstanceNumber.
    """
    n = _normal(ds)
    ipp = _vector(getattr(ds, "ImagePositionPatient", None), 3)
    if n is not None and ipp is not None:
        return float(np.dot(ipp, n))
    for tag in ("SliceLocation", "InstanceNumber"):
        v = getattr(ds, tag, None)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return 0.0


def _instance_number(ds):
    try:
        return float(getattr(ds, "InstanceNumber", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _candidate_files(path):
    if os.path.isfile(path):
        yield path
        return
    for root, dirs, names in os.walk(path):
        dirs.sort()                      # the same order on every machine
        for name in sorted(names):
            yield os.path.join(root, name)


def _looks_like_dicom(path):
    """True for a file that claims to be DICOM, by extension or by its magic bytes."""
    if os.path.splitext(path)[1].lower() in DICOM_EXT:
        return True
    try:
        with open(path, "rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"
    except OSError:
        return False


def _is_harmless_non_image(ds, sop_class):
    """A DICOM file without image rows: a legitimate non-image object (a report,
    a presentation state) or an image file that lost part of its header?

    A file cut short can end in the middle of the class UID itself, so an
    unknown class is not evidence of a non-image object. Only two cases count
    as harmless: a registered class that is not an image class, or an unknown
    (vendor) class in a header that is otherwise complete down to the series.
    """
    if not sop_class:
        return False
    name = str(getattr(sop_class, "name", "") or "")
    registered = name != str(sop_class)          # unknown UIDs are their own name
    if registered:
        return "Image Storage" not in name
    return bool(getattr(ds, "SeriesInstanceUID", None))


def _describe_spacing(series):
    """Fill plane, step and spacing from ALL frames of a series, not the first."""
    planes = {plane_of(d) for d in series.datasets}
    series.plane = planes.pop() if len(planes) == 1 else "mixed"
    if series.plane == "mixed" or not all(has_geometry(d) for d in series.datasets):
        return
    positions = sorted({round(slice_position(d), 2) for d in series.datasets})
    series.repeated_positions = len(positions) < len(series.datasets)
    if len(positions) < 2:
        return
    steps = np.diff(positions)
    series.step_mm = float(np.median(steps))
    series.step_min_mm = float(steps.min())
    series.step_max_mm = float(steps.max())
    uneven = (series.step_max_mm > 1.5 * series.step_mm
              or series.step_min_mm < 0.5 * series.step_mm)
    series.spacing = "irregular" if uneven else "regular"


def load_study(path, with_pixels=False):
    """Read every DICOM image under `path`, deduplicated and sorted per series."""
    study = Study()
    by_key = {}
    study_number = {}
    seen_sop = set()
    for p in _candidate_files(path):
        name = os.path.basename(p)
        if name.upper() == "DICOMDIR" or os.path.splitext(name)[1].lower() in NON_DICOM_EXT:
            study.skipped_files += 1
            continue
        claims_dicom = _looks_like_dicom(p)
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=not with_pixels, force=True)
        except Exception:
            if claims_dicom:
                study.unreadable.append(p)
            else:
                study.skipped_files += 1
            continue
        sop_class = getattr(ds, "SOPClassUID", None)
        if not sop_class or getattr(ds, "Rows", None) is None:
            if claims_dicom and not _is_harmless_non_image(ds, sop_class):
                study.unreadable.append(p)
            else:
                study.skipped_files += 1
            continue
        sop = str(getattr(ds, "SOPInstanceUID", "") or "")
        if sop:
            if sop in seen_sop:
                study.duplicates += 1
                continue
            seen_sop.add(sop)
        study_uid = str(getattr(ds, "StudyInstanceUID", "") or "")
        series_uid = str(getattr(ds, "SeriesInstanceUID", "") or "no-series-uid")
        number = study_number.setdefault(study_uid, len(study_number) + 1)
        s = by_key.get((study_uid, series_uid))
        if s is None:
            s = by_key[(study_uid, series_uid)] = Series(
                uid=series_uid,
                number=str(getattr(ds, "SeriesNumber", "") or ""),
                description=str(getattr(ds, "SeriesDescription", "")
                                or getattr(ds, "ProtocolName", "") or ""),
                modality=str(getattr(ds, "Modality", "") or ""),
                study=number,
                study_uid=study_uid,
            )
        s.datasets.append(ds)
        s.files.append(p)

    for s in by_key.values():
        order = sorted(range(len(s.datasets)),
                       key=lambda i: (slice_position(s.datasets[i]), _instance_number(s.datasets[i])))
        s.datasets = [s.datasets[i] for i in order]
        s.files = [s.files[i] for i in order]
        _describe_spacing(s)

    def order_key(s):
        try:
            return (s.study, 0, int(s.number), s.description)
        except ValueError:
            return (s.study, 1, 0, s.description)

    study.series = sorted(by_key.values(), key=order_key)
    return study


def pixels(ds):
    """Pixel values as float32 with rescale slope/intercept applied."""
    meta = getattr(ds, "file_meta", None)
    if meta is None:
        meta = ds.file_meta = FileMetaDataset()
    if getattr(meta, "TransferSyntaxUID", None) is None:
        # Old exports carry no file meta header; they are plain implicit little endian.
        meta.TransferSyntaxUID = ImplicitVRLittleEndian
    syntax = meta.TransferSyntaxUID
    try:
        arr = ds.pixel_array
    except Exception as e:
        # Library errors here run to many lines (one per missing plugin). Keep the
        # headline, and only blame a missing decoder when that is the actual cause.
        headline = (str(e).splitlines() or [""])[0].strip().rstrip(":")
        detail = "[%s: %s]" % (type(e).__name__, headline)
        name = getattr(syntax, "name", str(syntax))
        if getattr(syntax, "is_compressed", False):
            if "missing" in str(e).lower() or "no available" in str(e).lower():
                raise DecodeError("the study is compressed (%s) and no decoder for it is "
                                  "installed. %s %s" % (name, DECODER_HINT, detail)) from e
            raise DecodeError("compressed pixel data (%s) could not be decoded; the file may be "
                              "damaged %s" % (name, detail)) from e
        raise DecodeError("pixel data could not be read; the file may be damaged or incomplete "
                          "%s" % detail) from e
    arr = np.asarray(arr).astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    if slope != 1.0 or intercept != 0.0:
        arr = arr * slope + intercept
    return arr


def _first_number(value):
    if value is None:
        return None
    if hasattr(value, "__iter__") and not isinstance(value, str):
        value = list(value)
        if not value:
            return None
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def window_uint8(ds, arr, preset="auto"):
    """Map pixel values to 0..255 with the best window available.

    A named preset wins. Otherwise the window stored in the file; otherwise a
    1-99 percentile stretch over everything above the background floor.
    """
    if preset != "auto" and preset not in PRESETS:
        raise ValueError("unknown window %r; choose auto or one of: %s"
                         % (preset, ", ".join(sorted(PRESETS))))
    center = width = None
    if preset != "auto":
        center, width = PRESETS[preset]
    else:
        center = _first_number(getattr(ds, "WindowCenter", None))
        width = _first_number(getattr(ds, "WindowWidth", None))

    if center is not None and width is not None and width > 0:
        lo, hi = center - width / 2.0, center + width / 2.0
    else:
        finite = arr[np.isfinite(arr)]
        if finite.size:
            above = finite[finite > finite.min()]
            lo, hi = np.percentile(above if above.size > 100 else finite, [1.0, 99.0])
        else:
            lo, hi = 0.0, 1.0
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max())
            if hi <= lo:
                hi = lo + 1.0

    out = np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0
    if str(getattr(ds, "PhotometricInterpretation", "") or "").upper() == "MONOCHROME1":
        out = 255.0 - out
    return out.astype(np.uint8)
