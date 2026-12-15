"""Universal micrograph calibration: microns_per_px from a strict source priority, never a default.

Priority (the first source that is present decides; a present but unusable source fails, it is not skipped):
  1. override       microns_per_px given by the caller (e.g. the `microns_per_px` column of a lab's micrographs.csv)
  2. TIFF metadata  FEI / Thermo Fisher tag 34682  INI text, [Scan] PixelWidth in metres
                    Zeiss SmartSEM tag 34118       "AP_IMAGE_PIXEL_SIZE" / "Image Pixel Size = 2.233 nm"
                    ImageJ ImageDescription        "unit=micron" (or nm, \\u00B5m, ...) + XResolution = px per unit
                    plain TIFF                     XResolution + ResolutionUnit (generic_tiff_um_per_px)
  3. NETL footer    white footer with a scale bar and a "10µm" / "100µm" label, measured with 01_preprocess.py's
                    own functions and rounding, so NETL BMPs give exactly the microns_per_px in data/metadata.csv
Nothing applies -> status "unknown_calibration", microns_per_px None, and `detail` says what was tried.

calibrate() returns {"microns_per_px", "source", "crop_box", "status", "detail"}.
crop_box = (top, bottom, left, right) of the region free of instrument overlays, in the 01 convention. Only the
NETL footer and an FEI data bar (header [Image] ResolutionY < image height) are detected; otherwise it is the
full frame, and the caller must remove any other burned-in overlay itself (strict rule 2 in CLAUDE.md).

Importable on Windows: needs only numpy, Pillow (TIFF tags) and OpenCV (footer fallback, loaded lazily).
"""
from __future__ import annotations

import functools
import importlib.util
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS_OK, STATUS_UNKNOWN = "ok", "unknown_calibration"
PLAUSIBLE_UPX = (1e-5, 100.0)      # µm/px: 0.01 nm (HRTEM) .. 100 µm (stitched macro images); outside = a unit error
ANISOTROPY_TOL = 0.01              # X vs Y pixel size may differ by 1 %; more = non-square pixels, refuse
TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
FEI_TAG, ZEISS_TAG = 34682, 34118
TAG_DESCRIPTION, TAG_XRES, TAG_YRES, TAG_RES_UNIT = 270, 282, 283, 296
_UNIT_UM = {"pm": 1e-6, "nm": 1e-3, "um": 1.0, "mm": 1e3, "cm": 1e4, "m": 1e6}


def unit_to_um(unit: str) -> float | None:
    """µm per one `unit` ("nm", "µm", "micron", ImageJ's "\\u00B5m", ...), None if not a length unit."""
    u = unit.strip().strip('"').lower().replace("\\u00b5", "u").replace("µ", "u").replace("μ", "u")
    u = {"micron": "um", "microns": "um", "micrometer": "um", "micrometre": "um"}.get(u, u)
    return _UNIT_UM.get(u)


def _result(upx, source, crop_box, status=STATUS_OK, detail=""):
    return {"microns_per_px": upx, "source": source, "crop_box": crop_box, "status": status, "detail": detail}


def _unknown(source: str, detail: str, crop_box=None) -> dict:
    return _result(None, source, crop_box, STATUS_UNKNOWN, detail)


def _checked(upx, source: str, crop_box, detail: str = "") -> dict:
    """ok if upx is a finite, plausible micrograph scale; otherwise a loud unknown_calibration."""
    if upx is None or not math.isfinite(upx) or not PLAUSIBLE_UPX[0] <= upx <= PLAUSIBLE_UPX[1]:
        return _unknown(source, f"implausible microns_per_px {upx!r} (allowed {PLAUSIBLE_UPX[0]:g}..{PLAUSIBLE_UPX[1]:g}); "
                                f"{detail}".rstrip("; "), crop_box)
    return _result(float(upx), source, crop_box, detail=detail)


def _as_float(v) -> float | None:
    """TIFF rational / number / (num, den) -> float."""
    if v is None:
        return None
    if isinstance(v, tuple):
        if len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            return v[0] / v[1] if v[1] else None
        v = v[0] if v else None
    try:
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _text(v) -> str:
    if isinstance(v, tuple) and all(isinstance(x, int) for x in v):
        v = bytes(v)
    if isinstance(v, (bytes, bytearray)):
        try:
            return bytes(v).decode("utf-8")
        except UnicodeDecodeError:
            return bytes(v).decode("latin-1")   # Zeiss headers store µ as byte 0xB5
    return "" if v is None else str(v)


def _frame(shape) -> tuple[int, int, int, int] | None:
    return (0, int(shape[0]), 0, int(shape[1])) if shape else None


def _image_shape(path) -> tuple[int, int] | None:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.height, im.width
    except Exception:
        return None


# ---------------------------------------------------------------- priority 2: TIFF metadata
def read_tiff_tags(path) -> tuple[dict, tuple[int, int]] | None:
    """({tag: value} of the first IFD, (height, width)), or None if the file is not a TIFF.
    Pillow parses the IFD without decoding pixels, so vendor tags of large or 16-bit images are cheap to read."""
    with open(path, "rb") as f:
        if f.read(4) not in TIFF_MAGIC:
            return None
    from PIL import Image
    with Image.open(path) as im:
        return dict(im.tag_v2), (im.height, im.width)


def _ini_value(text: str, section: str, key: str) -> str | None:
    block = re.search(rf"^\[{section}\][ \t]*\r?$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    m = re.search(rf"^[ \t]*{key}[ \t]*=[ \t]*([^\r\n]*)", block.group(1) if block else "", re.M)
    return m.group(1).strip() if m and m.group(1).strip() else None


def fei_um_per_px(text: str, shape) -> dict:
    """FEI / Thermo Fisher tag 34682: INI header, [Scan] PixelWidth in metres (some tools: [EScan])."""
    src = "tiff:fei_34682"
    pw = _ini_value(text, "Scan", "PixelWidth") or _ini_value(text, "EScan", "PixelWidth")
    if pw is None:
        return _unknown(src, "FEI header without [Scan] PixelWidth", _frame(shape))
    try:
        upx = float(pw) * 1e6
    except ValueError:
        return _unknown(src, f"FEI PixelWidth is not a number: {pw!r}", _frame(shape))
    if not upx > 0:   # also NaN; a zero width must fail, not slip past the square-pixel check below
        return _unknown(src, f"FEI PixelWidth must be > 0: {pw!r}", _frame(shape))
    ph = _ini_value(text, "Scan", "PixelHeight") or _ini_value(text, "EScan", "PixelHeight")
    if ph is not None:
        try:
            phf = float(ph)
        except ValueError:
            return _unknown(src, f"FEI PixelHeight is not a number: {ph!r}", _frame(shape))
        if not phf > 0:
            return _unknown(src, f"FEI PixelHeight must be > 0: {ph!r}", _frame(shape))
    if ph is not None and abs(float(ph) - float(pw)) > ANISOTROPY_TOL * abs(float(pw)):
        return _unknown(src, f"non-square pixels: PixelWidth {pw} vs PixelHeight {ph} m", _frame(shape))
    crop, detail = _frame(shape), f"[Scan] PixelWidth={pw} m"
    ry, rx = _ini_value(text, "Image", "ResolutionY"), _ini_value(text, "Image", "ResolutionX")
    if crop and ry and ry.isdigit() and 0 < int(ry) < shape[0]:   # rows below the scan = FEI data bar
        crop = (0, int(ry), 0, min(int(rx), shape[1]) if rx and rx.isdigit() else shape[1])
        detail += f"; data bar below row {ry} excluded"
    return _checked(upx, src, crop, detail)


_ZEISS_AP = re.compile(r"AP_IMAGE_PIXEL_SIZE\s*[\r\n]+[^=\r\n]*=\s*([-+0-9.eE]+)\s*([^\s\x00]+)")
_ZEISS_ANY = re.compile(r"^[^\S\r\n]*(?:Image\s+)?Pixel\s+Size\s*=\s*([-+0-9.eE]+)\s*([^\s\x00]+)", re.M | re.I)


def zeiss_um_per_px(text: str, shape) -> dict:
    """Zeiss SmartSEM tag 34118 (CZ_SEM): "AP_IMAGE_PIXEL_SIZE" followed by "Image Pixel Size = 2.233 nm"."""
    src = "tiff:zeiss_34118"
    m = _ZEISS_AP.search(text) or _ZEISS_ANY.search(text)
    if m is None:
        return _unknown(src, "Zeiss header without AP_IMAGE_PIXEL_SIZE / Pixel Size", _frame(shape))
    f = unit_to_um(m.group(2))
    if f is None:
        return _unknown(src, f"Zeiss pixel size unit not a length: {m.group(2)!r}", _frame(shape))
    try:
        upx = float(m.group(1)) * f
    except ValueError:
        return _unknown(src, f"Zeiss pixel size is not a number: {m.group(1)!r}", _frame(shape))
    return _checked(upx, src, _frame(shape), f"Pixel Size = {m.group(1)} {m.group(2)}")


def imagej_um_per_px(desc: str, tags: dict, shape) -> dict | None:
    """ImageJ: description 'unit=<length unit>' + XResolution (pixels per unit). None = ImageJ says uncalibrated."""
    src = "tiff:imagej"
    m = re.search(r"^unit=(.+?)\s*$", desc, re.M)
    f = unit_to_um(m.group(1)) if m else None
    if f is None:                       # no unit, unit=pixel, unit=inch ...: ImageJ has no spatial calibration
        return None
    xres, yres = _as_float(tags.get(TAG_XRES)), _as_float(tags.get(TAG_YRES))
    if not xres or xres <= 0:
        return _unknown(src, f"ImageJ unit={m.group(1)} but no XResolution", _frame(shape))
    if yres and abs(xres - yres) > ANISOTROPY_TOL * xres:
        return _unknown(src, f"non-square pixels: XResolution {xres:g} vs YResolution {yres:g}", _frame(shape))
    return _checked(f / xres, src, _frame(shape), f"unit={m.group(1)}, XResolution={xres:g} px/unit")


def generic_tiff_um_per_px(xres: float | None, yres: float | None, unit_code: int | None) -> float | None:
    """µm/px from plain TIFF XResolution / YResolution (pixels per unit) and ResolutionUnit
    (1 = none, 2 = inch, 3 = centimetre; 2 is the TIFF default when the tag is absent).
    None = these tags do not describe a physical pixel size that can be trusted for a micrograph.
    Only centimetre units are trusted: inch values are almost always print-DPI defaults (72/96/300 dpi)."""
    if unit_code != 3 or not xres or not yres or xres <= 0 or yres <= 0:
        return None  # reject missing units and inch-based print DPI defaults
    if abs(xres - yres) / max(xres, yres) > ANISOTROPY_TOL:
        return None  # reject non-square pixels, matching vendor/ImageJ paths
    return 10_000.0 / float(xres)  # 1 cm = 10,000 µm


def tiff_calibration(path) -> dict | None:
    """Priority 2. A dict (ok or a loud failure) if the TIFF carries calibration metadata, None if it carries none."""
    read = read_tiff_tags(path)
    if read is None:
        return None
    tags, shape = read
    if FEI_TAG in tags:
        return fei_um_per_px(_text(tags[FEI_TAG]), shape)
    if ZEISS_TAG in tags:
        return zeiss_um_per_px(_text(tags[ZEISS_TAG]), shape)
    desc = _text(tags.get(TAG_DESCRIPTION))
    if desc.startswith("ImageJ="):
        return imagej_um_per_px(desc, tags, shape)  # None: ImageJ's own "uncalibrated" beats generic dpi tags
    xres = _as_float(tags.get(TAG_XRES))
    if xres:
        unit = int(_as_float(tags.get(TAG_RES_UNIT)) or 2)
        upx = generic_tiff_um_per_px(xres, _as_float(tags.get(TAG_YRES)), unit)
        if upx is not None:
            return _checked(upx, "tiff:resolution", _frame(shape), f"XResolution={xres:g} px per unit {unit}")
    return None


# ---------------------------------------------------------------- priority 3: NETL footer scale bar
@functools.lru_cache(maxsize=1)
def _netl_module():
    """01_preprocess.py as a module (same name and cached object as predict.py's loader)."""
    if "pre01" in sys.modules:
        return sys.modules["pre01"]
    spec = importlib.util.spec_from_file_location("pre01", ROOT / "src" / "01_preprocess.py")
    mod = sys.modules["pre01"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def netl_footer_calibration(gray) -> dict:
    """Exactly 01_preprocess.process_image's measurement (without writing a clean image), same statuses, same rounding."""
    m01 = _netl_module()
    src = "netl_footer"
    H, W = gray.shape
    top, bottom, left, right = m01.find_body(gray)
    footer = gray[bottom:]
    bar_px, bar_row, x0, x1 = m01.find_scale_bar(footer) if footer.size else (0, -1, 0, 0)
    lw = m01.label_width(footer, bar_row, x0, x1) if bar_px >= m01.MIN_BAR_PX else 0
    um = m01.label_to_um(lw)
    crop = (top, bottom, left, right)
    if bottom - top < 0.5 * H or right - left < 0.5 * W:
        return _unknown(src, "no micrograph body with a white footer (01: body_not_found)")
    if bar_px < m01.MIN_BAR_PX:
        return _unknown(src, "no scale bar in a footer below the image (01: no_scale_bar)", crop)
    if um is None:
        return _unknown(src, f"scale-bar label {lw} px wide is not a known label (01: unknown_scale_label)", crop)
    return _checked(round(um / bar_px, 6), src, crop, f"scale bar {um:g} um / {bar_px} px")


# ---------------------------------------------------------------- entry point
def calibrate(path=None, microns_per_px=None, gray=None) -> dict:
    """microns_per_px of one micrograph by the module's priority order. `gray` (2-D uint8) skips re-reading the
    image for the footer fallback; `path` is needed for TIFF metadata. Never returns a default scale."""
    shape = gray.shape[:2] if gray is not None else (_image_shape(path) if path is not None else None)
    if microns_per_px is not None:                                       # 1. override
        try:
            v = float(microns_per_px)
        except (TypeError, ValueError):
            return _unknown("override", f"microns_per_px is not a number: {microns_per_px!r}", _frame(shape))
        return _checked(v, "override", _frame(shape), "given by caller")
    tried = ["no override"]
    if path is not None:                                                 # 2. TIFF metadata
        try:
            res = tiff_calibration(path)
        except OSError as e:
            return _unknown("none", f"unreadable file: {e}")
        if res is not None:
            return res
        tried.append("no TIFF calibration metadata")
    if gray is None and path is not None:                                # 3. NETL footer
        import cv2
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)               # same read as 01_preprocess
    if gray is None:
        return _unknown("none", "; ".join(tried + ["image unreadable"]))
    res = netl_footer_calibration(gray)
    if res["status"] == STATUS_OK:
        return res
    return _unknown("none", "; ".join(tried + [f"NETL footer: {res['detail']}"]), res["crop_box"])
