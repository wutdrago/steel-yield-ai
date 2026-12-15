"""Multi-lab ingest: validate a lab's 3-table dataset bundle, export NETL into the same schema, stage EPFL downloads.

Bundle layout (one folder per lab; images may sit anywhere under --image-root, default = the bundle folder):
  specimens.csv         lab_id, heat_id, specimen_id [, composition_basis, heat_treatment, processing_route,
                        product_form, notes] + one column per element in wt% (C, Cr, Mo, ...; "<0.01" allowed)
  mechanical_tests.csv  lab_id, heat_id, specimen_id, test_temperature_C, yield_strength_MPa
                        [, test_id, uts_MPa, elongation_pct, reduction_area_pct, ys_definition, strain_rate_per_s,
                        loading_direction, notes]
  micrographs.csv       lab_id, heat_id, specimen_id, image_path [, image_id, microns_per_px, calibration_source,
                        modality, magnification, etchant, notes]
A blank microns_per_px is allowed only if src/calibration.py can read the scale from the image itself
(FEI / Zeiss / ImageJ TIFF metadata or a NETL-style footer scale bar). heat_id is the group for leakage-safe splits.

Subcommands
  validate <dataset_dir> [--image-root DIR] [--cross-check]
      Schema, key, range, physics and cross-table checks; prints a QA report.
      Exit 0 = valid (warnings allowed), 1 = validation errors, 2 = a table is missing or empty (as qc_folder.py).
  export-netl [<out_dir>] [--netl-data DIR]
      data/tensile*.csv + data/metadata.csv -> the 3 tables (default data/external/netl_v2/, gitignored), then the
      golden end-to-end test: calibration.py must reproduce every metadata.csv microns_per_px exactly from the raw
      BMP footers, and `validate` must pass.
  stage-epfl [--downloads DIR] [--dest DIR] [--extract]
      Copies mechanical-fig14-15-18.zip / ebsd.zip from ~/Downloads into data/external/epfl/ (gitignored) and lists
      their contents read-only. --extract also unpacks the .xlsx (-> mechanical/) and the .h5oina EBSD maps
      (-> ebsd_maps/), with zip-slip checks; the multi-GB EDS .raw cubes are skipped. Missing files are skipped.
  export-epfl [<out_dir>] [--epfl-dir DIR]
      Navarre et al., Addit. Manuf. 97 (2025) 104620 (CC BY 4.0): the 8 alloy x heat-treatment conditions whose
      tensile curves and EBSD map agree in file name, internal specimen label and the paper (EPFL_CLEAN) -> the 3
      tables (default data/external/epfl_v2/, gitignored), then `validate`. Yield strength is computed here from
      the raw force-extension curves (0.2 % offset, paper geometry) and flagged as such in ys_definition.
      Needs openpyxl and h5py (WSL full environment).
"""
from __future__ import annotations

import argparse
import math
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("specimens", "mechanical_tests", "micrographs")
KEYS = ["lab_id", "heat_id", "specimen_id"]
ELEMENTS = ["Fe", "C", "Mn", "Si", "P", "S", "Cr", "Ni", "Mo", "W", "V", "Nb", "Ti", "Al", "Cu", "Co", "B", "N", "O",
            "Ta", "Hf", "Re", "Zr", "Y", "Sn", "As", "Sb", "Ca", "Mg", "Ce", "La", "Pb", "Bi", "Zn", "H", "Se", "Te"]
REQUIRED = {"specimens": KEYS,
            "mechanical_tests": KEYS + ["test_temperature_C", "yield_strength_MPa"],
            "micrographs": KEYS + ["image_path"]}
OPTIONAL = {"specimens": ["composition_basis", "heat_treatment", "processing_route", "product_form", "notes"] + ELEMENTS,
            "mechanical_tests": ["test_id", "uts_MPa", "elongation_pct", "reduction_area_pct", "ys_definition",
                                 "strain_rate_per_s", "loading_direction", "notes"],
            "micrographs": ["image_id", "microns_per_px", "calibration_source", "modality", "magnification",
                            "etchant", "notes"]}
COMP_SUM_MAX = 100.5        # wt% rounding slack
YS_WARN_MPA, T_WARN_C = 4000.0, 1500.0
MAX_SHOWN = 8               # examples printed per check
EPFL_ZIPS = ["mechanical-fig14-15-18.zip", "ebsd.zip"]


# ---------------------------------------------------------------- report
class Report:
    def __init__(self):
        self.errors: dict[str, list[str]] = defaultdict(list)
        self.warnings: dict[str, list[str]] = defaultdict(list)
        self.info: list[str] = []

    def error(self, check: str, where: str, msg: str):
        self.errors[check].append(f"[{where}] {msg}")

    def warn(self, check: str, where: str, msg: str):
        self.warnings[check].append(f"[{where}] {msg}")

    def n_errors(self) -> int:
        return sum(map(len, self.errors.values()))

    def print(self, title: str, out=None):
        out = out or sys.stdout
        print(f"== {title}", file=out)
        for line in self.info:
            print(f"  {line}", file=out)
        for label, groups in (("ERRORS", self.errors), ("WARNINGS", self.warnings)):
            n = sum(map(len, groups.values()))
            if not n:
                continue
            print(f"{label} ({n}):", file=out)
            for check, items in groups.items():
                print(f"  {check}: {len(items)}", file=out)
                for it in items[:MAX_SHOWN]:
                    print(f"    {it}", file=out)
                if len(items) > MAX_SHOWN:
                    print(f"    ... and {len(items) - MAX_SHOWN} more", file=out)


def where(table: str, i: int) -> str:
    return f"{table}.csv:{i + 2}"     # +2: header is line 1, pandas index 0 is line 2


def number(s: str) -> float | None:
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def wt_pct(s: str) -> tuple[float | None, bool]:
    """('<0.01' -> (0.005, True)), ('0.15' -> (0.15, True)), ('' -> (None, True)), ('abc' -> (None, False))."""
    s = s.strip()
    if not s:
        return None, True
    if s.startswith("<"):
        v = number(s[1:])
        return (v / 2 if v is not None else None), v is not None
    v = number(s)
    return v, v is not None


# ---------------------------------------------------------------- validate
def load_tables(d: Path, rep: Report) -> dict[str, pd.DataFrame] | None:
    tables, problems = {}, []
    for t in TABLES:
        p = d / f"{t}.csv"
        if not p.is_file():
            problems.append(f"{t}.csv missing")
            continue
        try:
            df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()
        df.columns = [c.strip() for c in df.columns]
        df = df.fillna("").apply(lambda col: col.str.strip())    # fillna: short (ragged) rows -> blank cells
        if df.empty:
            problems.append(f"{t}.csv has no data rows")
        tables[t] = df
    for p in problems:
        rep.error("missing/empty table", d.name or str(d), p)
    return None if problems else tables


def check_columns(tables, rep: Report):
    for t, df in tables.items():
        missing = [c for c in REQUIRED[t] if c not in df.columns]
        for c in missing:
            rep.error("required column", f"{t}.csv:1", f"missing column '{c}'")
        extra = [c for c in df.columns if c not in REQUIRED[t] + OPTIONAL[t]]
        if extra:
            rep.warn("unknown column (ignored)", f"{t}.csv:1", ", ".join(extra))
        for c in REQUIRED[t]:                       # add missing required columns as blank so row checks still run
            if c not in df.columns:
                df[c] = ""


def check_keys(tables, rep: Report):
    for t, df in tables.items():
        for i, r in df.iterrows():
            blank = [k for k in KEYS if not r[k]]
            if blank:
                rep.error("missing key", where(t, i), f"blank {', '.join(blank)}")
    labs = sorted({x for df in tables.values() for x in df["lab_id"] if x})
    if len(labs) > 1:
        rep.warn("several lab_ids in one bundle", "all", ", ".join(labs))


def check_specimens(df: pd.DataFrame, rep: Report):
    dup = df[df.duplicated(["lab_id", "specimen_id"], keep=False) & (df["specimen_id"] != "")]
    for i, r in dup.iterrows():
        rep.error("duplicate specimen", where("specimens", i), f"({r.lab_id}, {r.specimen_id}) appears more than once")
    els = [e for e in ELEMENTS if e in df.columns]
    if not els:
        rep.warn("no composition", "specimens.csv:1", "no element columns (C, Cr, ...): rows cannot be used for prediction")
    comps = {}
    for i, r in df.iterrows():
        total = 0.0
        for e in els:
            v, ok = wt_pct(r[e])
            if not ok:
                rep.error("composition not a number", where("specimens", i), f"{e} = {r[e]!r}")
            elif v is not None and not 0 <= v <= 100:
                rep.error("composition out of 0-100 wt%", where("specimens", i), f"{e} = {r[e]}")
            elif v is not None:
                total += v
        if total > COMP_SUM_MAX:
            rep.error("composition sum > 100 wt%", where("specimens", i), f"sum = {total:.2f}")
        basis = r.get("composition_basis", "")
        if basis and basis.lower() not in {"measured", "nominal"}:
            rep.warn("composition_basis", where("specimens", i), f"{basis!r} (expected measured / nominal)")
        comps.setdefault((r.lab_id, r.heat_id), {})[tuple(r[e] for e in els)] = i
    for (lab, heat), variants in comps.items():
        if heat and len(variants) > 1:
            rep.warn("heat with different compositions", f"specimens.csv heat {heat}",
                     f"{len(variants)} different composition rows (lines {sorted(i + 2 for i in variants.values())})")


def check_mechanical(df: pd.DataFrame, rep: Report):
    for i, r in df.iterrows():
        w = where("mechanical_tests", i)
        ys, t = number(r["yield_strength_MPa"]), number(r["test_temperature_C"])
        uts = number(r["uts_MPa"]) if r.get("uts_MPa", "") else None
        if ys is None:
            rep.error("yield strength not a number", w, f"yield_strength_MPa = {r['yield_strength_MPa']!r}")
        elif ys <= 0:
            rep.error("yield strength <= 0", w, f"yield_strength_MPa = {r['yield_strength_MPa']}")
        elif ys > YS_WARN_MPA:
            rep.warn("yield strength > 4000 MPa (unit?)", w, f"{ys:g} MPa")
        if r.get("uts_MPa", "") and uts is None:
            rep.error("UTS not a number", w, f"uts_MPa = {r['uts_MPa']!r}")
        elif uts is not None and uts <= 0:
            rep.error("UTS <= 0", w, f"uts_MPa = {r['uts_MPa']}")
        elif uts is not None and ys is not None and ys > 0 and ys >= uts:
            rep.error("yield strength >= UTS", w, f"YS {ys:g} >= UTS {uts:g} MPa")
        if t is None:
            rep.error("test temperature not a number", w, f"test_temperature_C = {r['test_temperature_C']!r}")
        elif t <= -273.15:
            rep.error("test temperature below absolute zero", w, f"{t:g} C")
        elif t > T_WARN_C:
            rep.warn("test temperature > 1500 C (unit?)", w, f"{t:g} C")
        if r.get("reduction_area_pct", ""):                   # a fraction of the cross-section: bounded by 100
            v = number(r["reduction_area_pct"])
            if v is None or not 0 <= v <= 100:
                rep.error("reduction_area_pct not in 0-100", w, f"reduction_area_pct = {r['reduction_area_pct']!r}")
        if r.get("elongation_pct", ""):                       # not bounded: hot / superplastic tests exceed 100 %
            v = number(r["elongation_pct"])
            if v is None or v < 0:
                rep.error("elongation_pct not >= 0", w, f"elongation_pct = {r['elongation_pct']!r}")
            elif v > 100:
                rep.warn("elongation > 100 % (check)", w, f"{v:g} % at {r['test_temperature_C']} C")


def check_micrographs(df: pd.DataFrame, image_root: Path, cross_check: bool, rep: Report) -> Counter:
    sources = Counter()
    for i, r in df[df.duplicated("image_path", keep=False) & (df["image_path"] != "")].iterrows():
        rep.warn("same image listed twice", where("micrographs", i), r["image_path"])
    for i, r in df.iterrows():
        w = where("micrographs", i)
        if not r["image_path"]:
            continue                                            # reported by check_keys-like required check below
        path = (image_root / r["image_path"]).resolve()
        if not path.is_file():
            rep.error("image file not found", w, f"{r['image_path']} (under {image_root})")
            continue
        given = r.get("microns_per_px", "")
        if given:
            v = number(given)
            if v is None or v <= 0:
                rep.error("microns_per_px not > 0", w, f"microns_per_px = {given!r}")
                continue
            res = C.calibrate(path, microns_per_px=v)
            if res["status"] != C.STATUS_OK:
                rep.error("microns_per_px implausible", w, res["detail"])
                continue
            sources["microns_per_px column"] += 1
            if cross_check:
                auto = C.calibrate(path)
                if auto["status"] == C.STATUS_OK and abs(auto["microns_per_px"] - v) > 0.01 * v:
                    rep.warn("microns_per_px differs from image metadata", w,
                             f"column {v:g} vs {auto['source']} {auto['microns_per_px']:g} um/px")
        else:
            res = C.calibrate(path)
            if res["status"] != C.STATUS_OK:
                rep.error("unknown_calibration", w, f"blank microns_per_px and {res['detail']}")
                continue
            sources[res["source"]] += 1
    for i, r in df[df["image_path"] == ""].iterrows():
        rep.error("missing image_path", where("micrographs", i), "blank image_path")
    return sources


def check_references(tables, rep: Report):
    spec = tables["specimens"]
    heat_of = {(r.lab_id, r.specimen_id): r.heat_id for r in spec.itertuples()}
    for t in ("mechanical_tests", "micrographs"):
        for i, r in tables[t].iterrows():
            key = (r["lab_id"], r["specimen_id"])
            if not r["specimen_id"]:
                continue
            if key not in heat_of:
                rep.error("unknown specimen", where(t, i), f"({key[0]}, {key[1]}) is not in specimens.csv")
            elif r["heat_id"] and heat_of[key] != r["heat_id"]:
                rep.error("heat_id disagrees with specimens.csv", where(t, i),
                          f"{r['specimen_id']}: heat_id {r['heat_id']!r} here vs {heat_of[key]!r} in specimens.csv")
    tested = {(r["lab_id"], r["specimen_id"]) for _, r in tables["mechanical_tests"].iterrows()}
    for i, r in spec.iterrows():
        if r["specimen_id"] and (r["lab_id"], r["specimen_id"]) not in tested:
            rep.warn("specimen without mechanical tests", where("specimens", i), r["specimen_id"])


def validate(dataset_dir: Path, image_root: Path | None = None, cross_check: bool = False, out=None) -> int:
    out = out or sys.stdout
    dataset_dir = Path(dataset_dir)
    rep = Report()
    tables = load_tables(dataset_dir, rep) if dataset_dir.is_dir() else None
    if tables is None:
        if not dataset_dir.is_dir():
            rep.error("missing/empty table", str(dataset_dir), "not a folder")
        rep.print(f"validate {dataset_dir}", out)
        print("RESULT: MISSING/EMPTY TABLES (exit 2)", file=out)
        return 2
    check_columns(tables, rep)
    check_keys(tables, rep)
    check_specimens(tables["specimens"], rep)
    check_mechanical(tables["mechanical_tests"], rep)
    sources = check_micrographs(tables["micrographs"], Path(image_root or dataset_dir), cross_check, rep)
    check_references(tables, rep)
    s, m, g = (tables[t] for t in TABLES)
    rep.info += [f"specimens.csv         {len(s):5d} rows, {s.loc[s['heat_id'] != '', 'heat_id'].nunique():4d} heats",
                 f"mechanical_tests.csv  {len(m):5d} rows",
                 f"micrographs.csv       {len(g):5d} rows; calibrated: "
                 + (", ".join(f"{n} {k}" for k, n in sources.most_common()) or "none")]
    rep.print(f"validate {dataset_dir}", out)
    n = rep.n_errors()
    print(f"RESULT: {'VALID' if not n else f'INVALID, {n} errors'} (exit {int(bool(n))})", file=out)
    return int(bool(n))


# ---------------------------------------------------------------- export-netl
def export_netl(out_dir: Path, netl_data: Path) -> int:
    tensile = sorted(netl_data.glob("tensile*.csv"))
    meta_csv, raw_root = netl_data / "metadata.csv", netl_data / "raw_images"
    if len(tensile) != 1 or not meta_csv.is_file():
        print(f"export-netl: needs exactly one {netl_data}/tensile*.csv and {meta_csv} "
              f"(found {[p.name for p in tensile]}, metadata {meta_csv.is_file()})", file=sys.stderr)
        return 2
    t = pd.read_csv(tensile[0], dtype=str, keep_default_na=False)
    t = t[t["Alloy"].str.strip() != ""].copy()
    t["_line"] = t.index + 2
    els = [e for e in ELEMENTS if e in t.columns]

    specimens = []
    for alloy, g in t.groupby("Alloy", sort=False):
        comp = g[els].drop_duplicates()
        if len(comp) > 1:
            print(f"export-netl: {alloy} has {len(comp)} different compositions in {tensile[0].name}", file=sys.stderr)
            return 1
        specimens.append({"lab_id": "NETL", "heat_id": alloy, "specimen_id": alloy,
                          "heat_treatment": "hot-rolled, normalized and tempered plate (NETL Data in Brief; "
                                            "no per-alloy schedule published)",
                          "notes": f"one specimen per heat; Alloy ID {g['Alloy ID'].iloc[0] or '(blank)'}"}
                         | comp.iloc[0].to_dict())
    mech = pd.DataFrame({"lab_id": "NETL", "heat_id": t["Alloy"], "specimen_id": t["Alloy"],
                         "test_id": "NETL-L" + t["_line"].astype(str),
                         "test_temperature_C": t["Temperature, [C]"],
                         "yield_strength_MPa": t["Yield Stress, [MPa]"],
                         "uts_MPa": t["Ultimate Tensile Stress, [MPa]"],
                         "elongation_pct": t["Tensile elongation [%]"],
                         "reduction_area_pct": t["Reduction area [%]"],
                         "ys_definition": "", "notes": "line " + t["_line"].astype(str) + " of " + tensile[0].name})
    meta = pd.read_csv(meta_csv)
    meta = meta[meta["status"] == "ok"]
    rel = meta["raw_path"].str.replace("data/raw_images/", "", regex=False)
    micro = pd.DataFrame({"lab_id": "NETL", "heat_id": meta["heat_id"], "specimen_id": meta["heat_id"],
                          "image_id": meta["image_id"], "image_path": rel,
                          "microns_per_px": meta["microns_per_px"].map(lambda v: f"{v:.6f}"),
                          "calibration_source": "netl_footer:" + meta["scale_source"],
                          "modality": "SEM-BSE", "magnification": meta["scale_cohort"], "etchant": "", "notes": ""})

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(specimens).to_csv(out_dir / "specimens.csv", index=False)
    mech.to_csv(out_dir / "mechanical_tests.csv", index=False)
    micro.to_csv(out_dir / "micrographs.csv", index=False)
    (out_dir / "SOURCE.txt").write_text(
        "Derived from the U.S. DOE NETL 9% Cr steel dataset (edx.netl.doe.gov) by src/08_multilab_ingest.py "
        "export-netl.\nDo not redistribute; regenerate from the original download.\n", encoding="utf-8")
    print(f"export-netl: wrote {out_dir}: {len(specimens)} specimens, {len(mech)} tests, {len(micro)} micrographs")

    # golden 1: calibration.py must reproduce 01's microns_per_px from every raw NETL footer, exactly
    golden = Counter()
    bad = []
    for r, path in zip(meta.itertuples(), rel):
        if r.scale_source != "label":
            golden["skipped (folder override in scale_bar_overrides.csv)"] += 1
            continue
        res = C.calibrate(raw_root / path)
        if res["status"] == C.STATUS_OK and res["source"] == "netl_footer" and res["microns_per_px"] == r.microns_per_px \
                and res["crop_box"] == (r.crop_top, r.crop_bottom, r.crop_left, r.crop_right):
            golden["identical microns_per_px + crop_box"] += 1
        else:
            golden["MISMATCH"] += 1
            bad.append(f"{r.image_id}: metadata {r.microns_per_px} vs {res['microns_per_px']} ({res['detail']})")
    print("golden calibration check (calibration.py vs data/metadata.csv):",
          ", ".join(f"{n} {k}" for k, n in golden.items()))
    for b in bad[:MAX_SHOWN]:
        print(f"  {b}")
    # golden 2: the export must validate
    code = validate(out_dir, image_root=raw_root)
    return max(code, int(bool(bad)))


# ---------------------------------------------------------------- stage-epfl
EPFL_EXTRACT = {"mechanical-fig14-15-18.zip": ("mechanical", {".xlsx"}),
                "ebsd.zip": ("ebsd_maps", {".h5oina", ".rpl", ".bmp"})}   # .raw EDS cubes (0.3-1.2 GB each) skipped


def safe_extract(zpath: Path, dest: Path, exts: set[str]) -> int:
    """Extract members with these extensions from an untrusted zip: no absolute paths, no '..', no symlinks.
    Files already present with the right size are kept. Returns the number of matching members."""
    dest = dest.resolve()
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for i in z.infolist():
            if i.is_dir() or Path(i.filename).suffix.lower() not in exts:
                continue
            if (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"{zpath.name}: symlink member refused: {i.filename}")
            target = (dest / i.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"{zpath.name}: member escapes the destination: {i.filename}")
            n += 1
            if target.is_file() and target.stat().st_size == i.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 22)
    return n


def stage_epfl(downloads: Path, dest: Path, extract: bool = False) -> int:
    found = [downloads / n for n in EPFL_ZIPS if (downloads / n).is_file()]
    for n in EPFL_ZIPS:
        if not (downloads / n).is_file():
            print(f"stage-epfl: {n} not in {downloads}: skipped")
    for src in found:
        dest.mkdir(parents=True, exist_ok=True)
        dst = dest / src.name
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            print(f"stage-epfl: {dst} already staged ({src.stat().st_size / 1e6:.1f} MB)")
        else:
            shutil.copy2(src, dst)
            print(f"stage-epfl: copied {src.name} -> {dst} ({src.stat().st_size / 1e6:.1f} MB)")
        summarize_zip(dst)
        if extract and src.name in EPFL_EXTRACT:
            sub, exts = EPFL_EXTRACT[src.name]
            n = safe_extract(dst, dest / sub, exts)
            print(f"stage-epfl: extracted {n} {'/'.join(sorted(exts))} files -> {dest / sub}")
    return 0


def summarize_zip(path: Path, n_list: int = 12, n_peek: int = 6):
    """Read-only listing (no extraction): file count, sizes, extensions, top-level folders, CSV/TXT headers."""
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        print(f"  not a readable zip: {e}")
        return
    with zf:
        files = [i for i in zf.infolist() if not i.is_dir()]
        size = sum(i.file_size for i in files)
        exts = Counter(Path(i.filename).suffix.lower() or "(none)" for i in files)
        tops = Counter(i.filename.split("/")[0] for i in files)
        print(f"  {path.name}: {len(files)} files, {size / 1e6:.1f} MB uncompressed")
        print(f"  by extension: {dict(exts.most_common(10))}")
        print(f"  top level: {dict(tops.most_common(8))}")
        for i in files[:n_list]:
            print(f"    {i.file_size / 1e3:10.1f} kB  {i.filename}")
        if len(files) > n_list:
            print(f"    ... and {len(files) - n_list} more")
        peek = [i for i in files if Path(i.filename).suffix.lower() in {".csv", ".txt", ".tsv", ".dat"}][:n_peek]
        for i in peek:
            with zf.open(i) as f:
                head = f.read(400).decode("utf-8", "replace").splitlines()[:2]
            print(f"  head {i.filename}: " + " | ".join(h[:160] for h in head))


# ---------------------------------------------------------------- export-epfl
# Facts from Navarre et al., Additive Manufacturing 97 (2025) 104620, doi 10.1016/j.addma.2024.104620 (CC BY 4.0).
EPFL_CITATION = ("C. Navarre, C. Cayron, M. Buttard, A.M. Jamili, R.E. Loge, Additive Manufacturing 97 (2025) 104620, "
                 "doi 10.1016/j.addma.2024.104620; data: Mendeley Data doi 10.17632/6ck9wvyp2f.2 (CC BY 4.0)")
EPFL_A0_MM2 = math.pi / 4 * 2.5 ** 2          # §2.3: ASTM E8-16a specimen 5, Ø 2.5 mm in the gauge length
EPFL_L0_MM = 10.0                             # §2.3: gauge length = 10 mm extensometer
EPFL_STRAIN_RATE = 0.001                      # §2.3, s^-1, room temperature
EPFL_RT_C = 23.0                              # "room temperature" is not given as a number; 23 °C nominal
EPFL_316L_POWDER = {"C": 0.01, "Cr": 17.60, "Mn": 1.40, "Mo": 2.43, "Ni": 12.88, "Si": 0.51, "N": 0.08, "O": 0.05}
EPFL_HT = {"AB": "as-built", "A450": "450 C / 180 min, water quench", "A600": "600 C / 60 min, water quench",
           "A800": "800 C / 10 min, water quench", "A1200": "1200 C / 10 min, water quench"}   # Table 3
EPFL_DIRECTION = {"V": "V: loading parallel to the build direction", "H": "H: loading perpendicular to the build direction"}
EPFL_XLSX = Path("mechanical") / "mechanical-fig14-15-18" / "tensile_all_dir_paper.xlsx"
EPFL_MAPS = Path("ebsd_maps") / "ebsd"
# (wt% Al, heat treatment) -> raw curve names (sheet headers, stripped) with loading direction, EBSD map, and the
# map's internal Specimen Label (checked on export). Only conditions where file name, label and paper agree.
EPFL_CLEAN = {
    (1.5, "AB"):    {"curves": {"1_5hp25_AB": "H", "1-5p_ABs_1": "V"},
                     "map": "supplementaryfig4/1_5p_AB.h5oina", "label": "1_5p_AB25"},
    (1.5, "A800"):  {"curves": {"1_5hp22_800": "H", "1-5p_800s_7": "V"},
                     "map": "supplementaryfig4/1_5p_800.h5oina", "label": "1_5p_800_22flat"},
    (1.5, "A1200"): {"curves": {"1-5p_1200s_8": "V"},
                     "map": "supplementaryfig4/1_5p_1200.h5oina", "label": "1_5p_1200_crack"},
    (1.8, "A600"):  {"curves": {"1_8p4_600": "V", "2hp9_600": "H"},
                     "map": "fig4/1_8p600.h5oina", "label": "1-8p450&600"},        # Fig. 4 = Al1.8 furnace series
    (1.8, "A800"):  {"curves": {"1_8p5_800": "V", "2hp4_800": "H"},
                     "map": "fig4/1_8p800_zoom_retained.h5oina", "label": "1-8p800"},
    (1.8, "A1200"): {"curves": {"1_8p6_1200": "V", "2hp5_1200": "H"},
                     "map": "fig4/1_8p1200.h5oina", "label": "1__8p1200"},
    (1.2, "AB"):    {"curves": {"1_2p_AB _ 15": "V"},
                     "map": "fig2/1_2p Site 1 Map Data 1.h5oina", "label": "AB"},
    (0.0, "AB"):    {"curves": {"316L_5": "V"},
                     "map": "fig2/316L Site 1 Map Data 3.h5oina", "label": "316L"},
}
EPFL_YS_DEFINITION = ("0.2% offset, engineering stress; computed in 08 from the raw force-extension curve with "
                      "nominal geometry (A0 = 4.909 mm2, L0 = 10 mm) and the fitted elastic slope; NOT a paper-reported "
                      "value (paper anchors are 6-9% higher)")


def epfl_composition(al_wt: float) -> dict[str, float]:
    """316L powder (Table 1) diluted by al_wt % Al, Fe = balance. Reproduces the paper's Al1 / Al2 blend rows."""
    comp = {el: round(v * (1 - al_wt / 100), 3) for el, v in EPFL_316L_POWDER.items()}
    if al_wt:
        comp["Al"] = al_wt
    comp["Fe"] = round(100 - sum(comp.values()), 3)
    return comp


def tensile_from_curve(force_n, ext_mm, area_mm2: float = EPFL_A0_MM2, gauge_mm: float = EPFL_L0_MM,
                       window: tuple[float, float] = (0.15, 0.45)) -> dict:
    """Engineering 0.2 % offset yield, UTS and elongation from one force-extension curve.
    The elastic line is fitted between window[0] and window[1] of the maximum stress (before the maximum); its
    zero-stress intercept removes extensometer seating. The yield point is where the curve crosses the offset line,
    interpolated linearly between the two bracketing samples."""
    sig = np.asarray(force_n, float) / area_mm2
    eps = np.asarray(ext_mm, float) / gauge_mm
    nan = float("nan")
    im = int(np.argmax(sig))
    win = np.flatnonzero((sig[:im] > window[0] * sig[im]) & (sig[:im] < window[1] * sig[im]))
    out = {"uts_MPa": float(sig[im]), "n_points": int(sig.size), "n_elastic": int(win.size)}
    if win.size < 10:
        return out | {"ys_MPa": nan, "E_fit_GPa": nan, "elastic_r2": nan, "elongation_pct": nan}
    E, c = np.polyfit(eps[win], sig[win], 1)
    r2 = float(np.corrcoef(eps[win], sig[win])[0, 1] ** 2)
    eps0 = -c / E
    d = sig - E * (eps - eps0 - 0.002)                    # > 0 above the offset line
    after = np.flatnonzero(d[win[-1]:] < 0)
    ys = nan
    if after.size:
        k = win[-1] + after[0]                           # first sample below the line; k-1 is above it
        t = d[k - 1] / (d[k - 1] - d[k])
        ys = float(sig[k - 1] + t * (sig[k] - sig[k - 1]))
    return out | {"ys_MPa": ys, "E_fit_GPa": float(E / 1e3), "elastic_r2": r2,
                  "elongation_pct": float(100 * (eps[-1] - eps0))}


def curve_quality_issue(fit: dict) -> str | None:
    """Why a computed curve must not be exported (a short reason), or None if its yield strength can be trusted.
    `fit` is tensile_from_curve()'s dict: ys_MPa, uts_MPa, E_fit_GPa, elastic_r2, n_elastic, elongation_pct, n_points."""
    ys = fit.get("ys_MPa")
    if ys is None or not math.isfinite(ys) or ys <= 0:
        return "invalid or missing 0.2% offset yield strength"

    r2 = fit.get("elastic_r2")
    if r2 is None or not math.isfinite(r2) or r2 < 0.98:
        return f"poor elastic fit (R²={r2})"

    uts = fit.get("uts_MPa")
    if uts is not None and math.isfinite(uts) and ys >= uts:
        return f"YS ({ys:.1f}) >= UTS ({uts:.1f} MPa)"

    e_gpa = fit.get("E_fit_GPa")
    if e_gpa is not None and (not math.isfinite(e_gpa) or not (80.0 <= e_gpa <= 250.0)):
        return f"elastic modulus out of 80-250 GPa range ({e_gpa})"

    return None


def read_epfl_curves(xlsx: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{curve name: (force N, extensometer mm)} from sheet long_machined_april (4 columns per specimen:
    Time sec / Force N / Stroke mm / Ext.1 mm; name in row 1, quantity in row 2, unit in row 3)."""
    import openpyxl
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    rows = [list(r) for r in wb["long_machined_april"].iter_rows(values_only=True)]
    ncol = max(map(len, rows))
    rows = [r + [None] * (ncol - len(r)) for r in rows]
    curves = {}
    for j in range(0, ncol - 3, 4):
        if rows[0][j] is None:
            continue
        head, units = rows[1][j:j + 4], rows[2][j:j + 4]
        if [str(h).strip() for h in head] != ["Time", "Force", "Stroke", "Ext.1"] or str(units[1]).strip() != "N" \
                or str(units[3]).strip() != "mm":
            raise ValueError(f"{xlsx.name}: unexpected columns {head} {units} for {rows[0][j]!r}")
        data = np.array([[r[j + 1], r[j + 3]] for r in rows[3:]
                         if isinstance(r[j + 1], (int, float)) and isinstance(r[j + 3], (int, float))], float)
        curves[str(rows[0][j]).strip()] = (data[:, 0], data[:, 1])
    return curves


def read_h5oina_header(path: Path) -> dict:
    """Specimen label, square step (µm), cells and phase names from an Oxford Instruments .h5oina EBSD map."""
    import h5py

    def val(ds):
        v = ds[()]
        v = v.tolist() if hasattr(v, "tolist") else v
        v = v[0] if isinstance(v, list) and len(v) == 1 else v
        return v.decode("utf-8", "replace") if isinstance(v, bytes) else v

    with h5py.File(path, "r") as f:
        h = f["1/EBSD/Header"]
        return {"specimen_label": val(h["Specimen Label"]), "x_step_um": float(val(h["X Step"])),
                "y_step_um": float(val(h["Y Step"])), "x_cells": int(val(h["X Cells"])), "y_cells": int(val(h["Y Cells"])),
                "magnification": val(h["Magnification"]),
                "phases": [val(h[f"Phases/{k}/Phase Name"]) for k in sorted(h["Phases"], key=int)]}


def epfl_tables(fits: dict[str, dict], headers: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """The 3 tables for EPFL_CLEAN from per-curve fits ({curve: tensile_from_curve dict}) and per-map headers
    ({map path: read_h5oina_header dict}). Returns (specimens, mechanical_tests, micrographs, excluded curve notes).
    A missing curve/map or a map whose internal label disagrees with EPFL_CLEAN raises ValueError."""
    spec, mech, micro, excluded = [], [], [], []
    for (al, ht), cond in EPFL_CLEAN.items():
        heat = f"EPFL-316L-Al{al:g}" if al else "EPFL-316L"
        sid = f"{heat}_{ht}"
        spec.append({"lab_id": "EPFL", "heat_id": heat, "specimen_id": sid, "composition_basis": "nominal",
                     "heat_treatment": EPFL_HT[ht],
                     "processing_route": "LPBF (MySint100, 110 W, 1050 mm/s, 60 um hatch, 20 um layers), "
                                         "316L + Al powder blend",
                     "product_form": "LPBF bulk; tensile bars machined to ASTM E8 specimen 5",
                     "notes": "condition-level specimen: each tensile bar is a test row, the EBSD map is a separate "
                              "X-Y cross-section of the same condition; Al = EDS bulk after LPBF, other elements = "
                              "316L powder (Table 1) diluted by Al"} | epfl_composition(al))
        for curve, direction in cond["curves"].items():
            if curve not in fits:
                raise ValueError(f"curve {curve!r} not in the tensile file")
            fit = fits[curve]
            issue = curve_quality_issue(fit)
            if issue:
                excluded.append(f"{curve} ({sid}): {issue}")
                continue
            mech.append({"lab_id": "EPFL", "heat_id": heat, "specimen_id": sid,
                         "test_id": "EPFL-" + re.sub(r"[^A-Za-z0-9]+", "_", curve).strip("_"),
                         "test_temperature_C": EPFL_RT_C, "yield_strength_MPa": round(fit["ys_MPa"], 1),
                         "uts_MPa": round(fit["uts_MPa"], 1), "elongation_pct": round(fit["elongation_pct"], 1),
                         "ys_definition": EPFL_YS_DEFINITION, "strain_rate_per_s": EPFL_STRAIN_RATE,
                         "loading_direction": EPFL_DIRECTION[direction],
                         "notes": f"raw curve '{curve}'; E_fit {fit['E_fit_GPa']:.0f} GPa, elastic R2 "
                                  f"{fit['elastic_r2']:.4f}; UTS engineering (paper reports true UTS); elongation "
                                  f"= extensometer strain at the last sample; temperature = 'room temperature'"})
        h = headers.get(cond["map"])
        if h is None:
            raise ValueError(f"EBSD map {cond['map']!r} not found")
        if h["specimen_label"] != cond["label"]:
            raise ValueError(f"{cond['map']}: internal Specimen Label {h['specimen_label']!r}, expected {cond['label']!r}")
        if abs(h["x_step_um"] - h["y_step_um"]) > C.ANISOTROPY_TOL * h["x_step_um"]:
            raise ValueError(f"{cond['map']}: non-square EBSD step {h['x_step_um']} x {h['y_step_um']} um")
        micro.append({"lab_id": "EPFL", "heat_id": heat, "specimen_id": sid, "image_id": "EPFL-" + Path(cond["map"]).stem,
                      "image_path": (EPFL_MAPS / cond["map"]).as_posix(), "microns_per_px": h["x_step_um"],
                      "calibration_source": "h5oina 1/EBSD/Header X Step (1 px = 1 EBSD cell)",
                      "modality": "EBSD (Oxford Instruments .h5oina)", "magnification": h["magnification"],
                      "etchant": "", "notes": f"{h['x_cells']}x{h['y_cells']} cells; phases {', '.join(h['phases'])}; "
                                              f"specimen label '{h['specimen_label']}'"})
    return pd.DataFrame(spec), pd.DataFrame(mech), pd.DataFrame(micro), excluded


def export_epfl(out_dir: Path, epfl_dir: Path) -> int:
    xlsx = epfl_dir / EPFL_XLSX
    maps = {cond["map"]: epfl_dir / EPFL_MAPS / cond["map"] for cond in EPFL_CLEAN.values()}
    missing = [p for p in [xlsx, *maps.values()] if not p.is_file()]
    if missing:
        print(f"export-epfl: missing {[str(p) for p in missing]}; run `stage-epfl --extract` first", file=sys.stderr)
        return 2
    curves = read_epfl_curves(xlsx)
    fits = {name: tensile_from_curve(*fd) for name, fd in curves.items()}
    try:
        spec, mech, micro, excluded = epfl_tables(fits, {m: read_h5oina_header(p) for m, p in maps.items()})
    except ValueError as e:
        print(f"export-epfl: {e}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    spec.to_csv(out_dir / "specimens.csv", index=False)
    mech.to_csv(out_dir / "mechanical_tests.csv", index=False)
    micro.to_csv(out_dir / "micrographs.csv", index=False)
    (out_dir / "SOURCE.txt").write_text(f"Derived by src/08_multilab_ingest.py export-epfl from {EPFL_CITATION}.\n"
                                        "Yield strengths are computed from the raw curves, not taken from the paper.\n",
                                        encoding="utf-8")
    print(f"export-epfl: wrote {out_dir}: {len(spec)} specimens, {len(mech)} tests, {len(micro)} EBSD maps "
          f"({len(curves)} curves in the file, {sum(len(c['curves']) for c in EPFL_CLEAN.values())} in clean conditions)")
    for x in excluded:
        print(f"  excluded by curve_quality_issue: {x}")
    return validate(out_dir, image_root=epfl_dir)


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="validate a 3-table lab bundle")
    v.add_argument("dataset_dir", type=Path)
    v.add_argument("--image-root", type=Path, help="folder image_path is relative to (default: dataset_dir)")
    v.add_argument("--cross-check", action="store_true",
                   help="also read each image's own calibration and warn where it differs from microns_per_px by > 1%%")
    e = sub.add_parser("export-netl", help="NETL tensile CSV + metadata.csv -> 3 tables, then golden checks")
    e.add_argument("out_dir", type=Path, nargs="?", default=ROOT / "data" / "external" / "netl_v2")
    e.add_argument("--netl-data", type=Path, default=ROOT / "data", help="folder with tensile*.csv, metadata.csv, raw_images/")
    s = sub.add_parser("stage-epfl", help="copy EPFL zips from Downloads into data/external/epfl/ and list them")
    s.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    s.add_argument("--dest", type=Path, default=ROOT / "data" / "external" / "epfl")
    s.add_argument("--extract", action="store_true", help="also unpack the .xlsx and .h5oina files (zip-slip checked)")
    x = sub.add_parser("export-epfl", help="EPFL clean conditions -> 3 tables (computed YS), then validate")
    x.add_argument("out_dir", type=Path, nargs="?", default=ROOT / "data" / "external" / "epfl_v2")
    x.add_argument("--epfl-dir", type=Path, default=ROOT / "data" / "external" / "epfl",
                   help="folder with mechanical/ and ebsd_maps/ (from stage-epfl --extract)")
    a = ap.parse_args(argv)
    if a.cmd == "validate":
        return validate(a.dataset_dir, a.image_root, a.cross_check)
    if a.cmd == "export-netl":
        return export_netl(a.out_dir, a.netl_data)
    if a.cmd == "export-epfl":
        return export_epfl(a.out_dir, a.epfl_dir)
    return stage_epfl(a.downloads, a.dest, a.extract)


if __name__ == "__main__":
    sys.exit(main())
