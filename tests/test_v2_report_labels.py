"""Audit 905d370 finding 8: the SteelBench aux checks only show ID-string disjointness (grade ids vs paper ids), so
their names in code and in the committed report must say exactly that and nothing about papers."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEW = ("aux_grade_ids_disjoint_from_steel_pp_source_ids", "aux_grade_ids_disjoint_from_test_source_ids")
OLD = ("aux_papers_not_in_steel_pp", "aux_papers_never_in_test")


def _leak_names(code: str) -> set[str]:
    return set(re.findall(r'leak\(\s*"([^"]+)"', code))


def test_code_registers_the_id_disjointness_names():
    names = _leak_names((ROOT / "src" / "06_v2_tabular_benchmark.py").read_text(encoding="utf-8"))
    assert set(NEW) <= names and not (set(OLD) & names)


def test_report_leakage_table_and_caveat_use_the_new_names():
    text = (ROOT / "reports" / "v2_tabular_benchmark.md").read_text(encoding="utf-8")
    for n in NEW:
        assert re.search(rf"^\| {n} \| \d+ \| pass \|$", text, re.M), n
    assert not any(o in text for o in OLD)
    assert "underlying papers is unknown" in text
