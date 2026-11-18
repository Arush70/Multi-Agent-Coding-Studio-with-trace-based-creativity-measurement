"""Tests for the public measurement tool (macs.measure). No model, no network."""
from __future__ import annotations

import json

from macs.measure import main, score_solutions

LOOP = "def total(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s\n"
LOOP2 = "def total(values):\n    acc = 0\n    for v in values:\n        acc = acc + v\n    return acc\n"
BUILTIN = "def total(xs):\n    return sum(xs)\n"
RECUR = "def total(xs):\n    if not xs:\n        return 0\n    return xs[0] + total(xs[1:])\n"
REDUCE = ("from functools import reduce\n\ndef total(xs):\n    import operator\n"
          "    return reduce(operator.add, xs, 0)\n")
WHILE = "def total(xs):\n    i, s = 0, 0\n    while i < len(xs):\n        s += xs[i]\n        i += 1\n    return s\n"
REF = [LOOP, LOOP2] * 6 + [WHILE]      # ordinary output: almost always the plain loop


def test_copies_of_the_reference_are_not_novel_and_new_strategies_are():
    rep = score_solutions([LOOP, RECUR, REDUCE], reference=REF, correct=[True, True, False])
    rows = {r.index: r for r in rep.rows}
    assert rows[0].novel is False and rows[0].correct_and_novel is False
    assert rows[1].novel is True and rows[1].correct_and_novel is True
    assert rows[2].correct_and_novel is False            # novel but wrong never counts
    assert rep.correct_and_novel_rate == 1 / 3
    assert rep.selected() == [1]


def test_renaming_is_not_a_new_family():
    rep = score_solutions([LOOP, LOOP2, RECUR], reference=REF, correct=[True] * 3)
    assert rep.families == 2                              # LOOP and LOOP2 differ only in names


def test_unparseable_code_is_counted_but_not_scored():
    rep = score_solutions([LOOP, "def broken(:"], reference=REF, correct=[True, False])
    assert rep.n_solutions == 2 and rep.n_parsed == 1
    assert rep.rows[1].family is None and rep.rows[1].correct_and_novel is False


def test_command_line(tmp_path, capsys):
    sols = tmp_path / "s.jsonl"
    sols.write_text("".join(json.dumps({"code": c}) + "\n" for c in [LOOP, RECUR]))
    ref = tmp_path / "r.jsonl"
    ref.write_text("".join(json.dumps({"code": c}) + "\n" for c in REF))
    ok = tmp_path / "ok.json"
    ok.write_text("[true, true]")
    out = tmp_path / "report.json"
    assert main(["--solutions", str(sols), "--reference", str(ref), "--correct", str(ok), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["n_solutions"] == 2 and data["correct_and_novel_rate"] == 0.5
