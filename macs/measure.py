"""MACS measurement tool: score how widely a set of code solutions explores a task.

The same measures as the study, on any set of solutions to one task, from any source: samples from
one model, the proposals of an agent session, or a mixed pool. No model is called and no GPU is
needed; the main representation is the code's abstract syntax tree, computed on a CPU in seconds.

    from macs.measure import score_solutions
    report = score_solutions(codes, task_id="t2_humaneval0_has_close_elements", reference="shared")
    report.families, report.correct_and_novel_rate, report.rows[0]

Typical uses during model development:

  * checkpoint monitoring: score n samples per task from every checkpoint against the SAME shared
    reference, and watch families and the correct-and-novel rate for a collapse towards one answer;
  * training-data selection: keep the solutions flagged correct and novel (`report.selected()`);
  * a reward signal: `correct_and_novel(code)` style per-solution flags from `report.rows`.

Inputs:
  solutions   list of code strings (the function a task asks for).
  task_id     a task in the MACS bank (its held-out tests and references are used), or None with
              `correct` and `reference` supplied directly.
  reference   "shared" (fixed union of eight open models' references, comparable across models and
              checkpoints), "own:<model id>" (that model's own reference: is it less repetitive than
              itself?), or a list of code strings (your own reference set).
  correct     optional list of booleans from your own tests; otherwise the task's held-out tests run
              in a CPU- and time-limited subprocess.

Command line:
    macs-score --task t2_humaneval0_has_close_elements --solutions samples.jsonl --reference shared
where samples.jsonl has one {"code": "..."} per line (or plain .py files in a folder).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

CLUSTER_THRESHOLD = 3.0        # family distance threshold in standardised AST space (as in the study)
NOVEL_PERCENTILE = 0.90        # a solution is novel when it is rarer than 90% of the reference


@dataclass
class SolutionScore:
    index: int
    family: int | None
    novelty_z: float | None       # z-scored distance to the 5 nearest reference solutions
    rarity_percentile: float | None
    novel: bool | None
    correct: bool | None
    correct_and_novel: bool | None
    parsed: bool


@dataclass
class MeasureReport:
    task_id: str | None
    reference: str
    n_solutions: int
    n_parsed: int
    families: int                     # distinct solution families among the parsed solutions
    families_among_correct: int       # distinct families among the correct solutions
    mean_novelty_z: float | None
    correct_rate: float | None
    correct_and_novel_rate: float | None
    rows: list[SolutionScore] = field(default_factory=list)

    def selected(self) -> list[int]:
        """Indices of solutions that are both correct and novel (e.g. to keep as training data)."""
        return [r.index for r in self.rows if r.correct_and_novel]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _features(codes: Sequence[str]) -> tuple[np.ndarray, list[int]]:
    """AST features after the study's normalisation (comments and docstrings removed, names
    canonicalised, formatting standardised), exactly as the analysis computes them."""
    from macs.analysis.aggregate import _embed
    return _embed(list(codes), "ast")


def _reference_stats(reference: str | Sequence[str], task_id: str | None):
    from macs.metrics.novelty import ReferenceStats
    from macs.metrics.reference import SHARED, build_reference_stats
    if isinstance(reference, str):
        if task_id is None:
            raise ValueError("a named reference needs task_id; pass a list of code strings instead")
        model = SHARED if reference == "shared" else reference.split(":", 1)[1] if reference.startswith("own:") else None
        if model is None:
            raise ValueError("reference must be 'shared', 'own:<model id>' or a list of code strings")
        return build_reference_stats(task_id, model=model), reference
    from macs.metrics.reference import _represent
    X = _represent(list(reference), "ast")
    if len(X) < 6:
        raise ValueError("a custom reference needs at least 6 parseable solutions")
    return ReferenceStats.fit(X, standardise=True), f"custom ({len(X)} solutions)"


def score_solutions(solutions: Sequence[str], *, task_id: str | None = None,
                    reference: str | Sequence[str] = "shared", correct: Sequence[bool] | None = None,
                    backend: str = "subprocess") -> MeasureReport:
    from macs.analysis.aggregate import _standardise_for_clustering
    from macs.metrics.diversity import cluster_families

    codes = list(solutions)
    X, keep = _features(codes)
    rows = [SolutionScore(i, None, None, None, None, None, None, False) for i in range(len(codes))]
    for i in keep:
        rows[i].parsed = True

    # correctness: the caller's verdicts, or the task's held-out tests
    if correct is not None:
        if len(correct) != len(codes):
            raise ValueError("correct must have one entry per solution")
        for r, ok in zip(rows, correct):
            r.correct = bool(ok)
    elif task_id is not None:
        from macs.analysis.score import score_code_heldout, task_by_id
        task = task_by_id(task_id)
        for r, c in zip(rows, codes):
            res = score_code_heldout(task, c, backend=backend)
            r.correct = res.get("passed_all") if res.get("scored") else None

    # families, in the study's standardised AST space
    if len(keep) >= 1:
        Xc, _ = _standardise_for_clustering(X) if len(keep) > 1 else (X, "")
        labels = cluster_families(Xc, distance_threshold=CLUSTER_THRESHOLD)
        for i, lab in zip(keep, labels):
            rows[i].family = int(lab)

    # novelty against the reference
    stats, ref_name = _reference_stats(reference, task_id)
    if len(keep):
        z = stats.novelty(X)
        pct = stats.percentile(X)
        for i, zi, pi in zip(keep, z, pct):
            rows[i].novelty_z = None if np.isnan(zi) else float(zi)
            rows[i].rarity_percentile = float(pi)
            rows[i].novel = bool(pi >= NOVEL_PERCENTILE)
    for r in rows:
        if r.correct is not None and r.novel is not None:
            r.correct_and_novel = bool(r.correct and r.novel)
        elif r.correct is False:
            r.correct_and_novel = False

    zs = [r.novelty_z for r in rows if r.novelty_z is not None]
    judged = [r for r in rows if r.correct is not None]
    cn = [r.correct_and_novel for r in rows if r.correct_and_novel is not None]
    return MeasureReport(
        task_id=task_id, reference=ref_name, n_solutions=len(codes), n_parsed=len(keep),
        families=len({r.family for r in rows if r.family is not None}),
        families_among_correct=len({r.family for r in rows if r.family is not None and r.correct}),
        mean_novelty_z=float(np.mean(zs)) if zs else None,
        correct_rate=(sum(1 for r in judged if r.correct) / len(judged)) if judged else None,
        correct_and_novel_rate=(sum(cn) / len(cn)) if cn else None,
        rows=rows)


def _read_solutions(path: Path) -> list[str]:
    if path.is_dir():
        return [p.read_text(encoding="utf-8") for p in sorted(path.glob("*.py"))]
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out.append(rec["code"] if isinstance(rec, dict) else str(rec))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="macs-score", description=__doc__.split("\n\n")[0])
    ap.add_argument("--solutions", required=True, help="JSONL with one {\"code\": ...} per line, or a folder of .py files")
    ap.add_argument("--task", default=None, help="task id in the MACS bank (held-out tests and references)")
    ap.add_argument("--reference", default="shared",
                    help="'shared', 'own:<model id>', or a JSONL/folder of reference solutions")
    ap.add_argument("--correct", default=None, help="optional JSON list of booleans from your own tests")
    ap.add_argument("--out", default=None, help="write the full report as JSON here")
    a = ap.parse_args(argv)
    codes = _read_solutions(Path(a.solutions))
    ref: str | list[str] = a.reference
    if Path(a.reference).exists():
        ref = _read_solutions(Path(a.reference))
    correct = json.loads(Path(a.correct).read_text()) if a.correct else None
    rep = score_solutions(codes, task_id=a.task, reference=ref, correct=correct)
    print(f"task {rep.task_id}  reference {rep.reference}")
    print(f"solutions {rep.n_solutions} (parsed {rep.n_parsed})  families {rep.families}  "
          f"families among correct {rep.families_among_correct}")
    print(f"correct rate {rep.correct_rate}  mean novelty z {rep.mean_novelty_z}  "
          f"correct-and-novel rate {rep.correct_and_novel_rate}")
    if a.out:
        Path(a.out).write_text(json.dumps(rep.to_dict(), indent=1), encoding="utf-8")
        print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
