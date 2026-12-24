"""Reference data for tests/ValidationsV3Test.m (the V3 validation evaluators).

Runs the seven NuGApy evaluators ported in wave 3 / V3 for small settings and stores, per evaluator
and benchmark line, the dimension, note (space name), name, maximum error, display tolerance and
pass flag. The random streams of NumPy and MATLAB differ, so the MATLAB test compares the benchmark
names and order, the pass flags and the order of magnitude of the maximum errors, not the values.

It also stores reference values of the deterministic module helpers on explicit inputs
(span_distance, mismatches, fingerprint, bit_mismatches, euclidean_representations and the
canonical evaluator helpers _isometry_error / _metric_reflection / diag / m).

Run from the project root:  .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_v3.py
Output: NuGA-MATLAB/tests/data_validations_v3.json (numbers as repr strings, ASCII-escaped text).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np

from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace
from nuga.validations import (
    canonical_bivector,
    canonical_similitude,
    canonical_space,
    canonical_subspace,
    euclidean_bivector,
    euclidean_similitude,
    euclidean_subspace,
)
from nuga.validations.canonical_spaces import get_spaces

OUT = Path(__file__).resolve().parents[2] / "tests" / "data_validations_v3.json"

# Settings shared with tests/ValidationsV3Test.m (keep both in sync).
SEED = 42
SETTINGS = {
    "EuclideanSubspaceAccuracyEvaluator": {"dims": [2, 3, 4, 5], "trials": 10},
    "EuclideanBivectorAccuracyEvaluator": {"dims": [2, 3, 4, 5], "trials": 10},
    "EuclideanSimilitudeAccuracyEvaluator": {"dims": [2, 3, 4, 5], "trials": 10},
    "CanonicalSpaceAccuracyEvaluator": {"dims": [2, 3, 4, 5], "trials": 3},
    "CanonicalSubspaceAccuracyEvaluator": {"dims": [2, 3, 4, 5], "trials": 3},
    "CanonicalBivectorAccuracyEvaluator": {"dims": [2, 3, 4, 5], "trials": 3},
    "CanonicalSimilitudeAccuracyEvaluator": {"dims": [2, 3, 4, 5], "trials": 3},
}
MODULES = {
    "EuclideanSubspaceAccuracyEvaluator": euclidean_subspace,
    "EuclideanBivectorAccuracyEvaluator": euclidean_bivector,
    "EuclideanSimilitudeAccuracyEvaluator": euclidean_similitude,
    "CanonicalSpaceAccuracyEvaluator": canonical_space,
    "CanonicalSubspaceAccuracyEvaluator": canonical_subspace,
    "CanonicalBivectorAccuracyEvaluator": canonical_bivector,
    "CanonicalSimilitudeAccuracyEvaluator": canonical_similitude,
}


def num(x) -> str:
    return repr(float(x))


def nums(a) -> list[str]:
    return [num(x) for x in np.asarray(a, dtype=np.float64).ravel(order="F")]


def mat(a) -> dict:
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    return {"rows": a.shape[0], "cols": a.shape[1], "values": nums(a)}


def run_evaluators() -> dict:
    out = {}
    for name, module in MODULES.items():
        cfg = SETTINGS[name]
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = module.run_full_benchmarks(cfg["dims"], cfg["trials"], SEED, False)
        out[name] = {
            "dims": cfg["dims"],
            "trials": cfg["trials"],
            "seed": SEED,
            "results": [
                {
                    "dimensions": r.dimensions,
                    "note": r.note,
                    "name": r.name,
                    "max_error": num(r.max_error),
                    "display_tolerance": num(r.display_tolerance),
                    "passed": bool(r.passed),
                }
                for r in results
            ],
        }
        fails = sum(1 for r in results if not r.passed)
        print(f"{name}: {len(results)} lines, {fails} failing, {time.time() - t0:.1f} s")
    return out


def helper_cases() -> dict:
    rng = np.random.default_rng(20261209)
    helpers: dict = {}

    # span_distance ---------------------------------------------------------------------------
    cases = []
    for n, k in ((3, 1), (4, 2), (5, 3)):
        q1 = np.linalg.qr(rng.standard_normal((n, k)))[0]
        q2 = np.linalg.qr(rng.standard_normal((n, k)))[0]
        cases.append({"q1": mat(q1), "q2": mat(q2), "value": num(euclidean_subspace.span_distance(q1, q2))})
    helpers["span_distance"] = cases

    # mismatches (lists with NaN, length differences) -----------------------------------------
    m_cases = [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        ([1.0, 2.0, 3.0], [1.0, 2.5, 3.0]),
        ([1.0, math.nan, 3.0], [1.0, math.nan, 3.0]),
        ([1.0, math.nan], [1.0, 2.0]),
        ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0]),
        ([0.0], [-0.0]),
        ([], [5.0, 6.0]),
    ]
    helpers["mismatches"] = [
        {"expected": nums(e), "actual": nums(a), "value": num(euclidean_subspace.mismatches(e, a))} for e, a in m_cases
    ]

    # fingerprint on the four representations of the Euclidean metric --------------------------
    f_cases = []
    for n, k in ((3, 1), (3, 2), (4, 2), (5, 3)):
        basis = rng.uniform(-1.0, 1.0, (n, k))
        basis2 = rng.uniform(-1.0, 1.0, (n, k))
        v = rng.uniform(-1.0, 1.0, n)
        weight = float(rng.uniform(0.5, 2.0))
        spaces = {
            "Euclidean": EuclideanQuadraticSpace.euclidean(n),
            "Canonical": CanonicalQuadraticSpace.euclidean(n),
            "Witt": WittQuadraticSpace.euclidean(n),
            "Sylvester": SylvesterQuadraticSpace.euclidean(n),
        }
        entry = {"n": n, "k": k, "basis": mat(basis), "basis2": mat(basis2), "v": nums(v), "weight": num(weight)}
        for key, sp in spaces.items():
            entry[key] = nums(euclidean_subspace.fingerprint(sp, basis, weight, basis2, v))
        f_cases.append(entry)
    helpers["fingerprint"] = f_cases
    helpers["euclidean_representations"] = [
        {"n": n, "count": len(euclidean_subspace.euclidean_representations(n))} for n in (2, 3, 5)
    ]

    # bit_mismatches ---------------------------------------------------------------------------
    a = rng.uniform(-1.0, 1.0, (3, 2))
    b = a.copy()
    b[1, 0] += 1e-16 * 8
    c = a.copy()
    c[0, 1] = math.nan
    bm_cases = [(a, a), (a, b), (a, c), (c, c), (a, a[:, :1]), (a, a.T)]
    helpers["bit_mismatches"] = [
        {"a": mat(x), "b": mat(y), "value": num(canonical_space.bit_mismatches(x, y))} for x, y in bm_cases
    ]

    # canonical evaluator helpers on explicit inputs -------------------------------------------
    ce = []
    for diag in ([1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [0.0, 1.0, 1.0, -1.0], [-1.0, -1.0, -1.0, -1.0, -1.0]):
        space = CanonicalQuadraticSpace.canonical(diag)
        ev = canonical_space.CanonicalSpaceAccuracyEvaluator(space, "case", 1, SEED, False)
        n = len(diag)
        r = rng.uniform(-1.0, 1.0, (n, n))
        w = rng.uniform(-1.0, 1.0, n)
        while abs(space.norm_squared(w)) < 0.1:
            w = rng.uniform(-1.0, 1.0, n)
        ce.append({
            "diag": nums(diag), "r": mat(r), "w": nums(w),
            "isometry_error": num(ev._isometry_error(r)),
            "metric_reflection": mat(ev._metric_reflection(w)),
            "isometry_error_of_reflection": num(ev._isometry_error(ev._metric_reflection(w))),
        })
    helpers["canonical_helpers"] = ce

    # canonical test-space names (order of get_spaces, which drives the result order) ---------
    # (the diagonals of "Random Indefinite" / "Degenerate Indefinite" are random draws, so the
    # MATLAB spaces of those names may have another signature; the test compares the pass flags of
    # their lines only when the signatures agree)
    helpers["space_names"] = [
        {
            "n": n,
            "names": [name for name, _ in get_spaces(n, n, SEED)],
            "diagonals": [nums(space.metric_matrix_diagonal) for _, space in get_spaces(n, n, SEED)],
        }
        for n in (2, 3, 4, 5)
    ]
    return helpers


def main() -> None:
    data = {
        "generator": "tools/reference/gen_validations_v3.py",
        "seed": SEED,
        "evaluators": run_evaluators(),
        "helpers": helper_cases(),
    }
    OUT.write_text(json.dumps(data, ensure_ascii=True, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
