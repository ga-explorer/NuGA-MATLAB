"""Reference data for tests/ValidationsV4Test.m (the V4 validation evaluators).

Runs the eight NuGApy evaluators ported by V4 (Sylvester and Witt: space, subspace, bivector,
similitude) for small settings and stores, per evaluator and result line, the dimension, note
(space name), name, maximum error, display tolerance and pass flag.

The trial random streams of NumPy and MATLAB differ, so the MATLAB test compares the result lines
and their order, the pass flags and the order of magnitude of the maximum errors, not the values.
Two measures make that comparison fair:

- Same test spaces. The Witt test spaces are deterministic. The Sylvester test spaces draw their
  scalings and frames from CsRandom; nuga.validations.CsRandom is a MATLAB RandStream
  ('mt19937ar'), whose rand / randi streams NumPy's legacy RandomState reproduces exactly
  (rand = random_sample, randi(m) = floor(m * random_sample) + 1, matrices filled column by
  column). get_spaces_for is therefore run here with MatlabStreamRandom, so that Python evaluates
  the very spaces the MATLAB evaluators build (the test checks the metrics to 1e-12).
- Robust pass flags. At a few trials some benchmarks pass or fail by chance (C# behaviour kept by
  the port, e.g. the complement of a scalar / pseudoscalar blade). Each evaluator is also run
  with PROBE_SEEDS; a line is "robust" when it passes for SEED and for every probe seed. The test
  requires every robust Python pass to pass in MATLAB and reports the other lines.

It also stores reference values of the deterministic helpers on explicit inputs (the Witt
partner/sign metric products, the Sylvester evaluator helpers, the test-space names and metrics).

Run from the project root:  .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_v4.py
Output: NuGA-MATLAB/tests/data_validations_v4.json (numbers as repr strings, ASCII-escaped text).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from nuga.spaces.sylvester import SylvesterQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace
from nuga.validations import sylvester_spaces, witt_spaces
from nuga.validations.sylvester_bivector import SylvesterBivectorAccuracyEvaluator
from nuga.validations.sylvester_similitude import SylvesterSimilitudeAccuracyEvaluator
from nuga.validations.sylvester_space import SylvesterSpaceAccuracyEvaluator
from nuga.validations.sylvester_space import _fro as sylvester_fro
from nuga.validations.sylvester_space import _l2 as sylvester_l2
from nuga.validations.sylvester_subspace import SylvesterSubspaceAccuracyEvaluator
from nuga.validations.witt_bivector import WittBivectorAccuracyEvaluator
from nuga.validations.witt_similitude import WittSimilitudeAccuracyEvaluator
from nuga.validations.witt_space import WittSpaceAccuracyEvaluator
from nuga.validations.witt_space import _relative as witt_relative
from nuga.validations.witt_subspace import WittSubspaceAccuracyEvaluator

OUT = Path(__file__).resolve().parents[2] / "tests" / "data_validations_v4.json"

# Settings shared with tests/ValidationsV4Test.m (read from the JSON there).
SEED = 42
PROBE_SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
WITT = {"dims": [2, 3, 4, 5], "trials": 3}
SYLVESTER = {"dims": [2, 3], "trials": 2}
EVALUATORS = {
    "WittSpaceAccuracyEvaluator": (WittSpaceAccuracyEvaluator, "witt", WITT),
    "WittSubspaceAccuracyEvaluator": (WittSubspaceAccuracyEvaluator, "witt", WITT),
    "WittBivectorAccuracyEvaluator": (WittBivectorAccuracyEvaluator, "witt", WITT),
    "WittSimilitudeAccuracyEvaluator": (WittSimilitudeAccuracyEvaluator, "witt", WITT),
    "SylvesterSpaceAccuracyEvaluator": (SylvesterSpaceAccuracyEvaluator, "sylvester", SYLVESTER),
    "SylvesterSubspaceAccuracyEvaluator": (SylvesterSubspaceAccuracyEvaluator, "sylvester", SYLVESTER),
    "SylvesterBivectorAccuracyEvaluator": (SylvesterBivectorAccuracyEvaluator, "sylvester", SYLVESTER),
    "SylvesterSimilitudeAccuracyEvaluator": (SylvesterSimilitudeAccuracyEvaluator, "sylvester", SYLVESTER),
}


# ------------------------------------------------------------------------------------------------
#  The MATLAB stream of nuga.validations.CsRandom
# ------------------------------------------------------------------------------------------------
class MatlabStreamRandom:
    """The draws of nuga.validations.CsRandom (RandStream('mt19937ar', 'Seed', seed mod 2^32)).

    Only the members get_spaces_for uses. MATLAB rand(s) is RandomState(seed).random_sample(),
    randi(s, m) is floor(m * u) + 1, and rand(s, r, c) fills the matrix column by column.
    """

    def __init__(self, seed: int) -> None:
        self._rs = np.random.RandomState(int(seed) % 2**32)

    def _u(self) -> float:
        return float(self._rs.random_sample())

    def next_double(self) -> float:
        return self._u()

    def next(self, upper: int | None = None) -> int:
        if upper is None:
            return int(math.floor(self._u() * (2**31 - 1)))
        if upper <= 0:
            return 0
        return int(math.floor(self._u() * upper))

    def next_in(self, lower: int, upper: int) -> int:
        if upper <= lower:
            return int(lower)
        return int(lower) + int(math.floor(self._u() * (upper - lower)))

    def real_vector(self, n: int) -> np.ndarray:
        return -1.0 + 2.0 * self._rs.random_sample(n)

    def real_matrix(self, rows: int, cols: int) -> np.ndarray:
        return -1.0 + 2.0 * self._rs.random_sample(rows * cols).reshape((rows, cols), order="F")

    def orthogonal_matrix(self, n: int, k: int | None = None) -> np.ndarray:
        k = n if k is None else k
        if k == 0:
            return np.zeros((n, 0))
        q, r = np.linalg.qr(self.real_matrix(n, n))
        d = np.diag(r).copy()
        d[d == 0.0] = 1.0
        return (q * np.sign(d)[None, :])[:, :k].copy()


@contextmanager
def matlab_space_stream():
    original = sylvester_spaces.CsRandom
    sylvester_spaces.CsRandom = MatlabStreamRandom
    try:
        yield
    finally:
        sylvester_spaces.CsRandom = original


def sylvester_test_spaces(n: int, seed: int = SEED):
    with matlab_space_stream():
        return sylvester_spaces.get_spaces_for(n, seed)


# ------------------------------------------------------------------------------------------------
#  Encoding
# ------------------------------------------------------------------------------------------------
def num(x):
    """A float as its repr string (keeps every bit; inf / nan survive JSON)."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [num(v) for v in np.asarray(x, dtype=np.float64).ravel(order="C")]
    return repr(float(x))


def mat(a):
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    return {"rows": int(a.shape[0]), "cols": int(a.shape[1]), "data": num(a.ravel(order="F"))}


def vec(v):
    return num(np.asarray(v, dtype=np.float64).ravel())


# ------------------------------------------------------------------------------------------------
#  Evaluator runs
# ------------------------------------------------------------------------------------------------
def build(cls, family, item, trials, seed):
    if family == "witt":
        name, space = item
        return cls(space, name, trials, seed, False)
    return cls(item, trials, seed, False)


def items_for(family, n):
    return witt_spaces.get_spaces(n, n) if family == "witt" else sylvester_test_spaces(n)


def keyed(results):
    """Result lines keyed by (dimension, note, name, occurrence)."""
    out, seen = {}, {}
    for r in results:
        base = (int(r.dimensions), r.note, r.name)
        k = seen.get(base, 0)
        seen[base] = k + 1
        out[base + (k,)] = r
    return out


def run_evaluator(cls, family, settings):
    lines = []
    for n in settings["dims"]:
        for item in items_for(family, n):
            main = build(cls, family, item, settings["trials"], SEED).run_full_benchmark()
            probes = [keyed(build(cls, family, item, settings["trials"], s).run_full_benchmark()) for s in PROBE_SEEDS]
            for key, r in keyed(main).items():
                others = [p.get(key) for p in probes]
                present = [o for o in others if o is not None]
                envelope = max([r.max_error] + [o.max_error for o in present], key=lambda x: (not math.isnan(x), x))
                lines.append({
                    "dimensions": key[0], "note": key[1], "name": key[2],
                    "max_error": num(r.max_error), "display_tolerance": num(r.display_tolerance),
                    "passed": bool(r.passed),
                    "robust": bool(r.passed) and len(present) == len(others) and all(o.passed for o in present),
                    "always_printed": len(present) == len(others),
                    "probe_max_error": num(envelope),
                })
    return lines


# ------------------------------------------------------------------------------------------------
#  Helpers on explicit inputs
# ------------------------------------------------------------------------------------------------
def witt_helpers(rng):
    cases = []
    for p, q in [(2, 3), (1, 1), (0, 3), (3, 0), (2, 2)]:
        space = WittQuadraticSpace.witt(p, q)
        ev = WittSpaceAccuracyEvaluator(space, "case", 1, SEED, False)
        n = p + q
        x = rng.uniform(-1, 1, n)
        a = rng.uniform(-1, 1, (n, 3))
        s = rng.uniform(-1, 1, (n, n))
        cases.append({
            "p": p, "q": q, "x": vec(x), "a": mat(a), "s": mat(s),
            "partner": [int(v) + 1 for v in ev._partner], "sign": vec(ev._sign),
            "m": mat(ev.m),
            "apply": vec(ev.apply_reference_metric(x)),
            "left": mat(ev.reference_left_multiply(a)),
            "right": mat(ev.reference_right_multiply(s)),
            "relative": num(witt_relative(s, s + 1e-3 * np.outer(x, x))),
            "relative_small": num(witt_relative(1e-3 * s, 2e-3 * s)),
        })
    names = [{"n": n, "names": [name for name, _ in witt_spaces.get_spaces(n, n)]} for n in WITT["dims"]]
    return {"cases": cases, "space_names": names}


def sylvester_space_data():
    out = []
    for n in SYLVESTER["dims"]:
        for ts in sylvester_test_spaces(n):
            out.append({
                "n": n, "name": ts.name, "frame": mat(ts.frame), "eigenvalues": vec(ts.eigenvalues),
                "from_matrix": bool(ts.from_matrix), "reference_metric": mat(ts.reference_metric),
                "metric_matrix": mat(ts.space.metric_matrix),
            })
    return out


def pick(n, name):
    for ts in sylvester_test_spaces(n):
        if ts.name == name:
            return ts
    raise KeyError(name)


def sylvester_helpers(rng):
    cases = []
    for n, name in [(3, "Dense Indefinite (from matrix)"), (3, "Dense Minkowski"), (2, "Dense Positive Definite"),
                    (3, "Dense Galilean"), (4, "Conformal Null Basis (e0, einf; from matrix)")]:
        ts = pick(n, name)
        space_ev = SylvesterSpaceAccuracyEvaluator(ts, 1, SEED, False)
        sub_ev = SylvesterSubspaceAccuracyEvaluator(ts, 1, SEED, False)
        sim_ev = SylvesterSimilitudeAccuracyEvaluator(ts, 1, SEED, False)
        sp = ts.space
        r = rng.uniform(-1, 1, (n, n))
        w = rng.uniform(-1, 1, n)
        normals = rng.uniform(-1, 1, (n, 2))
        frame = rng.uniform(-1, 1, (n, 2))
        q, _ = np.linalg.qr(frame)
        projector = q @ q.T
        k = min(n - 1, 2)
        basis = rng.uniform(-1, 1, (n, k))
        weight = 1.75
        sub = sp.subspace(basis, weight)
        coefficients = rng.uniform(-1, 1, (n, n))
        coefficients = coefficients - coefficients.T
        biv = sp.bivector_from_coefficients_matrix(coefficients)
        sim = sp.similitude(normals, 1.25)
        cases.append({
            "n": n, "name": name, "r": mat(r), "w": vec(w), "normals": mat(normals), "frame": mat(frame),
            "basis": mat(basis), "weight": num(weight), "coefficients": mat(coefficients), "scale": num(1.25),
            "isometry_error": num(space_ev._isometry_error(r)),
            "metric_reflection": mat(space_ev._metric_reflection(w)),
            "metric_reflection_product": mat(space_ev._metric_reflection_product(normals)),
            "acceptable": [bool(space_ev._acceptable(w, ratio)) for ratio in (1e-3, 0.25, 0.9)],
            "off_diagonal_gram_error": num(space_ev._off_diagonal_gram_error(frame)),
            "span_residual": num(SylvesterSpaceAccuracyEvaluator._span_residual(projector, normals)),
            "fro": num(sylvester_fro(r)), "l2": num(sylvester_l2(w)),
            "gram_scale": [num(sub_ev._gram_scale(j)) for j in range(4)],
            "weighted_gram_scale": num(sub_ev._weighted_gram_scale(sub)),
            "sub_off_diagonal_gram_error": num(sub_ev._off_diagonal_gram_error(frame)),
            "gram_condition_number": num(sub_ev._gram_condition_number(sub)),
            "bivector_coefficients": num(SylvesterBivectorAccuracyEvaluator._coefficients(biv)),
            "similitude_acceptable": bool(sim_ev._acceptable(w)),
            "reflection_norm": num(sim_ev._reflection_norm(w)),
            "reflection_chain_norm": num(sim_ev._reflection_chain_norm(sim)),
        })
    factory = []
    for n in (2, 3, 4):
        for label, space, diagonal in [
            ("euclidean", SylvesterQuadraticSpace.euclidean(n), [1.0] * n),
            ("minkowski", SylvesterQuadraticSpace.minkowski(n), [1.0] * (n - 1) + [-1.0]),
            ("wrong", SylvesterQuadraticSpace.euclidean(n), [1.0] * (n - 1) + [-1.0]),
        ]:
            factory.append({"n": n, "label": label, "diagonal": vec(diagonal),
                            "value": num(SylvesterSpaceAccuracyEvaluator._factory_error(space, diagonal))})
    return {"cases": cases, "factory_error": factory}


def main() -> None:
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(20261209)
    data = {"seed": SEED, "probe_seeds": PROBE_SEEDS, "evaluators": {}}
    for label, (cls, family, settings) in EVALUATORS.items():
        t0 = time.time()
        lines = run_evaluator(cls, family, settings)
        data["evaluators"][label] = {"family": family, "dims": settings["dims"], "trials": settings["trials"],
                                     "seed": SEED, "results": lines}
        print(f"{label}: {len(lines)} lines, {sum(not x['passed'] for x in lines)} failing, "
              f"{sum(x['passed'] and not x['robust'] for x in lines)} passing but not robust, {time.time() - t0:.1f} s",
              flush=True)
    data["helpers"] = {"witt": witt_helpers(rng), "sylvester_spaces": sylvester_space_data(),
                       "sylvester": sylvester_helpers(rng)}
    OUT.write_text(json.dumps(data, ensure_ascii=True, indent=None))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
