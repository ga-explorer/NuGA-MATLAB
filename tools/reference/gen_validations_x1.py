"""Reference data for tests/ValidationsX1Test.m (the Euclidean cross-representation evaluators).

Runs the four NuGApy evaluators ported by X1 (quadratic_{spaces,subspaces,bivectors,similitudes}_euclidean) for
small settings (DIMS, TRIALS, SEED) and stores, per evaluator and result line, the dimension, name, maximum
error, display tolerance, pass flag and the per-trial values.

Same inputs on both sides. The evaluators draw every trial input from ``self._random`` (CsRandom(seed + n)).
nuga.validations.CsRandom is a MATLAB RandStream ('mt19937ar'), whose rand / randi streams NumPy's legacy
RandomState reproduces exactly (rand = random_sample, randi(m) = floor(m * random_sample) + 1, matrices filled
column by column; see gen_validations_v4.py). The main runs replace ``_random`` by MatlabStreamRandom, so that
Python evaluates the very inputs the MATLAB evaluators draw, and the per-trial values can be compared. Only the
draws of the library itself (``rng(seed)`` passed to random_* and randomize_basis, the global generator of
random_orthonormal_matrix()) use each language's own generator; the evaluators compare them within one language.

Robust pass flags: each evaluator also runs with its native NumPy stream at SEED and at PROBE_SEEDS; a line is
"robust" when it passes in the main run and in every native run.

It also stores reference values of the deterministic helpers on explicit inputs: the module functions of the
four modules, the per-representation error functions of the evaluators (called with explicit inputs), and the
inputs the evaluators draw from the MATLAB stream (``_draw_inputs``, the random helpers).

Run from the project root:  .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_x1.py
Output: NuGA-MATLAB/tests/data_validations_x1.json (numbers as repr strings, ASCII-escaped text).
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
from nuga.subspaces.canonical import CanonicalSubspace
from nuga.subspaces.witt import WittSubspace
from nuga.validations import quadratic_bivectors_euclidean as qb
from nuga.validations import quadratic_similitudes_euclidean as qm
from nuga.validations import quadratic_spaces_euclidean as qs
from nuga.validations import quadratic_subspaces_euclidean as qu

OUT = Path(__file__).resolve().parents[2] / "tests" / "data_validations_x1.json"

# Settings shared with tests/ValidationsX1Test.m (read from the JSON there).
SEED = 42
PROBE_SEEDS = [1, 2, 3, 4]
DIMS = [2, 3, 4, 5]
TRIALS = 4
EVALUATORS = {
    "QuadraticSpacesEuclideanAccuracyEvaluator": qs.QuadraticSpacesEuclideanAccuracyEvaluator,
    "QuadraticSubspacesEuclideanAccuracyEvaluator": qu.QuadraticSubspacesEuclideanAccuracyEvaluator,
    "QuadraticBivectorsEuclideanAccuracyEvaluator": qb.QuadraticBivectorsEuclideanAccuracyEvaluator,
    "QuadraticSimilitudesEuclideanAccuracyEvaluator": qm.QuadraticSimilitudesEuclideanAccuracyEvaluator,
}
REPS = ("Canonical", "Sylvester", "Witt")


# ------------------------------------------------------------------------------------------------
#  The MATLAB stream of nuga.validations.CsRandom (as in gen_validations_v4.py)
# ------------------------------------------------------------------------------------------------
class MatlabStreamRandom:
    """The draws of nuga.validations.CsRandom (RandStream('mt19937ar', 'Seed', seed mod 2^32)).

    MATLAB rand(s) is RandomState(seed).random_sample(), randi(s, m) is floor(m * u) + 1, and rand(s, r, c)
    fills the matrix column by column.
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


def matlab_evaluator(cls, n: int, trials: int = 1, seed: int = SEED):
    e = cls(n, trials, seed)
    e._random = MatlabStreamRandom(seed + n)
    e.out = lambda s: None
    return e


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


def colmat(a):
    """A 1-D array as an n x 1 matrix, a 2-D one as is."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return {"rows": int(a.shape[0]), "cols": int(a.shape[1]), "data": num(a.ravel(order="F"))}


def vec(v):
    return num(np.asarray(v, dtype=np.float64).ravel())


# ------------------------------------------------------------------------------------------------
#  Evaluator runs
# ------------------------------------------------------------------------------------------------
def keyed(results):
    """Result lines keyed by (dimension, name, occurrence)."""
    out, seen = {}, {}
    for r in results:
        base = (int(r.dimensions), r.name)
        k = seen.get(base, 0)
        seen[base] = k + 1
        out[base + (k,)] = r
    return out


def run_native(cls, n, seed):
    e = cls(n, TRIALS, seed)
    e.out = lambda s: None
    e.run_full_benchmark()
    return keyed(e.results)


def run_evaluator(cls):
    lines = []
    for n in DIMS:
        e = matlab_evaluator(cls, n, TRIALS)
        e.run_full_benchmark()
        natives = [run_native(cls, n, s) for s in [SEED] + PROBE_SEEDS]
        for key, r in keyed(e.results).items():
            others = [p.get(key) for p in natives]
            present = [o for o in others if o is not None]
            envelope = max([r.max_error] + [o.max_error for o in present], key=lambda x: (not math.isnan(x), x))
            lines.append({
                "dimensions": key[0], "name": key[1],
                "max_error": num(r.max_error), "display_tolerance": num(r.display_tolerance),
                "passed": bool(r.passed),
                "robust": bool(r.passed) and len(present) == len(others) and all(o.passed for o in present),
                "always_printed": len(present) == len(others),
                "probe_max_error": num(envelope),
                "values": num(r.statistics.values),
            })
    return lines


# ------------------------------------------------------------------------------------------------
#  Helpers on explicit inputs
# ------------------------------------------------------------------------------------------------
def spaces_of(n):
    return {"Euclidean": EuclideanQuadraticSpace.euclidean(n), "Canonical": CanonicalQuadraticSpace.euclidean(n),
            "Sylvester": SylvesterQuadraticSpace.euclidean(n), "Witt": WittQuadraticSpace.euclidean(n)}


def orthonormal(rng, n, k):
    q, r = np.linalg.qr(rng.uniform(-1, 1, (n, n)))
    return (q * np.sign(np.diag(r))[None, :])[:, :k].copy()


def skew(rng, n, norm):
    c = np.triu(rng.uniform(-1, 1, (n, n)), 1)
    c = c - c.T
    return c * (norm / np.linalg.norm(c))


def subspace_pairs(rng):
    """Blade pairs (actual in a representation, expected in Euclidean) for the subspace comparison helpers."""
    n = 3
    sp = spaces_of(n)
    q2 = orthonormal(rng, n, 2)
    rot = np.eye(n) + 1e-9 * skew(rng, n, 1.0)
    q2p = rot @ q2
    q1 = orthonormal(rng, n, 1)
    cases = [
        ("Canonical", q2, 1.3, q2, 1.3, True),
        ("Sylvester", q2p, 1.3 * (1 + 1e-10), q2, 1.3, True),
        ("Witt", q1, -0.7, q2, 0.7, True),
        ("Canonical", rng.uniform(-1, 1, (n, 2)), 2.0, rng.uniform(-1, 1, (n, 2)), 1.5, False),
        ("Witt", np.zeros((n, 0)), 0.9, np.zeros((n, 0)), 0.9, True),
    ]
    out = []
    for rep, ab, aw, eb, ew, ortho in cases:
        actual = sp[rep].subspace(ab, aw, ortho)
        expected = sp["Euclidean"].subspace(eb, ew, ortho)
        out.append({
            "rep": rep, "actual_basis": colmat(ab), "actual_weight": num(aw), "expected_basis": colmat(eb),
            "expected_weight": num(ew), "orthonormal": ortho,
            "spaces_mismatch": num(qs.subspace_mismatch(actual, expected)),
            "spaces_bits": num(qs.subspace_bit_mismatches(actual, expected)),
            "subspaces_mismatch": num(qu._subspace_mismatch(actual, expected)),
            "subspaces_bits": num(qu._subspace_bits(actual, expected)),
            "similitudes_error": num(qm._subspace_error(actual, expected)),
        })
    return out


def spaces_helpers(rng):
    h = {}
    h["det_parts"] = [{"data": vec(d), "value": vec(qs._det_parts(d))}
                      for d in [(1, 0.0, 1.0), (0, -math.inf, 0.0), (-1, math.log(2.0), -2.0), (1, math.log(3.5), 3.5)]]
    cases = []
    for n in (2, 3, 4):
        ev = matlab_evaluator(qs.QuadraticSpacesEuclideanAccuracyEvaluator, n)
        sp = spaces_of(n)
        normals = rng.uniform(-1, 1, (n, 3))
        # eigenspaces: distinct eigenvalues (a complex pair for n >= 3), a perturbed copy for the actual side
        d = np.diag(np.arange(1.0, n + 1.0) * 0.75)
        if n >= 3:
            d[0, 1], d[1, 0] = 0.9, -0.9
        q = orthonormal(rng, n, n)
        m = q @ d @ q.T
        mp = m + 1e-9 * rng.uniform(-1, 1, (n, n))
        eig = {}
        for kind in ("standard", "invariant", "generalized"):
            fn = f"get_{kind}_eigenspaces"
            eig[kind] = num(qs.QuadraticSpacesEuclideanAccuracyEvaluator._eigenspace_mismatch(
                getattr(sp["Euclidean"], fn)(m), getattr(sp["Canonical"], fn)(mp)))
        v = rng.uniform(-1, 1, n)
        frame = rng.uniform(-1, 1, (n, min(n, 4)))
        square = rng.uniform(-1, 1, (n, n))
        form = rng.uniform(-1, 1, (n, n))
        form = form + form.T
        biv = skew(rng, n, 1.0)
        orth = orthonormal(rng, n, min(n, 4))
        pb = orthonormal(rng, n, min(2, n))
        x = dict(weight=1.75, vector=rng.uniform(-1, 1, n), second_vector=rng.uniform(-1, 1, n),
                 normal=rng.uniform(-1, 1, n), vector_array=rng.uniform(-1, 1, n), basis=rng.uniform(-1, 1, (n, 3)),
                 orthonormal_basis=pb, plane_skew=np.outer(pb[:, 0], pb[:, 1]) - np.outer(pb[:, 1], pb[:, 0]))
        x["short_array"] = x["vector_array"][:max(1, n - 1)].copy()
        construction = {}
        for rep in REPS:
            mm, bb = ev._subspace_construction_errors(sp[rep], x)
            construction[rep] = vec([mm, bb])
        grade = min(2, max(1, n - 1))
        random_errors = {rep: num(ev._random_generator_errors(sp[rep], 0, grade)) for rep in REPS}
        cases.append({
            "n": n, "normals": mat(normals),
            "reflection_product": mat(ev.reference_reflection_product(normals)),
            "eig_m": mat(m), "eig_mp": mat(mp), "eigenspace_mismatch": eig,
            "v": vec(v), "frame": mat(frame), "square": mat(square), "form": mat(form), "biv": mat(biv),
            "sylvester_api_errors": num(ev._sylvester_api_errors(v, frame, square, form, biv)),
            "orthogonalization_input": mat(orth),
            "orthogonalization_errors": num(ev._metric_orthogonalization_errors(orth, frame)),
            "factory_overload": {rep: num(ev._factory_overload_errors(rep)) for rep in REPS},
            "metric_data": {rep: num(ev._representation_metric_data_errors(rep, np.eye(n))) for rep in REPS},
            "x": {"weight": num(x["weight"]), "vector": vec(x["vector"]), "second_vector": vec(x["second_vector"]),
                  "normal": vec(x["normal"]), "vector_array": vec(x["vector_array"]),
                  "short_array": vec(x["short_array"]), "basis": mat(x["basis"]),
                  "orthonormal_basis": mat(x["orthonormal_basis"]), "plane_skew": mat(x["plane_skew"])},
            "construction": construction,
            "random_generator_errors": random_errors,
        })
    h["cases"] = cases
    return h


def subspaces_helpers(rng):
    h = {}
    h["det_value"] = [{"det": vec(d), "value": num(qu._det_value(d)), "inverse": num(qu._det_value_inverse(d))}
                      for d in [(1, math.log(2.0)), (0, -math.inf), (-1, 0.5), (1, -800.0)]]
    a, b = [0.1, 0.2, 0.3], [0.1 + 1e-9, 0.2, 0.31]
    h["enumerable_deviation"] = [
        {"a": vec(a), "b": vec(b), "value": num(qu._enumerable_deviation(a, b))},
        {"a": vec(a), "b": vec(b[:2]), "value": num(qu._enumerable_deviation(a, b[:2]))},
        {"a": vec([2.5]), "b": vec([-3.0]), "value": num(qu._enumerable_deviation([2.5], [-3.0]))},
    ]
    cases = []
    for n in (2, 3, 4):
        ev = matlab_evaluator(qu.QuadraticSubspacesEuclideanAccuracyEvaluator, n)
        sp = spaces_of(n)
        grade = 1 + (1 if n > 2 else 0)
        basis, other_basis = orthonormal(rng, n, grade), orthonormal(rng, n, grade)
        pseudo = orthonormal(rng, n, n)
        weight, other_weight, unit_weight = 1.75, -1.25, 0.8
        state = {rep: num(ev._construction_state_errors(sp[rep], basis, other_basis, weight, other_weight,
                                                        unit_weight, pseudo, grade)) for rep in REPS}
        inputs = (orthonormal(rng, n, min(2, n)), rng.uniform(-1, 1, n), 1.4, 0.6, 1.9)
        factory = {"Canonical": num(ev._factory_errors(sp["Canonical"], CanonicalSubspace, inputs)),
                   "Witt": num(ev._factory_errors(sp["Witt"], WittSubspace, inputs))}
        operator = {rep: num(ev._operator_errors(sp[rep], inputs)) for rep in REPS}
        # the random frame of the MATLAB stream (seed 42 + n): frames of 2, 0 and n + 1 requested columns
        r = MatlabStreamRandom(SEED + n)
        frames = [mat(qu._random_frame(r, n, k)) for k in (2, 0, n + 1)]
        cases.append({
            "n": n, "grade": grade, "basis": mat(basis), "other_basis": mat(other_basis), "pseudo": mat(pseudo),
            "weight": num(weight), "other_weight": num(other_weight), "unit_weight": num(unit_weight),
            "state": state,
            "inputs": {"basis": mat(inputs[0]), "vector": vec(inputs[1]), "weight": num(inputs[2]),
                       "other_weight": num(inputs[3]), "scale": num(inputs[4])},
            "factory": factory, "operator": operator, "random_frames": frames,
        })
    h["cases"] = cases
    return h


def bivector_inputs(rng, n):
    return qb.BivectorInputs(skew(rng, n, 1.0), skew(rng, n, 1.0), 1.3, 0.6, rng.uniform(-1, 1, n),
                             rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(-1, 1, n),
                             orthonormal(rng, n, 2), rng.uniform(-1, 1, (n, n)),
                             qs.reference_exp(0.3 * skew(rng, n, 0.5)))


def encode_bivector_inputs(x):
    return {"coefficients_a": mat(x.coefficients_a), "coefficients_b": mat(x.coefficients_b), "scale": num(x.scale),
            "parameter": num(x.parameter), "vector_a": vec(x.vector_a), "vector_b": vec(x.vector_b),
            "probe": vec(x.probe), "normal": vec(x.normal), "frame": mat(x.frame), "mapping": mat(x.mapping),
            "rotation": mat(x.rotation)}


BIVECTOR_ERRORS = ["construction", "norm", "algebra", "commutator", "exponential", "mapping", "contraction",
                   "decomposition"]


def bivectors_helpers(rng):
    h = {"cases": [], "draws": []}
    for n in (2, 3, 4, 5):
        ev = matlab_evaluator(qb.QuadraticBivectorsEuclideanAccuracyEvaluator, n)
        x = bivector_inputs(rng, n)
        sp = {"Canonical": ev.canonical_space, "Sylvester": ev.sylvester_space, "Witt": ev.witt_space}
        errors = {}
        for kind in BIVECTOR_ERRORS:
            errors[kind] = {rep: num(getattr(ev, f"_{kind}_errors")(sp[rep], x)) for rep in REPS}
        h["cases"].append({"n": n, "inputs": encode_bivector_inputs(x), "errors": errors})
        # draws of the MATLAB stream: the inputs of the first two trials, then the random helpers
        ev2 = matlab_evaluator(qb.QuadraticBivectorsEuclideanAccuracyEvaluator, n)
        first = [encode_bivector_inputs(ev2._draw_inputs()) for _ in range(2)]
        r = MatlabStreamRandom(7 + n)
        helpers = {"vector": vec(qb._random_vector(r, n)), "matrix": mat(qb._random_matrix(r, n, 3)),
                   "skew": mat(qb._random_skew(r, n, 2.0)), "frame": mat(qb._random_frame(r, n, 2))}
        h["draws"].append({"n": n, "inputs": first, "helpers": helpers})
    return h


def similitude_inputs(rng, n, k, k2, seed):
    return qm.SimilitudeInputs(rng.uniform(-1, 1, (n, k)), rng.uniform(-1, 1, (n, k2)), 1.3, 0.7, skew(rng, n, 1.0),
                               orthonormal(rng, n, 2), qs.reference_exp(0.3 * skew(rng, n, 0.5)),
                               rng.uniform(-1, 1, n), rng.uniform(-1, 1, (n, 3)), rng.uniform(-1, 1, n), seed)


def encode_similitude_inputs(x):
    return {"normals": mat(x.normals), "normals2": mat(x.normals2), "scale": num(x.scale), "scale2": num(x.scale2),
            "skew": mat(x.skew), "frame": mat(x.frame), "rotation": mat(x.rotation), "probe": vec(x.probe),
            "block": mat(x.block), "normal": vec(x.normal), "seed": int(x.seed)}


SIMILITUDE_ERRORS = ["construction", "factory", "mapping", "reflection", "composition", "logarithm",
                     "invariant_subspace"]


def similitudes_helpers(rng):
    h = {"cases": [], "draws": [], "rotation_angles": []}
    for n, k, k2 in ((2, 2, 1), (3, 3, 2), (4, 2, 4), (5, 1, 3)):
        ev = matlab_evaluator(qm.QuadraticSimilitudesEuclideanAccuracyEvaluator, n)
        x = similitude_inputs(rng, n, k, k2, 1234 + n)
        sp = {"Canonical": ev.canonical_space, "Sylvester": ev.sylvester_space, "Witt": ev.witt_space}
        errors = {}
        for kind in SIMILITUDE_ERRORS:
            errors[kind] = {rep: num(getattr(ev, f"_{kind}_errors")(sp[rep], x)) for rep in REPS}
        errors["rotation_angle"] = num(ev._rotation_angle_errors(x))
        h["cases"].append({"n": n, "inputs": encode_similitude_inputs(x), "errors": errors})
        ev2 = matlab_evaluator(qm.QuadraticSimilitudesEuclideanAccuracyEvaluator, n)
        h["draws"].append({"n": n, "inputs": [encode_similitude_inputs(ev2._draw_inputs()) for _ in range(2)]})
    for n in (2, 3, 4, 5, 6):
        for scale in (0.3, 1.5):
            rotation = qs.reference_exp(scale * skew(rng, n, 1.0))
            h["rotation_angles"].append({"rotation": mat(rotation),
                                         "angle": num(qm._reference_primary_rotation_angle(rotation))})
    h["rotation_angles"].append({"rotation": mat(np.eye(3)), "angle": num(qm._reference_primary_rotation_angle(np.eye(3)))})
    return h


def main() -> None:
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(20261209)
    data = {"seed": SEED, "probe_seeds": PROBE_SEEDS, "dims": DIMS, "trials": TRIALS, "evaluators": {}}
    for label, cls in EVALUATORS.items():
        t0 = time.time()
        lines = run_evaluator(cls)
        data["evaluators"][label] = {"dims": DIMS, "trials": TRIALS, "seed": SEED, "results": lines}
        print(f"{label}: {len(lines)} lines, {sum(not x['passed'] for x in lines)} failing, "
              f"{sum(x['passed'] and not x['robust'] for x in lines)} passing but not robust, {time.time() - t0:.1f} s",
              flush=True)
    data["helpers"] = {"subspace_pairs": subspace_pairs(rng), "spaces": spaces_helpers(rng),
                       "subspaces": subspaces_helpers(rng), "bivectors": bivectors_helpers(rng),
                       "similitudes": similitudes_helpers(rng)}
    OUT.write_text(json.dumps(data, ensure_ascii=True, indent=None))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
