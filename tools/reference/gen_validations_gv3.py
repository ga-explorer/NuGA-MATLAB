"""Reference data for tests/ValidationsGV3Test.m (GV3 geometry validations).

Runs the three Python modules ported to MATLAB by GV3 for small settings and saves:

* ``geometric``: CGaGeometricSpaceValidations (canonical and Witt space, n = 2..4, one iteration): one
  row per (space, n, check) with the pass flag, the error text and the worst ``check_approx`` call
  (``|actual - expected|`` and its tolerance, recorded by patching ``check_approx``), plus ``run()``.
* ``canonical``: CanonicalCGaValidations (conformal n = 4..6, two repeats): one row per (n, check), the
  ``run()`` failures, and ``run()`` on the Witt space (whose CGA text / e_o helpers do not exist).
* ``comparison``: CGaImplementationComparisonEvaluator.run_full_comparisons (n = 2..4, 3 trials, seed 42):
  the result rows (backend summaries), the agreement statistics and failures().
* ``helpers``: deterministic helpers on explicit inputs (error measures, rotations, Witt <-> canonical
  coordinates, versor-zoo similarity matrices) and every comparison trial on explicit inputs.
* ``suites``: the summary lines printed by the three ``__main__`` run paths on tiny settings.

The random streams differ from MATLAB's, so random runs are compared by structure, pass flags and error
orders; the helpers and the explicit-input trials are compared to ~1e-12.

    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_gv3.py
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import traceback
import warnings

import numpy as np

from nuga.geometry import CanonicalCGaGeometricSpace, WittCGaGeometricSpace
from nuga.validations import __main__ as cli
from nuga.validations import canonical_cga_validations as ccv_mod
from nuga.validations import cga_geometric_space_validations as cgsv_mod
from nuga.validations.canonical_cga_validations import CanonicalCGaValidations
from nuga.validations.cga_geometric_space_validations import CGaGeometricSpaceValidations
from nuga.validations.cga_implementation_comparison import CGaImplementationComparisonEvaluator
from nuga.validations.cga_common import is_near_zero

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTS = os.path.join(ROOT, "tests")

GEO_DIMS = (2, 4)            # Euclidean n = 2..4
GEO_ITERATIONS = 1
CANON_DIMS = (4, 6)          # conformal n = 4..6
CANON_REPEATS = 2
CMP_DIMS = (2, 4)
CMP_TRIALS = 3
CMP_SEED = 42
HELPER_DIMS = (2, 3)


def camel(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


def upper_camel(name: str) -> str:
    return "".join(p[:1].upper() + p[1:] for p in name.split("_") if p)


def num(x):
    """JSON number; non-finite values as strings (decoded by the MATLAB test)."""
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return x


def mat(m):
    m = np.asarray(m, dtype=float)
    if m.ndim == 1:
        return [num(v) for v in m]
    return [[num(v) for v in row] for row in m]


# --------------------------------------------------------------------------------------------- check_approx probe
class ApproxProbe:
    """Records the worst |actual - expected| (relative to the tolerance) of check_approx per check."""

    def __init__(self, original):
        self.original = original
        self.reset()

    def reset(self):
        self.calls = 0
        self.max_err = None
        self.tol_at_max = None
        self.max_ratio = None

    def __call__(self, actual, expected, tolerance, message=""):
        a, e, t = float(actual), float(expected), float(tolerance)
        err = abs(a - e)
        self.calls += 1
        ratio = err / t if t > 0 else math.inf
        if self.max_ratio is None or ratio > self.max_ratio or (math.isnan(ratio)):
            self.max_ratio, self.max_err, self.tol_at_max = ratio, err, t
        return self.original(actual, expected, tolerance, message)

    def row(self):
        return {"calls": self.calls,
                "max_err": None if self.max_err is None else num(self.max_err),
                "tol": None if self.tol_at_max is None else num(self.tol_at_max)}


def error_text(ex):
    return f"{type(ex).__name__}: {ex}"


# --------------------------------------------------------------------------------------------- geometric
def geometric_data():
    probe = ApproxProbe(cgsv_mod.check_approx)
    cgsv_mod.check_approx = probe
    out = {"checks": [camel(c) for c in CGaGeometricSpaceValidations.CHECKS],
           "python_checks": list(CGaGeometricSpaceValidations.CHECKS),
           "iterations": GEO_ITERATIONS, "min": GEO_DIMS[0], "max": GEO_DIMS[1], "spaces": []}
    try:
        for space_class in (CanonicalCGaGeometricSpace, WittCGaGeometricSpace):
            v = CGaGeometricSpaceValidations(space_class)
            v.iterations = GEO_ITERATIONS
            rows = []
            for n in range(GEO_DIMS[0], GEO_DIMS[1] + 1):
                v.init_spaces(n)
                for name in v.CHECKS:
                    if name == "validate_embed_euclidean_subspace" and space_class is WittCGaGeometricSpace:
                        continue
                    probe.reset()
                    passed, err = True, ""
                    try:
                        getattr(v, name)()
                    except Exception as ex:  # noqa: BLE001
                        passed, err = False, error_text(ex)
                    rows.append({"n": n, "check": camel(name), "passed": passed, "error": err, **probe.row()})
            r = CGaGeometricSpaceValidations(space_class)
            r.iterations = GEO_ITERATIONS
            failures = [{"n": n, "check": camel(c), "error": e} for n, c, e in r.run(GEO_DIMS[0], GEO_DIMS[1])]
            out["spaces"].append({"space": "nuga.geometry." + space_class.__name__, "rows": rows, "run": failures})
    finally:
        cgsv_mod.check_approx = probe.original
    return out


# --------------------------------------------------------------------------------------------- canonical
def canonical_data():
    probe = ApproxProbe(ccv_mod.check_approx)
    ccv_mod.check_approx = probe
    out = {"checks": [camel(c) for c, _ in CanonicalCGaValidations.CHECKS],
           "arity": [a for _, a in CanonicalCGaValidations.CHECKS],
           "min": CANON_DIMS[0], "max": CANON_DIMS[1], "repeats": CANON_REPEATS}
    try:
        v = CanonicalCGaValidations()
        rows = {}
        order = []
        for n in range(CANON_DIMS[0], CANON_DIMS[1] + 1):
            space = v.get_geometric_space(n)
            for _ in range(CANON_REPEATS):
                for name, arity in v.CHECKS:
                    key = (n, name)
                    if key not in rows:
                        rows[key] = {"n": n, "check": camel(name), "passed": True, "error": "", "calls": 0,
                                     "max_err": None, "tol": None, "worst": None}
                        order.append(key)
                    row = rows[key]
                    if not row["passed"]:
                        continue
                    probe.reset()
                    args = (space, n - 2) if arity == 1 else (space, space, n - 2)
                    try:
                        getattr(v, name)(*args)
                    except Exception as ex:  # noqa: BLE001
                        row["passed"], row["error"] = False, error_text(ex)
                    row["calls"] += probe.calls
                    if probe.max_ratio is not None and (row["worst"] is None or probe.max_ratio > row["worst"]):
                        row["worst"], row["max_err"], row["tol"] = probe.max_ratio, num(probe.max_err), num(probe.tol_at_max)
        out["rows"] = [{k: val for k, val in rows[key].items() if k != "worst"} for key in order]
    finally:
        ccv_mod.check_approx = probe.original
    out["run"] = [{"n": n, "check": camel(c), "error": e}
                  for n, c, e in CanonicalCGaValidations().run(CANON_DIMS[0], CANON_DIMS[1], CANON_REPEATS)]
    out["witt_run"] = [{"n": n, "check": camel(c), "error": e}
                       for n, c, e in CanonicalCGaValidations(WittCGaGeometricSpace).run(4, 5, 1)]
    return out


# --------------------------------------------------------------------------------------------- comparison
def summary(s):
    return {"median": num(s.median), "max": num(s.max), "failures": s.failures}


def comparison_data():
    evaluators = CGaImplementationComparisonEvaluator.run_full_comparisons(
        trials=CMP_TRIALS, seed=CMP_SEED, min_dimensions=CMP_DIMS[0], max_dimensions=CMP_DIMS[1], verbose=False)
    out = {"min": CMP_DIMS[0], "max": CMP_DIMS[1], "trials": CMP_TRIALS, "seed": CMP_SEED, "evaluators": []}
    for e in evaluators:
        out["evaluators"].append({
            "n": e.euclidean_dimensions,
            "results": [{"name": r.test_name, "canonical": summary(r.canonical), "witt": summary(r.witt)}
                        for r in e.results],
            "agreement": [{"name": k, "max": num(s.get_max()), "median": num(s.get_median()), "count": len(s.values)}
                          for k, s in e.agreement.items()],
            "failures": e.failures(),
            "summary_fields": ["median", "max", "failures", "elapsed_milliseconds"],
        })
    return out


# --------------------------------------------------------------------------------------------- explicit-input helpers
def sub_json(s):
    return {"t": "sub", "basis": mat(s.basis_matrix), "weight": num(s.weight)}


def to_json(x):
    """Comparison-trial input values as tagged JSON (subspaces, tuples, lists of vectors)."""
    if hasattr(x, "basis_matrix"):
        return sub_json(x)
    if isinstance(x, tuple):
        return {"t": "tuple", "v": [to_json(y) for y in x]}
    if isinstance(x, list):
        return {"t": "cols", "v": mat(np.column_stack([np.asarray(y, dtype=float) for y in x]))}
    if isinstance(x, np.ndarray):
        if x.ndim == 1:
            return {"t": "vec", "v": mat(x)}
        return {"t": "mat", "v": mat(x), "shape": list(x.shape)}
    return {"t": "num", "v": num(x)}


def capture_trials(e):
    captured = {}

    def fake_compare(name, generate, trial, trial_count=0):
        captured[name] = (generate, trial)

    e.compare = fake_compare
    methods = ["compare_encoding_primitives", "compare_encode_decode_round_trip", "compare_duality_consistency",
               "compare_weight_covariance", "compare_weights_and_normalization", "compare_blade_conversions",
               "compare_construction_from_points", "compare_containment_and_distances",
               "compare_rigid_motion_covariance", "compare_similitude_covariance", "compare_euclidean_motions",
               "compare_conformal_maps", "compare_plane_alignment", "compare_versor_metric_consistency",
               "compare_far_from_origin_stress", "compare_small_radius_stress"]
    out = []
    for m in methods:
        getattr(e, m)()
        name = list(captured)[-1]
        out.append((m, name, *captured[name]))
    return out


def run_trial(trial, backend, inp):
    try:
        return num(trial(backend, inp))
    except Exception as ex:  # noqa: BLE001
        return f"error: {error_text(ex)}"


def helpers_for_dimension(n):
    rng = np.random.default_rng(1000 + n)
    e = CGaImplementationComparisonEvaluator(n, 1, 7)
    E = e._euclidean
    d = {"n": n}
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    d["a"], d["b"] = mat(a), mat(b)
    d["relative_error"] = num(e.relative_error(a, b))
    d["scalar_error"] = [num(e.scalar_error(0.3, -2.5)), num(e.scalar_error(1.25, 0.5))]
    d["strict_relative_error"] = num(e.strict_relative_error(1.0 + 1e-9, 1.0))
    m1 = rng.standard_normal((n, n - 1))
    m2 = m1 + 1e-3 * rng.standard_normal((n, n - 1))
    s1, s2 = E.subspace(m1), E.subspace(m2)
    d["m1"], d["m2"] = mat(m1), mat(m2)
    d["attitude_error"] = [num(e.attitude_error(s1, s2)), num(e.attitude_error(s2, s1)),
                           num(e.attitude_error(s1, E.subspace(rng.standard_normal((n, 1)))))]
    d["blade_error"] = [num(e.blade_error(s1, s2)), num(e.blade_error(s1, s1.times(-2.0)))]
    q = np.linalg.qr(rng.standard_normal((n, n - 1)))[0]
    d["q"] = mat(q)
    d["subspace_error"] = [num(e.subspace_error(s2, q)), num(e.subspace_error(s1, q[:, :1]))]
    d["project_onto"] = mat(e.project_onto(q, a))
    d["foot_point"] = mat(e.foot_point(q, a))
    d["distance_to_round"] = num(e.distance_to_round(q, a, 1.7, b))
    u, v = np.linalg.qr(rng.standard_normal((n, 2)))[0].T
    d["u"], d["v"] = mat(u), mat(v)
    d["rotate_in_plane"] = mat(e.rotate_in_plane(a, u, v, 0.7))
    rot = e.rotate_attitude(s1, u, v, 0.7)
    d["rotate_attitude"] = {"basis": mat(rot.basis_matrix), "weight": num(rot.weight)}
    d["unit_basis_vector_2"] = mat(e.unit_basis_vector(1))
    d["flag"] = [e.flag(True), e.flag(False)]
    # Witt <-> canonical coordinates
    w = e._witt
    vc = rng.standard_normal(n + 2)
    d["vc"] = mat(vc)
    d["to_canonical_vector"] = mat(w.to_canonical_vector(vc))
    d["from_canonical_vector"] = mat(w.from_canonical_vector(vc))
    d["to_canonical_matrix"] = mat(w._to_canonical)
    d["from_canonical_matrix"] = mat(w._from_canonical)
    x = rng.standard_normal(n)
    d["x"] = mat(x)
    d["witt_point"] = mat(w.space.point(x).to_vector())
    d["witt_to_euclidean"] = mat(w.to_euclidean(w.space.point(x).to_vector() * 2.5))
    d["canonical_to_euclidean"] = mat(e._canonical.to_euclidean(e._canonical.space.point(x).to_vector() * 2.5))
    wb = w.space.opns_round(x, s1, 2.0)
    d["witt_blade_center"] = mat(x)
    cb = w.to_canonical_blade(wb)
    d["to_canonical_blade"] = {"basis": mat(cb.basis_matrix), "weight": num(cb.weight)}
    t = rng.standard_normal(n)
    d["t"] = mat(t)
    d["canonical_similarity_canonical"] = mat(e._canonical.canonical_similarity_matrix(e._canonical.translation(t)))
    d["canonical_similarity_witt"] = mat(w.canonical_similarity_matrix(w.translation(t)))
    d["map_point"] = [{"v": mat(e.map_point(bk, bk.translation(t), x))} for bk in (e._canonical, w)]
    axis_a = np.array([0.2, 0.6, np.sqrt(1 - 0.04 - 0.36)])
    axis_b = np.array([0.95, 0.1, np.sqrt(1 - 0.9025 - 0.01)])
    d["plane_orthogonal_to_3d"] = [{"axis": mat(ax), "e1": mat(p[0]), "e2": mat(p[1])}
                                  for ax in (axis_a, axis_b) for p in [e.plane_orthogonal_to_3d(ax)]]
    # versor zoo (similarity matrices in canonical coordinates)
    zu, zv = np.linalg.qr(rng.standard_normal((n, 2)))[0].T
    normal = rng.standard_normal(n)
    normal /= np.linalg.norm(normal)
    glide = rng.standard_normal(n)
    glide -= glide.dot(normal) * normal
    glide *= 2.0 / np.linalg.norm(glide)
    normal_b = rng.standard_normal(n)
    normal_b /= np.linalg.norm(normal_b)
    source = rng.standard_normal(n) * 3
    sink = source + 1.5 * normal_b
    rotation = np.linalg.qr(rng.standard_normal((n, n)))[0]
    zoo = {"u": mat(zu), "v": mat(zv), "radians": 0.9, "normal": mat(normal), "center": mat(rng.standard_normal(n) * 2),
           "source": mat(source), "sink": mat(sink), "t": mat(rng.standard_normal(n)), "w": mat(0.2 * rng.standard_normal(n)),
           "scale": 1.3, "r_sq": 2.2, "factor": 0.4, "rotation": mat(rotation), "glide": mat(glide),
           "normal_b": mat(normal_b)}
    from nuga.validations.cga_common import rad
    args = (zu, zv, rad(0.9), E.subspace(np.column_stack([zu, zv])), normal, np.array(zoo["center"]), source, sink,
            np.array(zoo["t"]), np.array(zoo["w"]), 1.3, 2.2, 0.4, rotation, glide, normal_b)
    zoo["canonical"] = [{"m": mat(e._canonical.canonical_similarity_matrix(m))} for m in e.versor_zoo(e._canonical, *args)]
    zoo["witt"] = [{"m": mat(w.canonical_similarity_matrix(m))} for m in e.versor_zoo(w, *args)]
    zoo["scaling_factors"] = [num(m.scaling_factor) for m in e.versor_zoo(e._canonical, *args)]
    d["zoo"] = zoo
    # every comparison trial on explicit inputs
    e2 = CGaImplementationComparisonEvaluator(n, 1, 99)
    trials = []
    for method, name, generate, trial in capture_trials(e2):
        for rep in range(2):
            inp = generate()
            trials.append({"method": method, "name": name, "rep": rep,
                           "input": {upper_camel(k): to_json(val) for k, val in vars(inp).items()},
                           "canonical": run_trial(trial, e2._canonical, inp), "witt": run_trial(trial, e2._witt, inp)})
    d["trials"] = trials
    return d


def format_data():
    e = CGaImplementationComparisonEvaluator(2, 1, 1)
    values = [1e-13, 1e-12, 2.345e-5, 12345.678, float("nan"), float("inf")]
    return {"values": [num(x) for x in values], "format_error": [e.format_error(x) for x in values],
            "g2": [{"x": x, "s": f"{x:.2G}"} for x in (7.123, 12345.0, 0.5, 2.0, 99.9)],
            "e3": [{"x": num(x), "s": f"{x:.3E}"} for x in (1.2345e-7, 6.0, float("nan"))]}


def origin_reflection_data():
    """The validate_origin_reflection oddity: ndarray + subspace, read through NumPy's sequence protocol."""
    space = CanonicalCGaGeometricSpace.create(3)
    rows = []
    for point_1, scale in ((np.array([0.3, -1.2, 2.5]), 1.0), (np.array([1.0, 2.0, -0.5]), 1.0 + 1e-3)):
        q = space.origin_reflection().map_subspace(space.point(point_1))
        q /= q.get_cga_vector_eo_scalar()
        point_2 = space.get_cga_euclidean_part(q)
        s = point_1 * scale + point_2
        rows.append({"point": mat(point_1), "scale": scale, "dims": s.subspace_dimensions,
                     "near_zero": bool(is_near_zero(s))})
    return rows


# --------------------------------------------------------------------------------------------- CLI suites
def suites_data():
    class Args:
        min_dimensions = 2
        max_dimensions = 2
        trials = 2
        seed = 42

    out = {}
    for key, runner, name in (("canonical", cli._run_canonical_cga_validations, "canonical-cga-validations"),
                              ("comparison", cli._run_cga_comparison, "cga-comparison")):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bad = runner(Args())
        out[key] = {"bad": bad, "summary": f"{name}: {bad} unexpected failures",
                    "lines": [ln for ln in buf.getvalue().splitlines() if ln.startswith("n=")]}
    return out


def main():
    data = {
        "geometric": geometric_data(),
        "canonical": canonical_data(),
        "comparison": comparison_data(),
        "helpers": {"dims": [helpers_for_dimension(n) for n in range(HELPER_DIMS[0], HELPER_DIMS[1] + 1)],
                    "format": format_data(), "origin_reflection": origin_reflection_data()},
        "suites": suites_data(),
    }
    path = os.path.join(TESTS, "data_validations_gv3.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, allow_nan=False)
    print("wrote", path)


if __name__ == "__main__":
    main()
