"""Reference data for the MATLAB O2 port (tests/ValidationsO2Test.m): the spaces oracle.

Run from the library root with the NuGApy venv:
    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_o2.py NuGA-MATLAB/tests/data_validations_o2.json

Ported module: validations/spaces_oracle.py (SpacesAccuracyEvaluator, SpaceTolerances and the module functions).

* ``functions``: the module functions (gram_quantity, column_gram_quantity, skew_quantity, similarity_fit,
  similarity_quantity, scale_squared, real_logarithm_exists, rotor_log_truth, euclidean_hyperplane,
  blade_of_simple_bivector, k_vector_count, unresolved, standard_set, generalized_set, full_rank_by_library_rule,
  map_residual) and the deterministic private helpers (_orthonormal, _norm_ratio, _tune, null_decision,
  _plucker_terms) on explicit inputs; DD numbers as 40-digit strings (compare to ~1e-28 relative).
* ``fixed``: the catalog on Python's own trial inputs (no perturbations, kappa = 1) for FIXED_CASES: the home
  input, the rounded input of each frame, the LAPACK seeds of the eigen oracle (numpy eigvals of the reflection
  product and the dense map), every operation's truth in both frames, and every contestant's outcome, algorithmic
  error and detail.
* ``runs``: for every configuration of get_witt_configurations(RUN_MIN, RUN_MAX), the contestants, the operations
  and the startup notes; the configurations of dimension RUN_DIMENSION are also run (RUN_TRIALS trials, seed 42):
  one row per (operation, contestant) with the outcome counts, the maximum errors and the pass flag.

Matrices are {"rows", "cols", "data"} with the data in column-major order; DD numbers are strings.
Non-finite floats are written as the strings "NaN", "Infinity" and "-Infinity" (strict JSON).
Index fields (index, index2) are written 0-based, as Python draws them; the MATLAB test adds 1.
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings

import numpy as np

from nuga.validations import evaluator_base as eb
from nuga.validations import oracle_common as oc
from nuga.validations import spaces_oracle as so
from nuga.validations.dd import DDMatrix, ZERO, ctx, dd
from nuga.validations.harness import (
    BladeListValue, BladeValue, DecisionValue, EigenOracle, EigenSetValue, LogarithmValue, MatrixValue, Outcome,
    ResidualValue, ScalarValue, Score, SpanValue, StorageValue, TextValue, UndefinedValue,
)
from nuga.validations.random import CsRandom

warnings.filterwarnings("ignore", category=RuntimeWarning)

RUN_MIN, RUN_MAX, RUN_DIMENSION, RUN_TRIALS, SEED = 2, 4, 2, 12, 42
# (configuration name, dimension, trials): trials 0-2 have the Witt home frame, 3-5 the canonical one.
FIXED_CASES = [("Euclidean", 2, [0, 1, 2]), ("Minkowski", 2, [3, 4, 5]), ("Lorentzian Witt(1,2)", 3, [4])]

FIELD_NAMES = {
    "stratum": "Stratum", "u": "U", "v": "V", "nullish": "Nullish", "columns": "Columns", "frame_a": "FrameA",
    "frame_b": "FrameB", "frame_weights": "FrameWeights", "sub_a": "SubA", "sub_b": "SubB", "sub_weights": "SubWeights",
    "coefficients": "Coefficients", "generator": "Generator", "rotor": "Rotor", "reflections": "Reflections",
    "reflection_count": "ReflectionCount", "dense": "Dense", "test_isometry": "TestIsometry", "test_skew": "TestSkew",
    "test_basis": "TestBasis", "test_basis_strict": "TestBasisStrict", "test_euclidean_basis": "TestEuclideanBasis",
    "similarity": "Similarity", "orthogonal": "Orthogonal", "scale": "Scale", "weight": "Weight", "plucker": "Plucker",
    "plucker_grade": "PluckerGrade", "euclidean_normal": "EuclideanNormal", "plane_u": "PlaneU", "plane_v": "PlaneV",
    "simple_bivector": "SimpleBivector", "seed": "Seed", "index": "Index", "index2": "Index2",
    "random_grade": "RandomGrade", "random_reflections": "RandomReflections",
}


# ---------------------------------------------------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------------------------------------------------

def f(x) -> object:
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    return x


def s(x) -> str:
    """A DD real as a 40-digit decimal string."""
    return ctx.nstr(x, 40, strip_zeros=False) if ctx.isfinite(x) else ("NaN" if ctx.isnan(x) else
                                                                        ("Infinity" if x > 0 else "-Infinity"))


def sc(z) -> list:
    """A DD real or complex number as [re, im] strings."""
    if isinstance(z, type(ctx.mpc(0))):
        return [s(z.real), s(z.imag)]
    return [s(z), s(ZERO)]


def mat(m) -> dict:
    a = np.asarray(m, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return {"rows": a.shape[0], "cols": a.shape[1], "data": [f(x) for x in a.ravel(order="F")]}


def ddmat(m: DDMatrix) -> dict:
    return {"rows": m.rows, "cols": m.columns, "data": [s(m.a[i, j]) for j in range(m.columns) for i in range(m.rows)]}


def score(sv: Score) -> dict:
    return {"error": f(sv.error), "structural": sv.structural, "ambiguous": bool(sv.ambiguous)}


def value(v) -> object:
    return mat(v) if isinstance(v, np.ndarray) else (f(v) if not isinstance(v, (list, tuple)) else mat(np.array(v)))


def blade_data(b: BladeValue) -> dict:
    return {"dimensions": b.dimensions, "grade": b.grade, "unoriented": bool(b.unoriented),
            "plucker": [s(x) for x in b.plucker]}


def truth_data(v) -> dict:
    if v is None:
        return {"type": "None"}
    t = type(v).__name__
    out = {"type": t, "domain_ambiguous": bool(v.domain_ambiguous)}
    if isinstance(v, MatrixValue):
        out.update({"matrix": ddmat(v.matrix), "scale": f(v.natural_scale)})
    elif isinstance(v, ScalarValue):
        out.update({"value": sc(v.value), "scale": f(v.natural_scale)})
    elif isinstance(v, DecisionValue):
        out.update({"value": v.value, "quantity": f(v.quantity), "threshold": f(v.threshold),
                    "ambiguous": v.ambiguous})
    elif isinstance(v, StorageValue):
        out.update({"data": [f(x) for x in v.data]})
    elif isinstance(v, UndefinedValue):
        out.update({"reason": v.reason, "ambiguous": v.ambiguous})
    elif isinstance(v, BladeValue):
        out.update(blade_data(v))
    elif isinstance(v, BladeListValue):
        out.update({"items": [blade_data(b) for b in v.items]})
    elif isinstance(v, SpanValue):
        out.update({"is_zero": bool(v.is_zero_blade), "basis": ddmat(v.basis)})
    elif isinstance(v, EigenSetValue):
        out.update({"entries": [{"lam": sc(e.lam), "basis": ddmat(e.basis), "ambiguous": bool(e.ambiguous)}
                                for e in v.entries]})
    elif isinstance(v, LogarithmValue):
        out.update({"target": None if v.target is None else ddmat(v.target),
                    "to_generator": v.to_generator is not None})
    elif isinstance(v, ResidualValue):
        out.update({"description": v.description, "kappa": f(v.kappa)})
    elif isinstance(v, TextValue):
        out.update({"text": v.text})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Module functions on explicit inputs
# ---------------------------------------------------------------------------------------------------------------------

def evaluator(name: str, n: int, trials: int = 1) -> so.SpacesAccuracyEvaluator:
    configs = {(c, sp.dimensions): sp for c, sp in oc.get_witt_configurations(2, 4)}
    return so.SpacesAccuracyEvaluator(configs[(name, n)], name, trials, SEED)


def problem(e: so.SpacesAccuracyEvaluator, frame, **fields) -> oc.ProblemRecord:
    """A DD problem record in frame with the given double fields (columns/maps as DDMatrix)."""
    kinds = {k: (oc.FIXED if not isinstance(v, np.ndarray) else oc.MAP) for k, v in fields.items()}
    values = {k: (DDMatrix.from_real(v) if isinstance(v, np.ndarray) else v) for k, v in fields.items()}
    return oc.ProblemRecord(kinds, values, frame, e._tol)


def gen_functions() -> dict:
    out = {}
    rng = np.random.default_rng(11)
    witt = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # a Witt-type metric (1 hyperbolic pair)
    diag = np.diag([1.0, -1.0, 1.0])
    out["metrics"] = [mat(witt), mat(diag), mat(np.eye(3))]
    a = rng.uniform(-1, 1, (3, 3))
    b = rng.uniform(-1, 1, (3, 2))
    cs = rng.uniform(-1, 1, (3, 3))
    out["a"], out["b"], out["c"] = mat(a), mat(b), mat(cs)
    q, _ = np.linalg.qr(rng.uniform(-1, 1, (3, 3)))
    out["q"] = mat(q)
    rows = []
    for m in (witt, diag, np.eye(3)):
        dm = DDMatrix.from_real(m)
        mu = float(np.max(np.abs(m)))
        sigma, residual = so.similarity_fit(dm, DDMatrix.from_real(a))
        sigma_q, residual_q = so.similarity_fit(dm, DDMatrix.from_real(2.0 * q))
        rows.append({
            "mu": f(mu),
            "gram_plus": f(so.gram_quantity(dm, mu, DDMatrix.from_real(a), +1.0)),
            "gram_minus": f(so.gram_quantity(dm, mu, DDMatrix.from_real(a), -1.0)),
            "gram_q": f(so.gram_quantity(dm, mu, DDMatrix.from_real(q), +1.0)),
            "column_pseudo": f(so.column_gram_quantity(dm, mu, DDMatrix.from_real(b), True)),
            "column_strict": f(so.column_gram_quantity(dm, mu, DDMatrix.from_real(b), False)),
            "column_q": f(so.column_gram_quantity(dm, mu, DDMatrix.from_real(q[:, :2]), False)),
            "skew": f(so.skew_quantity(dm, DDMatrix.from_real(a))),
            "skew_generator": f(so.skew_quantity(dm, DDMatrix.from_real(oc.skew_real(cs)) * dm)),
            "sigma": s(sigma), "residual": s(residual), "sigma_q": s(sigma_q), "residual_q": s(residual_q),
            "similarity_quantity": f(so.similarity_quantity(dm, mu, DDMatrix.from_real(a))),
            "similarity_quantity_q": f(so.similarity_quantity(dm, mu, DDMatrix.from_real(2.0 * q))),
        })
    out["quantities"] = rows
    out["skew_zero"] = f(so.skew_quantity(DDMatrix.from_real(witt), DDMatrix(3, 3)))

    # Problem-based functions in the canonical frame of a Lorentzian (1,2) space and the Witt frame of Minkowski (2,1).
    cases = []
    for name, n, frame_name in (("Lorentzian Witt(1,2)", 3, "canonical"), ("Minkowski", 3, "Witt"),
                                ("Euclidean", 3, "Witt")):
        e = evaluator(name, n)
        frame = e.canonical_frame if frame_name == "canonical" else e.witt_frame
        m = frame.metric
        gen = DDMatrix.from_real(oc.skew_real(cs)) * m
        rotor = DDMatrix.exp(gen)
        # a rotor with a negative real eigenvalue pair (rotation by pi in a definite plane) and a reflection product
        normals = DDMatrix.from_real(np.array([[1.0, 0.3], [0.2, 1.0], [0.5, -0.4]]))
        reflections = oc.versor(m, normals, DDMatrix.identity(n))
        p = oc.ProblemRecord({"rotor": oc.MAP, "reflections": oc.MAP}, {"rotor": rotor, "reflections": reflections},
                             frame, e._tol)
        eig_rotor = EigenOracle.analyze(rotor)
        eig_refl = EigenOracle.analyze(reflections)
        log_coeff = so.rotor_log_truth(p, True)
        log_gen = so.rotor_log_truth(p, False)
        p2 = oc.ProblemRecord({"rotor": oc.MAP}, {"rotor": reflections}, frame, e._tol)   # det -1: no real log
        log_refl = so.rotor_log_truth(p2, True)
        frame_a = DDMatrix.from_real(a)
        frame_b = rotor * frame_a
        actual_good = MatrixValue(DDMatrix.from_real(rotor.to_real()))
        actual_bad = MatrixValue(DDMatrix.from_real(reflections.to_real()))
        sub_a = DDMatrix.from_real(b)
        sub_b = rotor * sub_a
        nullish = np.array([1.0, 1.0, 0.0]) if frame_name == "Witt" else np.array([1.0, 0.0, 1.0])
        p_null = problem(e, frame)
        near = DDMatrix.from_vector(nullish + 1e-9 * np.array([0.3, -0.2, 0.1]))
        cases.append({
            "name": name, "n": n, "frame": frame_name,
            "scale_squared": s(so.scale_squared(p, DDMatrix.from_real(2.0 * a))),
            "scale_squared_rotor": s(so.scale_squared(p, rotor.scale(dd(3.0)))),
            "real_log_rotor": list(so.real_logarithm_exists(eig_rotor)),
            "real_log_reflections": list(so.real_logarithm_exists(eig_refl)),
            "log_coefficients": truth_data(log_coeff), "log_generator": truth_data(log_gen),
            "log_reflections": truth_data(log_refl),
            "standard_set": truth_data(so.standard_set(eig_refl, reflections)),
            "generalized_set": truth_data(so.generalized_set(eig_refl, reflections)),
            "unresolved": [so.unresolved(t, 1e12) for t in eig_refl] + [so.unresolved(t, 1.0) for t in eig_refl],
            "map_good": score(so.map_residual(p, actual_good, frame_a, frame_b, True, False)),
            "map_improper": score(so.map_residual(p, actual_bad, frame_a, frame_b, True, False)),
            "map_bad": score(so.map_residual(p, actual_bad, frame_a, frame_b, False, False)),
            "map_span": score(so.map_residual(p, actual_good, sub_a, sub_b, True, True)),
            "map_shape": score(so.map_residual(p, MatrixValue(DDMatrix(n, 2)), frame_a, frame_b, False, False)),
            "map_type": score(so.map_residual(p, ScalarValue(dd(1.0)), frame_a, frame_b, False, False)),
            "full_rank": [so.full_rank_by_library_rule(p, x) for x in (
                DDMatrix.from_real(a), DDMatrix.from_real(b), DDMatrix(n, 0), DDMatrix.from_real(b[:, :1]),
                DDMatrix.from_real(np.column_stack([b[:, 0], b[:, 0] * (1 + 1e-13)])),
                DDMatrix.from_real(np.column_stack([b[:, 0], b[:, 0] + 1e-9 * b[:, 1]])),
                DDMatrix.from_real(np.zeros((n, 1))), DDMatrix.from_real(1e-11 * b[:, :1]))],
            "null_decision": [truth_data(e.null_decision(p_null, x)) for x in (
                DDMatrix.from_vector(nullish), near, DDMatrix.from_vector(np.array([0.5, -0.25, 1.0])),
                DDMatrix.from_vector(np.array([1e-15, 0.0, 0.0])), DDMatrix.from_vector(np.array([5e-12, 0.0, 0.0])))],
            "norm_ratio": [f(so.SpacesAccuracyEvaluator._norm_ratio(frame, x)) for x in (
                np.array([0.5, -0.25, 1.0]), nullish, np.zeros(3))],
            "tune": ddmat(so.SpacesAccuracyEvaluator._tune(
                reflections, DDMatrix.from_real(oc.skew_real(cs) + np.eye(3) * 0.1),
                lambda x: so.gram_quantity(m, frame.metric_entry_scale, x, +1.0), 3e-10)),
            "tune_skew": ddmat(so.SpacesAccuracyEvaluator._tune(
                gen, DDMatrix.from_real(a), lambda x: so.skew_quantity(m, x), 1e-12)),
        })
    out["cases"] = cases

    normal = DDMatrix.from_vector(np.array([0.3, -1.2, 0.7]))
    normal2 = DDMatrix.from_vector(np.array([0.6, -0.8, 0.0]))
    out["hyperplane"] = [blade_data(so.euclidean_hyperplane(normal, dd(2.5))),
                         blade_data(so.euclidean_hyperplane(normal2, dd(-1.0))),
                         blade_data(so.euclidean_hyperplane(DDMatrix.from_vector(np.array([0.0, 0.0, 2.0])), dd(1.0)))]
    simple = oc.outer_product(DDMatrix.from_vector(np.array([0.3, -1.2, 0.7, 0.1])),
                              DDMatrix.from_vector(np.array([1.0, 0.5, -0.25, 2.0])))
    out["simple"] = mat(simple.to_real())
    out["blade_of_simple"] = blade_data(so.blade_of_simple_bivector(DDMatrix.from_real(simple.to_real())))
    out["k_vector_count"] = [so.k_vector_count(n, k) for n in range(2, 6) for k in range(n + 1)]
    out["orthonormal"] = mat(so.SpacesAccuracyEvaluator._orthonormal(np.array([[1.0, 1.0, 0.2], [0.0, 1.0, 0.3],
                                                                                [1.0, 0.5, -2.0]])))
    e = evaluator("Euclidean", 4)
    plucker = np.array([0.5, -1.0, 0.25, 2.0, 1.5, -0.75])
    terms = e._plucker_terms(plucker, 2)
    out["plucker_terms"] = [{"indices": [i + 1 for i in k], "value": f(v)} for k, v in terms.items()]
    out["plucker_terms0"] = [{"indices": [i + 1 for i in k], "value": f(v)}
                             for k, v in e._plucker_terms(np.array([3.0]), 0).items()]
    out["constants"] = {"generic_norm_ratio": so.GENERIC_NORM_RATIO, "strata": list(so.SpacesAccuracyEvaluator.STRATA)}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Fixed problems and runs
# ---------------------------------------------------------------------------------------------------------------------

def seeds(a) -> list:
    """The LAPACK eigenvalues that seed EigenOracle.analyze, sorted as it sorts them ([re, im] pairs)."""
    return [[f(z.real), f(z.imag)] for z in sorted((complex(x) for x in np.linalg.eigvals(np.asarray(a, dtype=float))),
                                                    key=lambda z: (z.real, z.imag))]


def input_values(rec) -> dict:
    return {matlab: value(getattr(rec, key)) for key, matlab in FIELD_NAMES.items()}


def gen_fixed() -> list:
    out = []
    for name, n, trial_list in FIXED_CASES:
        e = evaluator(name, n, max(trial_list) + 1)
        e.perturbation_count = 0
        trials = []
        for trial in trial_list:
            stratum, home, home_frame = e._trial_layout(trial)
            inp = e.generate(CsRandom(e.trial_seed(trial)), home_frame, stratum)
            home_problem = e.to_problem(inp, home_frame)
            frame_trials = []
            for frame in (e.witt_frame, e.canonical_frame):
                end_to_end = e.transport(home_problem, home_frame, frame)
                rounded = e.round(end_to_end)
                algorithmic = e.to_problem(rounded, frame)
                frame_trials.append(eb._FrameTrial(frame, rounded, algorithmic, end_to_end, []))
            frames = []
            for ft in frame_trials:
                frame, rounded = ft.frame, ft.input
                ops = []
                for op in e.catalog:
                    if op.kind.value == "Consensus":
                        recs = e._score_consensus(op, frame_trials, trial, stratum, home)
                        rec = [{"contestant": c.name, "outcome": "NotApplicable" if r is None else r.outcome.value,
                                "detail": None if r is None else r.detail}
                               for c, r in zip(e.contestants, recs) if c.frame is frame]
                        ops.append({"name": op.name, "kind": op.kind.value, "truth": {"type": "None"}, "failed": False,
                                    "floor": "NaN", "records": rec})
                        continue
                    truth = e._compute_truth(op, ft)
                    rec = []
                    for c in e.contestants:
                        if c.frame is not frame:
                            continue
                        if truth.algorithmic is None and not truth.failed:
                            rec.append({"contestant": c.name, "outcome": "NotApplicable"})
                            continue
                        r, _, _ = e._score_contestant(op, c, ft, truth, trial, stratum, home)
                        rec.append({"contestant": c.name, "outcome": r.outcome.value, "algorithmic": f(r.algorithmic),
                                    "detail": r.detail})
                    ops.append({"name": op.name, "kind": op.kind.value, "truth": truth_data(truth.algorithmic),
                                "failed": truth.failed, "failure": truth.failure_message, "floor": f(truth.floor),
                                "records": rec})
                frames.append({"frame": frame.name, "input": input_values(rounded), "ops": ops,
                               "seeds": {key: seeds(getattr(rounded, key.lower())) for key in ("Reflections", "Dense")}})
            trials.append({"trial": trial, "stratum": stratum, "home": home, "home_input": input_values(inp),
                           "frames": frames})
        out.append({"name": name, "n": n, "configuration": e.configuration_name, "p": e.witt_space.positive_dimensions,
                    "q": e.witt_space.negative_dimensions, "trials": trials})
        print(f"  fixed {e.configuration_name}", file=sys.stderr)
    return out


def gen_runs() -> list:
    out = []
    for name, space in oc.get_witt_configurations(RUN_MIN, RUN_MAX):
        t0 = time.time()
        run = space.dimensions == RUN_DIMENSION
        e = so.SpacesAccuracyEvaluator(space, name, RUN_TRIALS if run else 1, SEED)
        item = {"name": name, "n": space.dimensions, "p": space.positive_dimensions, "q": space.negative_dimensions,
                "configuration": e.configuration_name, "startup_notes": e.startup_notes,
                "contestants": [c.name for c in e.contestants], "operations": [op.name for op in e.catalog],
                "groups": [op.group for op in e.catalog], "kinds": [op.kind.value for op in e.catalog],
                "ran": run}
        if run:
            lines = []
            e.out = lines.append
            e.run()
            rows = []
            for o, op in enumerate(e.catalog):
                for c, contestant in enumerate(e.contestants):
                    recs = e._records[(o, c)]
                    summ = eb._summarize(recs)
                    acc = [r.algorithmic for r in recs if r.outcome is Outcome.ACCURATE and math.isfinite(r.algorithmic)]
                    rows.append({"operation": op.name, "contestant": contestant.name, "count": summ.count,
                                 "accurate": summ.accurate, "ambiguous": summ.ambiguous, "wrong": summ.wrong,
                                 "structural": summ.structural, "missing": summ.missing_throw,
                                 "unexpected": summ.unexpected_throw, "correct_throw": summ.correct_throw,
                                 "oracle_failure": summ.oracle_failure, "failures": summ.failures,
                                 "normalized_max": f(summ.normalized_max), "algorithmic_max": f(max(acc) if acc else
                                                                                                math.nan),
                                 "passed": summ.failures == 0, "worst_detail": summ.worst_detail})
            item.update({"trials": RUN_TRIALS, "generation_failures": e._generation_failures, "rows": rows,
                         "seconds": time.time() - t0})
            print(f"  run {e.configuration_name}: {time.time() - t0:.1f} s", file=sys.stderr)
        out.append(item)
    return out


def main(path: str) -> None:
    t0 = time.time()
    data = {"functions": gen_functions()}
    print(f"functions: {time.time() - t0:.1f} s", file=sys.stderr)
    data["fixed"] = gen_fixed()
    print(f"fixed: {time.time() - t0:.1f} s", file=sys.stderr)
    data["runs"] = gen_runs()
    data["run_settings"] = {"min": RUN_MIN, "max": RUN_MAX, "dimension": RUN_DIMENSION, "trials": RUN_TRIALS,
                            "seed": SEED}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, allow_nan=False)
    print(f"wrote {path} in {time.time() - t0:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NuGA-MATLAB/tests/data_validations_o2.json")
