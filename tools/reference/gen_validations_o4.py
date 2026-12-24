"""Reference data for the MATLAB O4 port (tests/ValidationsO4Test.m): validations/similitudes_oracle.py.

Run from the library root with the NuGApy venv:
    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_o4.py NuGA-MATLAB/tests/data_validations_o4.json

* ``functions``: the module functions and constants on explicit inputs (a problem record in the canonical frame of
  Lorentzian Witt(1,2), synthetic eigen lists, small matrices).
* ``fixed``: the similitude catalog on explicit trial inputs drawn by Python (no perturbations, kappa = 1) for a few
  configurations and trials (both home frames, every stratum): every operation's truth in both frames, and every
  contestant's outcome, algorithmic error and detail.
* ``rows``: contestants, operations and startup notes of every configuration of get_witt_configurations(2, 4).
* ``runs``: the oracle run of the n = 2 configurations with RUN_TRIALS trials, seed 42: one row per (operation,
  contestant) with the outcome counts and the maximum errors. MATLAB's random streams differ, so MATLAB runs fewer
  trials and checks that every row passing here passes there (RUN_TRIALS is large so that the intermittent failures
  of the library on near-null inputs show up here).

The index field is written 1-based (MATLAB convention); null_normal None is JSON null. Matrices are {"rows", "cols",
"data"} with the data in column-major order; DD numbers are 40-digit strings. Non-finite floats are written as the
strings "NaN", "Infinity" and "-Infinity" (strict JSON).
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
from nuga.validations import similitudes_oracle as so
from nuga.validations.dd import DDMatrix, ONE, ZERO, ctx, dd
from nuga.validations.harness import (
    DecisionValue, EigenEntry, EigenOracle, EigenpairTruthValue, EigenSetValue, EigenTruth, InvariantListValue,
    LogarithmValue, MatrixValue, Outcome, SimilitudeValue, SpanListValue, SpanValue, StorageValue, UndefinedValue,
)
from nuga.validations.random import CsRandom

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = 42
FIXED = [("Euclidean", 3, [0, 4]), ("Minkowski", 2, [1, 2, 3]), ("Lorentzian Witt(1,2)", 3, [1, 5])]
RUN_MIN, RUN_MAX = 2, 2
RUN_TRIALS = 60

FIELD_NAMES = {"normals_a": "NormalsA", "scale_a": "ScaleA", "normals_b": "NormalsB", "scale_b": "ScaleB",
               "normals_rotor": "NormalsRotor", "scale_rotor": "ScaleRotor", "vector": "Vector", "columns": "Columns",
               "hyperplane_normal": "HyperplaneNormal", "subspace_basis": "SubspaceBasis",
               "subspace_weight": "SubspaceWeight", "invariant_basis": "InvariantBasis", "bivector": "Bivector",
               "new_scale": "NewScale", "index": "Index"}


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


def entries(es) -> list:
    return [{"lam": sc(e.lam), "basis": ddmat(e.basis), "ambiguous": bool(e.ambiguous)} for e in es]


def eigen_truths(ts) -> list:
    return [{"lam": sc(t.lam), "is_real": bool(t.is_real), "algebraic": t.algebraic, "geometric": t.geometric,
             "standard": ddmat(t.standard), "generalized": ddmat(t.generalized), "ambiguous": bool(t.ambiguous)}
            for t in ts]


def truth_data(v) -> dict:
    if v is None:
        return {"type": "None"}
    t = type(v).__name__
    out = {"type": t, "domain_ambiguous": bool(v.domain_ambiguous)}
    if isinstance(v, MatrixValue):
        out.update(matrix=ddmat(v.matrix), scale=f(v.natural_scale))
    elif isinstance(v, SimilitudeValue):
        out.update(normals=ddmat(v.normals), scale=s(v.scale))
    elif isinstance(v, SpanValue):
        out.update(basis=ddmat(v.basis), is_zero_blade=bool(v.is_zero_blade))
    elif isinstance(v, SpanListValue):
        out.update(items=[truth_data(i) for i in v.items])
    elif isinstance(v, DecisionValue):
        out.update(value=bool(v.value), quantity=f(v.quantity), threshold=f(v.threshold), ambiguous=bool(v.ambiguous))
    elif isinstance(v, StorageValue):
        out.update(data=[f(x) for x in v.data])
    elif isinstance(v, UndefinedValue):
        out.update(reason=v.reason, ambiguous=bool(v.ambiguous))
    elif isinstance(v, LogarithmValue):
        out.update(rotor=ddmat(v.rotor), target=None if v.target is None else ddmat(v.target),
                   to_generator=None if v.to_generator is None else ddmat(v.to_generator))
    elif isinstance(v, EigenSetValue):
        out.update(entries=entries(v.entries))
    elif isinstance(v, InvariantListValue):
        out.update(entries=entries(v.source.entries), spaces=[ddmat(x) for x in v.spaces], grade=v.grade,
                   expected_count=v.expected_count, any_ambiguous=bool(v.any_ambiguous))
    elif isinstance(v, EigenpairTruthValue):
        out.update(matrix=ddmat(v.matrix), entries=entries(v.source.entries), truths=eigen_truths(v.truths))
    return out


def input_values(x) -> dict:
    """A record's fields under their MATLAB names (index 1-based, null_normal None as JSON null)."""
    values = {}
    for py, matlab in FIELD_NAMES.items():
        v = getattr(x, py)
        if py == "index":
            values[matlab] = int(v) + 1
        elif isinstance(v, np.ndarray):
            values[matlab] = mat(v)
        else:
            values[matlab] = f(v)
    nn = x.null_normal
    values["NullNormal"] = None if nn is None else mat(nn)
    return values


def configurations(lo: int, hi: int) -> dict:
    return {(n, sp.dimensions): sp for n, sp in oc.get_witt_configurations(lo, hi)}


# ---------------------------------------------------------------------------------------------------------------------
# Module functions on explicit inputs
# ---------------------------------------------------------------------------------------------------------------------

def explicit_record(n: int, d: np.ndarray) -> tuple[oc.ProblemRecord, dict]:
    """An input record with explicit fields for a diagonal canonical metric d (n = 3)."""
    ip = int(np.argmax(d > 0))
    ineg = int(np.argmax(d < 0))
    e = np.eye(n)
    normals_a = np.column_stack([e[ip] + 0.25 * e[ineg], e[ip] - 0.5 * e[ineg] + 0.125 * e[(ip + 2) % n]])
    normals_b = np.column_stack([0.5 * e[ineg] + 0.1 * e[ip], e[0] + e[1] + e[2], 0.3 * e[ip] - 0.7 * e[ineg]])
    normals_rotor = np.column_stack([e[ineg] + 0.2 * e[ip], e[ineg] - 0.3 * e[ip] + 0.1 * e[(ineg + 1) % n]])
    values = dict(
        normals_a=normals_a, scale_a=1.5, normals_b=normals_b, scale_b=-0.75, normals_rotor=normals_rotor,
        scale_rotor=1.25, vector=np.array([0.5, -1.0, 0.25]), columns=np.array([[1.0, 0.5, 0.0], [0.25, -1.0, 2.0],
                                                                                [0.0, 0.75, 1.0]]),
        hyperplane_normal=np.array([1.0, 0.5, -0.25]), subspace_basis=so._orthonormal(np.array([[1.0, 0.2],
                                                                                                [0.3, 1.0],
                                                                                                [0.5, -0.4]])),
        subspace_weight=0.8, invariant_basis=np.eye(n)[:, :1], bivector=oc.skew_real(np.array([[0.0, 0.4, -0.7],
                                                                                              [0.0, 0.0, 0.25],
                                                                                              [0.0, 0.0, 0.0]])),
        new_scale=2.5, index=1)
    record = oc.ProblemRecord(so._KINDS, values, vector_fields=so._VECTORS)
    null_normal = e[ip] + e[ineg]
    object.__setattr__(record, "null_normal", null_normal)
    return record, {"ip": ip, "ineg": ineg}


def gen_functions() -> dict:
    out = {"constants": {"generic_norm_ratio": so.GENERIC_NORM_RATIO, "generic_gram_ratio": so.GENERIC_GRAM_RATIO,
                         "strata": list(so.SimilitudesAccuracyEvaluator.STRATA)}}
    a = np.array([[1.0, 0.5], [-2.0, 0.125]])
    b = a.copy()
    b[1, 1] = np.nextafter(b[1, 1], 1.0)
    z = np.zeros((2, 2))
    zn = z.copy()
    zn[0, 1] = -0.0
    out["bit_mismatches"] = [
        {"a": mat(a), "b": mat(a), "count": so._bit_mismatches(a, a)},
        {"a": mat(a), "b": mat(b), "count": so._bit_mismatches(a, b)},
        {"a": mat(z), "b": mat(zn), "count": so._bit_mismatches(z, zn)},
        {"a": mat(a), "b": mat(a[:, :1]), "count": so._bit_mismatches(a, a[:, :1])},
    ]
    x = np.array([[1.0, 1.0, 0.3], [0.0, 1.0, -0.2], [1.0, 0.5, 0.7], [0.25, -0.5, 1.0]])
    out["orthonormal"] = {"in": mat(x), "out": mat(so._orthonormal(x))}

    configs = configurations(3, 3)
    space = configs[("Lorentzian Witt(1,2)", 3)]
    e = so.SimilitudesAccuracyEvaluator(space, "Lorentzian Witt(1,2)", 1, SEED)
    frame = e.canonical_frame
    d = np.diag(frame.metric.to_real())
    record, idx = explicit_record(3, d)
    p = e.to_problem(record, frame)
    out["configuration"] = e.configuration_name
    out["metric"] = mat(frame.metric.to_real())
    out["input"] = input_values(record)
    out["zero"] = p.tol.zero
    out["mu"] = p.frame.metric_entry_scale

    # normals_valid on several normal sets
    ip, ineg = idx["ip"], idx["ineg"]
    t = p.tol.zero * p.frame.metric_entry_scale
    near = np.zeros(3)
    near[ip], near[ineg] = 1.0, 1.0 + 3.0 * t      # |ratio| ~ 3 t: valid but ambiguous
    null = np.zeros(3)
    null[ip], null[ineg] = 1.0, 1.0
    zero_col = np.column_stack([np.array([1.0, 0.0, 0.0]), np.zeros(3)])
    sets = {"normals_a": p.normals_a, "normals_b": p.normals_b, "near": DDMatrix.from_vector(near),
            "null": DDMatrix.from_vector(null), "zero": DDMatrix.from_real(zero_col), "empty": DDMatrix(3, 0)}
    out["normals_valid"] = [{"name": k, "normals": ddmat(v), "valid": so.normals_valid(p, v)[0],
                             "ambiguous": so.normals_valid(p, v)[1]} for k, v in sets.items()]

    def decision(v: DecisionValue) -> dict:
        return {"value": bool(v.value), "quantity": f(v.quantity), "threshold": f(v.threshold),
                "ambiguous": bool(v.ambiguous)}

    out["identity_component"] = [{"name": k, "decision": decision(so.identity_component(p, sets[k]))}
                                 for k in ("normals_a", "normals_b", "empty", "near")]
    out["scaled_rotation"] = [{"scale": sv, "decision": decision(so.scaled_rotation(p, p.normals_a, dd(sv)))}
                              for sv in (1.5, -1.5, 0.0)]

    eig_a = so.eigen_a(p)
    eig_r = so.eigen_rotor(p)
    out["isometry_a"] = ddmat(so.isometry_a(p))
    out["isometry_rotor"] = ddmat(so.isometry_rotor(p))
    out["eigen_a"] = eigen_truths(eig_a)
    out["eigen_rotor"] = eigen_truths(eig_r)
    out["real_log_a"] = list(so.real_logarithm_exists(eig_a))
    out["real_log_rotor"] = list(so.real_logarithm_exists(eig_r))

    # synthetic eigen lists for the branches of real_logarithm_exists
    def truth(re, im, is_real, alg, geo, amb) -> EigenTruth:
        return EigenTruth(ctx.mpc(re, im), is_real, alg, geo, DDMatrix(3, 0), DDMatrix(3, 0), amb)

    synthetic = {
        "positive": [truth(2.0, 0.0, True, 1, 1, False), truth(0.5, 0.0, True, 2, 2, False)],
        "negative_even": [truth(-1.0, 0.0, True, 2, 2, False), truth(1.0, 0.0, True, 1, 1, False)],
        "negative_odd": [truth(-1.0, 0.0, True, 1, 1, False), truth(1.0, 0.0, True, 2, 2, False)],
        "negative_defective": [truth(-1.0, 0.0, True, 2, 1, False)],
        "negative_ambiguous": [truth(-2.0, 0.0, True, 1, 1, True)],
        "complex_near_real": [truth(-1.0, 1e-9, False, 1, 1, False)],
        "complex": [truth(-0.5, 0.5, False, 1, 1, False)],
    }
    out["real_log_synthetic"] = [{"name": k, "items": [{"re": float(u.lam.real), "im": float(u.lam.imag),
                                                        "is_real": u.is_real, "algebraic": u.algebraic,
                                                        "geometric": u.geometric, "ambiguous": u.ambiguous}
                                                       for u in v],
                                  "exists": so.real_logarithm_exists(v)[0], "ambiguous": so.real_logarithm_exists(v)[1]}
                                 for k, v in synthetic.items()]

    out["logarithm"] = [truth_data(so.logarithm_truth(p, p.normals_rotor, p.scale_rotor, so.isometry_rotor(p),
                                                      eig_r, coefficients, so.valid_rotor(p)))
                        for coefficients in (False, True)]
    out["logarithm_a"] = truth_data(so.logarithm_truth(p, p.normals_a, p.scale_a, so.isometry_a(p), eig_a, False,
                                                       so.valid_a(p)))
    out["logarithm_invalid"] = truth_data(so.logarithm_truth(p, sets["null"], p.scale_a, so.isometry_a(p), eig_a,
                                                             False, so.normals_valid(p, sets["null"])))
    out["invariance"] = [decision(so.invariance(p, p.subspace_basis)), decision(so.invariance(p, p.invariant_basis)),
                         decision(so.invariance(p, DDMatrix(3, 0)))]
    real_spaces = [t.standard for t in eig_a if t.is_real and 0 < t.standard.columns < 3]
    out["invariance_eigenspace"] = (None if not real_spaces else
                                    {"basis": ddmat(real_spaces[0]),
                                     "decision": decision(so.invariance(p, real_spaces[0]))})
    out["hyperplane"] = truth_data(so.hyperplane(p, p.normals_b.column(1)))
    out["normalized_normals"] = ddmat(so.normalized_normals(p, p.normals_b))
    out["reverse_columns"] = ddmat(so.reverse_columns(p.normals_b))
    out["append"] = [ddmat(so.append(p.normals_a, p.normals_b)), ddmat(so.append(DDMatrix(3, 0), p.normals_b)),
                     ddmat(so.append(p.normals_a, DDMatrix(3, 0)))]
    big = DDMatrix.from_real(np.diag([1e8, 0.5, 2.0]))
    out["mark_unresolved"] = {"matrix": mat(big.to_real()),
                              "ambiguous": [bool(t.ambiguous) for t in so.mark_unresolved(EigenOracle.analyze(big), big)],
                              "lam": [sc(t.lam) for t in so.mark_unresolved(EigenOracle.analyze(big), big)]}
    out["sets"] = {"standard": truth_data(so.standard_set(eig_a)), "generalized": truth_data(so.generalized_set(eig_a)),
                   "lines": truth_data(so.invariant_lines(eig_a)), "planes": truth_data(so.invariant_planes(eig_a)),
                   "planes_rotor": truth_data(so.invariant_planes(eig_r))}
    out["storage_truth"] = [f(v) for v in so.SimilitudesAccuracyEvaluator._storage_truth(p).data]
    vectors = [np.array([1.0, 0.0, 0.0]), np.array([0.3, -0.7, 0.2]), np.zeros(3), null]
    out["norm_ratio"] = [{"v": mat(v), "ratio": f(so.SimilitudesAccuracyEvaluator._norm_ratio(frame, v))}
                         for v in vectors]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Fixed problems and runs
# ---------------------------------------------------------------------------------------------------------------------

def gen_fixed() -> list:
    configs = configurations(2, 4)
    out = []
    for name, n, trial_list in FIXED:
        space = configs[(name, n)]
        e = so.SimilitudesAccuracyEvaluator(space, name, max(trial_list) + 1, SEED)
        e.perturbation_count = 0
        trials = []
        for trial in trial_list:
            stratum, home, home_frame = e._trial_layout(trial)
            inp = e.generate(CsRandom(e.trial_seed(trial)), home_frame, stratum)
            home_problem = e.to_problem(inp, home_frame)
            frames = []
            for frame in (e.witt_frame, e.canonical_frame):
                end_to_end = e.transport(home_problem, home_frame, frame)
                rounded = e.round(end_to_end)
                algorithmic = e.to_problem(rounded, frame)
                ft = eb._FrameTrial(frame, rounded, algorithmic, end_to_end, [])
                ops = []
                for op in e.catalog:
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
                    ops.append({"name": op.name, "truth": truth_data(truth.algorithmic), "failed": truth.failed,
                                "failure": truth.failure_message, "records": rec})
                frames.append({"frame": frame.name, "input": input_values(rounded), "ops": ops})
            trials.append({"trial": trial, "stratum": stratum, "home": home, "home_input": input_values(inp),
                           "frames": frames})
            print(f"  fixed {e.configuration_name} trial {trial}", file=sys.stderr)
        out.append({"name": name, "n": n, "configuration": e.configuration_name, "trials": trials})
    return out


def gen_rows() -> list:
    out = []
    for name, space in oc.get_witt_configurations(2, 4):
        e = so.SimilitudesAccuracyEvaluator(space, name, 1, SEED)
        out.append({"name": name, "n": space.dimensions, "configuration": e.configuration_name,
                    "startup_notes": e.startup_notes, "contestants": [c.name for c in e.contestants],
                    "operations": [op.name for op in e.catalog], "groups": [op.group for op in e.catalog],
                    "kinds": [op.kind.value for op in e.catalog]})
    return out


def gen_runs() -> list:
    out = []
    for name, space in oc.get_witt_configurations(RUN_MIN, RUN_MAX):
        t0 = time.time()
        e = so.SimilitudesAccuracyEvaluator(space, name, RUN_TRIALS, SEED)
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
                             "normalized_max": f(summ.normalized_max), "algorithmic_max": f(max(acc) if acc else math.nan),
                             "worst_detail": summ.worst_detail, "passed": summ.failures == 0})
        out.append({"name": name, "n": space.dimensions, "configuration": e.configuration_name, "trials": RUN_TRIALS,
                    "generation_failures": e._generation_failures, "seconds": time.time() - t0, "rows": rows})
        print(f"  run {e.configuration_name}: {time.time() - t0:.1f} s", file=sys.stderr)
    return out


def main(path: str) -> None:
    t0 = time.time()
    data = {"functions": gen_functions()}
    print(f"functions: {time.time() - t0:.1f} s", file=sys.stderr)
    data["fixed"] = gen_fixed()
    print(f"fixed: {time.time() - t0:.1f} s", file=sys.stderr)
    data["rows"] = gen_rows()
    data["runs"] = gen_runs()
    data["run_settings"] = {"min": RUN_MIN, "max": RUN_MAX, "trials": RUN_TRIALS, "seed": SEED}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, allow_nan=False)
    print(f"wrote {path} in {time.time() - t0:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NuGA-MATLAB/tests/data_validations_o4.json")
