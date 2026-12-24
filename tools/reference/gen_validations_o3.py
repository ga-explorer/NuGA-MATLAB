"""Reference data for the MATLAB O3 port (tests/ValidationsO3Test.m): validations/subspaces_oracle.py.

Run from the library root with the NuGApy venv:
    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_o3.py NuGA-MATLAB/tests/data_validations_o3.json

* ``module``: the module functions and KVector on explicit inputs (k-vector algebra, contractions, image rank,
  double-double trigonometry, the SVD, principal angles, Gram rank and projector, factorisation, join, meet, the
  Karcher span, the zero-blade residual and decide), as decimal strings with 40 digits (the MATLAB port uses vpa at
  34 digits: compare to ~1e-28 relative).
* ``fixed``: the subspace catalog on explicit trial inputs drawn by Python for the trials of FIXED_CONFIGS (no
  perturbations, kappa = 1): every
  operation's truth in both frames, and every contestant's outcome and algorithmic error. The input of each frame is
  the rounded input Python's contestants received.
* ``rows``: the configuration names, contestants, operation names and startup notes of every configuration of
  get_witt_configurations(2, 4) (the evaluators are built, not run).
* ``runs``: the oracle run of RUN_CONFIGS with RUN_TRIALS trials, seed 42: one row per (operation, contestant) with
  the outcome counts and the maximum errors. MATLAB's random streams differ, so these rows are compared by pass flag
  and the order of magnitude of the errors.

Matrices are {"rows", "cols", "data"} with the data in column-major order; DD numbers are strings.
Non-finite floats are written as the strings "NaN", "Infinity" and "-Infinity" (strict JSON).
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings

import numpy as np

from nuga.spaces.witt import WittQuadraticSpace
from nuga.validations import evaluator_base as eb
from nuga.validations import oracle_common as oc
from nuga.validations import subspaces_oracle as so
from nuga.validations.dd import DDMatrix, ONE, ZERO, ctx, dd
from nuga.validations.harness import (
    BladeListValue, BladeValue, DecisionValue, MatrixValue, OperationKind, OracleFrame, Outcome, ResidualValue,
    ScalarValue,
    SpanValue, StorageValue, TextValue, UndefinedValue,
)
from nuga.validations.random import CsRandom

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = 42
# (name, n, trials): trials chosen to cover grades 1 .. n, the three strata and both home frames (the first
# trials of these seeds mostly draw a scalar A).
FIXED_CONFIGS = [("Euclidean", 3, (8, 9, 10)), ("Minkowski", 3, (3, 11, 13)), ("Split Witt(1,1)", 2, (12, 14, 16))]
ROWS_MIN, ROWS_MAX = 2, 4
RUN_CONFIGS = [("Euclidean", 2), ("AntiEuclidean Witt(0,2)", 2), ("Minkowski", 2), ("Split Witt(1,1)", 2),
               ("Minkowski", 3)]
RUN_TRIALS = 12
BADLY_SCALED = np.array([[0.93, -4.08e55], [-0.36, -1.05e56], [0.1, 3e55], [0.2, 1e30]])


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


def mat(m) -> dict:
    a = np.asarray(m, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return {"rows": a.shape[0], "cols": a.shape[1], "data": [f(x) for x in a.ravel(order="F")]}


def ddmat(m: DDMatrix) -> dict:
    return {"rows": m.rows, "cols": m.columns, "data": [s(m.a[i, j]) for j in range(m.columns) for i in range(m.rows)]}


def kv(x) -> dict:
    return {"dimensions": x.dimensions, "grade": x.grade, "coefficients": [s(c) for c in x.coefficients]}


def truth_data(v) -> dict:
    if v is None:
        return {"type": "None"}
    t = type(v).__name__
    if isinstance(v, MatrixValue):
        return {"type": t, "matrix": ddmat(v.matrix), "scale": f(v.natural_scale)}
    if isinstance(v, ScalarValue):
        return {"type": t, "value": s(v.value), "scale": f(v.natural_scale)}
    if isinstance(v, DecisionValue):
        return {"type": t, "value": v.value, "quantity": f(v.quantity), "threshold": f(v.threshold),
                "ambiguous": v.ambiguous}
    if isinstance(v, StorageValue):
        return {"type": t, "data": [f(x) for x in v.data]}
    if isinstance(v, UndefinedValue):
        return {"type": t, "reason": v.reason, "ambiguous": v.ambiguous}
    if isinstance(v, BladeValue):
        return {"type": t, "dimensions": v.dimensions, "grade": v.grade, "plucker": [s(c) for c in v.plucker],
                "unoriented": v.unoriented}
    if isinstance(v, BladeListValue):
        return {"type": t, "items": [truth_data(b) for b in v.items]}
    if isinstance(v, SpanValue):
        return {"type": t, "basis": ddmat(v.basis), "zero": v.is_zero_blade}
    if isinstance(v, ResidualValue):
        return {"type": t, "description": v.description, "kappa": f(v.kappa)}
    if isinstance(v, TextValue):
        return {"type": t, "text": v.text}
    return {"type": t}


class _Problem:
    """A stand-in problem record for the module functions that read p.m, p.mu, p.n and p.tol."""

    def __init__(self, metric: np.ndarray, tol):
        self.frame = OracleFrame("test", DDMatrix.from_real(metric), DDMatrix.identity(metric.shape[0]))
        self.tol = tol

    @property
    def m(self):
        return self.frame.metric

    @property
    def mu(self):
        return self.frame.metric_entry_scale

    @property
    def n(self):
        return self.frame.metric.rows


# ---------------------------------------------------------------------------------------------------------------------
# Module functions
# ---------------------------------------------------------------------------------------------------------------------

def gen_module() -> dict:
    out = {}
    out["layout"] = [{"n": n, "k": k, "masks": list(so._layout(n, k)[0])} for n, k in ((3, 0), (3, 2), (4, 2), (4, 4),
                                                                                      (5, 3))]
    out["reverse_sign"] = [so.reverse_sign(g) for g in range(7)]
    out["constants"] = [so.FULL, so.EXACT_LOSS, so.UNDECIDED]

    rng = np.random.default_rng(11)
    basis = rng.uniform(-1, 1, (4, 2))
    basis3 = rng.uniform(-1, 1, (4, 3))
    cov = rng.uniform(-1, 1, (4, 1))
    metric = np.diag([1.0, -1.0, 1.0, 1.0])
    metric[0, 1] = metric[1, 0] = 0.25
    out["basis"], out["basis3"], out["covector"], out["metric"] = mat(basis), mat(basis3), mat(cov), mat(metric)
    db, db3, dc, dm = (DDMatrix.from_real(x) for x in (basis, basis3, cov, metric))
    a = so.KVector.of(db, 1.5)
    b = so.KVector.of(DDMatrix.from_real(basis3[:, :2]), dd(-0.75))
    out["kvector"] = {
        "of": kv(a), "of3": kv(so.KVector.of(db3, -2.0)), "scalar": kv(so.KVector.scalar(4, 0.3)),
        "zero": kv(so.KVector.zero(4, 2)), "scale": kv(a.scale(dd(1.0) / 3)), "add": kv(a.add(b)),
        "subtract": kv(a.add(b, -1)), "norm": f(a.norm), "contract": kv(a.contract(dc)),
        "contract3": kv(so.KVector.of(db3, 0.5).contract(dm * dc)), "contract1": kv(so.KVector.of(dc, 2.0).contract(dc)),
        "contract0": kv(so.KVector.scalar(4, 2.0).contract(dc)),
        "of_empty": kv(so.KVector.of(DDMatrix(4, 0), 0.5)),
        "of_wide": kv(so.KVector.of(DDMatrix.from_real(np.hstack([basis3, basis])), 1.0)),
        # mpmath's det is 0 for a minor that its pivoted LU declares numerically singular
        "of_badly_scaled": kv(so.KVector.of(DDMatrix.from_real(BADLY_SCALED), 1.0)),
        "of_badly_scaled3": kv(so.KVector.of(DDMatrix.from_real(np.hstack([basis3[:, :2], 1e56 * cov])), 0.5)),
        "of_badly_scaled4": kv(so.KVector.of(DDMatrix.from_real(np.hstack([basis3, 1e56 * cov])), 0.5)),
    }
    out["badly_scaled"] = mat(BADLY_SCALED)
    dets = [np.array([[0.5, 1e56], [0.25, 3e55]]), np.array([[2.0, 1.0], [1.0, 3.0]]),
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]), np.array([[1e-40, 1.0], [1.0, 0.0]]),
            np.array([[3.0]])]
    out["determinant"] = [{"m": mat(m), "value": s(DDMatrix.from_real(m).determinant())} for m in dets]
    out["left_contraction"] = [kv(so.left_contraction(dm, DDMatrix.from_real(basis[:, :1]), dd(0.5),
                                                      so.KVector.of(db3, 1.25))),
                               kv(so.left_contraction(dm, db, dd(-1.5), so.KVector.of(db3, 1.25))),
                               kv(so.left_contraction(dm, db3, dd(2.0), so.KVector.of(db, 1.0)))]
    out["right_contraction"] = [kv(so.right_contraction(dm, db3, dd(1.25), db, dd(0.5))),
                                kv(so.right_contraction(dm, db3, dd(1.25), DDMatrix.from_real(basis[:, :1]), dd(-2.0))),
                                kv(so.right_contraction(dm, db, dd(1.0), db3, dd(1.0)))]
    out["contract_onto_pseudoscalar"] = kv(so.contract_onto_pseudoscalar(dm, db, dd(1.5)))
    out["hodge_dual"] = [kv(so.hodge_dual(db, dd(1.5))), kv(so.hodge_dual(db3, dd(-0.5))),
                         kv(so.hodge_dual(DDMatrix(4, 0), dd(2.0)))]

    # image rank
    full = np.array([[1.0, 0.5], [0.0, 1.0], [0.25, -1.0]])
    loss = np.array([[1.0, 2.0], [0.5, 1.0], [0.25, 0.5]])
    near = np.array([[1.0, 1.0], [0.5, 0.5 + 1e-13], [0.25, 0.25]])
    zero = np.zeros((3, 1))
    out["image_rank"] = [{"m": mat(m), "tol": t, "kind": so.image_rank(DDMatrix.from_real(m), t)}
                         for m, t in ((full, 1e-12), (loss, 1e-12), (near, 1e-12), (zero, 1e-12), (full[:, :1], 1e-12),
                                      (np.zeros((3, 0)), 1e-12))]

    # double-double scalar functions
    out["atan2"] = [{"y": s(y), "x": s(x), "value": s(so.atan2(y, x))}
                    for y, x in ((ZERO, dd(2.0)), (ZERO, dd(-1.0)), (dd(0.5), dd(-0.25)), (dd(1e-20), ONE),
                                 (dd(-1.0) / 3, dd(0.75)))]
    out["exp_log"] = {"x": s(dd(1.0) / 7), "exp": s(so.dd_exp(dd(1.0) / 7)), "log": s(so.dd_log(dd(1.0) / 7))}
    c, sn = so.cos_sin(dd(2.0) / 3)
    out["cos_sin"] = {"x": s(dd(2.0) / 3), "cos": s(c), "sin": s(sn)}

    # SVD (singular values) and principal angles
    svds = []
    for m in (rng.uniform(-1, 1, (4, 3)), rng.uniform(-1, 1, (3, 3)), rng.uniform(-1, 1, (3, 5)), loss,
              np.zeros((3, 2)), rng.uniform(-1, 1, (4, 1))):
        _, sigma, _ = so.jacobi_svd(DDMatrix.from_real(m))
        svds.append({"m": mat(m), "sigma": [s(x) for x in sigma]})
    out["svd"] = svds
    qa = DDMatrix.from_real(rng.uniform(-1, 1, (4, 2))).orthonormalize()
    qb = DDMatrix.from_real(rng.uniform(-1, 1, (4, 2))).orthonormalize()
    out["qa"], out["qb"] = ddmat(qa), ddmat(qb)
    out["principal_angles"] = [s(t) for t in so.principal_angles(qa, qb)]
    out["principal_angles_same"] = [s(t) for t in so.principal_angles(qa, qa)]

    # Gram rank, projector and determinant
    tol = so.SubspaceTolerances(1e-12, 1e-10, 1e-9, 1e-11, 3, 1)
    out["tol"] = [tol.zero, tol.geometric, tol.equivalence, tol.rank, tol.positive, tol.negative, tol.definite,
                  tol.euclidean]
    p = _Problem(metric, tol)
    null_vector = np.array([[1.0], [1.0], [0.0], [0.0]])
    q_null = DDMatrix.from_real(np.hstack([null_vector / math.sqrt(2.0), np.array([[0.0], [0.0], [1.0], [0.0]])]))
    grams = []
    for name, q in (("qa", qa), ("qb", qb), ("null", q_null), ("empty", DDMatrix(4, 0)),
                    ("full", DDMatrix.identity(4))):
        rank, amb, smallest, tau = so.gram_rank(p, q)
        pr = so.projector(p, q)
        grams.append({"name": name, "q": ddmat(q), "eigenvalues": [f(x) for x in so.gram_eigenvalues(p.m, q)],
                      "rank": rank, "ambiguous": amb, "smallest": f(smallest), "tau": f(tau),
                      "projector": None if pr is None else ddmat(pr), "determinant": s(so.gram_determinant(p, q))})
    out["gram"] = grams

    # factorisation, join, meet, Karcher span
    qa3 = DDMatrix.from_real(rng.uniform(-1, 1, (4, 3))).orthonormalize()
    out["qa3"] = ddmat(qa3)
    qc = qa3 * DDMatrix.from_real(np.array([[1.0], [0.5], [-0.25]]))
    out["qc"] = ddmat(qc)
    out["factor"] = [None if x is None else kv(x) for x in (
        so.factor_truth(qa3, dd(1.5), qc, dd(0.5)), so.factor_truth(qa3, dd(1.5), DDMatrix(4, 0), dd(2.0)),
        so.factor_truth(qa, dd(1.0), qa3, dd(1.0)), so.factor_truth(qa3, dd(-2.0), qa3.sub_columns(0, 2), ONE))]
    joins = []
    for name, q1, q2 in (("ab", qa, qb), ("a3c", qa3, qc), ("empty", DDMatrix(4, 0), DDMatrix(4, 0)),
                         ("aa", qa, qa)):
        j = so.join_basis(q1, q2)
        m = so.meet_basis(q1, q2)
        joins.append({"name": name, "join": None if j is None else ddmat(j), "meet": None if m is None else ddmat(m)})
    out["join_meet"] = joins
    near = (qa + DDMatrix.from_real(np.full((4, 2), 1e-6))).orthonormalize()
    out["near"] = ddmat(near)
    jn = so.meet_basis(qa, near)
    out["meet_near"] = None if jn is None else ddmat(jn)
    k = so.karcher_span([qa, qb, qa])
    out["karcher"] = None if k is None else ddmat(k)
    out["karcher_lines"] = ddmat(so.karcher_span([qa.sub_columns(0, 1), qb.sub_columns(0, 1), qa.sub_columns(0, 1)]))

    # truth helpers
    blade = BladeValue.from_basis(DDMatrix.from_real(basis), dd(1e-3))
    z = so.zero_blade_truth(0.5)
    out["zero_blade"] = {"description": z.description, "error": f(z.compare(blade).error),
                         "other": z.compare(ScalarValue(ONE)).structural}
    out["blade_truth"] = [truth_data(so.blade_truth(so.KVector.of(db, x), 1.0, u)) for x, u in
                          ((1.5, False), (1e-25, False), (0.5, True))]
    out["decide"] = [truth_data(d) for d in (so.decide(True), so.decide(False, (1e-12, 1e-10)),
                                             so.decide(True, (0.5, 1e-10), (2e-10, 1e-10)),
                                             so.decide(False, (math.inf, 0.0), (3e-9, 1e-10)),
                                             so.decide(True, (0.0, 1e-10)))]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Fixed problems and runs
# ---------------------------------------------------------------------------------------------------------------------

FIELD_NAMES = {"stratum": "Stratum", "qa": "Qa", "wa": "Wa", "qb": "Qb", "wb": "Wb", "qc": "Qc", "wc": "Wc",
               "qn": "Qn", "wn": "Wn", "qh": "Qh", "wh": "Wh", "v": "V", "normal": "Normal", "local": "Local",
               "in_span": "InSpan", "map": "Map", "x": "X", "s": "S", "t": "T", "index": "Index", "seed": "Seed"}


def record_values(rec) -> dict:
    out = {}
    for py, matlab in FIELD_NAMES.items():
        v = getattr(rec, py)
        out[matlab] = mat(v) if isinstance(v, np.ndarray) else f(v)
    return out


def gen_fixed() -> list:
    configs = {(n, sp.dimensions): sp for n, sp in oc.get_witt_configurations(2, 4)}
    out = []
    for name, n, trial_numbers in FIXED_CONFIGS:
        space = configs[(name, n)]
        t0 = time.time()
        e = so.SubspacesAccuracyEvaluator(space, name, max(trial_numbers) + 1, SEED)
        e.perturbation_count = 0
        trials = []
        for trial in trial_numbers:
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
                    if op.kind is not OperationKind.CONSENSUS:
                        for c in e.contestants:
                            if c.frame is not frame:
                                continue
                            if truth.algorithmic is None and not truth.failed:
                                rec.append({"contestant": c.name, "outcome": "NotApplicable"})
                                continue
                            r, _, _ = e._score_contestant(op, c, ft, truth, trial, stratum, home)
                            rec.append({"contestant": c.name, "outcome": r.outcome.value,
                                        "algorithmic": f(r.algorithmic), "detail": r.detail})
                    ops.append({"name": op.name, "kind": op.kind.value, "truth": truth_data(truth.algorithmic),
                                "failed": truth.failed, "failure": truth.failure_message, "records": rec})
                frames.append({"frame": frame.name, "input": record_values(rounded), "ops": ops})
            trials.append({"trial": trial, "stratum": stratum, "home": home, "home_input": record_values(inp),
                           "frames": frames})
        out.append({"name": name, "n": n, "configuration": e.configuration_name, "p": space.positive_dimensions,
                    "q": space.negative_dimensions, "trials": trials})
        print(f"  fixed {e.configuration_name}: {time.time() - t0:.1f} s", file=sys.stderr)
    return out


def gen_rows() -> list:
    out = []
    for name, space in oc.get_witt_configurations(ROWS_MIN, ROWS_MAX):
        e = so.SubspacesAccuracyEvaluator(space, name, 1, SEED)
        out.append({"name": name, "n": space.dimensions, "configuration": e.configuration_name,
                    "contestants": [c.name for c in e.contestants], "operations": [op.name for op in e.catalog],
                    "groups": [op.group for op in e.catalog], "kinds": [op.kind.value for op in e.catalog],
                    "startup_notes": e.startup_notes})
    return out


def gen_runs() -> list:
    configs = {(n, sp.dimensions): sp for n, sp in oc.get_witt_configurations(2, 4)}
    out = []
    for name, n in RUN_CONFIGS:
        space = configs[(name, n)]
        t0 = time.time()
        e = so.SubspacesAccuracyEvaluator(space, name, RUN_TRIALS, SEED)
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
                             "normalized_max": f(summ.normalized_max), "normalized_p95": f(summ.normalized_p95),
                             "algorithmic_max": f(max(acc) if acc else math.nan), "worst_detail": summ.worst_detail,
                             "passed": summ.failures == 0})
        seconds = time.time() - t0
        out.append({"name": name, "n": n, "configuration": e.configuration_name, "trials": RUN_TRIALS,
                    "generation_failures": e._generation_failures, "seconds": seconds,
                    "seconds_per_trial": seconds / RUN_TRIALS, "rows": rows})
        print(f"  run {e.configuration_name}: {seconds:.1f} s", file=sys.stderr)
    return out


def main(path: str) -> None:
    t0 = time.time()
    data = {"module": gen_module()}
    print(f"module: {time.time() - t0:.1f} s", file=sys.stderr)
    data["fixed"] = gen_fixed()
    data["rows"] = gen_rows()
    data["runs"] = gen_runs()
    data["settings"] = {"seed": SEED, "rows_min": ROWS_MIN, "rows_max": ROWS_MAX,
                        "run_trials": RUN_TRIALS}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, allow_nan=False)
    print(f"wrote {path} in {time.time() - t0:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NuGA-MATLAB/tests/data_validations_o3.json")
