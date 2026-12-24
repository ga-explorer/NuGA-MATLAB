"""Reference data for the MATLAB CanonicalQuadraticSpace / SylvesterQuadraticSpace tests
(tests/CanonicalSylvesterSpaceTest.m).

Run with the NuGApy venv:
    ../.venv/bin/python -I tools/reference/gen_canonical_sylvester_space.py tests/data_canonical_sylvester_space.mat

Every input is saved next to its results, so MATLAB feeds the same numbers (later steps take
Python's own intermediate results as inputs, e.g. the rotor exp(L)). Results that are not unique
(eigenvector bases of a Sylvester decomposition, eigenspace bases, the eigenvector-based metric
orthogonal basis) are saved as invariants. A failing call is saved as <key>_err (exception class
name) and <key>_msg. Indices named in the data are 0-based Python indices only where noted.
"""
import sys

import numpy as np
import scipy.io as sio
from scipy.linalg import expm

from nuga.spaces import canonical as CM
from nuga.spaces import sylvester as SM
from nuga.spaces.canonical import CanonicalQuadraticSpace as C
from nuga.spaces.sylvester import SylvesterQuadraticSpace as S
from nuga.tolerances import NumericalLinearAlgebraTolerances as T

rng = np.random.default_rng(20261209)


def orth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))[None, :]


def skew(n):
    a = rng.uniform(-1.0, 1.0, (n, n))
    return np.triu(a, 1) - np.triu(a, 1).T


def projector(b):
    return b @ np.linalg.pinv(b) if b.shape[1] else np.zeros((b.shape[0], b.shape[0]))


def rec(d, key, fn):
    """Store fn() under key, or its exception as key_err / key_msg."""
    try:
        v = fn()
    except Exception as e:  # noqa: BLE001
        d[key + "_err"] = type(e).__name__
        d[key + "_msg"] = str(e)
        return None
    if v is None:
        d[key + "_none"] = 1.0
    elif isinstance(v, (bool, np.bool_)):
        d[key] = float(v)
    elif isinstance(v, tuple):
        d[key] = np.array([float(x) for x in v])
    elif isinstance(v, str):
        d[key] = v
    else:
        d[key] = np.asarray(v, dtype=float)
    return v


def eigen_invariants(d, key, eig):
    """Eigenvalues sorted by (re, im) and the projectors of the eigenspaces in that order."""
    items = sorted(eig.items(), key=lambda kv: (round(kv[0].real, 8), round(kv[0].imag, 8)))
    n = items[0][1].space_dimensions if items else 0
    d[key + "_val"] = np.array([k for k, _ in items], dtype=complex)
    ps = np.zeros((n, n, max(1, len(items))))
    for i, (_, s) in enumerate(items):
        ps[:, :, i] = projector(s.basis_matrix)
    d[key + "_proj"] = ps
    d[key + "_dims"] = np.array([float(s.subspace_dimensions) for _, s in items])


FLAGS = ["is_positive_definite", "is_negative_definite", "is_definite", "is_euclidean", "is_galilean",
         "is_minkowski", "is_diagonal", "is_pseudo_euclidean", "is_canonical", "is_degenerate",
         "is_non_euclidean", "is_non_diagonal", "is_non_euclidean_diagonal"]


def common_queries(d, sp, exact_frame):
    n = sp.dimensions
    d["n"] = float(n)
    d["flags"] = np.array([float(getattr(sp, f)) for f in FLAGS])
    d["valid"] = float(sp.is_valid())
    d["repr"] = repr(sp)
    d["kind"] = sp.metric_matrix_kind.name
    d["det"] = np.array([float(x) for x in sp.metric_matrix_determinant])
    d["rank"] = float(sp.metric_rank)
    d["entry_scale"] = sp.metric_entry_scale
    d["M"] = np.array(sp.metric_matrix)
    d["Minv"] = np.array(sp.metric_matrix_inverse)
    d["Mdiag"] = sp.get_metric_matrix_diagonal()
    d["item01"] = sp.metric_matrix_item(0, min(1, n - 1))
    d["item00"] = sp.metric_matrix_item(0, 0)
    d["ditem"] = sp.metric_matrix_diagonal_item(n - 1)
    d["ipw"] = sp.inverse_pseudoscalar_weight()
    rec(d, "mct", sp.get_metric_coordinate_transform)

    # products (lane order / DiagonalDot2: bit for bit when M is)
    u = rng.standard_normal(n)
    v = rng.standard_normal(n)
    big = 1e8 * rng.standard_normal(n)
    ub = big + rng.standard_normal(n)        # cancellation-prone pair
    vb = big[::-1].copy() + rng.standard_normal(n)
    X = rng.standard_normal((n, 3))
    d.update(u=u, v=v, ub=ub, vb=vb, X=X)
    d["ip"] = sp.inner_product(u, v)
    d["ip_big"] = sp.inner_product(ub, vb)
    d["ns"] = sp.norm_squared(u)
    d["ds"] = sp.distance_squared(u, v)
    d["ds_big"] = sp.distance_squared(ub, vb)
    d["dist"] = sp.distance(u, v)
    d["nrm"] = sp.norm(u)
    d["wv"] = sp.get_metric_weighted_vector(u)
    d["wX"] = sp.get_metric_weighted_column_vectors(X)
    d["wX0"] = float(sp.get_metric_weighted_column_vectors(np.zeros((n, 0))).shape[1])
    d["gram"] = sp.get_metric_gram_matrix(X)
    d["null_u"] = float(sp.is_null_vector(u))
    rec(d, "ip_bad", lambda: sp.inner_product(u[:-1], v))
    rec(d, "wX_bad", lambda: sp.get_metric_weighted_column_vectors(np.zeros((n + 1, 2))))
    rec(d, "item_bad", lambda: sp.metric_matrix_item(n, 0))

    # generators, rotors, logarithms (coefficients scaled so that L = C*M stays O(1) for kappa = 1e3)
    Cs = skew(n) / max(1.0, sp.metric_entry_scale)
    d["C"] = Cs
    L = sp.bivector_isometry_generator_from_coefficients_matrix(Cs)
    d["L"] = L
    d["C_from_L"] = sp.bivector_coefficients_from_isometry_generator_matrix(L)
    R = rec(d, "R", lambda: sp.exp_of_isometry_generator_core(L))
    if R is not None:
        rec(d, "logR", lambda: sp.bivector_isometry_generator_matrix_from_rotor_matrix(R))
        rec(d, "C_from_R", lambda: sp.bivector_coefficients_matrix_from_rotor_matrix(R))
        d["iso_R"] = float(sp.is_isometry(R))
        d["anti_R"] = float(sp.is_anti_isometry(R))
        ok, sig = sp.is_similarity(2.0 * R)
        d["sim_2R"] = np.array([float(ok), sig])
        d["exp_R"] = float(sp.is_isometry_in_exp_image(R))
        d["bexp_R"] = float(sp.is_bivector_exp(R))
        d["skew_L"] = float(sp.is_skew_symmetric(L))
        d["skew_C"] = float(sp.is_skew_symmetric(Cs))
        s1 = rec(d, "simI", lambda: sp.similitude_from_isometry_matrix(R, 1.5).get_similarity_matrix())
        s2 = rec(d, "simC", lambda: sp.similitude_from_bivector_coefficients_matrix(Cs).get_similarity_matrix())
        s3 = rec(d, "simL", lambda: sp.similitude_from_bivector_isometry_generator_matrix(L).get_similarity_matrix())
        rec(d, "simSim", lambda: sp.similitude_from_similarity_matrix(2.0 * R).get_similarity_matrix())
        rec(d, "eig_R_err_probe", lambda: 0.0)
        try:
            eigen_invariants(d, "eigR", sp.get_invariant_eigenspaces(R))
        except Exception as e:  # noqa: BLE001
            d["eigR_err"] = type(e).__name__
        del s1, s2, s3
    rec(d, "simBad", lambda: sp.similitude_from_isometry_matrix(np.eye(n) + 0.1 * Cs, 1.0))
    rec(d, "simInf", lambda: sp.similitude_from_isometry_matrix(np.eye(n), np.inf))
    rec(d, "logBad", lambda: sp.bivector_isometry_generator_matrix_from_rotor_matrix(np.eye(n + 1)))
    rec(d, "c2lBad", lambda: sp.bivector_coefficients_from_isometry_generator_matrix(np.eye(n + 1)))
    rec(d, "simCbad", lambda: sp.similitude_from_bivector_coefficients_matrix(np.eye(n)))
    rec(d, "simLbad", lambda: sp.similitude_from_bivector_isometry_generator_matrix(np.eye(n)))
    Q = orth(n)
    d["Q"] = Q
    d["toSylM"] = np.array(sp.to_sylvester_space(Q).metric_matrix)
    d["sameSelf"] = float(sp.is_same_metric(sp))
    d["orthoI"] = float(sp.is_orthonormal(np.eye(n)))
    if exact_frame:
        pass
    return Cs, L, R


out = {}

# ============================================================================ canonical spaces
canon_cases = [
    ("euc3", "euclidean", [3]), ("anti3", "anti_euclidean", [3]), ("mink4", "minkowski", [4]),
    ("lor4", "lorentzian", [4]), ("semi22", "semi_euclidean", [2, 2]), ("alt5", "canonical", [[1.0, -1.0, 1.0, -1.0, 1.0]]),
    ("gal4", "galilean", [4]), ("deg4", "canonical", [[1.0, 0.0, 1.0, -1.0]]), ("sig211", "from_signature", [2, 1, 1]),
    ("witt231", "witt", [2, 3, 1]), ("wmink4", "witt_minkowski", [4]), ("wlor4", "witt_lorentzian", [4]),
    ("negdeg3", "canonical", [[-1.0, -1.0, 0.0]]), ("rad2", "canonical", [[0.0, 0.0]]),
]
CC = {}
for name, factory, args in canon_cases:
    d = {"factory": factory}
    sp = getattr(C, factory)(*args)
    for i, a in enumerate(args):
        d[f"arg{i}"] = np.asarray(a, dtype=float)
    d["nargs"] = float(len(args))
    d["eta"] = np.array(sp.eta)
    n = sp.dimensions
    Cs, L, R = common_queries(d, sp, True)
    eta = sp.eta
    # module helpers (bit for bit)
    A = rng.standard_normal((n, n))
    d["A"] = A
    P = A.copy()
    CM.project_generator_in_place(P, eta, n)
    d["projA"] = P
    definite = bool(np.all(eta > 0) or np.all(eta < 0))
    d["expProj"] = CM.exp_of_projected_generator(P, definite, 1e-12)
    if R is not None:
        nr = CM.factorize_isometry_to_normals(R, eta, n)
        if nr is None:
            d["normalsR_none"] = 1.0
        else:
            d["normalsR"] = nr
        core = sp.similitude_from_isometry_core(R, 2.0)
        d["coreNormals"] = core.reflection_vectors_matrix
        d["coreScale"] = core.scaling_factor
        d["subdet"] = CM._submatrix_determinant(R, [0, n - 1])
        if sp.is_pseudo_euclidean and not sp.is_definite:
            d["logMO"] = CM._log_of_metric_orthogonal(R)
    d["subdet0"] = CM._submatrix_determinant(np.eye(n), [])
    d["normalsI_none"] = float(CM.factorize_isometry_to_normals(np.eye(n), eta, n) is None)
    # reflections that break the identity component
    flip = np.eye(n)
    pos = [i for i in range(n) if eta[i] > 0]
    neg = [i for i in range(n) if eta[i] < 0]
    if pos and neg:
        flip[pos[0], pos[0]] = -1.0
        flip[neg[0], neg[0]] = -1.0
    elif len(pos) >= 2 or len(neg) >= 2:
        idx = pos if len(pos) >= 2 else neg
        flip[idx[0], idx[0]] = -1.0
        flip[idx[1], idx[1]] = -1.0
    d["flip"] = flip
    d["exp_flip"] = float(sp.is_isometry_in_exp_image(flip))
    rec(d, "log_flip", lambda: sp.bivector_isometry_generator_matrix_from_rotor_matrix(flip))
    d["exp_bad_shape"] = float(sp.is_isometry_in_exp_image(np.eye(n + 1)))
    if np.any(eta == 0):
        # a rotor that moves the radical has no bivector logarithm
        bad = np.eye(n)
        r0 = int(np.flatnonzero(eta == 0)[0])
        bad[(r0 + 1) % n, r0] = 0.5
        d["radBad"] = bad
        rec(d, "log_radBad", lambda: sp.bivector_isometry_generator_matrix_from_rotor_matrix(bad))
        d["exp_radBad"] = float(sp.is_isometry_in_exp_image(bad))
    # random kernel: properties only (streams differ)
    rm = CM.random_metric_orthogonal_matrix(np.random.default_rng(5), eta, 1e-12)
    d["rand_iso"] = float(sp.is_isometry(rm))
    CC[name] = d

# tolerance arguments of the factories
CC["tol"] = {
    "zero_num": C.canonical([1.0, -1.0], 1e-11).tolerances.zero,
    "dims_set": float(C.canonical([1.0, -1.0, 1.0], T.from_dimensions(7)).tolerances.dimensions),
    "eu_zero": C.euclidean(2, 1e-9).tolerances.zero,
}
errs = {}
rec(errs, "semi01", lambda: C.semi_euclidean(0, 1))
rec(errs, "signeg", lambda: C.from_signature(-1, 1))
rec(errs, "wittneg", lambda: C.witt(1, -1))
rec(errs, "dim0", lambda: C.canonical([]))
CC["errs"] = errs
CC["ravel"] = np.array(C.canonical([[1.0, -1.0], [0.0, 1.0]]).eta)
CC["same"] = np.array([float(C.minkowski(3).is_same_metric(C.minkowski(3))),
                       float(C.minkowski(3).is_same_metric(C.lorentzian(3))),
                       float(C.minkowski(3).is_same_metric(C.minkowski(4))),
                       float(C.minkowski(3).is_same_metric(S.minkowski(3)))])
CC["det_bad"] = np.array([float(x) for x in S.diagonal([1.0, -2.0, 0.5]).metric_matrix_determinant])
out["C"] = CC
out["canon_names"] = np.array([c[0] for c in canon_cases], dtype=object)

# ============================================================================ Sylvester spaces
SS = {}


def eig_metric(vals, Q):
    return Q @ np.diag(vals) @ Q.T


Q4a = orth(4)
Q4b = orth(4)
Q4c = orth(4)
Q4d = orth(4)
Mk = eig_metric([1e3, -2.0, 0.5, -1.0], Q4b)
Mdeg = eig_metric([3.0, 0.0, -1.0, 2.0], Q4c)
Mrep = eig_metric([2.0, 2.0, -1.0, -1.0], Q4d)
syl_cases = [
    # name, builder, exact frame?, description of the inputs for MATLAB
    ("euc3", lambda: S.euclidean(3), True, {"factory": "euclidean", "arg0": 3.0}),
    ("semi22", lambda: S.semi_euclidean(2, 2), True, {"factory": "semi_euclidean", "arg0": 2.0, "arg1": 2.0}),
    ("mink4", lambda: S.minkowski(4), True, {"factory": "minkowski", "arg0": 4.0}),
    ("lor3", lambda: S.lorentzian(3), True, {"factory": "lorentzian", "arg0": 3.0}),
    ("gal4", lambda: S.galilean(4), True, {"factory": "galilean", "arg0": 4.0}),
    ("diag", lambda: S.diagonal([2.0, -3.0, 0.5, 0.0]), True, {"factory": "diagonal", "arg0": np.array([2.0, -3.0, 0.5, 0.0])}),
    ("diagU", lambda: S.diagonal([1.0, -1.0, 0.0]), True, {"factory": "diagonal", "arg0": np.array([1.0, -1.0, 0.0])}),
    ("expl", lambda: S.sylvester(C.canonical([1.0, 1.0, -1.0, -1.0]), [1e3, 2.0, 0.5, 3.0], Q4a), True,
     {"factory": "sylvester_bsq", "eta0": np.array([1.0, 1.0, -1.0, -1.0]), "s0": np.array([1e3, 2.0, 0.5, 3.0]), "Q0": Q4a}),
    ("explQ", lambda: S.sylvester(C.minkowski(4), Q4a), True, {"factory": "sylvester_bq", "eta0": np.array([1.0, 1.0, 1.0, -1.0]), "Q0": Q4a}),
    ("toSyl", lambda: C.minkowski(4).to_sylvester_space(Q4b), True, {"factory": "to_sylvester", "eta0": np.array([1.0, 1.0, 1.0, -1.0]), "Q0": Q4b}),
    ("symM", lambda: S.sylvester(Mk), False, {"factory": "sylvester_m", "M0": Mk}),
    ("symDeg", lambda: S.sylvester(Mdeg), False, {"factory": "sylvester_m", "M0": Mdeg}),
    ("symRep", lambda: S.sylvester(Mrep), False, {"factory": "sylvester_m", "M0": Mrep}),
]
for name, build, exact, desc in syl_cases:
    sp = build()
    d = dict(desc)
    d["exact"] = float(exact)
    d["eta"] = np.array(sp.base_metric_space.eta)
    d["s"] = np.array(sp.squared_scaling_vector)
    d["unit"] = float(sp.is_unit_scaling)
    if exact:
        d["Qf"] = np.array(sp.orthogonal_frame)
    Cs, L, R = common_queries(d, sp, exact)
    n = sp.dimensions
    u, X = d["u"], d["X"]
    A = rng.standard_normal((n, n))
    d["A"] = A
    if exact:
        d["m_v_to"] = sp.map_vector_to_base_space(u)
        d["m_v_from"] = sp.map_vector_from_base_space(u)
        d["m_c_to"] = sp.map_column_vectors_to_base_space(X)
        d["m_c_from"] = sp.map_column_vectors_from_base_space(X)
        d["m_o_to"] = sp.map_operator_to_base_space(A)
        d["m_o_from"] = sp.map_operator_from_base_space(A)
        d["m_b_to"] = sp.map_bilinear_form_to_base_space(A)
        d["m_b_from"] = sp.map_bilinear_form_from_base_space(A)
        d["m_bv_to"] = sp.map_bivector_to_base_space(Cs)
        d["m_bv_from"] = sp.map_bivector_from_base_space(Cs)
        d["m_td_v"] = sp.map_to_diagonal(u)
        d["m_td_X"] = sp.map_to_diagonal(X)
        d["m_fd_v"] = sp.map_from_diagonal(u)
        d["m_fd_X"] = sp.map_from_diagonal(X)
        if R is not None:
            rec(d, "simI_normals", lambda: sp.similitude_from_isometry_matrix(R, 1.5).reflection_vectors_matrix)
    rec(d, "m_bad", lambda: sp.map_operator_to_base_space(np.zeros((n, 2))))
    rec(d, "m_bad_v", lambda: sp.map_bivector_to_base_space(np.zeros(n)))
    # metric orthogonal bases
    Bo = rec(d, "orthoB", lambda: sp.get_metric_orthogonal_basis(X))
    if Bo is not None:
        g = Bo.T @ sp.metric_matrix @ Bo
        d["orthoB_offdiag"] = float(np.max(np.abs(g - np.diag(np.diag(g)))) / max(1.0, np.max(np.abs(g))))
        d["orthoB_proj"] = projector(Bo)
        d["orthoB_gdiag"] = np.sort(np.diag(g))
    rec(d, "mgs", lambda: sp.get_metric_orthogonal_basis_via_mgs(X))
    nullv = np.zeros((n, 2))
    nullv[:, 0] = 1.0
    d["mgs_null_in"] = nullv
    rec(d, "mgs_null", lambda: sp.get_metric_orthogonal_basis_via_mgs(nullv))
    d["mct_mapped"] = float(sp.get_metric_coordinate_transform() is not None)
    d["toSylSelf"] = float(sp.to_sylvester_space() is sp)
    SS[name] = d

errs = {}
mink = C.minkowski(3)
rec(errs, "frame_shape", lambda: S(mink, np.ones(3), np.eye(4), mink.tolerances))
rec(errs, "frame_orth", lambda: S(mink, np.ones(3), 2.0 * np.eye(3), mink.tolerances))
rec(errs, "s_len", lambda: S(mink, np.ones(4), np.eye(3), mink.tolerances))
rec(errs, "s_neg", lambda: S(mink, np.array([1.0, -1.0, 1.0]), np.eye(3), mink.tolerances))
rec(errs, "s_inf", lambda: S(mink, np.array([1.0, np.inf, 1.0]), np.eye(3), mink.tolerances))
rec(errs, "m_nonfinite", lambda: S.sylvester(np.array([[1.0, np.nan], [np.nan, 1.0]])))
rec(errs, "m_rect", lambda: S.sylvester(np.ones((2, 3))))
rec(errs, "semi_neg", lambda: S.semi_euclidean(-1, 2))
rec(errs, "semi_zero", lambda: S.semi_euclidean(0, 2))
rec(errs, "diag_inf", lambda: S.diagonal([1.0, np.inf]))
rec(errs, "base_only", lambda: S.sylvester(mink))
SS["errs"] = errs
Mt = eig_metric([5.0, -1.0, 2.0, 1.0], Q4a)
SS["tol"] = {
    "Mt": Mt,
    "kw": S.sylvester(Mt, tolerances=1e-11).tolerances.zero,
    "pos": S.sylvester(Mt, 1e-11).tolerances.zero,
    "bsq": S.sylvester(C.minkowski(4), np.ones(4), Q4a, 1e-11).tolerances.zero,
    "bq_kw": S.sylvester(C.minkowski(4), Q4a, tolerances=1e-11).tolerances.zero,
    "bq_def": S.sylvester(C.minkowski(4, 1e-10), Q4a).tolerances.zero,
    "wrap_kw": S.minkowski(4, 1e-11).tolerances.zero,
    "diag_kw": S.diagonal([2.0, -1.0], 1e-11).tolerances.zero,
}
Mn = eig_metric([1.0, 1.0, -1.0, 1.0], Q4a)
SS["same"] = np.array([float(S.minkowski(4).is_same_metric(C.minkowski(4))),
                       float(S.minkowski(4).is_same_metric(S.lorentzian(4))),
                       float(S.sylvester(Mn).is_same_metric(S.sylvester(Mn + 1e-12))),
                       float(S.minkowski(4).is_same_metric(3.0))])
SS["helpers"] = {
    "sq_orth": np.array([float(SM._is_square_orthogonal(Q4a, 1e-12)), float(SM._is_square_orthogonal(np.ones((2, 3)), 1e-12)),
                         float(SM._is_square_orthogonal(2.0 * np.eye(2), 1e-12))]),
    "prefix": np.array([float(SM._is_prefix_all_positive([1, 1, -1])), float(SM._is_prefix_all_positive([1, -1, 0]))]),
}
out["S"] = SS
out["syl_names"] = np.array([c[0] for c in syl_cases], dtype=object)

sio.savemat(sys.argv[1] if len(sys.argv) > 1 else "data_canonical_sylvester_space.mat", out, oned_as="column")
print("saved", len(canon_cases), "canonical and", len(syl_cases), "Sylvester cases")
