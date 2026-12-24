"""Reference data for the MATLAB Witt space and converter tests (tests/WittSpaceConvertersTest.m).

Run with the NuGApy venv:
    ../.venv/bin/python -I tools/reference/gen_witt_space_converters.py tests/data_witt_space_converters.mat

Witt spaces of several signatures (Euclidean, anti-Euclidean, Minkowski, (2,2), (3,2), (1,4)) and
the five converters. Every input is saved next to its results, so MATLAB feeds the same numbers.
Keys are '<tag>_<name>' for the Witt signatures and 'cv_<name>' for the symmetric/bilinear
converters. Results that are not unique (eigenspace bases, the eigenvectors of a repeated metric
eigenvalue, reflection normals of a factorization) are saved as invariants: orthogonal projectors,
weighted Plucker coordinates, similarity matrices, absolute values, round trips.
"""
import itertools
import sys

import numpy as np
import scipy.io as sio
from scipy.linalg import orth

from nuga.converters import (BilinearSpaceConverter, SymmetricToDiagonalConverter,
                             SymmetricToEuclideanConverter, SymmetricToInertiaConverter,
                             WittMetricConverter)
from nuga.converters import witt_metric
from nuga.spaces import witt
from nuga.spaces.sylvester import SylvesterQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace

out = {}
rng = np.random.default_rng(20261210)

SIGNATURES = [("euc", 3, 0), ("neg", 0, 2), ("mink", 3, 1), ("w22", 2, 2), ("w32", 3, 2), ("w14", 1, 4)]


def plucker(sub):
    """Weighted Plucker coordinates w * det(B[rows, :]) over sorted row sets (invariant of the blade)."""
    b = np.asarray(sub.basis_matrix)
    n, k = b.shape
    if k == 0:
        return np.array([sub.weight])
    return np.array([sub.weight * np.linalg.det(b[list(r), :]) for r in itertools.combinations(range(n), k)])


def eig_dict(d, n):
    """Sorted eigenvalues, orthogonal projectors onto each eigenspace, and their dimensions."""
    items = sorted(d.items(), key=lambda kv: (round(kv[0].real, 8), round(kv[0].imag, 8)))
    vals = np.array([k for k, _ in items], dtype=complex)
    ps = np.zeros((n, n, max(1, len(items))))
    dims = np.zeros(len(items))
    for i, (_, s) in enumerate(items):
        q = orth(np.asarray(s.basis_matrix))
        ps[:, :, i] = q @ q.T
        dims[i] = s.subspace_dimensions
    return vals, ps, dims


def random_orthogonal(n):
    return np.linalg.qr(rng.standard_normal((n, n)))[0]


def flags(sp):
    return np.array([sp.is_positive_definite, sp.is_negative_definite, sp.is_definite, sp.is_euclidean,
                     sp.is_galilean, sp.is_minkowski, sp.is_diagonal, sp.is_canonical, sp.is_pseudo_euclidean,
                     sp.is_degenerate, sp.is_non_euclidean, sp.is_non_diagonal, sp.is_non_euclidean_diagonal],
                    dtype=float)


out["tags"] = np.array([t for t, _, _ in SIGNATURES], dtype=object)
out["flag_names"] = np.array(["IsPositiveDefinite", "IsNegativeDefinite", "IsDefinite", "IsEuclidean",
                              "IsGalilean", "IsMinkowski", "IsDiagonal", "IsCanonical", "IsPseudoEuclidean",
                              "IsDegenerate", "IsNonEuclidean", "IsNonDiagonal", "IsNonEuclideanDiagonal"],
                             dtype=object)
out["inv_sqrt2_space"] = witt.INV_SQRT2
out["inv_sqrt2_converter"] = witt_metric.INV_SQRT2

for tag, p, q in SIGNATURES:
    S = WittQuadraticSpace.witt(p, q)
    n = p + q
    r = min(p, q)
    d = {}
    d["p"], d["q"], d["n"] = p, q, n
    d["repr"] = repr(S)
    d["metric"] = np.array(S.metric_matrix)
    d["metric_inv"] = np.array(S.metric_matrix_inverse)
    d["det"] = np.array(S.metric_matrix_determinant, dtype=float)
    d["flags"] = flags(S)
    d["ints"] = np.array([S.null_pair_count, S.tail_dimensions, S.euclidean_dimensions, S.tail_sign,
                          S.metric_rank, S.metric_entry_scale, S.positive_dimensions, S.negative_dimensions],
                         dtype=float)
    d["items"] = np.array([[S.metric_matrix_item(i, j) for j in range(n)] for i in range(n)])
    d["diag_items"] = np.array([S.metric_matrix_diagonal_item(i) for i in range(n)])
    d["diag"] = S.get_metric_matrix_diagonal()
    d["ipw"] = S.inverse_pseudoscalar_weight()
    d["H"] = np.array(S.get_hadamard_matrix())
    d["Hinv"] = np.array(S.get_hadamard_matrix_inverse())
    d["canonical_metric"] = np.array(S.to_canonical_space().metric_matrix)
    d["canonical_space_metric"] = np.array(S.canonical_space.metric_matrix)
    d["sylvester_metric"] = np.array(S.to_sylvester_space().metric_matrix)
    U = random_orthogonal(n)
    d["U"] = U
    d["sylvester_u_metric"] = np.array(S.to_sylvester_space(U).metric_matrix)
    t = S.get_metric_coordinate_transform()
    d["mct_is_none"] = t is None
    d["mct"] = np.zeros((0, 0)) if t is None else t

    # ------------------------------------------------------------------ metric application
    u = rng.uniform(-1.0, 1.0, n)
    v = rng.uniform(-1.0, 1.0, n)
    A = rng.uniform(-1.0, 1.0, (n, n))
    X = rng.uniform(-1.0, 1.0, (n, 3))
    K = rng.uniform(-1.0, 1.0, (n, n))
    C = 0.5 * (K - K.T)
    d.update(u=u, v=v, A=A, X=X, C=C)
    d["inner"] = S.inner_product(u, v)
    d["normsq"] = S.norm_squared(u)
    d["dist2"] = S.distance_squared(u, v)
    d["dist"] = S.distance(u, v)
    d["norm"] = S.norm(u)
    d["weighted_u"] = S.get_metric_weighted_vector(u)
    d["weighted_X"] = S.get_metric_weighted_column_vectors(X)
    d["gram_X"] = S.get_metric_gram_matrix(X)
    d["rmm"] = S.right_multiply_by_metric(A)
    d["tmm"] = S.transpose_metric_multiply(A, X)
    d["tmm_vv"] = S.transpose_metric_multiply(u, v)
    d["tmm_xv"] = S.transpose_metric_multiply(X, u)
    d["tmulm"] = S.transpose_multiply_metric(X)
    m1 = X.copy()
    S.apply_metric_in_place_to_columns(m1)
    m2 = A.copy()
    S.right_multiply_by_metric_in_place(m2)
    vv = u.copy()
    S.apply_metric_in_place(vv)
    d.update(inplace_cols=m1, inplace_right=m2, inplace_vec=vv)
    d["enforce"] = S.enforce_witt_metric_skew_symmetry(A)

    # ------------------------------------------------------------------ coordinate maps
    d["to_can_v"] = S.map_vector_to_canonical(u)
    d["from_can_v"] = S.map_vector_from_canonical(u)
    d["to_can_X"] = S.map_column_vectors_to_canonical(X)
    d["from_can_X"] = S.map_column_vectors_from_canonical(X)
    d["to_can_A"] = S.map_matrix_to_canonical(A)
    d["from_can_A"] = S.map_matrix_from_canonical(A)
    d["to_diag_v"] = S.map_to_diagonal(u)
    d["to_diag_X"] = S.map_to_diagonal(X)
    d["from_diag_v"] = S.map_from_diagonal(u)
    d["from_diag_X"] = S.map_from_diagonal(X)

    # ------------------------------------------------------------------ generators, exp, log
    gen = S.bivector_isometry_generator_from_coefficients_matrix(C)
    d["gen"] = gen
    d["coeff_back"] = S.bivector_coefficients_from_isometry_generator_matrix(gen)
    d["coeff_from_A"] = S.bivector_coefficients_from_isometry_generator_matrix(A)
    Cs = 0.3 * C
    gen_s = S.bivector_isometry_generator_from_coefficients_matrix(Cs)
    rotor = S.exp_of_isometry_generator_core(gen_s)
    d.update(Cs=Cs, gen_s=gen_s, rotor=rotor)
    d["log_rotor"] = S.bivector_isometry_generator_matrix_from_rotor_matrix(rotor)
    d["coeff_rotor"] = S.bivector_coefficients_matrix_from_rotor_matrix(rotor)
    d["skew_gen"] = S.is_metric_skew_symmetric(gen)
    d["skew_alias_gen"] = S.is_skew_symmetric(gen)
    d["skew_A"] = S.is_skew_symmetric(A)

    # ------------------------------------------------------------------ isometry tests
    sim_py = S.random_similitude(rng, min(n, 3))
    iso = np.array(sim_py.get_isometry_matrix())
    d["iso"] = iso
    d["iso_tests"] = np.array([S.is_metric_isometry(iso), S.is_isometry(iso), S.is_isometry_map(iso),
                               S.is_anti_isometry(iso), S.is_anti_isometry_map(A), S.is_isometry(A),
                               S.is_isometry_in_exp_image(iso), S.is_isometry_in_exp_image(rotor),
                               S.is_bivector_exp(rotor), S.is_bivector_exp(iso)], dtype=float)
    ok, sigma = S.is_similarity(1.7 * iso)
    d["simil"] = np.array([ok, sigma], dtype=float)
    ok, sigma = S.is_similarity(A)
    d["simil_A"] = np.array([ok, sigma], dtype=float)
    orth_m = S.random_orthonormal_matrix(rng)
    d["orth_m"] = orth_m
    d["orth_tests"] = np.array([S.is_orthonormal(orth_m), S.is_orthonormal(X), S.is_metric_isometry(orth_m)],
                               dtype=float)

    # ------------------------------------------------------------------ similitudes
    d["sim_iso"] = np.array(S.similitude_from_isometry_matrix(iso, 1.3).get_similarity_matrix())
    d["sim_coef"] = np.array(S.similitude_from_bivector_coefficients_matrix(Cs).get_similarity_matrix())
    d["sim_gen"] = np.array(S.similitude_from_bivector_isometry_generator_matrix(gen_s).get_similarity_matrix())
    s = S.similitude_from_similarity_matrix(1.7 * iso)
    d["sim_simm"] = np.array(s.get_similarity_matrix())
    d["sim_simm_scale"] = s.scaling_factor
    s0 = S.similitude_from_bivector_coefficients_matrix(np.zeros((n, n)))
    d["sim_zero_count"] = np.asarray(s0.reflection_vectors_matrix).shape[1]
    d["sim_zero"] = np.array(s0.get_similarity_matrix())

    # ------------------------------------------------------------------ elements
    d["biv_gen_coeffs"] = np.array(S.bivector_from_isometry_generator_matrix(gen).coefficients_matrix)
    d["biv_rotor_coeffs"] = np.array(S.bivector_from_rotor_matrix(rotor).coefficients_matrix)
    d["scalar_plk"] = plucker(S.scalar(2.5))
    d["pseudo_plk"] = plucker(S.pseudoscalar(1.5))
    d["sub_plk"] = plucker(S.subspace(X[:, :2], 1.2))
    d["sim_normals_matrix"] = np.array(S.similitude(np.array(sim_py.reflection_vectors_matrix), 1.3)
                                       .get_similarity_matrix())
    d["sim_normals"] = np.array(sim_py.reflection_vectors_matrix)

    # ------------------------------------------------------------------ eigenspaces
    vals, ps, dims = eig_dict(S.get_invariant_eigenspaces(iso), n)
    d.update(eig_vals=vals, eig_proj=ps, eig_dims=dims)
    vals, ps, dims = eig_dict(S.get_invariant_eigenspaces(rotor), n)
    d.update(eig2_vals=vals, eig2_proj=ps, eig2_dims=dims)

    # ------------------------------------------------------------------ same metric, null pairs
    d["same"] = np.array([S.is_same_metric(S), S.is_same_metric(WittQuadraticSpace.witt(p, q)),
                          S.is_same_metric(WittQuadraticSpace.witt(q, p) if p != q else WittQuadraticSpace.witt(p + 1, q)),
                          S.is_same_metric(S.to_canonical_space())], dtype=float)
    if r > 0:
        e = np.eye(n)
        d["null"] = np.array([S.is_null_vector(e[:, 0]), S.is_null_vector(e[:, 1]),
                              S.inner_product(e[:, 0], e[:, 1]), S.is_null_vector(e[:, 0] + e[:, 1])], dtype=float)

    # ------------------------------------------------------------------ WittMetricConverter
    cv = WittMetricConverter.witt(p, q)
    d["c_dims"] = np.array([cv.dimensions, cv.positive_dimensions, cv.negative_dimensions], dtype=float)
    d["c_metric_metric"] = np.array(cv.base_metric_space.metric_matrix)
    d["c_quadratic_metric"] = np.array(cv.base_quadratic_space.metric_matrix)
    d["c_w2m_v"] = cv.witt_to_metric_vector(u)
    d["c_m2w_v"] = cv.metric_to_witt_vector(u)
    d["c_w2q_v"] = cv.witt_to_quadratic_vector(u)
    d["c_m2q_v"] = cv.metric_to_quadratic_vector(u)
    d["c_q2m_v"] = cv.quadratic_to_metric_vector(u)
    d["c_w2m_X"] = cv.witt_to_metric_column_vectors(X)
    d["c_m2w_X"] = cv.metric_to_witt_column_vectors(X)
    d["c_m2q_X"] = cv.metric_to_quadratic_column_vectors(X)
    d["c_q2m_X"] = cv.quadratic_to_metric_column_vectors(X)
    d["c_w2m_A"] = cv.witt_to_metric_matrix(A)
    d["c_m2w_A"] = cv.metric_to_witt_matrix(A)
    d["c_m2q_A"] = cv.metric_to_quadratic_matrix(A)
    d["c_q2m_A"] = cv.quadratic_to_metric_matrix(A)
    d["c_w2m_C"] = cv.witt_to_metric_bivector_coefficients(C)
    d["c_m2w_C"] = cv.metric_to_witt_bivector_coefficients(C)
    d["c_w2m_sub"] = plucker(cv.witt_to_metric_subspace(cv.base_witt_space.subspace(X[:, :2], 1.2)))
    d["c_m2w_sub"] = plucker(cv.metric_to_witt_subspace(cv.base_metric_space.subspace(X[:, :2], 0.8)))
    d["c_w2m_biv"] = np.array(cv.witt_to_metric_bivector(cv.base_witt_space.bivector(C)).coefficients_matrix)
    d["c_m2w_biv"] = np.array(cv.metric_to_witt_bivector(cv.base_metric_space.bivector(C)).coefficients_matrix)
    d["c_w2q_biv"] = np.array(cv.witt_to_quadratic_bivector(cv.base_witt_space.bivector(C)).coefficients_matrix)
    d["c_q2w_biv"] = np.array(cv.quadratic_to_witt_bivector(cv.base_quadratic_space.bivector(C)).coefficients_matrix)
    nw = np.array(cv.base_witt_space.random_similitude(rng, min(n, 3)).reflection_vectors_matrix)
    nm = np.array(cv.base_metric_space.random_similitude(rng, min(n, 2)).reflection_vectors_matrix)
    d.update(c_nw=nw, c_nm=nm)
    sw = cv.witt_to_metric_similitude(cv.base_witt_space.similitude(nw, 1.3))
    sm = cv.metric_to_witt_similitude(cv.base_metric_space.similitude(nm, 0.7))
    d["c_w2m_sim_normals"] = np.array(sw.reflection_vectors_matrix)
    d["c_w2m_sim"] = np.array(sw.get_similarity_matrix())
    d["c_m2w_sim_normals"] = np.array(sm.reflection_vectors_matrix)
    d["c_m2w_sim"] = np.array(sm.get_similarity_matrix())

    for k, val in d.items():
        out[f"{tag}_{k}"] = val

# ---------------------------------------------------------------------- symmetric converters
n = 4
Q = random_orthogonal(n)
M_e = Q @ Q.T
M_i = Q @ np.diag([2.0, -0.5, 3.0, -1.5]) @ Q.T
M_z = Q @ np.diag([2.0, 0.0, -1.0, 1.0]) @ Q.T
M_d = Q @ np.diag([1.0, -1.0, 1.0, -1.0]) @ Q.T
u = rng.uniform(-1.0, 1.0, n)
v = rng.uniform(-1.0, 1.0, n)
B = rng.uniform(-1.0, 1.0, (n, 2))
out.update(cv_M_e=M_e, cv_M_i=M_i, cv_M_z=M_z, cv_M_d=M_d, cv_u=u, cv_v=v, cv_B=B)

S_e = SylvesterQuadraticSpace.sylvester(M_e)
S_i = SylvesterQuadraticSpace.sylvester(M_i)
S_z = SylvesterQuadraticSpace.sylvester(M_z)
S_d = SylvesterQuadraticSpace.sylvester(M_d)
out["cv_S_e_metric"] = np.array(S_e.metric_matrix)
out["cv_S_i_metric"] = np.array(S_i.metric_matrix)
out["cv_S_z_metric"] = np.array(S_z.metric_matrix)
out["cv_S_d_metric"] = np.array(S_d.metric_matrix)

ce = SymmetricToEuclideanConverter(S_e)
ue = ce.to_euclidean(u)
out["cv_e_norm"] = np.linalg.norm(ue)
out["cv_e_inner"] = S_e.inner_product(u, v)
out["cv_e_dims"] = ce.euclidean_space_base.dimensions
out["cv_e_round"] = ce.to_symmetric(ue)
try:
    SymmetricToEuclideanConverter(S_i)
    out["cv_e_raises"] = 0.0
except RuntimeError:
    out["cv_e_raises"] = 1.0

for tag, sp in (("i", S_i), ("z", S_z)):
    ci = SymmetricToInertiaConverter(sp)
    out[f"cv_{tag}_eta"] = np.array(ci.inertia_space_base.get_metric_matrix_diagonal())
    ui = ci.to_inertia(u)
    vi = ci.to_inertia(v)
    out[f"cv_{tag}_abs_u"] = np.abs(ui)
    out[f"cv_{tag}_inner_mapped"] = ci.inertia_space_base.inner_product(ui, vi)
    out[f"cv_{tag}_inner"] = sp.inner_product(u, v)
    out[f"cv_{tag}_round"] = ci.to_symmetric(ui)
    out[f"cv_{tag}_abs_forward"] = np.abs(ci._forward)
    out[f"cv_{tag}_abs_reverse"] = np.abs(ci._reverse)
    sub = sp.subspace(B, 1.4)
    out[f"cv_{tag}_sub_round"] = plucker(ci.to_symmetric(ci.to_inertia(sub)))
    out[f"cv_{tag}_sub"] = plucker(sub)

nd = np.array(S_i.random_similitude(rng, 2).reflection_vectors_matrix)
out["cv_i_sim_normals"] = nd
ci = SymmetricToInertiaConverter(S_i)
sim_i = ci.to_inertia(S_i.similitude(nd, 1.2))
out["cv_i_sim_abs"] = np.abs(np.array(sim_i.get_similarity_matrix()))
out["cv_i_sim_round"] = np.array(ci.to_symmetric(sim_i).get_similarity_matrix())
out["cv_i_sim_src"] = np.array(S_i.similitude(nd, 1.2).get_similarity_matrix())

cd = SymmetricToDiagonalConverter(S_d)
out["cv_d_eta"] = np.array(cd.diagonal_space_base.get_metric_matrix_diagonal())
ud, vd = cd.to_diagonal(u), cd.to_diagonal(v)
out["cv_d_inner_mapped"] = cd.diagonal_space_base.inner_product(ud, vd)
out["cv_d_inner"] = S_d.inner_product(u, v)
out["cv_d_round"] = cd.to_symmetric(ud)
sub = S_d.subspace(B, 0.9)
out["cv_d_sub"] = plucker(sub)
out["cv_d_sub_round"] = plucker(cd.to_symmetric(cd.to_diagonal(sub)))
nd2 = np.array(S_d.random_similitude(rng, 2).reflection_vectors_matrix)
out["cv_d_sim_normals"] = nd2
out["cv_d_sim_src"] = np.array(S_d.similitude(nd2, 0.8).get_similarity_matrix())
out["cv_d_sim_round"] = np.array(cd.to_symmetric(cd.to_diagonal(S_d.similitude(nd2, 0.8))).get_similarity_matrix())
try:
    SymmetricToDiagonalConverter(S_i)
    out["cv_d_raises"] = 0.0
except RuntimeError:
    out["cv_d_raises"] = 1.0

# ---------------------------------------------------------------------- bilinear converter
Amap = rng.uniform(-1.0, 1.0, (n, n)) + 2.0 * np.eye(n)
M_src = Amap.T @ np.array(S_i.metric_matrix) @ Amap
S_src = SylvesterQuadraticSpace.sylvester(M_src)
out.update(cv_Amap=Amap, cv_M_src=M_src, cv_S_src_metric=np.array(S_src.metric_matrix))
cb = BilinearSpaceConverter(S_src, S_i, Amap)
Tm = rng.uniform(-1.0, 1.0, (n, n))
out["cv_T"] = Tm
out["cv_b_is_isometry"] = float(cb.is_isometry)
out["cv_b_forward"] = cb.forward_map
out["cv_b_reverse"] = cb.reverse_map
out["cv_b_to_target"] = cb.to_target(u)
out["cv_b_to_source"] = cb.to_source(u)
out["cv_b_to_target_X"] = cb.to_target(B)
out["cv_b_map_to_target"] = cb.map_transformation_to_target(Tm)
out["cv_b_map_to_source"] = cb.map_transformation_to_source(Tm)
out["cv_b_sub"] = plucker(cb.to_target(S_src.subspace(B, 1.1)))
out["cv_b_sub_src"] = plucker(cb.to_source(S_i.subspace(B, 0.6)))
ns = np.array(S_src.random_similitude(rng, 2).reflection_vectors_matrix)
out["cv_b_sim_normals"] = ns
tsim = cb.to_target_symmetric_similarity(S_src.similitude(ns, 1.5))
out["cv_b_sim"] = np.array(tsim.get_similarity_matrix())
out["cv_b_sim_scale"] = tsim.scaling_factor
cb2 = BilinearSpaceConverter(S_d, S_i, Amap)
out["cv_b2_is_isometry"] = float(cb2.is_isometry)

sio.savemat(sys.argv[1], out, oned_as="column")
print(f"saved {len(out)} arrays to {sys.argv[1]}")
