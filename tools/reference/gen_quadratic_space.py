"""Reference data for the MATLAB quadratic-space tests (tests/QuadraticSpaceTest.m).

Covers nuga.QuadraticSpaceBase, nuga.QuadraticSpace and nuga.EuclideanQuadraticSpace on Euclidean
spaces of dimension 2..6. Run with the NuGApy venv:
    ../.venv/bin/python -I tools/reference/gen_quadratic_space.py tests/data_quadratic_space.mat

One struct per dimension (e2 ... e6). Every input is saved next to its results, so MATLAB feeds
the same numbers. Results that are not unique (frames mapped by a Procrustes map of k < n columns,
eigenspace and fitted bases, the Newton completion of a k < n frame) are saved as invariants:
the image of the frame, projectors, weighted Plucker coordinates. The generic (non-Euclidean)
code of QuadraticSpaceBase is reached through its private helpers, which run on M = I as well.
Indices in the saved data are 1-based where they name a basis vector.
"""
import itertools
import sys

import numpy as np
import scipy.io as sio
from scipy.linalg import expm

from nuga.kernels import linalg as la
from nuga.spaces.euclidean import EuclideanQuadraticSpace

rng = np.random.default_rng(20261210)


def orth(a):
    return np.linalg.qr(a)[0]


def rotation(n):
    q = orth(rng.standard_normal((n, n)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def projector(basis):
    return basis @ basis.T


def plucker(sub):
    b = sub.basis_matrix
    n, k = b.shape
    if k == 0:
        return np.array([sub.weight])
    return np.array([sub.weight * np.linalg.det(b[list(r), :]) for r in itertools.combinations(range(n), k)])


def eig_dict(d, n):
    items = sorted(d.items(), key=lambda kv: (kv[0].real, kv[0].imag))
    vals = np.array([k for k, _ in items], dtype=complex)
    ps = np.zeros((n, n, max(1, len(items))))
    dims = np.zeros(len(items))
    for i, (_, s) in enumerate(items):
        ps[:, :, i] = projector(s.basis_matrix)
        dims[i] = s.subspace_dimensions
    return vals, ps, dims


def error_name(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return type(e).__name__
    return ""


def flt(x):
    return float(x)


out = {}
for n in range(2, 7):
    d: dict = {"n": float(n)}
    S = EuclideanQuadraticSpace.euclidean(n)

    # ------------------------------------------------------------- metric queries
    u, v = rng.standard_normal(n), rng.standard_normal(n)
    tiny = 1e-14 * rng.standard_normal(n)
    d.update(u=u, v=v, tiny=tiny,
             inner=S.inner_product(u, v), normsq=S.norm_squared(u), dist2=S.distance_squared(u, v),
             dist=S.distance(u, v), norm=S.norm(u), null_u=flt(S.is_null_vector(u)),
             null_tiny=flt(S.is_null_vector(tiny)), ipw=S.inverse_pseudoscalar_weight(),
             rank=flt(S.metric_rank), mes=S.metric_entry_scale, mct=S.metric_check_tolerance,
             det=np.array(S.metric_matrix_determinant, dtype=float), repr=repr(S),
             flags=np.array([S.is_degenerate, S.is_positive_definite, S.is_negative_definite, S.is_definite,
                             S.is_euclidean, S.is_galilean, S.is_minkowski, S.is_pseudo_euclidean, S.is_canonical,
                             S.is_diagonal, S.is_non_euclidean, S.is_non_euclidean_diagonal, S.is_non_diagonal,
                             S.is_valid()], dtype=float),
             kind=flt(S.metric_matrix_kind.value),
             items=np.array([[S.metric_matrix_item(i, j) for j in range(n)] for i in range(n)]),
             ditems=np.array([S.metric_matrix_diagonal_item(i) for i in range(n)]),
             mdiag=S.get_metric_matrix_diagonal(), bv_last=S.basis_vector(n - 1),
             bcv=S.basis_column_vectors(n - 1, 0), mct_transform=S.get_metric_coordinate_transform(),
             wv=S.get_metric_weighted_vector(u))
    d["err_basis_vector"] = error_name(lambda: S.basis_vector(n))
    d["err_bcv"] = error_name(lambda: S.basis_column_vectors(0, n))
    d["err_item"] = error_name(lambda: S.metric_matrix_item(n, 0))
    d["err_ditem"] = error_name(lambda: S.metric_matrix_diagonal_item(-1))
    d["err_gram_rows"] = error_name(lambda: S.get_metric_gram_matrix(np.ones((n + 1, 2))))

    # ---------------------------------------------------------------- Gram tests
    k = min(3, n)
    Q = orth(rng.standard_normal((n, k)))
    B = rng.standard_normal((n, k))
    Bdef = B.copy()
    Bdef[:, -1] = B[:, 0] + 2.0 * B[:, 1] if k > 1 else 0.0
    Qs = Q.copy()
    Qs[:, -1] *= 1.0 + 1e-6
    Qz = Q.copy()
    Qz[:, -1] = 0.0
    Qt = Q.copy()
    Qt[:, 0] *= 1.0 + 1e-12
    gram_inputs = dict(Q=Q, B=B, Qs=Qs, Qz=Qz, Qt=Qt, E=np.zeros((n, 0)))
    d.update({"g_" + key: val for key, val in gram_inputs.items()}, g_Bdef=Bdef)
    d["gram_B"] = S.get_metric_gram_matrix(B)
    d["gram_E"] = S.get_metric_gram_matrix(np.zeros((n, 0)))
    d["recip_B"] = S.get_reciprocal_frame(B)
    d["recip_Bdef"] = S.get_reciprocal_frame(Bdef)
    d["wcv_B"] = S.get_metric_weighted_column_vectors(B)
    d["g_names"] = np.array(list(gram_inputs), dtype=object)
    d["g_table"] = np.array([[S.is_metric_orthonormal(m), S.is_metric_pseudo_orthonormal(m),
                              S.check_column_euclidean_gram(m, False), S.check_column_euclidean_gram(m, True),
                              S._check_column_gram(m, False), S._check_column_gram(m, True)]
                             for m in gram_inputs.values()], dtype=float)
    d["g_wrong_rows"] = flt(S.is_metric_orthonormal(np.eye(n + 1)))

    R = rotation(n)
    F = R.copy()
    F[:, 0] = -F[:, 0]
    A = rng.standard_normal((n, n))
    iso_inputs = dict(R=R, F=F, A=A, P12=R + 1e-12 * rng.standard_normal((n, n)),
                      P8=R + 1e-8 * rng.standard_normal((n, n)), S=2.5 * R, Z=np.zeros((n, n)), N=-np.eye(n))
    d.update({"i_" + key: val for key, val in iso_inputs.items()})
    d["i_names"] = np.array(list(iso_inputs), dtype=object)
    rows = []
    for m in iso_inputs.values():
        is_sim, sig = S.is_similarity_map(m)
        res, sig2 = S.get_similarity_map_ratio(m)
        res3, sig3 = S.get_euclidean_similarity_map_ratio(m)
        rows.append([S.is_metric_isometry(m), S.is_isometry_map(m), S.is_anti_isometry_map(m),
                     S.gram_matches_euclidean(m, 1.0), S.gram_matches_euclidean(m, -1.0),
                     S._gram_matches_metric(m, 1.0), S._gram_matches_metric(m, -1.0),
                     is_sim, sig, res, sig2, res3, sig3,
                     S.estimate_similarity_scale_squared(m), S.estimate_similarity_scale(m),
                     S.is_bivector_exp(m), S.is_isometry_in_exp_image(m),
                     S._is_isometry_in_exp_image_core(m, True), S._is_isometry_in_exp_image_core(m, False),
                     S.is_metric_skew_symmetric(m)])
    d["i_table"] = np.array(rows, dtype=float)
    d["i_wrong_shape"] = flt(S.is_metric_isometry(np.eye(n + 1)))
    d["err_ratio_shape"] = error_name(lambda: S.get_similarity_map_ratio(np.eye(n + 1)))

    # exp-image test on rotations with negative eigenvalue pairs and on reflections
    K = np.zeros((n, n))
    K[0, 1] = np.pi                       # a rotation by pi: eigenvalues -1, -1
    if n >= 4:
        K[2, 3] = 0.7
    Kpi = R @ (K - K.T) @ R.T
    Rpi = expm(Kpi)
    D1 = np.diag([-1.0, -2.0] + [1.0] * (n - 2))      # two distinct negatives: no real log
    D2 = np.diag([-1.5, -1.5] + [1.0] * (n - 2))      # a pair of equal negatives
    exp_inputs = dict(Rpi=Rpi, D1=R @ D1 @ R.T, D2=R @ D2 @ R.T, Inf=np.full((n, n), np.inf), Sing=np.diag([0.0] + [1.0] * (n - 1)))
    d.update({"x_" + key: val for key, val in exp_inputs.items()})
    d["x_names"] = np.array(list(exp_inputs), dtype=object)
    d["x_table"] = np.array([[S._is_isometry_in_exp_image_core(m, False), S._is_isometry_in_exp_image_core(m, True),
                              S.is_isometry_in_exp_image(m)] for m in exp_inputs.values()], dtype=float)

    Ksk = rng.standard_normal((n, n))
    Ksk = Ksk - Ksk.T
    Kbad = Ksk.copy()
    Kbad[0, 1] += 1e-6
    d.update(Ksk=Ksk, Kbad=Kbad, skew=np.array([S.is_metric_skew_symmetric(Ksk), S.is_metric_skew_symmetric(Kbad),
                                                 S.is_metric_skew_symmetric(np.zeros((n + 1, n + 1)))], dtype=float))

    # --------------------------------------------------------------- frame maps
    frames = {}
    for kk in range(1, n + 1):
        Fa = rng.standard_normal((n, kk))
        Fb = rng.standard_normal((n, kk))
        frames[kk] = (Fa, Fb)
        d[f"fa{kk}"], d[f"fb{kk}"] = Fa, Fb
        d[f"fr_rot_a{kk}"] = S.get_optimal_frame_rotation_matrix(Fa, Fb) @ Fa
        d[f"fr_iso_a{kk}"] = S.get_optimal_frame_isometry_matrix(Fa, Fb) @ Fa
        d[f"fr_wrot_a{kk}"] = S.get_optimal_frame_rotation_matrix(Fa, Fb, np.linspace(0.5, 1.5, kk)) @ Fa
        d[f"fr_nrot_a{kk}"] = S.get_optimal_frame_rotation_matrix_via_newton(Fa, Fb) @ Fa
        d[f"fr_niso_a{kk}"] = S.get_optimal_frame_isometry_matrix_via_newton(Fa, Fb) @ Fa
        d[f"fr_sub{kk}"] = S.get_optimal_subspace_rotation_matrix(Fa, Fb)
        al, M = S.align_bases(Fa, Fb)
        d[f"fr_align{kk}"], d[f"fr_align_m_a{kk}"] = al, M @ Fa
        if kk >= n - 1:
            # unique: Kabsch rotation of rank >= n - 1, and every full-rank map
            d[f"fr_rot_full{kk}"] = S.get_optimal_frame_rotation_matrix(Fa, Fb)
            d[f"core_rot{kk}"] = S._get_optimal_frame_isometry_via_newton_core(Fa, Fb, la.optimal_euclidean_frame_rotation, True)
        if kk == n:
            d[f"fr_iso_full{kk}"] = S.get_optimal_frame_isometry_matrix(Fa, Fb)
            d[f"core_iso{kk}"] = S._get_optimal_frame_isometry_via_newton_core(Fa, Fb, la.optimal_euclidean_frame_isometry, False)
        # isometric frames b = Q a: the generic Newton core maps a onto b
        Qr = rotation(n)
        Fc = Qr @ Fa
        d[f"fc{kk}"] = Fc
        d[f"core_rot_iso_a{kk}"] = S._get_optimal_frame_isometry_via_newton_core(Fa, Fc, la.optimal_euclidean_frame_rotation, True) @ Fa
        d[f"core_iso_iso_a{kk}"] = S._get_optimal_frame_isometry_via_newton_core(Fa, Fc, la.optimal_euclidean_frame_isometry, False) @ Fa
    d["fr_agree"] = S.get_optimal_frame_rotation_matrix_via_newton(frames[1][0], frames[1][0] + 1e-12)
    d["core_agree"] = S._get_optimal_frame_isometry_via_newton_core(frames[1][0], frames[1][0] + 1e-12,
                                                                    la.optimal_euclidean_frame_rotation, True)
    d["err_frame_rows"] = error_name(lambda: S.validate_frame_pair(np.ones((n + 1, 1)), np.ones((n + 1, 1))))
    d["err_frame_cols"] = error_name(lambda: S.validate_frame_pair(np.ones((n, 1)), np.ones((n, 2))))
    d["err_newton_cols"] = error_name(lambda: S.get_optimal_frame_rotation_matrix_via_newton(np.ones((n, 1)), np.ones((n, 2))))

    # private Newton helpers
    X = rng.standard_normal((n, n))
    d["X"] = X
    d["newton_X"] = S._nearest_metric_isometry_by_newton(X)
    d["newton_sing"] = flt(S._nearest_metric_isometry_by_newton(np.diag([0.0] + [1.0] * (n - 1))) is None)
    d["newton_nan"] = flt(S._nearest_metric_isometry_by_newton(np.full((n, n), np.nan)) is None)
    d["defrot_X"] = S._nearest_definite_rotation(X)
    d["nearorth_X"] = np.asarray(__import__("nuga.spaces.quadratic_base", fromlist=["x"])._nearest_orthogonal_matrix(X))
    d["l1_X"] = __import__("nuga.spaces.quadratic_base", fromlist=["x"])._l1_norm(X)
    w = rng.standard_normal(n)
    d["w"] = w
    d["refl_w"] = S._metric_reflection_matrix(w)
    d["err_refl_zero"] = error_name(lambda: S._metric_reflection_matrix(np.zeros(n)))
    for kk in range(0, n + 1):
        Fa = frames[kk][0] if kk > 0 else np.zeros((n, 0))
        comp = S._metric_orthonormal_complement(Fa)
        d[f"moc_none{kk}"] = flt(comp is None)
        if comp is not None:
            d[f"moc_P{kk}"] = projector(comp[0])
            d[f"moc_np{kk}"], d[f"moc_nn{kk}"] = flt(comp[0].shape[1]), flt(comp[1].shape[1])
    Fdef = np.column_stack([frames[2][0][:, 0], 2.0 * frames[2][0][:, 0]]) if n > 2 else None
    if Fdef is not None:
        d["fdef"] = Fdef
        d["moc_def_none"] = flt(S._metric_orthonormal_complement(Fdef) is None)
    if n >= 3:
        Fa, Fb = frames[2]
        completion, flip = S._try_metric_complement_completion(Fa, Fb, np.eye(n))
        d["tmc"] = completion
        d["tmc_flip_norm"] = float(np.linalg.norm(flip))
        d["tmc_flip_res"] = float(np.linalg.norm(Fa.T @ flip))

    # ------------------------------------------------------ bivector conversions
    C = rng.standard_normal((n, n))
    C = 0.5 * (C - C.T)
    Kr = np.zeros((n, n))
    Kr[0, 1] = 0.9
    if n >= 4:
        Kr[2, 3] = -1.7
    Kr = R @ (Kr - Kr.T) @ R.T
    Rr = expm(Kr)
    d.update(C=C, Kr=Kr, Rr=Rr, L=A,
             bc_gen_from_c=S.bivector_isometry_generator_from_coefficients_matrix(C),
             bc_c_from_gen=S.bivector_coefficients_from_isometry_generator_matrix(A),
             bc_gen_from_rotor=S.bivector_isometry_generator_matrix_from_rotor_matrix(Rr),
             bc_c_from_rotor=S.bivector_coefficients_matrix_from_rotor_matrix(Rr),
             bc_exp=S.exp_of_isometry_generator_core(Kr), bc_exp_A=S.exp_of_isometry_generator_core(A))
    d["err_gen_from_c"] = error_name(lambda: S.bivector_isometry_generator_from_coefficients_matrix(A))
    d["err_c_from_gen"] = error_name(lambda: S.bivector_coefficients_from_isometry_generator_matrix(np.eye(n + 1)))

    # ------------------------------------------- bivectors and similitudes (siblings)
    P1 = orth(rng.standard_normal((n, 2)))
    P2 = orth(rng.standard_normal((n, 2)))
    plane = S.subspace(P1, 1.3, assume_orthonormal=True)
    plane2 = S.subspace(P2, -0.4, assume_orthonormal=True)
    B2 = rng.standard_normal((n, 2))
    blade = S.subspace(B2, 0.8)
    d.update(P1=P1, P2=P2, B2=B2,
             sim_fbc=S.similitude_from_bivector_coefficients_matrix(C).get_similarity_matrix(),
             sim_fbg=S.similitude_from_bivector_isometry_generator_matrix(Kr).get_similarity_matrix(),
             sim_fbm=S.similitude_from_bivector_matrix(Kr).get_similarity_matrix(),
             sim_fim=S.similitude_from_isometry_matrix(F, 1.7).get_similarity_matrix(),
             sim_id=S.identity_similitude(2.0).get_similarity_matrix(),
             sim_fb_blade=S.similitude_from_bivector(blade, 1.3).get_similarity_matrix(),
             sim_fb_plane=S.similitude_from_bivector(plane).get_similarity_matrix(),
             sim_fb_biv=S.similitude_from_bivector(S.bivector(C), 2.0).get_similarity_matrix(),
             sim_rot=S.rotation(plane, 0.8).get_similarity_matrix(),
             sim_crot=S.composite_rotation([(plane, 0.8), (plane2, -1.1)]).get_similarity_matrix(),
             sim_refl=S.reflection(plane).get_similarity_matrix(),
             sim_crefl=S.composite_reflection(S.vector(u), plane).get_similarity_matrix())
    sm = S.similitude_from_similarity_matrix(1.7 * R)
    d["sim_fsm"], d["sim_fsm_scale"] = sm.get_similarity_matrix(), sm.scaling_factor
    d["err_fsm"] = error_name(lambda: S.similitude_from_similarity_matrix(np.zeros((n, n))))
    d["err_fsm_shape"] = error_name(lambda: S.similitude_from_similarity_matrix(np.eye(n + 1)))
    d["err_fb_grade"] = error_name(lambda: S.similitude_from_bivector(S.vector(u)))
    d.update(bv=S.bivector(C).coefficients_matrix, bv_zero=S.zero_bivector().coefficients_matrix,
             bv_from_gen=S.bivector_from_isometry_generator_matrix(A).coefficients_matrix,
             bv_from_rotor=S.bivector_from_rotor_matrix(Rr).coefficients_matrix,
             bv_from_outer=S.bivector_from_outer_product(u, v).coefficients_matrix,
             bv_from_sub=S.bivector_from_subspace(blade).coefficients_matrix,
             bv_from_subsum=S.bivector_from_subspace_sum([plane, plane2]).coefficients_matrix,
             bv_from_rotsim=S.bivector_from_rotor_similitude(S.similitude_from_bivector_matrix(Kr)).coefficients_matrix)
    d["err_outer"] = error_name(lambda: S.bivector_from_outer_product(np.ones(n + 1), np.ones(n + 1)))
    d["err_from_sub"] = error_name(lambda: S.bivector_from_subspace(S.vector(u)))

    # ------------------------------------------------------------ blades and text
    d["text_u"] = S.to_ga_text(u)
    d["latex_u"] = S.to_ga_latex(u)
    d["cat"] = S.concatenate_bases(plane, S.vector(u), S.scalar())
    d["err_cat"] = error_name(lambda: S.concatenate_bases([]))
    d["sub_plucker"] = plucker(S.subspace(B2, 0.8))
    d["sub_class"] = type(S.subspace(B2)).__name__

    # ----------------------------------------------------------------- eigenspaces
    eig_inputs = {}
    Ssym = rng.standard_normal((n, n))
    eig_inputs["sym"] = Ssym + Ssym.T
    eig_inputs["rot"] = Rr
    Mj = rng.standard_normal((n, n))
    J = np.diag(np.arange(1.0, n + 1.0))
    J[0, 0] = J[1, 1] = 2.0
    J[0, 1] = 1.0
    eig_inputs["jordan"] = Mj @ J @ np.linalg.inv(Mj)
    Dr = np.diag(np.arange(1.0, n + 1.0))
    Dr[1, 1] = 1.0
    eig_inputs["repeated"] = Mj @ Dr @ np.linalg.inv(Mj)
    eig_inputs["general"] = rng.standard_normal((n, n))
    eig_inputs["zero"] = np.zeros((n, n))
    d["e_names"] = np.array(list(eig_inputs), dtype=object)
    for tag, m in eig_inputs.items():
        d[f"e_{tag}"] = m
        for kind, fn in (("inv", S.get_invariant_eigenspaces), ("gen", S.get_generalized_eigenspaces),
                         ("std", S.get_standard_eigenspaces)):
            vals, ps, dims = eig_dict(fn(m), n)
            d[f"e_{tag}_{kind}_vals"], d[f"e_{tag}_{kind}_P"], d[f"e_{tag}_{kind}_dims"] = vals, ps, dims

    # --------------------------------------------------------------- point fitting
    pts = rng.standard_normal((n, n + 1))
    d["pts"] = pts
    sub = S.subspace_from_points([pts[:, j] for j in range(n + 1)], min(2, n - 1), 1.4)
    d["pf_sfp_P"], d["pf_sfp_plucker"] = projector(sub.basis_matrix), plucker(sub)
    sub, center = S.get_affine_flat_attitude_center([pts[:, j] for j in range(min(3, n))])
    d["pf_att_P"], d["pf_att_c"], d["pf_att_k"] = projector(sub.basis_matrix), center, flt(sub.subspace_dimensions)
    normal, dist = S.get_affine_flat_normal_distance([pts[:, j] for j in range(n)])
    d["pf_nd_P"], d["pf_nd_absdist"], d["pf_nd_signed"] = projector(normal.basis_matrix), abs(dist), dist * normal.basis_vector(0)
    ssub, scenter, srad = S.get_subspace_sphere([pts[:, j] for j in range(n)])
    d["pf_sph_P"], d["pf_sph_c"], d["pf_sph_r"] = projector(ssub.basis_matrix), scenter, srad

    out[f"e{n}"] = d

sio.savemat(sys.argv[1], out, oned_as="column")
print("wrote", sys.argv[1])
