"""Reference data for the MATLAB GrassmannSpace tests (tests/GrassmannSpaceTest.m).

Run with the NuGApy venv:
    ../.venv/bin/python -I tools/reference/gen_grassmann_space.py tests/data_grassmann_space.mat

Every input is saved next to its results, so MATLAB feeds the same numbers. Results that are
not unique (bases of eigenspaces, fitted subspaces, normals of a reflection factorization of a
subspace) are saved as invariants: projectors, weighted Plucker coordinates, mapped frames.
Indices in the saved data are 1-based where they name a basis vector.
"""
import itertools
import sys

import numpy as np
import scipy.io as sio
from scipy.linalg import expm

from nuga.spaces import grassmann as G
from nuga.spaces.grassmann import GrassmannSpace

out = {}
rng = np.random.default_rng(20261209)


def orth(a):
    return np.linalg.qr(a)[0]


def projector(basis):
    return basis @ basis.T


def plucker(sub):
    """Weighted Plucker coordinates w * det(B[rows, :]) over sorted row sets (invariant of the blade)."""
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


# ------------------------------------------------------------------ metric queries
n = 4
sp = GrassmannSpace.grassmann(n)
u = rng.standard_normal(n)
v = rng.standard_normal(n)
tiny = 1e-14 * rng.standard_normal(n)
out.update(u=u, v=v, tiny=tiny,
           mq_inner=sp.inner_product(u, v), mq_normsq=sp.norm_squared(u), mq_dist2=sp.distance_squared(u, v),
           mq_dist=sp.distance(u, v), mq_norm=sp.norm(u), mq_null_u=sp.is_null_vector(u),
           mq_null_tiny=sp.is_null_vector(tiny), mq_mct=sp.metric_check_tolerance,
           mq_ipw=np.array([GrassmannSpace.grassmann(k).inverse_pseudoscalar_weight() for k in range(1, 9)]),
           mq_mct300=GrassmannSpace.grassmann(300).metric_check_tolerance,
           mq_mct_t=GrassmannSpace.grassmann(3, 1e-11).tolerances.zero,
           mq_repr=repr(sp), mq_bcv=sp.basis_column_vectors(0, 2))

# --------------------------------------------------------------------- Gram tests
Q4 = orth(rng.standard_normal((n, n)))
Q3 = Q4[:, :3].copy()
B = rng.standard_normal((n, 3))
Bdef = B.copy()
Bdef[:, 2] = B[:, 0] + 2.0 * B[:, 1]
Qs = Q3.copy()
Qs[:, 1] *= 1.0 + 1e-6
Qz = Q3.copy()
Qz[:, 2] = 0.0
Qt = Q3.copy()
Qt[:, 0] *= 1.0 + 1e-12
gram_inputs = dict(gQ3=Q3, gB=B, gQs=Qs, gQz=Qz, gQt=Qt, gQ4=Q4)
out.update(gram_inputs, gBdef=Bdef)
out["g_gram_B"] = sp.get_metric_gram_matrix(B)
out["g_recip_B"] = sp.get_reciprocal_frame(B)
out["g_recip_Bdef"] = sp.get_reciprocal_frame(Bdef)
names = list(gram_inputs)
out["g_names"] = np.array(names, dtype=object)
out["g_check"] = np.array([[sp.check_column_grassmann_gram(gram_inputs[k], p) for p in (False, True)] for k in names], dtype=float)
out["g_orth"] = np.array([[sp.is_orthonormal(gram_inputs[k]), sp.is_pseudo_orthonormal(gram_inputs[k])] for k in names], dtype=float)
out["g_orth_wrongrows"] = float(sp.is_orthonormal(np.eye(3)))

R4 = Q4 if np.linalg.det(Q4) > 0 else Q4[:, [1, 0, 2, 3]]
F4 = Q4 if np.linalg.det(Q4) < 0 else Q4[:, [1, 0, 2, 3]]
A4 = rng.standard_normal((n, n))
P12 = R4 + 1e-12 * rng.standard_normal((n, n))
P8 = R4 + 1e-8 * rng.standard_normal((n, n))
iso_inputs = dict(iR4=R4, iF4=F4, iA4=A4, iP12=P12, iP8=P8, iS4=2.5 * R4, iZ4=np.zeros((n, n)))
out.update(iso_inputs)
inames = list(iso_inputs)
out["i_names"] = np.array(inames, dtype=object)
rows = []
for k in inames:
    m = iso_inputs[k]
    is_sim, sig = sp.is_similarity(m)
    res, sig2 = sp.get_similarity_map_ratio(m)
    rows.append([sp.is_isometry(m), sp.is_anti_isometry(m), sp.gram_matches_grassmann(m, 1.0),
                 sp.gram_matches_grassmann(m, -1.0), is_sim, sig, res, sig2,
                 sp.estimate_similarity_scale_squared(m), sp.estimate_similarity_scale(m),
                 sp.is_bivector_exp(m), sp.is_isometry_in_exp_image(m)])
out["i_table"] = np.array(rows, dtype=float)
out["i_shape"] = float(sp.is_isometry(np.eye(3)))

K4 = rng.standard_normal((n, n))
K4 = K4 - K4.T
Kp = K4.copy()
Kp[0, 1] += 1e-14
Kbad = K4.copy()
Kbad[0, 1] += 1e-6
out.update(K4=K4, Kp=Kp, Kbad=Kbad,
           sk=np.array([sp.is_skew_symmetric(K4), sp.is_skew_symmetric(Kp), sp.is_skew_symmetric(Kbad),
                        sp.is_skew_symmetric(np.zeros((3, 3)))], dtype=float))

# ------------------------------------------------------------------ optimal frames
Fa = orth(rng.standard_normal((n, 2)))
Fb = orth(rng.standard_normal((n, 2)))
aligned, S = sp.align_bases(Fa, Fb)
out.update(Fa=Fa, Fb=Fb, al_aligned=aligned, al_S_Fa=S @ Fa,
           fr_rot_Fa=sp.get_optimal_frame_rotation_matrix(Fa, Fb) @ Fa,
           fr_iso_Fa=sp.get_optimal_frame_isometry_matrix(Fa, Fb) @ Fa)
Ga = orth(rng.standard_normal((n, n)))
Gb = orth(rng.standard_normal((n, n)))
out.update(Ga=Ga, Gb=Gb, fr_rot_full=sp.get_optimal_frame_rotation_matrix(Ga, Gb),
           fr_iso_full=sp.get_optimal_frame_isometry_matrix(Ga, Gb),
           fr_agree=sp.get_optimal_frame_rotation_matrix(Fa, Fa + 1e-12))

# ------------------------------------------------------------- bivector conversions
Krot = np.zeros((n, n))
Krot[0, 1], Krot[2, 3] = 0.7, 1.9
Mrot = orth(rng.standard_normal((n, n)))
Krot = Mrot @ (Krot - Krot.T) @ Mrot.T
Rrot = expm(Krot)
out.update(Krot=Krot, Rrot=Rrot, bv_log=sp.bivector_matrix_from_rotor_matrix(Rrot),
           bv_expgen=G.exp_of_projected_generator(G.project_generator(Krot), 1e-12),
           bv_projgen=G.project_generator(A4),
           bv_normals=G.factorize_isometry_to_normals(Rrot),
           bv_normals_A=G.factorize_isometry_to_normals(Q4),
           bv_normals_eta=G.factorize_isometry_to_normals(np.diag([1.0, -1.0, 1.0, 1.0]), np.array([1.0, -1.0, 1.0, 1.0])))
out["bv_normals_I"] = float(G.factorize_isometry_to_normals(np.eye(n)) is None)
refl = G.factorize_isometry_into_reflections(Q4)
out["bv_refl_list"] = np.column_stack(refl)

# similitudes (compare the maps they represent)
out["sim_fbm"] = sp.similitude_from_bivector_matrix(Krot).get_isometry_matrix()
out["sim_fim"] = sp.similitude_from_isometry_matrix(F4, 2.0).get_similarity_matrix()
sm = sp.similitude_from_similarity_matrix(2.5 * R4)
out["sim_fsm"], out["sim_fsm_scale"] = sm.get_similarity_matrix(), sm.scaling_factor
plane = sp.subspace(Fa, 1.3, assume_orthonormal=True)
plane2 = sp.subspace(Fb, -0.4, assume_orthonormal=True)
out["sim_fb_blade"] = sp.similitude_from_bivector(plane, 1.5).get_similarity_matrix()
out["sim_fb_blade_normals"] = sp.similitude_from_bivector(plane, 1.5).reflection_vectors_matrix
out["sim_fb_biv"] = sp.similitude_from_bivector(sp.bivector(Krot)).get_isometry_matrix()
out["sim_rot"] = sp.rotation(plane, 0.8).get_isometry_matrix()
out["sim_crot"] = sp.composite_rotation([(plane, 0.8), (plane2, -1.1)]).get_isometry_matrix()
line = sp.vector(u)
out["sim_refl_line"] = sp.reflection(line).get_isometry_matrix()
out["sim_refl_plane"] = sp.reflection(plane).get_isometry_matrix()
out["sim_crefl"] = sp.composite_reflection(line, plane).get_isometry_matrix()
out["sim_id"] = sp.identity_similitude(3.0).get_similarity_matrix()
out["bv_from_rotor"] = sp.bivector_from_rotor_matrix(Rrot).coefficients_matrix
out["bv_from_outer"] = sp.bivector_from_outer_product(u, v).coefficients_matrix
out["bv_from_sub"] = sp.bivector_from_subspace(plane).coefficients_matrix
out["bv_from_subsum"] = sp.bivector_from_subspace_sum([plane, plane2]).coefficients_matrix
out["bv_from_rotsim"] = sp.bivector_from_rotor_similitude(sp.similitude_from_bivector_matrix(Krot)).coefficients_matrix

# ------------------------------------------------------------------- blade factories
out["bf_vector_basis"], out["bf_vector_w"] = sp.vector(u).basis_matrix, sp.vector(u).weight
vw = sp.vector(u, 2.0)
out["bf_vectorw_basis"], out["bf_vectorw_w"] = vw.basis_matrix, vw.weight
vp = sp.vector(1.0, 2.0)
out["bf_vecpad_basis"], out["bf_vecpad_w"] = vp.basis_matrix, vp.weight
hp = sp.hyperplane_from_normal(u, 0.7)
out["bf_hyper_basis"], out["bf_hyper_w"] = hp.basis_matrix, hp.weight
hpn = sp.hyperplane_from_normal(-np.abs(u), 0.7)
out["bf_hyperneg_basis"], out["bf_hyperneg_w"] = hpn.basis_matrix, hpn.weight
terms2 = {(0, 1): 0.3, (0, 2): -1.2, (1, 2): 0.0, (0, 3): 0.5, (1, 3): 0.0, (2, 3): 0.0}
bt = sp.subspace_from_blade_terms(terms2)
out["bt2_keys"] = np.array([[i + 1 for i in k] for k in terms2], dtype=float)
out["bt2_vals"] = np.array(list(terms2.values()))
out["bt2_plucker"] = plucker(bt)
bt1 = sp.subspace_from_blade_terms({(1,): 2.0, (3,): -1.0})
out["bt1_plucker"] = plucker(bt1)
out["bt0_w"] = sp.subspace_from_blade_terms({(): 2.5}).weight
out["bt4_w"] = sp.subspace_from_blade_terms({(0, 1, 2, 3): -1.5}).weight
Bs = np.outer(Fa[:, 0], Fa[:, 1]) - np.outer(Fa[:, 1], Fa[:, 0])
Bs = 1.7 * Bs
bsm = sp.bivector_subspace_from_matrix(Bs)
out["Bs"] = Bs
out["bsm_basis"], out["bsm_w"] = bsm.basis_matrix, bsm.weight
sp3 = GrassmannSpace.grassmann(3)
b3 = sp3.bivector_subspace_3d(0.5, -1.0, 2.0)
out["b3_plucker"] = plucker(b3)
out["b3_basis"], out["b3_w"] = b3.basis_matrix, b3.weight
bvs = sp.bivector_subspace(u, v, 2.0)
out["bvs_plucker"] = plucker(bvs)
out["bss_count"] = np.array([len(list(sp.basis_subspaces(g))) for g in range(n + 1)] + [len(list(sp.basis_subspaces()))], dtype=float)
out["bss2"] = np.stack([s.basis_matrix for s in sp.basis_subspaces(2)], axis=2)
out["text_u"] = sp.to_ga_text(np.array([1.0, 0.0, -2.0, 0.5]))

# -------------------------------------------------------------------- point fitting
pts = rng.standard_normal((n, 5))
out["pts"] = pts
out["pf_sfp_P"] = projector(sp.subspace_from_points([pts[:, j] for j in range(5)], 2).basis_matrix)
sub, center = sp.get_affine_flat_attitude_center([pts[:, j] for j in range(3)])
out["pf_att_P"], out["pf_att_c"] = projector(sub.basis_matrix), center
normal, dist = sp.get_affine_flat_normal_distance([pts[:, j] for j in range(4)])
out["pf_nd_P"], out["pf_nd_absdist"] = projector(normal.basis_matrix), abs(dist)
out["pf_nd_signed"] = dist * normal.basis_vector(0)
ssub, scenter, srad = sp.get_subspace_sphere([pts[:, j] for j in range(4)])
out["pf_sph_P"], out["pf_sph_c"], out["pf_sph_r"] = projector(ssub.basis_matrix), scenter, srad
ssub1, scenter1, srad1 = sp.get_subspace_sphere([pts[:, 0]])
out["pf_sph1_c"], out["pf_sph1_r"], out["pf_sph1_k"] = scenter1, srad1, float(ssub1.subspace_dimensions)

# ----------------------------------------------------------------------- eigenspaces
eig_inputs = {}
Ssym = rng.standard_normal((n, n))
eig_inputs["sym"] = Ssym + Ssym.T
Kr = np.zeros((n, n))
Kr[0, 1], Kr[2, 3] = 0.6, 1.4
eig_inputs["rot"] = Mrot @ expm(Kr - Kr.T) @ Mrot.T
J = np.array([[2.0, 1.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.5], [0.0, 0.0, 0.0, -1.0]])
Mj = rng.standard_normal((n, n))
eig_inputs["jordan"] = Mj @ J @ np.linalg.inv(Mj)
D = np.diag([1.0, 1.0, 2.0, -0.5])
eig_inputs["repeated"] = Mj @ D @ np.linalg.inv(Mj)
eig_inputs["general"] = rng.standard_normal((5, 5))
eig_inputs["general6"] = rng.standard_normal((6, 6))
eig_inputs["zero"] = np.zeros((3, 3))
eig_inputs["scalar"] = 3.0 * np.eye(3)
eig_inputs["jordan3"] = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
eig_inputs["shear_rot"] = np.array([[0.0, -1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 1.0, 0.0]])
enames = list(eig_inputs)
out["e_names"] = np.array(enames, dtype=object)
for tag, m in eig_inputs.items():
    k = m.shape[0]
    spk = GrassmannSpace.grassmann(k)
    out[f"e_{tag}"] = m
    vals, ps, dims = eig_dict(spk.get_generalized_eigenspaces(m), k)
    out[f"e_{tag}_gen_vals"], out[f"e_{tag}_gen_P"], out[f"e_{tag}_gen_dims"] = vals, ps, dims
    vals, ps, dims = eig_dict(spk.get_standard_eigenspaces(m), k)
    out[f"e_{tag}_std_vals"], out[f"e_{tag}_std_P"], out[f"e_{tag}_std_dims"] = vals, ps, dims
    # the spectral helpers, clusters sorted by (re, im)
    spec = G.analyze_spectrum(m, spk.tolerances)
    out[f"s_{tag}_anorm"], out[f"s_{tag}_tscale"] = spec.a_norm, spec.t_scale
    out[f"s_{tag}_count"], out[f"s_{tag}_blockdiag"] = float(spec.cluster_count), float(spec.is_block_diagonal)
    out[f"s_{tag}_basetol"] = spec.base_tolerance
    ent = sorted((e.re, e.im, e.size, e.start >= 0) for e in spec.entries)
    out[f"s_{tag}_entries"] = np.array(ent, dtype=float).reshape(-1, 4)
    cls = [G.summarize_cluster(spec, c) for c in range(spec.cluster_count)]
    cls.sort(key=lambda c: (c.re, c.im))
    rows, gp = [], np.zeros((k, k, max(1, len(cls))))
    lead_p, lead_ev = np.zeros((k, k, max(1, len(cls)))), np.zeros((k, max(1, len(cls))), dtype=complex)
    sch_p = np.zeros((k, k, max(1, len(cls))))
    for i, c in enumerate(cls):
        rows.append([c.multiplicity, c.re, c.im, c.reorderable, G.cluster_spread(spec, c)])
        gb = G.generalized_eigenspace_basis(spec.a, c.re, c.im, c.multiplicity)
        gp[:, :, i] = projector(gb)
        if c.reorderable:
            lead = G.try_leading_invariant_subspace(spec, c)
            if lead is not None:
                lead_p[:, :, i] = projector(lead[0])
                ev = np.sort_complex(np.linalg.eigvals(lead[1]))
                lead_ev[: len(ev), i] = ev
        if spec.is_block_diagonal:
            sch_p[:, :, i] = projector(G.schur_columns(spec, c))
    out[f"s_{tag}_clusters"] = np.array(rows, dtype=float).reshape(-1, 5)
    out[f"s_{tag}_genP"], out[f"s_{tag}_leadP"], out[f"s_{tag}_leadEv"] = gp, lead_p, lead_ev
    out[f"s_{tag}_schurP"] = sch_p

# small helpers on explicit inputs
Pn = np.diag([3.0, 1e-12, 2.0, 1e-13]) @ Q4.T
out.update(Pn=Pn, sn_P=projector(G.small_null_space_basis(Pn, 1e-9)),
           sn_k=float(G.small_null_space_basis(Pn, 1e-9).shape[1]),
           ir_val=G.invariance_residual(A4, Q3), ir_val2=G.invariance_residual(eig_inputs["sym"], Q3))

sio.savemat(sys.argv[1], out, oned_as="column")
print("wrote", sys.argv[1], len(out), "arrays")
