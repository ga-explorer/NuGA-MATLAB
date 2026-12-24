"""Reference data for tests/GrassmannBivectorSimilitudeTest.m.

GrassmannBivector, GrassmannSimilitude (dimensions 2..7) and PlaneExponential, from explicit
inputs that are saved with the results. Non-unique objects (plane bases, Schur bases, subspace
bases) are stored as invariants: sorted plane weights, sums of Pluecker coordinates, projectors.

Run with the NuGApy venv:
  ../.venv/bin/python -I tools/reference/gen_grassmann_bivector_similitude.py tests/data_grassmann_bivector_similitude.mat
"""
import itertools
import sys

import numpy as np
import scipy.io as sio

from nuga.bivectors import grassmann as BG
from nuga.bivectors.plane_exponential import PlaneExponential
from nuga.similitudes import grassmann as SG
from nuga.spaces.grassmann import GrassmannSpace

out = {}
rng = np.random.default_rng(20261209)


def skew(n, scale=1.0):
    a = rng.uniform(-1.0, 1.0, (n, n)) * scale
    return a - a.T


def pluecker(sub):
    """Weighted Pluecker coordinates over the lexicographic k-subsets of rows."""
    q = sub.basis_matrix
    n, k = q.shape
    if k == 0:
        return np.array([sub.weight])
    return np.array([np.linalg.det(q[list(rows), :]) * sub.weight for rows in itertools.combinations(range(n), k)])


def projector(sub):
    q = sub.basis_matrix
    return q @ q.T


def put(prefix, **kw):
    for k, v in kw.items():
        if isinstance(v, bool):
            v = float(v)
        out[f"{prefix}_{k}"] = v


def sorted_weights(planes):
    return np.sort(np.array([w for _, _, w in planes], dtype=float))


def subspace_sum(subs):
    """Sum of the Pluecker vectors of a list of subspaces of one grade."""
    return np.sum(np.column_stack([pluecker(s) for s in subs]), axis=1) if subs else np.zeros(0)


# ------------------------------------------------------------------ module helpers
noisy = skew(5) + 1e-13 * rng.standard_normal((5, 5))
out["h_noisy"] = noisy
out["h_exactskew"] = BG.to_exact_skew(noisy)
xm = rng.standard_normal((4, 4))
out["h_x"] = xm
out["h_anti2"] = BG.antisymmetric_part_times_two(xm)
for tag, m in (("p4", skew(4)), ("p6", skew(6)), ("p5", skew(5))):
    s, la = BG.pfaffian(m, 0.0)
    out[f"h_{tag}"], out[f"h_{tag}_sign"], out[f"h_{tag}_log"] = m, float(s), la
# rank-deficient even skew matrix: exact-zero test vs. relative threshold
a, b = rng.standard_normal(6), rng.standard_normal(6)
c2, d2 = rng.standard_normal(6), rng.standard_normal(6)
rd = np.outer(a, b) - np.outer(b, a) + np.outer(c2, d2) - np.outer(d2, c2)
out["h_rd"] = rd
for tag, thr in (("rd0", 0.0), ("rdt", 1e-12 * np.max(np.abs(rd)))):
    s, la = BG.pfaffian(rd, thr)
    out[f"h_{tag}_sign"], out[f"h_{tag}_log"], out[f"h_{tag}_thr"] = float(s), la, thr
# isSimpleBlade probes: first values of default_rng(0x5EED)
out["h_probes"] = np.where(np.random.default_rng(0x5EED).random(400) < 0.5, -1.0, 1.0)

# ------------------------------------------------------------------ per dimension
for n in range(2, 8):
    sp = GrassmannSpace.grassmann(n)
    p = f"n{n}"
    c1, c2 = skew(n), skew(n)
    u, v = rng.standard_normal(n), rng.standard_normal(n)
    cs = np.outer(u, v) - np.outer(v, u)
    x = rng.standard_normal(n)
    vecm = rng.standard_normal((n, 3))
    put(p, c1=c1, c2=c2, cs=cs, x=x, vecm=vecm)
    b1, b2, bs = sp.bivector(c1), sp.bivector(c2), sp.bivector(cs)

    # arithmetic
    put(p, b1c=b1.coefficients_matrix, plus=(b1 + b2).coefficients_matrix, minus=(b1 - b2).coefficients_matrix,
        mul=(b1 * 2.5).coefficients_matrix, rmul=(-0.75 * b1).coefficients_matrix, div=(b1 / 3.0).coefficients_matrix,
        neg=(-b1).coefficients_matrix, normalize=b1.normalize().coefficients_matrix,
        scale=b1.scale(1.25).coefficients_matrix, iso=b1.get_isometry_generator_matrix())
    # norms
    put(p, ns=b1.norm_squared(), mag=b1.magnitude(), qbn=b1.quad_blade_norm_squared(), qbns=bs.quad_blade_norm_squared(),
        ip=b1.inner_product(b2), gd=b1.grassmann_distance_to(b2), md=b1.metric_distance_to(b2),
        kf=b1.killing_form(b2))
    # planes
    planes = b1.canonical_plane_list
    put(p, pw=sorted_weights(planes), pcount=float(len(planes)), spcount=float(len(b1._support_planes)),
        pws=sorted_weights(bs.canonical_plane_list))
    # determinant / pfaffian
    ds, dl = b1.determinant()
    fs, fl = b1.pfaffian()
    put(p, dets=float(ds), detl=dl, pfs=float(fs), pfl=fl, pfv=b1.pfaffian_value(), pfvs=bs.pfaffian_value())
    # simplicity
    near = sp.bivector(cs + 1e-7 * c1)
    put(p, simple1=b1.is_simple_blade(), simples=bs.is_simple_blade(), simplenear=near.is_simple_blade(),
        det1=b1.is_simple_blade_deterministic(), dets_=bs.is_simple_blade_deterministic(),
        detnear=near.is_simple_blade_deterministic(), detnear_tol=near.is_simple_blade_deterministic(1e-6))
    # decompositions
    can = b1.get_canonical_subspaces()
    put(p, canw=np.array([s.weight for s in can]), canpl=np.column_stack([pluecker(s) for s in can]),
        commsum=subspace_sum(b1.get_commuting_subspaces()), commcount=float(len(b1.get_commuting_subspaces())),
        dictv=np.array(list(b1.get_ga_basis_scalar_dictionary(2.0).values())))
    # exponentials
    t_small, t_big = 0.3, 4.0
    put(p, expm=b1.exp_as_matrix(), expsim=b1.exp().get_isometry_matrix(), cay=b1.get_cayley_transform_rotor(),
        aes=b1.apply_exponential(t_small, x), aeb=b1.apply_exponential(t_big, x), aet=b1.apply_exponential_via_taylor(x),
        aecf=b1.apply_exponential_closed_form(t_big, x), kry=b1.apply_exponential_via_krylov(x, 0.7, n),
        kry2=b1.apply_exponential_via_krylov(x, 0.7, 2))
    half = sp.bivector(0.5 * c1)
    put(p, logexp=sp.bivector_from_rotor_matrix(half.exp_as_matrix()).coefficients_matrix)
    # Lie algebra
    put(p, comm=b1.commutator(b2).coefficients_matrix, bch=(b1 * 0.2).bch_combinator(b2 * 0.3).coefficients_matrix,
        slerp=half.slerp(sp.bivector(0.5 * c2), 0.3).coefficients_matrix)
    # maps
    mm = rng.standard_normal((n, n))
    nrm = rng.standard_normal(n)
    sub_b = rng.standard_normal((n, max(1, n // 2)))
    put(p, mm=mm, nrm=nrm, subb=sub_b, mapusing=b1.map_using(mm).coefficients_matrix,
        refhyp=b1.reflect_in_hyperplane(nrm).coefficients_matrix,
        refsub=b1.reflect_in_subspace(sp.subspace(sub_b)).coefficients_matrix)
    # vector applications
    put(p, am=b1.apply_matrix(x), lc=b1.left_contraction_with_vector(x), rc=b1.right_contraction_with_vector(x),
        proj=b1.project_vector(x), rej=b1.rejection_of_vector(x), solve=b1.solve_support(b1.apply_matrix(x)),
        projs=bs.project_vector(x))
    put(p, repr=repr(b1))

    # ------------------------------------------------------------ similitudes
    n3, n4 = rng.standard_normal((n, 3)), rng.standard_normal((n, 4))
    n3[:, 1] *= 2.0 ** 40  # exercises the power-of-two normal scaling
    put(p, N3=n3, N4=n4)
    g3, g4 = sp.similitude(n3, 1.7), sp.similitude(n4, 1.3)
    put(p, g3sim=g3.get_similarity_matrix(), g3iso=g3.get_isometry_matrix(), g4sim=g4.get_similarity_matrix(),
        g3unit=g3._unit, g3nsq=g3._norms_sq, compose=(g3 * g4).get_similarity_matrix(),
        inverse=g3.get_inverse().get_similarity_matrix(), divide=(g4 / g3).get_similarity_matrix(),
        mapv=g3.map_vector(x), mapcols=g3.map_column_vectors(vecm), mapbiv=g3.map_bivector(b1).coefficients_matrix,
        mapsim=g3.map_similitude(g4).get_similarity_matrix(), normrefl=g3.normalize_reflections().reflection_vectors_matrix,
        refhypn=g3.reflect_in_hyperplane(nrm).reflection_vectors_matrix,
        refsubn=g3.reflect_in_subspace(sp.subspace(sub_b)).reflection_vectors_matrix,
        withs=g3.with_scaling_factor(0.5).get_similarity_matrix())
    msub = sp.subspace(sub_b, 1.5)
    put(p, mapsub=pluecker(g3.map_subspace(msub)), mapsubw=g3.map_subspace(msub).weight,
        mapsub4=pluecker(g4.map_subspace(msub)))
    hyp = g3.get_reflection_hyperplanes()
    put(p, hyppl=np.column_stack([pluecker(h) for h in hyp]))
    put(p, g3rot=g3.is_rotation(), g4rot=g4.is_rotation(), g4srot=g4.is_scaled_rotation(), g4log=g4.has_bivector_logarithm(),
        g3proper=g3.is_proper_rotation, g4proper=g4.is_proper_rotation, g3angle=g3.get_primary_rotation_angle(),
        g4angle=g4.get_primary_rotation_angle(), g4logm=g4.get_logarithm_matrix(),
        g4logb=g4.get_logarithm_bivector().coefficients_matrix)
    g1 = sp.similitude(n4, 1.0)
    put(p, g1rot=g1.is_rotation(), g3repr=repr(g3))
    # eigen-structure of the isometry of g4
    vecs = g4.get_invariant_vector_subspaces()
    planes4 = g4.get_invariant_bivector_subspaces()
    ev = g4.get_eigenvectors()
    put(p, invvcount=float(len(vecs)), invvproj=sum((projector(s) for s in vecs), np.zeros((n, n))),
        invpcount=float(len(planes4)),
        invpproj=np.stack([projector(s) for s in planes4], axis=2) if planes4 else np.zeros((n, n, 0)),
        eigvals=np.array([lam for lam, _ in ev], dtype=complex),
        stdeig=np.array(list(g4.get_standard_eigenspaces().keys()), dtype=complex),
        stdeigdim=np.array([s.subspace_dimensions for s in g4.get_standard_eigenspaces().values()], dtype=float))
    put(p, invsub=g4.is_invariant_subspace(planes4[0]) if planes4 else True,
        invsubr=g4.is_invariant_subspace(msub))

# ------------------------------------------------------------------ PlaneExponential
cases = [
    (1.0, 0.2, 2.0, 1.0, 1.0, 0.7),       # elliptic, positive definite -> reflection pair
    (-1.0, 0.3, -2.0, 1.0, 1.0, 1.3),     # elliptic, negative definite (pivot second)
    (1.0, 0.5, -2.0, 1.0, 1.0, 0.9),      # hyperbolic
    (-3.0, 0.1, 1.0, 1.0, 1.0, -2.1),     # hyperbolic, mean < 0
    (0.0, 1.0, 0.0, 1.0, 1.0, 0.8),       # hyperbolic null basis, |lambda_p| = 1
    (1e-3, 0.0, 1e-3, 1.0, 1.0, 0.8),     # nearly null elliptic -> closed form
    (1e-3, 2e-3, 1e-3, 1.0, 1.0, 0.8),    # nearly null hyperbolic -> closed form
    (0.0, 0.0, 0.0, 1.0, 1.0, 0.5),       # null plane -> closed form, phi = 0
    (1.0, 0.0, 1.0, 1.0, 1.0, 0.0),       # zero weight -> identity
    (1.0, 0.0, 1.0, 0.0, 1.0, 0.4),       # non-positive Euclidean scale -> identity
    (2.0, -0.7, 0.5, 2.0, 3.0, 5.0),      # scales
]
pe = np.zeros((len(cases), 7))
reprs = []
for i, cse in enumerate(cases):
    r = PlaneExponential.analyze(*cse)
    pe[i] = [r.kind.value, r.n1u, r.n1v, r.n2u, r.n2v, r.f1, r.f2]
    reprs.append(repr(r))
out["pe_in"] = np.array(cases)
out["pe_out"] = pe
out["pe_repr"] = np.array(reprs, dtype=object)
errs = [(1.0, 0.0, 1.0, 1.0, 1.0, float("nan")), (-1.0, 3.0, 1.0, 1.0, 1.0, 1e300), (1e-3, 2e-3, 1e-3, 1.0, 1.0, 1e300)]
for cse in errs:
    try:
        PlaneExponential.analyze(*cse)
        raise SystemExit("expected ValueError")
    except ValueError:
        pass
out["pe_err"] = np.array(errs)

sio.savemat(sys.argv[1], out, oned_as="column")
print("wrote", sys.argv[1], len(out), "arrays")
