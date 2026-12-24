"""Reference data for the MATLAB kernel tests (tests/KernelsTest.m).

Run with the NuGApy venv:  ../.venv/bin/python -I tools/reference/gen_kernels.py <out.mat>
"""
import sys
import numpy as np
import scipy.io as sio
from nuga.kernels import utils as U, accuracy as A, linalg as LA, reflections as R
from nuga.spaces.canonical import random_metric_orthogonal_matrix

out = {}
rng = np.random.default_rng(20261209)
for n in (1, 3, 4, 7, 8, 13, 37, 129, 300):
    a = rng.standard_normal(n) * 10.0 ** rng.uniform(-6, 6, n)
    b = rng.standard_normal(n)
    d = rng.choice([-1.0, 0.0, 1.0], n)
    out[f"a{n}"], out[f"b{n}"], out[f"d{n}"] = a, b, d
    out[f"dot{n}"] = U.dot(a, b)
    out[f"diagdot{n}"] = U.diagonal_dot(a, b, d)
    out[f"dot2_{n}"] = U.dot2(a, b)
    out[f"diagdot2_{n}"] = U.diagonal_dot2(a, b, d)
    out[f"dist2_{n}"] = U.diagonal_distance_squared2(a, b, d)
    out[f"neum{n}"] = U.neumaier_sum(a)
    out[f"npsum{n}"] = float(np.sum(a))
    out[f"cdot{n}"] = A.compensated_dot(a, b)

B = rng.standard_normal((23, 6)); MB = rng.standard_normal((23, 6)); X = rng.standard_normal((23, 4))
Q = rng.standard_normal((9, 9)); dq = rng.choice([-1.0, 1.0, 0.0], 9)
Msym = rng.standard_normal((9, 9)); Msym = Msym + Msym.T; xv = rng.standard_normal(9); Xm = rng.standard_normal((9, 3))
out.update(B=B, MB=MB, X=X, Q=Q, dq=dq, Msym=Msym, xv=xv, Xm=Xm,
           cross=U.cross_product(B, X), gram=U.symmetric_gram(B, MB),
           congl=U.symmetric_congruence_lane(Q, dq), smulv=U.symmetric_multiply(Msym, xv),
           smulm=U.symmetric_multiply(Msym, Xm))

# compensated versor kernels
n, k = 6, 4
normals = rng.standard_normal((n, k)); co = normals * np.array([1, -1, 1, 1, -1, 1.0])[:, None]
nsq = np.einsum("ij,ij->j", normals, co)
xvec = rng.standard_normal(n); Mc = rng.standard_normal((n, 3)); Bk = rng.standard_normal((n, n)); Bk = Bk - Bk.T
out.update(vn=normals, vco=co, vnsq=nsq, vx=xvec, vM=Mc, vB=Bk,
           versor=A.apply_versor_in_place(xvec, normals, co, nsq, 1.7),
           mapcols=A.map_columns(Mc, normals, co, nsq, 0.9),
           mapbiv=A.map_bivector(Bk, normals, co, nsq, 1.3))

# reflections: canonical isometries
for tag, eta in (("e", np.ones(5)), ("m", np.array([1, 1, 1, -1.0])), ("g", np.array([1, -1, 1, -1, 1, 1.0]))):
    iso = random_metric_orthogonal_matrix(rng, eta, 1e-12)
    out[f"iso_{tag}"], out[f"eta_{tag}"] = iso, eta
    refl = R.factorize_isometry_into_reflections(iso.copy(), eta, len(eta))
    out[f"refl_{tag}"] = np.column_stack(refl) if refl else np.zeros((len(eta), 0))

# linalg
K = rng.standard_normal((7, 7)); K = K - K.T
Rot = LA.exp_of_skew_symmetric(K)
out.update(K=K, expK=Rot, logR=LA.log_of_orthogonal(Rot))
G = rng.standard_normal((6, 4)); G = G @ G.T
out.update(G=G, spinv=LA.symmetric_pseudo_inverse(G, 1e-10))
Fa = np.linalg.qr(rng.standard_normal((8, 3)))[0]; Fb = np.linalg.qr(rng.standard_normal((8, 3)))[0]
out.update(Fa=Fa, Fb=Fb, pang=np.array(LA.euclidean_principal_angles(Fa, Fb)),
           psine=LA.largest_principal_sine(Fa, Fb), subrot=LA.optimal_euclidean_subspace_rotation(Fa, Fb),
           frot=LA.optimal_euclidean_frame_rotation(Fa, Fb), fiso=LA.optimal_euclidean_frame_isometry(Fa, Fb))
Sg = rng.standard_normal((5, 7)); Sg[4] = Sg[0] + Sg[1]
out.update(Sg=Sg, nulls=LA.null_space_basis(Sg, 1e-10), pinvS=np.linalg.pinv(Sg))
sio.savemat(sys.argv[1], out, oned_as="column")
print("wrote", sys.argv[1], len(out), "arrays")
