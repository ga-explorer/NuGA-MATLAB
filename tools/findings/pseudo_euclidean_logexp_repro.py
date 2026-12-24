"""Reproduce in NuGApy the (5,5) Log-Exp Roundtrip failure found by the MATLAB 1000-trial run.

Usage: python -I pseudo_euclidean_logexp_repro.py pseudo_euclidean_logexp_5_5_trial987.mat
The .mat holds the Witt coefficient matrix C of the drawn bivector (trial 987, seed 42, MATLAB stream)
and the errors MATLAB measured; the script recomputes the three representations with NuGApy.
"""
import sys, numpy as np, scipy.io, warnings
warnings.filterwarnings("ignore")
from nuga.validations.pseudo_euclidean import PseudoEuclideanAccuracyEvaluator
d = scipy.io.loadmat(sys.argv[1], squeeze_me=True, struct_as_record=False)
bad = np.atleast_1d(d['bad'])
e = PseudoEuclideanAccuracyEvaluator(5, 5, 1, 42)
for b in bad:
    c = np.asarray(b.C, dtype=float)
    wb = e.witt_space.bivector_from_coefficients_matrix(c.copy())
    mb = e.converter.witt_to_metric_bivector(wb)
    qb = e.converter.witt_to_quadratic_bivector(wb)
    sims = e._similitudes_from_witt(wb.exp(), mb.exp(), qb.exp())
    errs = []
    for rep in e.reps:
        if rep.name not in sims:
            continue
        sim = sims[rep.name]
        try:
            biv = rep.space.bivector_from_isometry_generator_matrix(sim.get_logarithm_matrix())
            errs.append(np.linalg.norm(biv.exp_as_matrix() - sim.get_isometry_matrix()))
        except Exception as exc:
            errs.append(f"{type(exc).__name__}: {exc}")
    r = wb.exp().get_isometry_matrix()
    ev = np.linalg.eigvals(r)
    print(f"trial {b.Trial}: ||C||_F={np.linalg.norm(c):.4g}; MATLAB {np.round(b.Errors, 6)}; Python {errs}; "
          f"min |eig(R)+1| = {np.min(np.abs(ev + 1)):.3g}, max |eig| = {np.max(np.abs(ev)):.3g}")
