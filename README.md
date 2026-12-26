# NuGA-MATLAB (`+nuga`)

**Numerical geometric algebra for MATLAB, over real quadratic spaces of any signature.**

NuGA-MATLAB is the MATLAB port of [NuGApy](https://github.com/ga-explorer/NuGApy), Ahmad Hosny Eid's Python
library for numerical geometric algebra, which is itself a port of the C# NuGA
`QuadraticSpaces` library
([GeometricAlgebraFulcrumLib](https://github.com/ga-explorer/GeometricAlgebraFulcrumLib)).
It works over real quadratic spaces with a symmetric, possibly singular metric
matrix `M`: Euclidean and anti-Euclidean, but also Lorentzian, Galilean and
fully degenerate metrics. On top of the quadratic spaces it builds projective
geometric algebra (PGA), conformal geometric algebra (CGA) in two coordinate
layouts, and affine subspaces. Next to these classes, which store blades and
versors as small matrices, it has full multivectors, quaternions and dual
quaternions, and two packages for signals: operators that commute with a
symmetry, and vector-valued convolution. Three newer packages add geometric
calculus, fits of geometric objects and motions, and Kalman filters.

This is version 0.11.0. It follows NuGApy 0.11.0; [CHANGELOG.md](CHANGELOG.md)
lists what changed.

The port keeps the classes, algorithms, tolerances and operation order of
NuGApy, and it is tested against NuGApy on the same inputs.

## What the library provides

- **Arbitrary signature, degeneracy included.** Euclidean `R^n`, Minkowski
  `R^{3,1}`, the degenerate Galilean metric of PGA, or any symmetric metric
  matrix. Null directions, semi-Euclidean and Galilean signatures are handled
  as regular cases.
- **Blades, bivectors and similitudes.** Weighted subspaces with their
  geometric algebra (outer product, contractions, duals, join and meet,
  projections, principal angles, Grassmannian interpolation and Karcher
  means); bivectors with their Lie algebra and six exponential methods;
  similitudes (scaled products of reflections) with logarithms and
  eigen-structure.
- **Numerics first.** Every algorithm carries its tolerance. The kernels use a
  fixed summation order, so results are bitwise reproducible, and the
  accuracy-critical ones are compensated (error-free transforms, Dot2).
- **Two layouts for CGA.** The canonical layout `(e_1..e_n, e_+, e_-)` and the
  Witt layout `(e_o, -e_inf, e_1..e_n)`, with exact converters between them.
- **Full multivectors.** `nuga.algebra` has sparse multivectors of any grade in
  any metric, with rotors, versors, outermorphisms, and conversions to and from
  the subspaces, bivectors and similitudes.
- **Many objects in one.** A `Multivector`, `Quaternion` or `DualQuaternion`
  object holds N items as columns, and every operation works on all of them
  without a loop.
- **Symmetry and signals.** `nuga.symmetry` projects operators on the class that
  commutes with a group and measures the distance from it; `nuga.signals`
  convolves and transforms vector-valued signals.
- **Geometric calculus.** `nuga.calculus` gives derivatives of functions of
  multivectors, vectors, bivectors, blades and similitudes, geodesics of
  subspaces, and curved surfaces. `nuga.geometry.PGaCalculus` and `CGaCalculus`
  do this for points, planes, circles, spheres and motions.
- **Fits.** `nuga.estimation` fits flats, circles, spheres, motors, similarities
  and conformal maps to data, and has a least-squares solver for versors.
- **Kalman filters.** `nuga.filtering` has square-root filters for vectors,
  versors, subspaces, poses with inertial sensors, circles and spheres, with
  smoothers, steady states and consistency tests; and filters for polyphase
  signals, rotating frames and any system with a symmetry. Robust losses give wrong
  measurements a small weight, and `NoiseEstimate` finds noise that is not known.
- **Validated.** The validation suites of NuGApy (themselves ports of the C#
  accuracy evaluators) are ported in `nuga.validations`.

## The space families

Five families cover every real quadratic space; each has a space, a subspace
(blade), a bivector and a similitude class.

| Family | Metric | Space class |
|---|---|---|
| Grassmann | identity; the engine behind the others | `nuga.GrassmannSpace` |
| Euclidean | identity | `nuga.EuclideanQuadraticSpace` |
| Canonical | diagonal `eta` in {-1, 0, +1}^n (degenerate allowed) | `nuga.CanonicalQuadraticSpace` |
| Sylvester | general symmetric `M = Q*diag(s.*eta)*Q'` | `nuga.SylvesterQuadraticSpace` |
| Witt | signature (p, q) as null pairs plus a definite tail | `nuga.WittQuadraticSpace` |

The companion classes follow the same naming: `nuga.WittSubspace`,
`nuga.WittBivector`, `nuga.WittSimilitude`, and so on.

## Requirements

- MATLAB R2024a or later.
- No toolbox for the library, the tests and the tutorial.
- The Symbolic Math Toolbox only for the double-double oracle validations
  (`nuga.validations.SpacesAccuracyEvaluator`, `SubspacesAccuracyEvaluator`,
  `BivectorsAccuracyEvaluator` and `SimilitudesAccuracyEvaluator`), which use variable-precision arithmetic as the reference.
  `vpa` is much slower than NuGApy's mpmath: an oracle trial takes 5 to 20 s
  (about 30 times the Python time), so run the oracles with few trials, e.g.
  `nuga.validations.runValidations('spaces-oracle', 'Trials', 5, 'Max', 3)`.

The Python scripts in `tools/` regenerate the reference data of the tests from
NuGApy; they need NuGApy and its Python environment, but running the tests
does not. They assume `NuGA-MATLAB` next to a folder `NuGApy` with version 0.11.0 and a Python 3.13 environment (NuGApy uses `math.fma`) where
`nuga` is importable; the header of each script gives its command line.

## Installation

Add the `NuGA-MATLAB` folder (the folder that contains `+nuga`) to the MATLAB
path. `+nuga` is a package folder: do not add it to the path itself.

```matlab
addpath('/path/to/NuGA-MATLAB')
savepath            % optional: keep the path for later sessions
```

Classes are then reached as `nuga.ClassName` (and `nuga.geometry.ClassName`,
`nuga.converters.ClassName`, ...), or by their short names after
`import nuga.*` inside a function or script. `help nuga.WittQuadraticSpace`
shows the help of a class, and `help NuGA-MATLAB` lists the main classes
(`Contents.m`).

## Quick start

A Minkowski space, a bivector exponential, and back again:

```matlab
space = nuga.WittQuadraticSpace.minkowski(4)      % signature (3, 1): one null pair + 2 tail axes
rs = RandStream('mt19937ar', 'Seed', 1);

b = space.randomBivector(rs);
r = b.expAsMatrix();                              % rotor matrix exp(C*M)
space.isMetricIsometry(r)                         % true
logB = space.bivectorFromRotorMatrix(r);          % principal logarithm, back to b
norm(logB.CoefficientsMatrix - b.CoefficientsMatrix, 'fro') < 1e-12    % true

rotor = space.similitudeFromBivectorCoefficientsMatrix(0.3 * b.CoefficientsMatrix);
rotor.getReflectionVectorsMatrix()                % its reflection normals (columns)

sameMetric = space.toSylvesterSpace();            % the same metric as a Sylvester space
norm(sameMetric.MetricMatrix - space.MetricMatrix, 'fro') < 1e-12      % true
```

Conformal geometry in the Witt layout: encode a sphere, move it, decode it.

```matlab
cga = nuga.geometry.WittCGaGeometricSpace.create(3);   % or nuga.geometry.CanonicalCGaGeometricSpace.create(3)
ball = cga.ipnsHyperSphere([1; 2; 0], 4.0);           % centre (1, 2, 0), squared radius 4
cga.decodeIpnsBlade(ball).Center                       % [1; 2; 0]
cga.ipnsRoundContainsPoint(ball, [3; 2; 0])            % true
moved = cga.translation([0; 0; 5]).mapSubspace(ball);
cga.decodeIpnsBlade(moved).Center                      % [1; 2; 5]
```

Blades and their products (Python's `plane ^ v` is `plane.gaOp(v)`):

```matlab
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
plane = e3.subspace([1 1; 0 1; 0 0]);       % the xy-plane, weight = area 1
v = e3.vector(0, 0, 2);
volume = plane.gaOp(v);                     % outer product
volume.Weight                               % 2
disp(plane.hodgeDual())                     % the z-axis: <3>
```

Full multivectors, quaternions and signals, each for many items at once:

```matlab
ga = nuga.algebra.GeometricAlgebra.euclidean(3);
R = exp(ga.bladeTerm([1 2], -pi/8));                   % a rotor: turns e1 towards e2 by pi/4
X = ga.vectors(randn(3, 1000));                        % one object, 1000 vectors
Y = R * X * ~R;                                        % one vectorized product

q = nuga.linalg.Quaternion.fromAxisAngle([0; 0; 1], linspace(0, pi/2, 91));
path = q.rotate([1; 0; 0]);                            % 3 x 91

group = nuga.symmetry.Groups.cyclicChannelShift(3);    % shifts of three phases
Z = [2 .5 .4; .4 2 .5; .5 .4 2.1];
nuga.symmetry.Operators.rho(Z, group)                  % distance from a balanced operator, 0 to 1
```

Derivatives and a Kalman filter:

```matlab
D = nuga.calculus.Operators;
x = ga.vector(1, 2, 2);
D.gradient(@(y) sqrt(sp(y, y)), x)                     % x / |x|

f = nuga.filtering.LinearKalmanFilter([0; 1], eye(2));          % position and velocity
f.predict([1 1; 0 1], 0.01 * eye(2));                           % one second later
f.update(1.2, [1 0], 0.1);                                      % the position is measured
f.Mean, f.Covariance.matrix()

t = (0:399) / 2000;                                             % a 50 Hz supply, one phase lower
volts = [0.4; 1; 1] .* cos(2*pi*50*t - [0; 2*pi/3; 4*pi/3]);
tracker = nuga.filtering.PolyphaseTracker(2000, 50, 'Noise', 0.0025, 'AmplitudeNoise', 1);
estimates = tracker.track(volts);
estimates{end}.Amplitudes                                       % zero, negative, positive sequence

noise = nuga.filtering.NoiseEstimate(1);                        % the noise is not known, first guess 1
loss = nuga.filtering.StudentTLoss();                           % wrong values get a small weight
g = nuga.filtering.LinearKalmanFilter(0, nuga.filtering.Covariance.unknownIn(1));
for k = 1:200
    z = 5 + 0.1 * (-1)^k + 4 * (mod(k, 20) == 0);               % one value in 20 is wrong
    g.update(z, 1, noise, 'Loss', loss);
end
g.Mean, noise.matrix()                                          % near 5 and 0.01
```

## Data layout

| Data | Layout |
|---|---|
| vectors, points, reflection normals | columns of an n x k matrix |
| N multivectors (`nuga.algebra.Multivector`) | K x 1 blade masks `Blades`, K x N coefficients `Values` |
| N quaternions, N dual quaternions | 4 x N components, 2 x (4 x N) |
| signals | channels (or vector components) x time samples |
| N x N matrix per frequency or sample | N x N x T array (pages) |
| harmonic, sequence and frequency numbers | start at 0, as in the formulas |
| array and basis indices | start at 1 |

NuGApy stores signals with time first. `x(:)` of the MATLAB matrix equals the
flattened array of NuGApy, so operators on whole signals are the same matrices
in both libraries.

**Quaternion convention.** `nuga.linalg.Quaternion` stores the rotation by t about
n as `cos(t/2) - sin(t/2)*n`, the components of the rotor, as NuGA.NET and NuGApy
do. The geometry classes read a plain vector `[w; x; y; z]` as
`cos(t/2) + sin(t/2)*n`, the common convention, and convert `Quaternion` objects.

## Tutorial

`tutorial/` holds a port of the NuGApy notebook `NuGApy_Complete_Tutorial.ipynb`
as MATLAB scripts with `%%` sections: `NuGA_Tutorial.m` (introduction,
conventions, setup) and `NuGA_Tutorial_Part1.m` to `NuGA_Tutorial_Part9.m`,
one per part of the notebook, with the same section numbers and titles.
`NuGA_Tutorial_Part10.m` (calculus and fits) and `NuGA_Tutorial_Part11.m` (Kalman
filters) are new. Each
part is self-contained. Run a part, open it as a Live Script (right-click,
"Open as Live Script"), or publish it:

```matlab
publish('tutorial/NuGA_Tutorial_Part2.m')
```

(In `matlab -batch`, which has no display, pass
`struct('figureSnapMethod', 'print')` as the publish options.) Results that come
from random inputs differ from the notebook, because MATLAB's `RandStream` and
NumPy's generators produce different streams; the deterministic results are
the same, and `tests/TutorialTest.m` checks them.

## Package layout

```text
NuGA-MATLAB/
├─ +nuga/                spaces, subspaces, bivectors and similitudes of the five families,
│  │                     NumericalLinearAlgebraTolerances, PlaneExponential
│  ├─ +kernels/          fixed-order, compensated and error-free kernels (classes of static methods)
│  ├─ +algebra/          full multivectors, rotors, versors, outermorphisms, conversions
│  ├─ +linalg/           quaternions, dual quaternions, elementary linear maps, factorizations
│  ├─ +symmetry/         symmetry groups, operators that commute with them, polarization, passivity
│  ├─ +signals/          vector-valued convolution and Fourier transforms
│  ├─ +calculus/         derivatives of multivectors and of the objects of a space, geodesics, surfaces
│  ├─ +estimation/       fits of flats, rounds and motions, least squares for versors
│  ├─ +filtering/        Kalman filters, smoothers, steady states, filters for symmetric systems
│  ├─ +converters/       Witt / canonical / Sylvester / inertia / Euclidean / bilinear converters
│  ├─ +geometry/         PGA, CGA (canonical and Witt layouts), affine subspaces, dual quaternions
│  └─ +validations/      ports of the NuGApy validation suites
├─ tests/                matlab.unittest tests and their reference data
├─ tools/                Python generators of the reference data (reference/, difftest/)
├─ tutorial/             the tutorial scripts
├─ Contents.m            list of the main classes
├─ runAllTests.m         test runner
├─ CHANGELOG.md
├─ PORTING_CONVENTIONS.md
└─ PYTHON_FINDINGS.md
```

One Python module maps to one MATLAB class file. Python module functions
become static methods of the module's class, and pure-function modules
(`nuga/kernels/*.py`) become classes of static methods
(`nuga.kernels.Utils.dot2`).

## Names: from Python to MATLAB

The mapping is mechanical. The full rules are in
[PORTING_CONVENTIONS.md](PORTING_CONVENTIONS.md).

| Python (NuGApy) | MATLAB (NuGA-MATLAB) |
|---|---|
| `from nuga import WittQuadraticSpace` | `nuga.WittQuadraticSpace`, or `import nuga.*` |
| `WittQuadraticSpace.witt(2, 1)` (class method) | `nuga.WittQuadraticSpace.witt(2, 1)` (static method) |
| property `space.metric_matrix` | property `space.MetricMatrix` |
| method `space.get_metric_matrix()` | method `space.getMetricMatrix()` |
| `nuga.kernels.utils.dot2(a, b)` | `nuga.kernels.Utils.dot2(a, b)` |
| `a ^ b` (outer product) | `a.gaOp(b)` |
| `a + b`, `a - b`, `-a`, `2 * a`, `a / 2` | the same operators |
| `s1 * s2`, `s1.compose(s2)` (`s2` acts first) | the same |
| `space.basis_subspace(0, 1)` | `space.basisSubspace(1, 2)` (indices are 1-based) |
| 1-D array `np.array([1.0, 2.0, 3.0])` | column vector `[1; 2; 3]` (rows accepted on input) |
| list of vectors or points | matrix with the vectors as columns (or a cell array) |
| list of objects | cell array |
| `None` | `[]` |
| tuple result `sign, log_abs = b.pfaffian()` | `[sgn, logAbs] = b.pfaffian()` |
| list of tuples, e.g. planes `(u, v, w)` | struct array, fields `U1`, `U2`, `W` |
| `dict` of eigenspaces | struct array, fields `Eigenvalue`, `Subspace` |
| keyword-only argument `weight=2.0` | name-value pair `'Weight', 2.0` |
| `rng = np.random.default_rng(7)` | `rs = RandStream('mt19937ar', 'Seed', 7)` |
| `raise ValueError(...)` | `error('nuga:ValueError', ...)` (same message) |
| `str(blade)`, `repr(space)` | `blade.toString()`, `disp(space)` |
| `python -m nuga.validations <suite> --trials 100` | `nuga.validations.runValidations('<suite>', 'Trials', 100)` |

## Tests

```matlab
runAllTests                 % every test class in tests/
runAllTests('Tutorial')     % only the test classes whose name contains 'Tutorial'
```

The tests compare the port with NuGApy on explicit inputs. Their reference data
(`tests/data_*.mat`, `tests/data_*.json`) are produced by the Python scripts in
`tools/reference/` and `tools/difftest/`, run with NuGApy (see the header of
each script). Numbers are compared to about 1e-12 relative; kernels that NuGApy
documents with a fixed summation order are compared bit for bit; results that
are not unique (eigenvector signs, bases of repeated eigenvalues) are compared
through invariants. The new packages (`LinalgTest`, `AlgebraTest`,
`SymmetryTest`, `SignalsTest`) are compared with recorded results of NuGApy and,
where NuGA.NET has the same member, with the reference values that the C# and
Python libraries share. `ReflectionCountTest` checks that similitudes of isometry
matrices have the smallest number of reflections. `CalculusTest`,
`CalculusSpacesTest`, `GeometryCalculusTest`, `EstimationTest`, `LinearFiltersTest`,
`StateFiltersTest`, `ReadyFiltersTest`, `SymmetricFiltersTest` and `RobustFiltersTest` compare the calculus
and the filters with 189 recorded cases of NuGApy 0.11.0. Some validation test classes run for a few minutes each.

## Validations

`nuga.validations.runValidations` is the port of `python -m nuga.validations`:
the same suite names, the same options (`'Trials'`, `'Seed'`, `'Min'`, `'Max'`,
`'AllLines'`) and the same summary lines. It returns the number of failures
(the Python CLI exits with status 1 when it is not zero).

```matlab
nuga.validations.runValidations()                          % list the names
nuga.validations.runValidations('witt-space', 'Trials', 100, 'Min', 2, 'Max', 6)
nuga.validations.runValidations('pseudo-euclidean', 'Trials', 1000, 'Min', 4, 'Max', 4)
```

A suite runs its benchmarks over random spaces and dimensions and flags a
result line when its maximum error exceeds the display tolerance (1e-6 for the space,
subspace, bivector and similitude suites, 1e-7 for the others, as in NuGApy). Some
benchmarks also fail in NuGApy itself; they are listed in `PYTHON_FINDINGS.md`.
Each suite also has a static entry point of its own:

| NuGApy suite | MATLAB entry point (`nuga.validations.`) |
|---|---|
| `grassmann`, `{euclidean,canonical,sylvester,witt}-{space,subspace,bivector,similitude}` | `<Family><Kind>AccuracyEvaluator.runFullBenchmarks`, e.g. `WittSpaceAccuracyEvaluator.runFullBenchmarks` |
| `pseudo-euclidean` | `PseudoEuclideanAccuracyEvaluator.runPseudoEuclidean` |
| `witt-robustness` | `WittSpaceRobustnessEvaluator(p, q, seed).runFullEvaluation` |
| `rotor-tracer` | `RotorPipelineTracer.trace` |
| `witt-converter` | `WittMetricConverterValidations.validateAll` |
| `euclidean-validations`, `quadratic-space-validations` | `EuclideanValidations.validateAll`, `QuadraticSpaceValidations.validateAll` |
| `witt-metric-quadratic`, `euclidean-metric-quadratic` | `WittMetricQuadraticValidations.runWittMetricQuadratic`, `EuclideanMetricQuadraticValidations.runEuclideanMetricQuadratic` |
| `cross-{spaces,subspaces,bivectors,similitudes}-{witt,euclidean}` | `Quadratic<Kind>s<Reference>AccuracyEvaluator.runCross<Kind>s<Reference>`, e.g. `QuadraticSpacesWittAccuracyEvaluator.runCrossSpacesWitt` |
| `{spaces,subspaces,bivectors,similitudes}-oracle` | `{Spaces,Subspaces,Bivectors,Similitudes}AccuracyEvaluator.runFullBenchmarks` and `.cli` (Symbolic Math Toolbox) |
| `cga-geometric-space-validations`, `canonical-cga-validations` | `CGaGeometricSpaceValidations.runCgaGeometricSpaceValidations`, `CanonicalCGaValidations.runCanonicalCgaValidations` |
| `canonical-cga-accuracy`, `witt-cga-accuracy`, `cga-comparison` | `CanonicalCGaAccuracyEvaluator.runCanonicalCgaAccuracy`, `WittCGaAccuracyEvaluator.runWittCgaAccuracy`, `CGaImplementationComparisonEvaluator.runCgaComparison` |

For example:

```matlab
bad = nuga.validations.PseudoEuclideanAccuracyEvaluator.runPseudoEuclidean(2, 6, 100, 42);
results = nuga.validations.EuclideanSpaceAccuracyEvaluator.runFullBenchmarks(3, 5, 42, false);
nnz(cellfun(@(r) r.Passed, results))       % result lines that pass
```

`help nuga.validations.<Class>` documents the arguments of each entry point.

## Relationship to NuGApy

NuGA-MATLAB ports NuGApy 0.11.0. NuGApy
is the reference: where the port and NuGApy differ on the same deterministic
input, the port is wrong. The MATLAB-specific choices (1-based indices, an
emulated fused multiply-add, `RandStream` instead of NumPy generators, error
identifiers) are documented in [PORTING_CONVENTIONS.md](PORTING_CONVENTIONS.md).
Results that are mathematically not unique, such as the signs of singular
vectors, may legitimately differ between NumPy's and MATLAB's LAPACK calls.

[PYTHON_FINDINGS.md](PYTHON_FINDINGS.md) lists the NuGApy behaviours found
while porting: benchmarks that fail in NuGApy itself, missing or inconsistent
argument checks, and results that depend on LAPACK rounding. The port
reproduces them as they are; they are candidates for review in NuGApy.

The new packages are not line-by-line ports. They have the same names and give the
same results, but their code works on whole matrices and pages, and their data
layout is the one that suits MATLAB.

## Citation

If you use NuGA-MATLAB in academic work, please cite NuGApy
(<https://doi.org/10.5281/zenodo.25012349>):

> Ahmad Hosny Eid. (2026). *NuGApy: Numerical geometric algebra for Python —
> over real quadratic spaces of any signature* (v0.11.0). Zenodo.
> https://doi.org/10.5281/zenodo.25012349

## License

Released under the MIT License, the license of NuGApy
(Copyright (c) 2026 Ahmad Hosny Eid). The full text is in [LICENSE](LICENSE).
