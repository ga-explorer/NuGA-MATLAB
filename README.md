# NuGA-MATLAB (`+nuga`)

**Numerical geometric algebra for MATLAB — over real quadratic spaces of *any* signature.**

![MATLAB R2024a+](https://img.shields.io/badge/MATLAB-R2024a%2B-0076A8)
![No toolboxes](https://img.shields.io/badge/toolboxes-none%20required-9C27B0)
![License](https://img.shields.io/badge/license-MIT-green)
![Last commit](https://img.shields.io/github/last-commit/ga-explorer/NuGA-MATLAB)
![Repo size](https://img.shields.io/github/repo-size/ga-explorer/NuGA-MATLAB)

NuGA-MATLAB is a MATLAB library for numerical geometric algebra over real quadratic spaces:
Euclidean and anti-Euclidean, but also Lorentzian, Galilean and fully degenerate metrics. It
computes with **subspaces (blades)**, **bivectors** and **similitudes (scaled versors)** by means of
numerical linear algebra: every blade is a weighted orthonormal frame, every bivector is a
skew-symmetric coefficient matrix, and every transformation is a product of reflections.

On top of the quadratic spaces it has projective geometric algebra (PGA), conformal geometric
algebra (CGA) in two coordinate layouts, and affine subspaces. It also has full multivectors in any
metric, quaternions and dual quaternions, operators that commute with a symmetry group,
vector-valued signals, exact derivatives of functions of all these objects, fits of objects and
motions to data, and square-root Kalman filters.

NuGA-MATLAB is the MATLAB port of [NuGApy](https://github.com/ga-explorer/NuGApy), which is itself
the Python port of the original C# library [NuGA.NET](https://github.com/ga-explorer/NuGA.NET). It
keeps the classes, algorithms, tolerances and operation order of NuGApy, and it is tested against
NuGApy on the same inputs.

This is version **0.15.0**. NuGA-MATLAB is one of five libraries with the same capabilities, in C#,
Python, Julia, MATLAB and Rust/TypeScript: see [The NuGA family](#the-nuga-family).

**Contents:** [The NuGA family](#the-nuga-family) · [What's new](#whats-new-in-v0150) · [Why NuGA-MATLAB?](#why-nuga-matlab) · [Space families](#the-space-families) · [Library map](#library-map) · [Installation](#installation) · [Quick start](#quick-start) · [Numerics](#numerics) · [Geometry](#geometry-on-top-pga-cga-and-affine-subspaces) · [Multivectors, symmetry, rigid motions](#full-multivectors-symmetry-operators-and-rigid-motions) · [Calculus and estimation](#geometric-calculus-and-estimation) · [Kalman filters](#kalman-filters) · [Symmetric systems and signals](#symmetric-systems-and-signals) · [Working in MATLAB](#working-in-matlab) · [Conventions](#conventions) · [Tests and validations](#tests-and-validations) · [Documentation](#documentation) · [Repository layout](#repository-layout) · [Background](#background-and-related-work) · [Citation](#citation) · [License](#license)

## The NuGA family

NuGA exists for five programming environments. Choose the repository for your language:

| Library | Language | Role |
|---|---|---|
| [NuGA.NET](https://github.com/ga-explorer/NuGA.NET) | C# (.NET 10) | The original implementation. It also has extended-precision scalars, sample programs, and walkthroughs of the operator theory. |
| [NuGApy](https://github.com/ga-explorer/NuGApy) (`nuga`) | Python (NumPy and SciPy) | The Python port of NuGA.NET, now developed together with it, and the reference for the three versions below. It also has a tutorial notebook. |
| [NuGA.jl](https://github.com/ga-explorer/NuGA.jl) | Julia (no dependencies) | The Julia version, with multiple dispatch and operators such as `a ∧ b`. |
| [NuGA-MATLAB](https://github.com/ga-explorer/NuGA-MATLAB) (`+nuga`) **(this repository)** | MATLAB (no toolboxes) | The MATLAB version, with objects that hold many items at once, and tutorial scripts. |
| [NuGA-Rust](https://github.com/ga-explorer/NuGA-Rust) (`nuga`, `@nuga/core`) | Rust, WebAssembly and TypeScript | The version for native programs, browsers and Node.js, with an interactive website. |

The five libraries have the same version number, the same capabilities and similar names, and the
examples on this page give the same numbers in each of them. NuGA.NET computes a file of reference
values, and NuGApy records test cases for random inputs. The tests of the other libraries read both.

## What's new in v0.15.0

- **Integrals.** `IntegrationDomain` is an oriented curve, surface or solid, from a formula or from a
  mesh of flat pieces. It integrates numbers, multivectors and forms, and `integrateAdaptive` also
  gives an error estimate. `moments` has the mass, the centroid and the inertia. The `cone` of a
  closed surface is the solid inside, so the triangles of a surface are enough. See
  [Integrals and differential forms](#integrals-and-differential-forms).
- **Alternating forms.** `AlternatingForm` holds linear forms and forms of higher degree, with
  the wedge product, the pullback and the Hodge dual. The values and the pullback also work in PGA.
- **Differential forms.** `DifferentialForm` has an exact `exteriorDerivative`, the
  Laplacian, the pullback along a map, integrals with the sign of Stokes' theorem, and the
  `potential` of a closed form.
- **Derivatives of derivatives.** The operators of the calculus can be nested, as in
  `D.curl(@(y) D.curl(f, y), x)`.

Version 0.14.0 introduced [bilinear forms](#bilinear-forms), the solution of equations, means and the
uncertainty of [linear maps](#linear-maps-between-spaces).

## Why NuGA-MATLAB?

- **Arbitrary signature, degeneracy included.** Work in the metric your problem actually lives in:
  Euclidean `R^n`, Minkowski `R^{3,1}`, the degenerate Galilean metric of PGA, or any symmetric,
  possibly singular metric matrix `M`. Null directions and semi-Euclidean signatures are regular
  cases, not error cases.
- **Numerics first.** Every algorithm carries its numerical tolerance. The accuracy-critical kernels
  (dot products, sums, norms, determinants) are compensated, small angles do not cancel, and
  determinants do not overflow.
- **Factored and full representations.** Blades and versors are stored in factored form, so the
  storage grows with `n²` and hundreds of dimensions are possible. When you need sums of different
  grades, there are sparse full multivectors in the same metric and the same coordinates, with
  conversions both ways.
- **Two coordinate layouts for CGA.** Conformal geometry works both in the canonical layout
  (`e_1..e_n, e_+, e_-`) and in the Witt layout (`e_o, -e_inf, e_1..e_n`), with validated
  conversions between them.
- **Derivatives included.** Functions of multivectors, blades, bivectors and similitudes are
  differentiated with exact rules, not with finite differences.
- **Uncertainty included.** The state of a Kalman filter can be a vector, a motor, an extended pose,
  a subspace, a circle or a sphere, with square-root covariances and smoothers.
- **Checked against the other libraries.** The tests compare the results with those of NuGApy on the
  same inputs, and with reference values that NuGA.NET computed.
- **Validated, not just tested.** The validation suites of NuGApy (themselves ports of the C#
  accuracy evaluators) are ported in `nuga.validations`.
- **Many objects in one.** A `Multivector`, `Quaternion` or `DualQuaternion` object holds N items as
  columns, and every operation works on all of them without a loop.
- **Reproducible.** The kernels use a fixed summation order, so results are bitwise reproducible.
- **No toolboxes** for the library, the tests and the tutorial.

## The space families

Five families cover every real quadratic space, each with its space, subspace (blade), bivector and
similitude class:

| Family | Metric | Space class |
|---|---|---|
| Grassmann | identity; the Euclidean engine behind the rest | `nuga.GrassmannSpace` |
| Euclidean | identity | `nuga.EuclideanQuadraticSpace` |
| Canonical | diagonal η ∈ {−1, 0, +1}ⁿ (degenerate allowed) | `nuga.CanonicalQuadraticSpace` |
| Sylvester | general symmetric M = Q·diag(s⊙η)·Qᵀ, also singular | `nuga.SylvesterQuadraticSpace` |
| Witt | signature (p, q) as null pairs and a definite tail | `nuga.WittQuadraticSpace` |

The Grassmann family is the Euclidean engine behind the rest: every quadratic space has a Grassmann
space of the same dimension and tolerances, and leaves its Euclidean geometry to it. The companion
classes follow one naming pattern: `nuga.WittSubspace`, `nuga.WittBivector`, `nuga.WittSimilitude`,
and so on.

## Library map

| Part | Package |
|---|---|
| Spaces, blades, bivectors and similitudes of the five families | `nuga` |
| Converters between metrics and coordinate layouts | `nuga.converters` |
| PGA, CGA and affine subspaces | `nuga.geometry` |
| Linear maps between two spaces | `nuga.outermorphisms` |
| Bilinear forms: inertias, stiffnesses, weights; alternating and differential forms | `nuga.forms` |
| Integrals over curves, surfaces, solids and meshes | `nuga.calculus.IntegrationDomain` |
| Sparse full multivectors in any metric, rotors, versors, outermorphisms, frames | `nuga.algebra` |
| Quaternions, dual quaternions, and linear maps stored by planes and directions | `nuga.linalg` |
| Geometric calculus | `nuga.calculus` |
| Fits of objects and motions, least squares for versors | `nuga.estimation` |
| Kalman filters, smoothers, steady states, consistency tests | `nuga.filtering` |
| Operators that commute with a symmetry group, their transforms, polarization, steered convolutions, passivity and stability | `nuga.symmetry` |
| Batched scale-rotations, vector-valued convolution and planar Fourier transforms | `nuga.signals` |
| Validations | `nuga.validations` |

One Python module maps to one MATLAB class file. Python module functions become static methods of
the module's class, and pure-function modules (`nuga/kernels/*.py`) become classes of static methods
(`nuga.kernels.Utils.dot2`).

## Installation

NuGA-MATLAB needs MATLAB R2024a or later. The library, the tests and the tutorial need no toolbox.
Only the double-double oracle validations need the Symbolic Math Toolbox: see
[Tests and validations](#tests-and-validations).

```bash
git clone https://github.com/ga-explorer/NuGA-MATLAB.git
```

Add the `NuGA-MATLAB` folder (the folder that contains `+nuga`) to the MATLAB path. `+nuga` is a
package folder: do not add it to the path itself.

```matlab
addpath('/path/to/NuGA-MATLAB')
savepath            % optional: keep the path for later sessions
```

Classes are then reached as `nuga.ClassName` (and `nuga.geometry.ClassName`,
`nuga.converters.ClassName`, ...), or by their short names after `import nuga.*` inside a function
or script. `help nuga.WittQuadraticSpace` shows the help of a class, and `help NuGA-MATLAB` lists
the main classes (`Contents.m`).

## Quick start

The examples of this page form one script: each one uses the objects of the examples before it. A
comment `% →` states the result of a line.

### Blades, bivectors and rotors

A plane in space and its products, then a Minkowski space, a bivector exponential, and back again:

```matlab
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
plane = e3.subspace([1 1; 0 1; 0 0]);                        % the span of two columns
volume = plane.gaOp(e3.vector(0, 0, 2));                     % outer product
volume.Weight                                                % → 2
plane.projectVector([1; 2; 3])                               % → [1; 2; 0]

space = nuga.WittQuadraticSpace.minkowski(4);                % signature (3, 1): one null pair + 2 tail axes
b = 0.2 * space.bivectorFromOuterProduct([1; 2; 0.5; -1], [0; 1; 1; 2]);
rotor = b.exp();                                             % a similitude (scaled versor)
space.isMetricIsometry(b.expAsMatrix())                      % → true
rotor.mapVector([1; 0; 0; 0])                                % → [0.9747; -0.4994; -0.4614; -0.8721]
back = space.bivectorFromRotorMatrix(b.expAsMatrix());       % principal logarithm, back to b
```

### Conformal geometry

Encode a sphere in the Witt layout, move it, and decode it. The canonical layout has the same
methods:

```matlab
cga = nuga.geometry.WittCGaGeometricSpace.create(3);         % or nuga.geometry.CanonicalCGaGeometricSpace.create(3)
ball = cga.ipnsHyperSphere([1; 2; 0], 4.0);                  % centre (1, 2, 0), squared radius 4
cga.ipnsRoundContainsPoint(ball, [3; 2; 0])                  % → true
moved = cga.translation([0; 0; 5]).mapSubspace(ball);
cga.decodeIpnsBlade(moved).Center                            % → [1; 2; 5]
```

## Numerics

- **Tolerances.** `nuga.NumericalLinearAlgebraTolerances` is a set of five tolerances: zero,
  geometric, equivalence, rank and convergence. Every space owns one, and you can choose it when you
  create the space.
- **Compensated kernels.** Dot products and sums carry their rounding errors along (error-free
  transforms), and determinants are stored as a sign and a logarithm.
- **Exponentials and logarithms.** The exponential of a bivector is the matrix exponential of
  `L = C·M`, with structured kernels for diagonal and Witt metrics. The principal logarithm is its
  inverse, in every metric family, degenerate ones included.
- **Few reflections.** The similitude of an isometry matrix has the smallest possible number of
  reflections.
- **Bitwise reproducible.** The kernels use a fixed summation order. The accuracy-critical ones use
  error-free transforms (Dot2) with an emulated fused multiply-add.

## Geometry on top: PGA, CGA, and affine subspaces

- **Affine subspaces**: points, lines, planes and their kin, with distances and containment
  (`AffineSubspace`).
- **PGA** over the Galilean metric (`PGaGeometricSpace`): points, lines and planes, reflections and
  motors. The last basis vector `e_0` is the null direction, with `e_0² = 0`.
- **CGA** in the canonical and the Witt layout (`CanonicalCGaGeometricSpace` and
  `WittCGaGeometricSpace`): encoders for directions, flats, tangents and rounds (OPNS and IPNS),
  classification and decoding, containment and distances, and the full conformal versor set:
  translations, rotations, scalings, inversions, reflections and loxodromic maps.
- **Converters** (`SymmetricToDiagonalConverter`, `SymmetricToInertiaConverter`,
  `SymmetricToEuclideanConverter`, `BilinearSpaceConverter`, `WittMetricConverter`) turn a
  computation in one metric into a computation in another: symmetric to diagonal, inertia or
  Euclidean coordinates, bilinear spaces, and Witt to canonical coordinates.

### Linear maps between spaces

An outermorphism extends a linear map to blades by `f(a ∧ b) = f(a) ∧ f(b)`. Use it for maps between two
spaces, and for maps that are not similitudes, such as projections and stretches.

```matlab
from = @nuga.outermorphisms.Outermorphism.fromMatrix;
spacetime = nuga.CanonicalQuadraticSpace.fromSignature(3, 1, 0);
f = from(spacetime, [1 0 0 1; 0 2 0 0; 0 0 1 1], e3);
f.mapVector([1; 2; 3; 4])                                    % → [5; 4; 7]
f.mapSubspace(spacetime.subspace([1 0; 0 1; 0 1; 0 0]))      % the image of a plane
f.Rank, f.kernel()                                           % → 3, and the line of (1, 0, 1, -1)
f.adjoint()                                                  % f(x).y = x.adjoint(y) for the metrics of both spaces

mirror = nuga.outermorphisms.Outermorphism.hyperplaneReflection(spacetime, [1; 1; 0; 0]);
mirror.determinant()                                         % → -1
```

A map has the decompositions of its matrix, for the metrics of its spaces, and tests for its kind:

```matlab
g = from(nuga.EuclideanQuadraticSpace.euclidean(2), [1.2 0.5; 0 0.9]);   % the deformation of a sheet
g.singularValueDecomposition().SingularValues                % → [1.3709; 0.7878]
g.determinant()                                              % → 1.08
parts = g.polarDecomposition();                              % first the stretch, then the isometry
turn = parts.Isometry.toSimilitude();                        % a rotation by 13.39 degrees
[g.isAutomorphism(), g.isSimilitude(), parts.Isometry.isRotation()]      % → [1, 0, 1]
half = g.log().exp(0.5);                                     % the state after half of the time
```

For PGA, `affineMap`, `homography` and `pinholeCamera` create maps of points, lines and planes:

```matlab
pga = nuga.geometry.PGaGeometricSpace.create(3);
camera = pga.pinholeCamera([800 0 320; 0 800 240; 0 0 1]);
camera.mapPoints([1; 0.5; 4])                                % → [520; 340]
imageLine = camera.mapFlat(pga.line([1; 0.5; 4], [0; 1; 1]));            % the image of a line
sight = camera.pullBackFlat(imageLine);                      % the plane through the camera and the line
```

Maps can be found from measured data. Here a camera is found from the corners and the face centres of a
cube, seen with whole pixels (simulated data). One corner has a wrong match, which the robust loss
almost ignores:

```matlab
original = pga.pinholeCamera([800 0 320; 0 800 240; 0 0 1], [], [0.1; -0.2; 6]);
[z, y, x] = ndgrid([-1 1], [-1 1], [-1 1]);
cube = [x(:) y(:) z(:); eye(3); -eye(3)].';
pixels = round(original.mapPoints(cube));
pixels(:, 4) = pixels(:, 4) + [40; -25];                     % a wrong match

imageSpace = nuga.geometry.PGaGeometricSpace.create(2);
found = nuga.estimation.ProjectiveMapFit(pga, imageSpace, 'Loss', nuga.filtering.StudentTLoss()).fit(cube, pixels);
c = found.Map.cameraParameters();
c.Calibration(1, 1), c.Translation                           % → 801.1 pixels, and [0.111; -0.190; 6.004]
found.Weights(4)                                             % → 0.00025
```

- In a space with an indefinite metric, some maps have no singular value decomposition or no polar
  decomposition. These methods then give an error. The metric of PGA is degenerate, so for an affine map
  use its linear part.
- Not every map has a real logarithm: a reflection has none.

### Bilinear forms

A bilinear form is a number `b(x, y)` that is linear in two vectors. Here the masses and the
stiffnesses of a building with three floors are two forms, and their common axes are the modes of its
vibration. The numbers are only an example, in tonnes and MN/m.

```matlab
floors = nuga.EuclideanQuadraticSpace.euclidean(3);
mass = nuga.forms.BilinearForm(floors, diag([20 20 15]));
stiffness = nuga.forms.BilinearForm(floors, [40 -20 0; -20 35 -15; 0 -15 15]);
stiffness.quadratic([0.01; 0.02; 0.03]) / 2                    % → 0.00275 MJ of energy
modes = stiffness.principalAxes(mass);                         % K v = λ M v
sqrt(1000 * modes.Values) / (2 * pi)                           % → 2.375, 6.099, 8.802 Hz

% Correlations that were measured one by one do not belong together. The nearest covariance matrix:
measured = nuga.forms.BilinearForm(floors, [1 0.9 0.2; 0.9 1 0.9; 0.2 0.9 1]);
measured.signature()                                           % → 2 1 0
nearest = measured.nearestPositive();
nearest.Matrix(1, :)                                           % → 1.0407 0.8377 0.2407
```

- The values of a form do not depend on the metric, so it works in every space, including the one of PGA.
  The principal axes need a positive definite metric or second form.
- A bivector is a skew form. A symmetric form has no blade, which is why it has its own class.

## Full multivectors, symmetry operators, and rigid motions

Multivectors hold only their nonzero terms, in any metric, with rotors, versors, outermorphisms and
frames. The symmetry operators project a matrix on the class that commutes with a group and measure
the distance from it. Quaternions and dual quaternions describe rotations and rigid motions.

```matlab
ga = nuga.algebra.GeometricAlgebra.euclidean(3);
ga.vector(1, 2, 0) * ga.vector(0, 1, 3)                      % → 2 + e12 + 3 e13 + 6 e23

turn = nuga.linalg.Quaternion.fromAxisAngle([0; 0; 1], pi/2);
last = nuga.linalg.DualQuaternion.motion([0; 0; 2], turn);
half = nuga.linalg.DualQuaternion.identity().sclerp(last, 0.5);          % half of the screw motion
half.transformPoints([1; 0; 0])                              % → [0.7071; 0.7071; 1]

z = [2 .5 .4; .4 2 .5; .5 .4 2.2];
group = nuga.symmetry.Groups.cyclicChannelShift(3);          % shifts of three phases
nuga.symmetry.Operators.rho(z, group)                        % distance from the balanced operators, → 0.0435
```

## Geometric calculus and estimation

You write a function with the usual methods, and the library differentiates it. The first
derivatives are exact up to rounding, and there is no step size to choose.

| Task | Where |
|---|---|
| Differential, gradient, divergence, curl, Laplacian, adjoint and Jacobian matrix of functions of multivectors, to any order | `nuga.calculus.Operators` |
| Derivatives of functions of vectors, bivectors, blades and similitudes, in all five families; shortest paths between subspaces and parallel transport | `nuga.calculus.SpaceOperators`, `nuga.calculus.Geodesics` |
| Curved surfaces: covariant derivatives, shape operator, curvature | `nuga.calculus.VectorManifold` |
| Rates of points, lines, planes, circles, spheres and motions in PGA and CGA, and velocities of moving bodies | `nuga.geometry.PGaCalculus`, `nuga.geometry.CGaCalculus`, `decodeMotion` |
| Integrals over curves, surfaces, solids and meshes; alternating and differential forms | `nuga.calculus.IntegrationDomain`, `nuga.forms.DifferentialForm` |
| Fits of flats, circles and spheres | `nuga.estimation.FittedObjects` |
| Fits of motors, similarities and conformal maps | `nuga.estimation.TransformationFit`, `nuga.estimation.LeastSquares` |
| Fits of linear maps, affine maps, homographies and cameras, from points and lines | `nuga.estimation.ProjectiveMapFit` |

```matlab
D = nuga.calculus.Operators;
D.gradient(@(y) sqrt(sp(y, y)), ga.vector(1, 2, 2))          % x / |x|, → (1/3, 2/3, 2/3)

% The velocity of a rotated point: the derivative by a bivector
S = nuga.calculus.SpaceOperators;
spin = e3.bivectorFromOuterProduct([1; 0; 0], [0; 0; 1]);
S.differential(@(b) b.exp().mapVector([1; 2; 3]), 0.5 * spin, spin)      % → [2.1533; 0; -2.3159]

% The rigid motion that fits measured points best
points = [0 1 0 0; 0 0 2 0; 0 0 0 3];                        % the columns are points
measured = [1 1 -1 1; 0 1 0 0; 0 0.01 0 3];
fit = nuga.estimation.TransformationFit(pga, 'rigid').points(points, measured);
pga.decodeMotion(fit.Transformation).Translation             % → [1.0005; 0.0011; 0.0025]
```

### Integrals and differential forms

An integration domain is an oriented curve, surface or solid. A differential form is a function that
such a domain can integrate: a force along a path, a flux through a surface, or a density in a solid.
The numbers of these examples are not measured.

```matlab
e = {ga.vector(1, 0, 0), ga.vector(0, 1, 0), ga.vector(0, 0, 1)};
origin = ga.vector(0, 0, 0);
% Faraday's law for a ring of 10 cm, in a magnetic field along its axis that falls by 50*pi T/s
electric = nuga.forms.DifferentialForm.fromComponents(ga, 1, {1, @(x) -25 * pi * x.coefficient(2); 2, @(x) 25 * pi * x.coefficient(1)});
disk = nuga.calculus.IntegrationDomain.fromParametrization( ...
    @(r, p) r * (cos(p) * e{1} + sin(p) * e{2}), [0 0.1; 0 2*pi], 'Periodic', [false true]);
electric.integrate(disk.boundary())                            % → 4.9348 V along the ring
electric.exteriorDerivative().integrate(disk)                  % → 4.9348, the same through the disk

% The area that a three-phase voltage sweeps in one period. A drop in phase 2 tilts its plane.
voltage = @(t) 325 * (cos(t) * e{1} + 0.8 * cos(t - 2*pi/3) * e{2} + cos(t + 2*pi/3) * e{3});
period = nuga.calculus.IntegrationDomain.curve(voltage, 0, 2*pi, 'Periodic', true);
period.cone(origin).directedMeasure()                          % → 229899 e12 - 287374 e13 + 229899 e23

% Mass and inertia of a steel body from the triangles of its surface. The points are columns.
surface = nuga.calculus.IntegrationDomain.mesh(ga, [zeros(3, 1), 0.3 * eye(3)], [1 3 2; 1 2 4; 1 4 3; 2 3 4]);
body = surface.cone(origin).moments(@(x) 7850, 'Signed', true);
body.Mass                                                      % → 35.325 kg
inertia = body.inertia(nuga.EuclideanQuadraticSpace.euclidean(3));
inertia.Matrix(1, :)                                           % → 0.2384 0.0397 0.0397 kg m^2
```

- A fixed order has no error estimate. Use the adaptive integrals for functions with peaks or corners.
- The test for a closed form looks at some points and is not a proof.
- The number of components grows as 2ⁿ, so the forms are for small dimensions.

## Kalman filters

The filters estimate moving objects from measurements with errors. The uncertainty of a motor is a
covariance of bivectors, so every estimate is again a motor. Covariances are stored as square roots.

| State | Use |
|---|---|
| Vector with linear functions; exact measurements and an unknown start are allowed | `LinearKalmanFilter` |
| Rotation, rigid motion or similarity, from points, directions, lines, planes, spheres or poses | `MotorFilter` |
| Rotation, velocity, position, landmarks and sensor errors of a body with an inertial sensor | `InertialFilter` |
| Subspace that turns | `SubspaceMotionFilter` |
| Circle or sphere | `RoundFilter` |
| Large linear system with a symmetry | `SymmetricKalmanFilter` |
| Sequences, harmonics and frequency of a polyphase signal | `PolyphaseTracker` |
| System that is constant in a turning frame, such as a salient machine | `RotatingFrameFilter` |
| Your own state and functions | `KalmanFilter` |

```matlab
poses = nuga.filtering.MotorStates(pga);
start = nuga.filtering.Gaussian(poses, poses.identity(), poses.covarianceOf('Linear', 1, 'Angular', 0.7));   % deviations
f = nuga.filtering.MotorFilter(start);

marks = [4 0 0 -3; 0 5 0 2; 0 0 3 1];                                    % known points of the world
f.update(f.Measurements.points(marks, marks - [1; 0; 0], 0.01));         % where the body sees them, variance 0.01
turning = [0 -0.3 0; 0.3 0 0; 0 0 0];
f.predictVelocity(poses.changeOf('Linear', [0.5; 0; 0], 'Angular', turning), 1, ...
    poses.covarianceOf('Linear', 0.02, 'Angular', 0.02));
result = f.update(f.Measurements.points(marks(:, 1), [2.4; -0.8; 0], 0.01), 'Gate', 0.999);
result.IsAccepted                                            % → true; an outlier is ignored
pga.decodeMotion(f.Mean).Translation                         % → [1.4829; 0.0694; 0.0002]
track = f.smooth();                                          % the path, given all measurements
```

All these classes are in `nuga.filtering`. `FilterStep` computes the steady state of a linear
filter, and `Consistency.simulate` tests whether the errors of a filter have the covariance that it
estimates.

### Wrong measurements and unknown noise

New in 0.11.0. Two sensors measure the same constant value 5, and one of the 16 values is wrong. The
robust loss gives it a small weight, and the noise estimate takes the place of a noise covariance
that you do not know:

```matlab
% runFilter.m
function f = runFilter(values, noise)
    f = nuga.filtering.LinearKalmanFilter(0, nuga.filtering.Covariance.unknownIn(1));
    for z = values                                           % each sensor has its own weight
        f.update(z, [1; 1], noise, 'Loss', nuga.filtering.StudentTLoss(), 'GroupSize', 1);
    end
end
```

```matlab
values = [5.1 5.0 4.9 5.1 5.0 4.9 5.1 5.0; 4.9 5.1 5.0 9.0 4.9 5.1 5.0 4.9];
noise = nuga.filtering.NoiseEstimate(eye(2), 'Structure', 'scale');      % first guess: variance 1
nuga.filtering.NoiseEstimate.fit(@() runFilter(values, noise), {noise}); % the most likely noise for recorded data
R = noise.matrix();
sqrt(R(1, 1))                                                % → 0.1012
runFilter(values, noise).Mean                                % → 5.0029, not 5.25
```

- With Student's t distribution, the noise is the scale matrix of the errors, not their covariance.
  Huber's loss has only one best state for a linear model.
- A first guess of the noise that is much too small needs many measurements to grow. Start with a
  value that is too large.
- `SymmetricKalmanFilter` and `RotatingFrameFilter` still need a noise that is known.

## Symmetric systems and signals

If a system does not change when its channels change places, its filters, covariances and stability
tests split into small independent parts, the modes of the symmetry group.

| Task | Use |
|---|---|
| Modes of any group, with type and multiplicity | `nuga.symmetry.ModeDecomposition` |
| Filter and steady state with one small problem for each mode | `SymmetricKalmanFilter`, `SymmetricKalmanFilter.steadyState` |
| Does a covariance have a symmetry? A better estimate from few samples | `CovarianceSymmetry.shares`, `.test`, `.estimate` |
| Axes, plane and direction of an ellipse with errors | `UncertainEllipse` |
| Wiener filters, and the frequency response of a Kalman filter | `SpectralFilters.wiener`, `SteadyResponse` |
| Passivity and the safe unbalance, without a grid of frequencies | `nuga.symmetry.StateSpaceModel`, `nuga.symmetry.StabilityMargin` |
| Errors of a pose that the symmetry of the markers makes independent | `PoseSymmetry` |
| Best linear part of a function, with its distortion | `Gaussian.bestLinearPart` |

Phase a of a three-phase supply falls to 40% at 0.1 s:

```matlab
time = (0:399) / 2000;
volts = [1 - 0.6 * (time >= 0.1); ones(2, 400)] .* cos(2*pi * (50 * time - (0:2)' / 3));
tracker = nuga.filtering.PolyphaseTracker(2000, 50, 'Noise', 0.0025, 'AmplitudeNoise', 1);
tracker.track(volts);                                        % after each sample
later = tracker.smooth();                                    % with all samples
later{301}.Amplitudes                                        % zero, negative, positive sequence: → 0.2, 0.2, 0.8

nuga.symmetry.StabilityMargin([-1 20; 0 -1]).Margin          % → 0.0499, but the eigenvalues are at -1
```

**Vector-valued signals.** `nuga.signals` has batched polar scale-rotations
`|x| X^{-1/2} v X^{1/2}`, the vector-valued (VV) convolution of Dalal and Sandoval (direct, or by
FFT for long signals), and planar Fourier transforms.

## Working in MATLAB

**Many items at once.** One object can hold many vectors, rotations or motions as columns, and each
operation is one vectorized product:

```matlab
T = exp(ga.bladeTerm([1 2], -pi/8));                         % a rotor: turns e1 towards e2 by pi/4
X = ga.vectors(randn(3, 1000));                              % one object, 1000 vectors
Y = T * X * ~T;                                              % one vectorized product

q = nuga.linalg.Quaternion.fromAxisAngle([0; 0; 1], linspace(0, pi/2, 91));
arc = q.rotate([1; 0; 0]);                                   % 3 x 91
```

**The same metric in another family**, and a random bivector:

```matlab
rs = RandStream('mt19937ar', 'Seed', 1);
rb = space.randomBivector(rs);
rotor = space.similitudeFromBivectorCoefficientsMatrix(0.3 * rb.CoefficientsMatrix);
rotor.getReflectionVectorsMatrix()                           % its reflection normals (columns)
sameMetric = space.toSylvesterSpace();                       % the same metric as a Sylvester space
norm(sameMetric.MetricMatrix - space.MetricMatrix, 'fro') < 1e-12        % → true
```

**A linear Kalman filter** for a position and a velocity:

```matlab
g = nuga.filtering.LinearKalmanFilter([0; 1], eye(2));
g.predict([1 1; 0 1], 0.01 * eye(2));                        % one second later
g.update(1.2, [1 0], 0.1);                                   % the position is measured
g.Mean, g.Covariance.matrix()
```

### Data layout

| Data | Layout |
|---|---|
| vectors, points, reflection normals | columns of an n x k matrix |
| N multivectors (`nuga.algebra.Multivector`) | K x 1 blade masks `Blades`, K x N coefficients `Values` |
| N quaternions, N dual quaternions | 4 x N components, 2 x (4 x N) |
| signals | channels (or vector components) x time samples |
| N x N matrix per frequency or sample | N x N x T array (pages) |
| harmonic, sequence and frequency numbers | start at 0, as in the formulas |
| array and basis indices | start at 1 |

NuGApy stores signals with time first. `x(:)` of the MATLAB matrix equals the flattened array of
NuGApy, so operators on whole signals are the same matrices in both libraries.

### Tutorial

`tutorial/` holds a port of the NuGApy notebook `NuGApy_Complete_Tutorial.ipynb` as MATLAB scripts
with `%%` sections: `NuGA_Tutorial.m` (introduction, conventions, setup) and `NuGA_Tutorial_Part1.m`
to `NuGA_Tutorial_Part9.m`, one per part of the notebook, with the same section numbers and titles.
`NuGA_Tutorial_Part10.m` (calculus and fits), `NuGA_Tutorial_Part11.m` (Kalman filters),
`NuGA_Tutorial_Part12.m` (linear maps between spaces) and
`NuGA_Tutorial_Part13.m` (integrals and differential forms) are new.
Each part is self-contained. Run a part, open it as a Live Script (right-click, "Open as Live
Script"), or publish it:

```matlab
publish('tutorial/NuGA_Tutorial_Part2.m')
```

(In `matlab -batch`, which has no display, pass `struct('figureSnapMethod', 'print')` as the publish
options.) Results that come from random inputs differ from the notebook, because MATLAB's
`RandStream` and NumPy's generators produce different streams; the deterministic results are the
same, and `tests/TutorialTest.m` checks them.

### Names: from Python to MATLAB

The mapping is mechanical. The full rules are in [PORTING_CONVENTIONS.md](PORTING_CONVENTIONS.md).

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

## Conventions

| | NuGA-MATLAB |
|---|---|
| Indices in code | from 1; harmonic, sequence and frequency numbers from 0, as in the formulas |
| Basis names in text | from 1: `e12` |
| Vectors | columns; a list of points is a matrix with one point per column |
| Frames of blades, reflection normals | columns of a matrix |
| Signals | n × T: rows are channels, columns are time samples |
| Composition | `f * g` applies `g` first |
| Outer product of blades | `a.gaOp(b)` |

**Sign of quaternions.** The quaternion types store the rotation by θ about the unit axis n as
`(cos θ/2, −sin θ/2 · n)`, the components of the rotor. This is the conjugate of the convention of
most graphics libraries. The geometry classes read a plain vector `[w; x; y; z]` with
`+ sin θ/2 · n`, the common convention, and convert `Quaternion` objects. The real part of a dual
quaternion motion has `+ sin θ/2 · n`, the usual convention for rigid motions.

## Tests and validations

```matlab
runAllTests                 % every test class in tests/
runAllTests('Tutorial')     % only the test classes whose name contains 'Tutorial'
```

The tests compare the port with NuGApy on explicit inputs. Their reference data (`tests/data_*.mat`,
`tests/data_*.json`) are produced by the Python scripts in `tools/reference/` and `tools/difftest/`,
run with NuGApy (see the header of each script). Numbers are compared to about 1e-12 relative;
kernels that NuGApy documents with a fixed summation order are compared bit for bit; results that
are not unique (eigenvector signs, bases of repeated eigenvalues) are compared through invariants.
The new packages (`LinalgTest`, `AlgebraTest`, `SymmetryTest`, `SignalsTest`) are compared with
recorded results of NuGApy and, where NuGA.NET has the same member, with the reference values that
the C# and Python libraries share. `ReflectionCountTest` checks that similitudes of isometry
matrices have the smallest number of reflections. `CalculusTest`, `CalculusSpacesTest`,
`GeometryCalculusTest`, `EstimationTest`, `LinearFiltersTest`, `StateFiltersTest`,
`ReadyFiltersTest`, `SymmetricFiltersTest` and `RobustFiltersTest` compare the calculus and the
filters with 189 recorded cases of NuGApy 0.11.0. `OutermorphismTest`, `FormTest` and `IntegrationTest` compare the linear maps, the forms and the integrals with the
reference values that all five libraries share. All tests of version 0.13.1 passed in
MATLAB. The additions of versions 0.14.0 and 0.15.0 were tested with GNU Octave, so please run `runAllTests` once in MATLAB. Some validation test classes run for a few minutes
each.

### Validations

`nuga.validations.runValidations` is the port of `python -m nuga.validations`: the same suite names,
the same options (`'Trials'`, `'Seed'`, `'Min'`, `'Max'`, `'AllLines'`) and the same summary lines.
It returns the number of failures (the Python CLI exits with status 1 when it is not zero).

```matlab
nuga.validations.runValidations()                          % list the names
nuga.validations.runValidations('witt-space', 'Trials', 100, 'Min', 2, 'Max', 6)
nuga.validations.runValidations('pseudo-euclidean', 'Trials', 1000, 'Min', 4, 'Max', 4)
```

A suite runs its benchmarks over random spaces and dimensions and flags a result line when its
maximum error exceeds the display tolerance (1e-6 for the space, subspace, bivector and similitude
suites, 1e-7 for the others, as in NuGApy). Some benchmarks also fail in NuGApy itself; they are
listed in `PYTHON_FINDINGS.md`. Each suite also has a static entry point of its own:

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

The oracle suites use variable-precision arithmetic of the Symbolic Math Toolbox as the reference.
`vpa` is much slower than NuGApy's mpmath: an oracle trial takes 5 to 20 s (about 30 times the
Python time), so run the oracles with few trials, e.g.
`nuga.validations.runValidations('spaces-oracle', 'Trials', 5, 'Max', 3)`.

### Reference data

The Python scripts in `tools/` regenerate the reference data of the tests from NuGApy. They need
NuGApy and its Python environment, but running the tests does not. They assume `NuGA-MATLAB` next to
a folder `NuGApy` with version 0.15.0 and a Python 3.13 environment (NuGApy uses `math.fma`) where
`nuga` is importable. The header of each script gives its command line.

## Documentation

| Document | Contents |
|---|---|
| `help nuga.<Class>`, `help NuGA-MATLAB` | The help of each class, and the list of the main classes ([Contents.m](Contents.m)) |
| [Tutorial scripts](tutorial/) | The NuGApy tutorial as MATLAB scripts, with three new parts: see [Tutorial](#tutorial) |
| [Porting conventions](PORTING_CONVENTIONS.md) | Names, layouts and decisions of the port |
| [Python findings](PYTHON_FINDINGS.md) | NuGApy behaviours found while porting |
| [Changelog](CHANGELOG.md) | The changes of each version |
| [NuGApy Math Guide](https://github.com/ga-explorer/NuGApy/blob/main/docs/NuGApy_Math_Guide.pdf) | The mathematics and the algorithms, which are the same in this port |

## Repository layout

```text
NuGA-MATLAB/
├─ +nuga/                spaces, subspaces, bivectors and similitudes of the five families,
│  │                     NumericalLinearAlgebraTolerances, PlaneExponential
│  ├─ +kernels/          fixed-order, compensated and error-free kernels (classes of static methods)
│  ├─ +algebra/          full multivectors, rotors, versors, outermorphisms, conversions
│  ├─ +outermorphisms/   linear maps between two spaces, their decompositions and generators
│  ├─ +forms/            bilinear, alternating and differential forms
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

## Background and related work

The approach is a development of Chapter 5 of Daniel Fontijne's 2007 PhD thesis *Efficient
Implementation of Geometric Algebra*
([pure.uva.nl](https://pure.uva.nl/ws/files/4375498/52687_fontijne.pdf)): the multiplicative,
factorised representation of blades and versors, with `O(n²)` storage and `O(n³)` operations. NuGA
extends it to arbitrary metrics, including degenerate ones, through the isometry group: bivector
exponentials and principal logarithms take the place of versor simplification.

The only other roughly similar implementations are [TbGAL](https://github.com/Prograf-UFF/TbGAL) and
[GeometricAlgebra.jl](https://github.com/velexi-research/GeometricAlgebra.jl). The NuGApy README
[compares all of them in detail](https://github.com/ga-explorer/NuGApy#comparison-with-related-multiplicative-implementations).

**Relationship to NuGApy.** NuGA-MATLAB ports NuGApy 0.15.0. NuGApy is the reference: where the port
and NuGApy differ on the same deterministic input, the port is wrong. The MATLAB-specific choices
(1-based indices, an emulated fused multiply-add, `RandStream` instead of NumPy generators, error
identifiers) are documented in [PORTING_CONVENTIONS.md](PORTING_CONVENTIONS.md). Results that are
mathematically not unique, such as the signs of singular vectors, may legitimately differ between
NumPy's and MATLAB's LAPACK calls.

[PYTHON_FINDINGS.md](PYTHON_FINDINGS.md) lists the NuGApy behaviours found while porting: benchmarks that fail in NuGApy itself, missing or inconsistent argument checks, and results that depend on LAPACK rounding. The port reproduces them as they are; they are candidates for review in NuGApy.

The new packages are not line-by-line ports. They have the same names and give the same results, but
their code works on whole matrices and pages, and their data layout is the one that suits MATLAB.

## Citation

If you use NuGA-MATLAB in academic or scientific work, please cite the Zenodo archive of NuGApy,
https://doi.org/10.5281/zenodo.25012349:

> Ahmad Hosny Eid. (2026). *NuGApy: Numerical geometric algebra for Python — over real quadratic spaces of any signature* (v0.15.0). Zenodo. https://doi.org/10.5281/zenodo.25012349

```bibtex
@software{nugapy_25012349,
  author       = {Hosny Eid, Ahmad},
  title        = {NuGApy: Numerical geometric algebra for Python — over real quadratic spaces of any signature},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v0.15.0},
  doi          = {10.5281/zenodo.25012349},
  url          = {https://doi.org/10.5281/zenodo.25012349}
}
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Ahmad Hosny Eid.
