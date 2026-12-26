%% NuGA Tutorial, Part IX: Full multivectors, rigid motions and symmetry
% Sections 54-59 of the NuGA-MATLAB tutorial (a port of the NuGApy notebook).
% See |NuGA_Tutorial.m| for the contents and the conventions. Numbers that
% come from random inputs differ from the Python notebook, because MATLAB's
% |RandStream| and NumPy's generators produce different streams.
%
% The classes of this part are value classes, and most of them hold *many*
% objects in one: a multivector with N columns of coefficients, N
% quaternions, N rigid motions. One call then works on all of them, without
% a loop.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part9'))));
end

%% 54. Full multivectors
% The classes so far store a blade by a frame and a versor by reflection
% normals. |nuga.algebra| instead stores a sum of terms *coefficient x basis
% blade* of any grades. Only non-zero terms are stored. The operators are
% |*| (geometric product), |^| (outer product), |~| (reversion) and the
% vertical bar (left contraction). In MATLAB the vertical bar binds more
% weakly than + and *, so put it in parentheses.
%
% A rotor $R = \exp(\frac{\theta}{2} P)$ with a unit 2-blade $P$ acts by
% $x \mapsto R\,x\,\tilde R$. |GeometricAlgebra| also covers what
% blade-preserving code cannot: sums of different grades, their inverses, and
% the exponential of any multivector.
fprintf('--- full multivectors ---\n');

ga = nuga.algebra.GeometricAlgebra.euclidean(3);
a = ga.vector(1, 2, 0);
b = ga.vector(0, 1, 3);
c = ga.vector(1, 0, 1);
productAB = a * b;
wedgeAB = a ^ b;
contraction = a | (b ^ c);
fprintf('a b          = %s\n', productAB.toString());
fprintf('a ^ b        = %s\n', wedgeAB.toString());
fprintf('a | (b ^ c)  = %s\n', contraction.toString());
contractionHolds = isClose(contraction, c * a.sp(b) - b * a.sp(c));
isAssociative = isClose((a * b) * c, a * (b * c));
fprintf('identity holds: %d, (a b) c = a (b c): %d\n', contractionHolds, isAssociative);

I3 = ga.pseudoscalar();
squareI3 = scalarPart(I3 * I3);
inverseOnePlusI = inverse(1 + I3);
fprintf('I^2 = %g, (1 + I)^-1 = %s\n', squareI3, inverseOnePlusI.toString());

R = nuga.algebra.Rotor.fromAngle(pi / 3, ga.bladeTerm([2, 1]));          % turns e1 towards e2
rotatedE1 = R.mapVectors([1; 0; 0]);
rotorAngle = R.angleAndPlane();
fprintf('R e1 ~R      = [%.4f; %.4f; %.4f], angle of R = %.6f\n', rotatedE1, rotorAngle);

f = nuga.algebra.Outermorphism(ga, [2 1 0; 0 1 0; 0 0 3]);
mapsOuterProduct = isClose(f.apply(a ^ b), f.apply(a) ^ f.apply(b));
determinantF = f.determinant();
fprintf('f(a ^ b) = f(a) ^ f(b): %d, det f = %g\n', mapsOuterProduct, determinantF);

%%
% *Many multivectors at once.* An object can hold N multivectors over the same
% basis blades. A rotor times 1000 vectors is one product.
rs = RandStream('mt19937ar', 'Seed', 5);
points = randn(rs, 3, 1000);
X = ga.vectors(points);                        % one object with 1000 columns
rotor = R.Multivector;
Y = rotor * X * ~rotor;
rotatesAll = norm(Y.toArray(3)) > 0 && norm(Y.toVector(3) - R.mapVectors(points), 'fro') < 1e-12;
fprintf('%d vectors rotated in one product: %d\n', X.Count, rotatesAll);

%%
% A bivector of $R^6$ splits into commuting planes, so its exponential is a
% product of simple rotors.
e6 = nuga.algebra.GeometricAlgebra.euclidean(6);
B = e6.randomKVector(rs, 2);
planes = nuga.algebra.BivectorAlgorithms.invariantPlanes(B);
fprintf('weights of the planes: %s\n', sprintf('%.4f ', [planes.W]));
planeExponentials = cell(1, numel(planes));
for k = 1:numel(planes)
    planeExponentials{k} = exp(planes(k).W * (e6.vectors(planes(k).U1) ^ e6.vectors(planes(k).U2)));
end
splitsExp = isClose(e6.geometricProduct(planeExponentials), exp(B), 1e-10, 1e-12);
fprintf('exp(B) = product of the plane exponentials: %d\n', splitsExp);

%% 55. Multivectors in a general metric and conversions
% The coefficients refer to the outer-product basis
% $e_{i_1}\wedge\cdots\wedge e_{i_k}$ in the coordinates of a space, also when
% its metric is not diagonal. The product then follows from
% $e_i X = e_i \wedge X + e_i \rfloor X$. In the Witt layout, for example, a
% null pair gives $e_1 e_2 = 1 + e_1 \wedge e_2$.
%
% Subspaces, bivectors and similitudes convert to multivectors and back. A
% similitude acts as the twisted sandwich $x \mapsto V \hat x V^{-1}$ of its
% versor $V = n_1 n_2 \cdots$.
fprintf('--- general metrics and conversions ---\n');

witt21 = nuga.WittQuadraticSpace.fromSignature(2, 1);
alg = nuga.algebra.GeometricAlgebra.fromSpace(witt21);
nullPairProduct = alg.basisVector(1) * alg.basisVector(2);
nullSquare = alg.basisVector(1) * alg.basisVector(1);
fprintf('e1 e2 = %s, e1 e1 = %s\n', nullPairProduct.toString(), nullSquare.toString());

rs = RandStream('mt19937ar', 'Seed', 7);
blade = witt21.randomSubspace(2, rs);
Bw = witt21.randomBivector(rs);
S = witt21.similitudeFromBivector(Bw);
Rw = exp(0.5 * nuga.algebra.Convert.fromBivector(Bw, alg));              % the rotor of the same isometry
Xw = nuga.algebra.Convert.fromSubspace(blade, alg);
image = nuga.algebra.Convert.fromSubspace(S.mapSubspace(blade), alg);
rotorAgrees = isClose(Rw * Xw * ~Rw, image, 1e-10, 1e-11);
V = nuga.algebra.Convert.fromSimilitude(S, alg);
versorAgrees = isClose(V * Xw * inverse(V), image, 1e-10, 1e-11);
back = nuga.algebra.Convert.toSimilitude(V, witt21);
similitudeReturns = norm(back.getSimilarityMatrix() - S.getSimilarityMatrix(), 'fro') < 1e-10;
bladeBack = nuga.algebra.Convert.toSubspace(Xw, witt21);
bladeReturns = bladeBack.isSameSpan(blade);
fprintf('rotor exp(B/2) maps the blade as the similitude does: %d\n', rotorAgrees);
fprintf('versor of the reflection normals, too: %d\n', versorAgrees);
fprintf('and back to a similitude: %d\n', similitudeReturns);
fprintf('blade to multivector to blade: %d\n', bladeReturns);

%%
% The conformal point in the null basis $(e_o, e_1, e_2, e_3, e_\infty)$:
specs = nuga.QuadraticSpaceBasisSpecs.cga(5);
cga3 = nuga.geometry.CanonicalCGaGeometricSpace.create(3);
conformalPointText = specs.toText(cga3.point([1; 2; 3]), 1e-12);
fprintf('point (1, 2, 3): %s\n', conformalPointText);

%% 56. Quaternions, dual quaternions and screw motions
% |nuga.linalg| holds rotations and rigid motions of three-dimensional space.
% A unit quaternion stands for the right-handed rotation by $\theta$ about $n$
% with $w = \cos\frac{\theta}{2}$ and vector part $-\sin\frac{\theta}{2}\,n$,
% the components of the rotor. (Many libraries use the opposite sign of the
% vector part.) |a.then(b)| applies |a| first.
%
% A dual quaternion stands for a rigid motion, which by Chasles' theorem is a
% screw: a rotation about a line and a translation along it. |sclerp|
% interpolates along this screw at constant speed. The CGA and PGA spaces
% accept both kinds of objects.
fprintf('--- quaternions and screws ---\n');

q = nuga.linalg.Quaternion.fromAxisAngle([0; 0; 1], pi / 2);
quarterTurn = q.rotate([1; 0; 0]);
fprintf('rotate e1 by 90 degrees about z: [%g; %g; %g]\n', round(quarterTurn, 12));
p = nuga.linalg.Quaternion.fromAxisAngle([1; 0; 0], 0.4);
qThenP = q.then(p);
compositionMatrix = qThenP.toMatrix();
compositionAgrees = norm(compositionMatrix - p.toMatrix() * q.toMatrix()) < 1e-14;
fprintf('q.then(p) = matrix product: %d\n', compositionAgrees);

startMotion = nuga.linalg.DualQuaternion.identity();
endRotation = nuga.linalg.Quaternion.fromAxisAngle([0; 0; 1], 0.9 * pi);
endMotion = nuga.linalg.DualQuaternion.motion([1; 1; 2], endRotation);
screw = endMotion.screwParameters();
fprintf('axis [%g; %g; %g], angle %.4f, pitch %.4f, point on the axis [%.4f; %.4f; %.4f]\n', ...
    screw.Axis, screw.Angle, screw.Pitch, screw.Point);

x0 = [2; 0; 0];
motor = cga3.motorFromDualQuaternion3d(endMotion);
motorImage = cga3.decodeIpnsHyperSphereCenter(motor.mapSubspace(cga3.point(x0)));
endPoint = endMotion.transformPoints(x0);
motorAgrees = norm(motorImage - endPoint) < 1e-12;
fprintf('the CGA motor agrees: %d\n', motorAgrees);

%%
% |sclerp| takes all parameter values in one call and returns 60 motions in one
% object:
motions = startMotion.sclerp(endMotion, linspace(0, 1, 60));
path = motions.transformPoints(x0);            % 3 x 60
axisEnds = screw.Point + screw.Axis * [0, 2.2];
figure('Name', 'Screw motion');
plot3(path(1, :), path(2, :), path(3, :), 'LineWidth', 2);
hold on;
plot3(axisEnds(1, :), axisEnds(2, :), axisEnds(3, :), '--', 'Color', [0.5 0.5 0.5]);
plot3(path(1, [1, end]), path(2, [1, end]), path(3, [1, end]), 'k.', 'MarkerSize', 16);
hold off; grid on; axis equal; view(40, 25);
xlabel('x'); ylabel('y'); zlabel('z');
legend({'screw interpolation', 'screw axis'}, 'Location', 'northwest');
title('A point moved along a screw');

%% 57. Operators that commute with a symmetry
% |nuga.symmetry| works with operators on signals. A signal with N channels and
% T samples is an N x T matrix here: channels are rows and time runs along the
% columns. (NuGApy stores the transposed array, so |x(:)| is the same vector
% in both.) For a symmetry group $G$, the class $A(G)$ holds all real-linear
% operators that commute with $G$. The group average is the orthogonal
% projection on this class, and
%
% $$\rho_G(A) = \frac{\|A - P_G(A)\|_F}{\|A\|_F} \in [0, 1]$$
%
% measures how far an operator is from it. For cyclic shifts of the phases the
% class holds the circulant (balanced) operators. Its transform is the split
% into symmetrical components, and together with time shifts it becomes the
% two-dimensional DFT over channels and time.
fprintf('--- symmetry classes ---\n');

rs = RandStream('mt19937ar', 'Seed', 11);
group = nuga.symmetry.Groups.cyclicChannelShift(3);
balanced = [2.0 0.5 0.4; 0.4 2.0 0.5; 0.5 0.4 2.0];
classDimension = nuga.symmetry.Commutant.dimension(group);
fprintf('dimension of the class: %d\n', classDimension);
levels = linspace(0, 1, 21);
noise = randn(rs, 3, 3);
rho = arrayfun(@(s) nuga.symmetry.Operators.rho(balanced + s * noise, group), levels);
rhoBalanced = rho(1);
fprintf('rho of the balanced operator: %.12g, with a random perturbation: %.4f\n', round(rhoBalanced, 12), rho(end));
nearestBalanced = nuga.symmetry.Operators.project(balanced + noise, group);
fprintf('nearest balanced operator:\n');
disp(nearestBalanced);

T = 48;
t = (0:T - 1) / T;
phase = 2 * pi * (0:2).' / 3;
phases = cos(2 * pi * t - phase) + 0.3 * cos(2 * pi * 5 * t + phase);    % 3 x 48
spectrum = abs(nuga.symmetry.Transforms.jointDft(phases));               % sequences k by harmonics m
figure('Name', 'Symmetry classes');
subplot(1, 3, 1); plot(t, phases); title('three phases'); xlabel('t / T'); grid on;
subplot(1, 3, 2); imagesc(0:11, 0:2, spectrum(:, 1:12)); axis xy; colorbar;
title('|X(k, m)|'); xlabel('harmonic m'); ylabel('sequence k');
subplot(1, 3, 3); plot(levels, rho); grid on;
title('distance from the balanced class'); xlabel('size of the perturbation'); ylabel('\rho');

%%
% The DFT is a rotation: $F = \exp(jK)$ with $K = \frac{\pi}{4}(I + R - 2H)$.
% Its powers form a one-parameter group.
dft8 = nuga.symmetry.DftCartanStructure(8);
F = nuga.symmetry.Transforms.dftMatrix(8);
half = dft8.fractionalPower(0.5);
fullPowerIsDft = norm(dft8.fractionalPower(1.0) - F) < 1e-12;
halfSquaredIsDft = norm(half * half - F) < 1e-12;
fprintf('F^1 is the unitary DFT: %d\n', fullPowerIsDft);
fprintf('F^(1/2) F^(1/2) = F: %d\n', halfSquaredIsDft);

%%
% *Vector signals.* |nuga.signals| extends products and convolution from
% numbers to vectors: a sample $x_k$ acts on another vector as the scaling by
% $|x_k|$ and the smallest rotation that takes the first axis to the direction
% of $x_k$. In the plane this is the product of complex numbers.
zx = exp(-0.1 * (0:15)) .* exp(0.7i * (0:15));
zh = exp(-0.3 * (0:7));
yPlane = nuga.signals.VectorSignals.vvConvolve([real(zx); imag(zx)], [real(zh); imag(zh)], 1.0);
zy = conv(zx, zh);
complexConvolutionAgrees = norm(complex(yPlane(1, :), yPlane(2, :)) - zy(1:size(yPlane, 2))) < 1e-12;
fprintf('in the plane, the vector convolution is the complex one: %d\n', complexConvolutionAgrees);

%% 58. Validation suites
% The package |nuga.validations| ports the NuGApy validation suites (Python
% |python -m nuga.validations <suite>|), which port the C# accuracy
% evaluators. Each suite compares the library against reference formulas
% over many random spaces and dimensions, and flags a result line when its
% maximum error exceeds the display tolerance $10^{-7}$.
%
% |nuga.validations.runValidations| runs any suite by its Python name, with
% the Python options as name-value pairs, e.g.
% |runValidations('witt-space', 'Trials', 100, 'Min', 2, 'Max', 6)|; with no
% argument it lists the names. Each suite also has a static entry point:
%
%  Python suite                     MATLAB entry point (nuga.validations.)
%  -------------------------------  -----------------------------------------------------------
%  grassmann                        GrassmannSpaceAccuracyEvaluator.runFullBenchmarks
%  {euclidean,canonical,sylvester,  <Family><Kind>AccuracyEvaluator.runFullBenchmarks,
%   witt}-{space,subspace,          e.g. WittSpaceAccuracyEvaluator.runFullBenchmarks
%   bivector,similitude}
%  pseudo-euclidean                 PseudoEuclideanAccuracyEvaluator.runPseudoEuclidean
%  witt-robustness                  WittSpaceRobustnessEvaluator(p, q, seed).runFullEvaluation
%  rotor-tracer                     RotorPipelineTracer.trace
%  witt-converter                   WittMetricConverterValidations.validateAll
%  euclidean-validations            EuclideanValidations.validateAll
%  quadratic-space-validations      QuadraticSpaceValidations.validateAll
%  witt-metric-quadratic            WittMetricQuadraticValidations.runWittMetricQuadratic
%  euclidean-metric-quadratic       EuclideanMetricQuadraticValidations.runEuclideanMetricQuadratic
%  cross-{spaces,subspaces,         Quadratic<Kind>s<Reference>AccuracyEvaluator.runCross<Kind>s<Reference>,
%   bivectors,similitudes}-         e.g. QuadraticSpacesWittAccuracyEvaluator.runCrossSpacesWitt
%   {witt,euclidean}
%  {spaces,subspaces,bivectors,     {Spaces,Subspaces,Bivectors,Similitudes}AccuracyEvaluator
%   similitudes}-oracle             .runFullBenchmarks (double-double oracles); they need the
%                                   Symbolic Math Toolbox (the library itself never does)
%  cga-geometric-space-validations  CGaGeometricSpaceValidations.runCgaGeometricSpaceValidations
%  canonical-cga-validations        CanonicalCGaValidations.runCanonicalCgaValidations
%  canonical-cga-accuracy           CanonicalCGaAccuracyEvaluator.runCanonicalCgaAccuracy
%  witt-cga-accuracy                WittCGaAccuracyEvaluator.runWittCgaAccuracy
%  cga-comparison                   CGaImplementationComparisonEvaluator.runCgaComparison
%
% |help nuga.validations.<Class>| gives the arguments of each entry point
% (dimensions, trials, seed). The result lines that fail in NuGApy itself
% fail in MATLAB too; |PYTHON_FINDINGS.md| lists them.
%
% For example (from the command line, not run here):
%
%   bad = nuga.validations.PseudoEuclideanAccuracyEvaluator.runPseudoEuclidean(2, 6, 100, 42);
%   results = nuga.validations.WittSpaceAccuracyEvaluator.runFullBenchmarks(2:5, 50, 42, false);
%   nFailed = sum(~cellfun(@(r) r.Passed, results));
%
% A small run, for one dimension and a few trials:
evaluatorResults = nuga.validations.EuclideanSpaceAccuracyEvaluator.runFullBenchmarks(3, 5, 42, false);
evaluatorPassed = cellfun(@(r) r.Passed, evaluatorResults);
fprintf('EuclideanSpaceAccuracyEvaluator, n = 3, 5 trials: %d of %d result lines pass\n', ...
    nnz(evaluatorPassed), numel(evaluatorPassed));

%% 59. API quick reference
%
%  Task                       Entry points
%  -------------------------  --------------------------------------------------------------
%  Quadratic spaces           nuga.EuclideanQuadraticSpace.euclidean(n),
%                             nuga.CanonicalQuadraticSpace.minkowski(n),
%                             nuga.CanonicalQuadraticSpace.fromSignature(p, q, r),
%                             nuga.SylvesterQuadraticSpace.sylvester(M),
%                             nuga.WittQuadraticSpace.witt(p, q)
%  Subspaces                  subspace(basis), subspaceFromPoints(points, k), vector(...),
%                             basisSubspace(i1, i2, ...)
%  Predicates                 isSameSpan, isSameOrientedSpan, isSameSubspace, contains,
%                             isOrthogonalTo, isIsoclinicTo
%  Products                   gaOp (outer), gaSp (scalar), leftContraction,
%                             rightContraction, join, meet
%  Duals and involutions      gaReverse, gaGradeInvolution, gaCliffordConjugate, gaInverse,
%                             hodgeDual, gaDual
%  Projections and distances  projectVector, reflectVector, getPrincipalAngles,
%                             getGeodesicDistance, getGapDistance
%  Interpolation and means    slerp, getKarcherMean, getFrechetVariance
%  Fitting                    subspaceFromPoints, nuga.geometry.AffineSubspace.createFromPoints,
%                             getSubspaceSphere, getAffineFlatAttitudeCenter
%  Bivectors                  bivector(C), applyExponential, expAsMatrix, commutator,
%                             killingForm, bchCombinator, slerp, mapUsing
%  Similitudes                reflection, rotation, compositeRotation, mapVector, mapSubspace,
%                             mapBivector, compose (or *), getLogarithmBivector,
%                             getEigenvectors, isInIdentityComponent
%  Converters                 nuga.converters.WittMetricConverter,
%                             SymmetricToInertiaConverter, SymmetricToDiagonalConverter,
%                             BilinearSpaceConverter
%  Projective geometry        nuga.geometry.PGaGeometricSpace.create, point, line, hyperPlane,
%                             motorFromBivector, motorInterpolate, motorLookAt3d
%  Conformal geometry         nuga.geometry.CanonicalCGaGeometricSpace.create, point,
%                             ipnsHyperSphere, ipnsHyperPlane, opnsRealRound,
%                             sphericalInversion, decode*
%  Affine geometry            nuga.geometry.AffineSubspace, createFromPoints, intersection,
%                             distanceTo, projectClamped
%  Full multivectors          nuga.algebra.GeometricAlgebra, Multivector, Rotor, Versor,
%                             Outermorphism, VectorFrame, Convert
%  Rotations and motions      nuga.linalg.Quaternion, DualQuaternion, MapSequence
%  Symmetry operators         nuga.symmetry.Operators, OperatorClass, ConvolutionOperator,
%                             PolarizedHarmonicSpectrum, Groups
%  Vector signals             nuga.signals.VectorSignals, PolarDecomposition
%  Kernels                    nuga.kernels.Utils (dot, dot2, neumaierSum, eigh, pinv, lstsq),
%                             nuga.kernels.Accuracy (twoSum, twoProduct, compensatedDot)
%  Derivatives                nuga.calculus.Operators (multivectors), SpaceOperators (objects of
%                             a space), Geodesics, VectorManifold, ScalarJet
%  Fits                       nuga.estimation.TransformationFit, FittedObjects, LeastSquares
%  Kalman filters             nuga.filtering.LinearKalmanFilter, KalmanFilter, MotorFilter,
%                             InertialFilter, PolyphaseTracker, SymmetricKalmanFilter
%  Validation                 nuga.validations.<Evaluator>.runFullBenchmarks and the
%                             suites of Section 58
%
% The MATLAB help covers every class and method: |help nuga.WittQuadraticSpace|,
% |doc nuga.geometry.CGaGeometricSpaceCore|, or |help nuga| for the package
% contents.

%% Where to go from here
% This tour has used every layer of the library:
%
% * spaces and metrics (Part I), blades and their algebra (Part II),
% * the Sylvester and Witt metric families and their converters (Part III),
% * bivectors, the Lie algebra and exponentials (Part IV), similitude
%   versors (Part V),
% * optimal maps, factorisations and spectral tools (Part VI),
% * the conformal, projective and affine models of Euclidean geometry
%   (Part VII),
% * the numerical machinery: compensated kernels, determinism and
%   tolerances (Part VIII),
% * and full multivectors, screw motions and symmetry classes (Part IX).
%
% Part X continues with derivatives and fits, and Part XI with Kalman filters.
%
% Three companions go further: the NuGApy *API Guide* (the full member
% reference of every class; the MATLAB names follow the mapping of
% |PORTING_CONVENTIONS.md|), the NuGApy *Math Guide* (the derivations and the
% error analysis behind every algorithm), and the validation suites of
% Section 58, which verify a build.
%
% A good next exercise is a problem from your own field: point-cloud
% registration (optimal frame isometries, Section 33), orientation averaging
% (Karcher means on the Grassmannian, Section 13), or rigid-body animation
% (PGA motors and |motorInterpolate|, Section 41).
