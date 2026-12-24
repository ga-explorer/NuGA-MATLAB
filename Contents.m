% NuGA-MATLAB: numerical geometric algebra over real quadratic spaces of any signature
% Version 0.6.2 (MATLAB port of NuGApy 0.6.2) 24-Dec-2026
%
% Put this folder on the path; the classes are in the package nuga (+nuga).
%
% Tolerances and plane exponentials (package nuga)
%   nuga.NumericalLinearAlgebraTolerances - Tolerance set used by every space (Zero, Geometric, Equivalence, ...).
%   nuga.PlaneExponential                 - The exponential of a 2-blade generator in any metric.
%   nuga.PlaneExponentialKind             - How PlaneExponential.analyze writes the exponential.
%   nuga.QuadraticSpaceMetricMatrixKind   - How a quadratic space stores its metric matrix.
%   nuga.QuadraticSpaceBasisSpecs         - Labels of a display basis, with text and LaTeX output (e_o, e_inf, ...).
%
% Grassmann family: the identity-metric engine (package nuga)
%   nuga.GrassmannSpace         - Grassmann space of dimension n, metric M = I.
%   nuga.GrassmannSubspace      - Weighted k-dimensional subspace (blade) of a Grassmann space.
%   nuga.GrassmannBivector      - Bivector of a Grassmann space.
%   nuga.GrassmannSimilitude    - Similitude of a Grassmann space: reflection normals and a scale.
%
% Generic quadratic layer (package nuga)
%   nuga.QuadraticSpaceBase     - Representation-independent part of a quadratic space.
%   nuga.QuadraticSpace         - Generic layer of the Euclidean, Canonical, Sylvester and Witt spaces.
%   nuga.QuadraticSubspace      - Blade of a quadratic space with a symmetric metric M.
%   nuga.QuadraticBivector      - Bivector of a quadratic space (generator L = C*M).
%   nuga.QuadraticSimilitude    - Scaled product of metric reflections.
%
% Euclidean family, M = I (package nuga)
%   nuga.EuclideanQuadraticSpace - Euclidean quadratic space.
%   nuga.EuclideanSubspace       - Blade of a Euclidean space.
%   nuga.EuclideanBivector       - Bivector of a Euclidean space.
%   nuga.EuclideanSimilitude     - Similitude of a Euclidean space.
%
% Canonical family, M = diag(eta), eta in {-1, 0, +1} (package nuga)
%   nuga.CanonicalQuadraticSpace - Diagonal metric of any signature, degenerate allowed.
%   nuga.CanonicalSubspace       - Blade of a canonical space.
%   nuga.CanonicalBivector       - Bivector of a canonical space.
%   nuga.CanonicalSimilitude     - Similitude of a canonical space.
%
% Sylvester family, M = Q*diag(s.*eta)*Q' (package nuga)
%   nuga.SylvesterQuadraticSpace - General symmetric metric through its inertia factorisation.
%   nuga.SylvesterSubspace       - Blade of a Sylvester space.
%   nuga.SylvesterBivector       - Bivector of a Sylvester space.
%   nuga.SylvesterSimilitude     - Similitude of a Sylvester space.
%
% Witt family, signature (p, q) as null pairs and a definite tail (package nuga)
%   nuga.WittQuadraticSpace     - Non-degenerate metric of signature (p, q) in the Witt basis.
%   nuga.WittSubspace           - Blade of a Witt space.
%   nuga.WittBivector           - Bivector of a Witt space.
%   nuga.WittSimilitude         - Similitude of a Witt space.
%
% Kernels (package nuga.kernels, classes of static methods)
%   nuga.kernels.Utils          - Fixed lane-order and compensated dot products and sums, eigh, pinv, lstsq.
%   nuga.kernels.Accuracy       - Error-free transforms (twoSum, twoProduct), Dot2, versor kernels.
%   nuga.kernels.Linalg         - Real Schur forms, skew exponentials and logarithms, Procrustes maps.
%   nuga.kernels.Reflections    - Factorisation of an isometry into reflections.
%   nuga.kernels.DeterminantData - Determinants as mantissa and exponent, without overflow.
%   nuga.kernels.OrthogonalMatrixDecomposition - Invariant planes and logarithms of orthogonal matrices.
%
% Full multivectors (package nuga.algebra; one object holds N multivectors)
%   nuga.algebra.GeometricAlgebra - A metric plus the factories of its multivectors.
%   nuga.algebra.Multivector      - Sparse multivectors with all products, inverses, duals and functions.
%   nuga.algebra.Rotor            - Even unit versors; also ScalingRotor and Versor.
%   nuga.algebra.Outermorphism    - Extension of a linear map to all grades; also LinearMap and MapSequence.
%   nuga.algebra.Projector        - Projection on a blade; also Reflector and BladeSubspace.
%   nuga.algebra.VectorFrame      - Lists of vectors, reciprocal frames; also GramSchmidtFrame.
%   nuga.algebra.ConformalSpace   - A small conformal model on multivectors.
%   nuga.algebra.BivectorAlgorithms - Invariant planes and exponentials of bivectors.
%   nuga.algebra.Convert          - To and from subspaces, bivectors and similitudes.
%   nuga.algebra.Basis            - Basis blades as bit masks, and the signs of their products.
%
% Rotations and linear maps (package nuga.linalg)
%   nuga.linalg.Quaternion        - N quaternions as rotors of 3-D space.
%   nuga.linalg.DualQuaternion    - N rigid motions, points, lines or planes of 3-D space.
%   nuga.linalg.PlanarRotation    - Rotation in one plane of R^n.
%   nuga.linalg.HyperplaneReflection, nuga.linalg.DirectionalScaling - Other elementary maps.
%   nuga.linalg.MapSequence       - Maps applied in turn, and factorizations of matrices into them.
%
% Operators that commute with a symmetry (package nuga.symmetry; signals are N x T)
%   nuga.symmetry.Groups          - Named groups: cyclic shifts, quarter turn, rotations, time shifts, ...
%   nuga.symmetry.Operators       - Projection on a symmetry class and the distance rho from it.
%   nuga.symmetry.OperatorClass, nuga.symmetry.Commutant - The class, its basis and its dimension.
%   nuga.symmetry.Transforms      - Unitary DFTs over channels and time, analytic signals.
%   nuga.symmetry.SequenceTransform, ClarkeTransform, SparseSequenceRealization - Symmetrical components.
%   nuga.symmetry.CirculantOperator, ConvolutionOperator, SteeredConvolution - Equivariant operators.
%   nuga.symmetry.DftCartanStructure, SpinLift, RealifiedDftRotor - The DFT as a rotation.
%   nuga.symmetry.Polarization, PolarizedHarmonicSpectrum, TimeFrequency - Ellipses and circles in signals.
%   nuga.symmetry.Passivity, MemorylessPassivity, BalancedStability - Certificates from a symmetry.
%
% Vector signals (package nuga.signals; signals are n x T)
%   nuga.signals.VectorSignals      - Vector-valued convolution and Fourier transforms.
%   nuga.signals.PolarDecomposition - Lengths, angles and rotation planes of the samples.
%
% Converters (package nuga.converters)
%   nuga.converters.WittMetricConverter           - Exact Witt <-> canonical <-> Sylvester coordinates.
%   nuga.converters.SymmetricToInertiaConverter   - Sylvester space to its inertia form diag(+1, -1, 0).
%   nuga.converters.SymmetricToDiagonalConverter  - Sylvester space with eigenvalues in {-1, 0, +1} to canonical.
%   nuga.converters.SymmetricToEuclideanConverter - Sylvester space with unit eigenvalues to Euclidean.
%   nuga.converters.BilinearSpaceConverter        - Linear change of coordinates between Sylvester spaces.
%
% Geometry (package nuga.geometry)
%   nuga.geometry.PGaGeometricSpace          - Projective GA over a Galilean space: points, planes, motors.
%   nuga.geometry.CanonicalCGaGeometricSpace - Conformal GA in the canonical layout (e1..en, e+, e-).
%   nuga.geometry.WittCGaGeometricSpace      - Conformal GA in the Witt layout (eo, -einf, e1..en).
%   nuga.geometry.CGaGeometricSpaceCore      - Shared CGA encoders, decoders, predicates and versors.
%   nuga.geometry.CGaBladeComponents         - Decoded CGA blade: kind, attitude, centre, squared radius.
%   nuga.geometry.CGaBladeKind               - Kind of a CGA blade: DIRECTION, TANGENT, FLAT, ROUND.
%   nuga.geometry.AffineSubspace             - Affine flat: origin plus a Euclidean linear subspace.
%   nuga.geometry.DualQuaternion             - Dual quaternion of a rigid motion (scalar class of the motors).
%   nuga.geometry.ConformalRounds            - Accurate centres and radii of rounds and tangents.
%
% Validations (package nuga.validations; entry points of the NuGApy suites)
%   runValidations                                                     - python -m nuga.validations: run any suite by name.
%   GrassmannSpaceAccuracyEvaluator.runFullBenchmarks                  - grassmann.
%   <Family><Kind>AccuracyEvaluator.runFullBenchmarks                  - {euclidean,canonical,sylvester,witt}-{space,subspace,bivector,similitude}.
%   PseudoEuclideanAccuracyEvaluator.runPseudoEuclidean                - pseudo-euclidean.
%   WittSpaceRobustnessEvaluator                                       - witt-robustness (runFullEvaluation per signature).
%   RotorPipelineTracer.trace                                          - rotor-tracer.
%   WittMetricConverterValidations.validateAll                         - witt-converter.
%   EuclideanValidations.validateAll                                   - euclidean-validations.
%   QuadraticSpaceValidations.validateAll                              - quadratic-space-validations.
%   WittMetricQuadraticValidations.runWittMetricQuadratic              - witt-metric-quadratic.
%   EuclideanMetricQuadraticValidations.runEuclideanMetricQuadratic    - euclidean-metric-quadratic.
%   Quadratic<Kind>s<Reference>AccuracyEvaluator.runCross<Kind>s<Reference> - cross-{spaces,subspaces,bivectors,similitudes}-{witt,euclidean}.
%   {Spaces,Subspaces,Bivectors,Similitudes}AccuracyEvaluator.runFullBenchmarks - *-oracle (Symbolic Math Toolbox).
%   CGaGeometricSpaceValidations.runCgaGeometricSpaceValidations       - cga-geometric-space-validations.
%   CanonicalCGaValidations.runCanonicalCgaValidations                 - canonical-cga-validations.
%   CanonicalCGaAccuracyEvaluator.runCanonicalCgaAccuracy              - canonical-cga-accuracy.
%   WittCGaAccuracyEvaluator.runWittCgaAccuracy                        - witt-cga-accuracy.
%   CGaImplementationComparisonEvaluator.runCgaComparison              - cga-comparison.
%
% Tests and tutorial
%   runAllTests                 - Run the matlab.unittest suite in tests/ (optionally filtered by name).
%   tutorial/NuGA_Tutorial.m    - The tutorial (Parts 1-9 in tutorial/NuGA_Tutorial_Part<k>.m).
%
% See README.md, CHANGELOG.md, PORTING_CONVENTIONS.md and PYTHON_FINDINGS.md.
