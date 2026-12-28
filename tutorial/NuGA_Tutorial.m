%% NuGA for MATLAB: The Complete Tutorial
% *Numerical geometric algebra over real quadratic spaces: the mathematics and
% the API of the |+nuga| package in one guided tour.*
%
% NuGA-MATLAB is the MATLAB port of NuGApy, the Python port of the C# NuGA
% quadratic-spaces library by Ahmad Hosny Eid. The package |+nuga| provides:
%
%  Layer                 What you get
%  --------------------  -----------------------------------------------------
%  Spaces                quadratic spaces of every supported metric: Euclidean,
%                        anti-Euclidean, semi-Euclidean, Minkowski, Lorentzian,
%                        Galilean, general symmetric (Sylvester) and Witt
%  Subspaces (blades)    weighted k-dimensional subspaces with a full geometric
%                        algebra: products, duals, projections, principal
%                        angles, fitting, interpolation on the Grassmannian
%  Bivectors             grade-2 elements with their Lie algebra, plane
%                        decompositions and exponentials by six methods
%  Similitudes           scaled versors (rotations, reflections, boosts) with
%                        logarithms and eigen-structure
%  Converters            exact coordinate changes between the Witt, canonical,
%                        Sylvester, inertia and Euclidean representations
%  Geometry              conformal geometric algebra (CGA) in canonical and Witt
%                        layouts, projective geometric algebra (PGA), affine
%                        subspaces
%  Multivectors          sums of blades of any grade in any metric, rotors,
%                        versors and outermorphisms (nuga.algebra)
%  Linear maps           quaternions, dual quaternions, planar rotations and
%                        reflections (nuga.linalg)
%  Symmetry and signals  operators that commute with a symmetry, polarization
%                        and vector-valued convolution (nuga.symmetry,
%                        nuga.signals)
%  Kernels               compensated, deterministic dot products and sums
%
% This tutorial is a port of the NuGApy notebook
% |NuGApy_Complete_Tutorial.ipynb|. It keeps the section numbers and titles of
% the notebook. It walks through the library in order of increasing
% complexity: plain spaces, blades and their algebra, bivectors and the Lie
% algebra, versors, the non-Euclidean metric families, the conformal,
% projective and affine models of Euclidean geometry, and the numerical
% machinery underneath. Each section states the mathematics briefly, then
% runs examples against the library, and draws a figure where the geometry
% can be seen.

%% Contents
% The tutorial is split into one script per part. Each script is
% self-contained: it rebuilds the objects it needs from earlier parts, so the
% parts can be run, published or opened as Live Scripts in any order.
%
% * |NuGA_Tutorial_Part1.m|, Part I: Quadratic spaces (sections 1-4)
% * |NuGA_Tutorial_Part2.m|, Part II: Subspaces (blades) (sections 5-15)
% * |NuGA_Tutorial_Part3.m|, Part III: Other metric layouts (sections 16-20)
% * |NuGA_Tutorial_Part4.m|, Part IV: Bivectors and the Lie algebra of
%   isometries (sections 21-26)
% * |NuGA_Tutorial_Part5.m|, Part V: Similitudes, rotations and reflections
%   (sections 27-32)
% * |NuGA_Tutorial_Part6.m|, Part VI: Optimal maps, factorisations and
%   spectral tools (sections 33-39)
% * |NuGA_Tutorial_Part7.m|, Part VII: Projective, conformal and affine
%   geometry (sections 40-49)
% * |NuGA_Tutorial_Part8.m|, Part VIII: Numerical machinery and errors
%   (sections 50-53)
% * |NuGA_Tutorial_Part9.m|, Part IX: Full multivectors, rigid motions and
%   symmetry (sections 54-59)
% * |NuGA_Tutorial_Part10.m|, Part X: Geometric calculus and fits
%   (sections 60-63)
% * |NuGA_Tutorial_Part11.m|, Part XI: Kalman filters (sections 64-70)
% * |NuGA_Tutorial_Part12.m|, Part XII: Linear maps between spaces
%   (sections 71-76)
% * |NuGA_Tutorial_Part13.m|, Part XIII: Integrals and differential forms
%   (sections 77-80)
%
% Section by section:
%
%  Part I     1. Metrics and spaces
%             2. Inner products, norms and null vectors
%             3. The light cone
%             4. Tolerances
%  Part II    5. Creating subspaces
%             6. Predicates and comparisons
%             7. Geometric algebra products
%             8. Involutions, inverses and duals
%             9. Join, meet and factorisation
%            10. Blade arithmetic: when is a sum of blades a blade?
%            11. Projections, reflections and rejections
%            12. Principal angles and distances
%            13. Interpolation and the Karcher mean on the Grassmannian
%            14. Constrained least squares and alignment
%            15. Fitting subspaces, flats and spheres to point clouds
%  Part III  16. Sylvester spaces: arbitrary symmetric metrics
%            17. Metric-orthogonal bases
%            18. Witt layout and the Hadamard map
%            19. Null vectors in the Witt plane
%            20. Converters between representations
%  Part IV   21. Bivector coefficients and generators
%            22. The Lie bracket, the Killing form and BCH
%            23. Simple bivectors, planes and Pfaffians
%            24. Exponentials: six routes to the same isometry
%            25. Interpolating and transporting bivectors
%            26. Bivector method summary
%  Part V    27. Reflections, rotations and composition
%            28. Acting on vectors, subspaces and bivectors
%            29. Identity component, logarithms and eigen-structure
%            30. Eigenvalues of similitudes
%            31. Scaled versors and versors from matrices
%            32. Lorentz boosts and relativistic velocity addition
%  Part VI   33. Optimal frame rotations (orthogonal Procrustes)
%            34. Isometries of the Minkowski plane
%            35. Factorisation into reflections
%            36. Exponential image and logarithms
%            37. A degenerate logarithm: the Galilean shear
%            38. Spectral tools: eigenspaces, Jordan blocks and metric
%                orthogonality
%            39. Random objects and determinism
%  Part VII  40. PGA points, lines, planes and incidence
%            41. Motors: rigid motions, logarithms, interpolation and dual
%                quaternions
%            42. Forward kinematics of a planar two-link arm
%            43. CGA points, circles and spheres
%            44. Classification and decoding
%            45. Versors: the conformal group
%            46. Moebius geometry: the inversion image of a line
%            47. Screw motions and interpolation of versors
%            48. Witt layout compared with the canonical layout
%            49. Affine subspaces
%  Part VIII 50. Error-free transforms and compensated kernels
%            51. Determinism
%            52. Performance
%            53. Errors and how to read them
%  Part IX   54. Full multivectors
%            55. Multivectors in a general metric and conversions
%            56. Quaternions, dual quaternions and screw motions
%            57. Operators that commute with a symmetry
%            58. Validation suites
%            59. API quick reference
%  Part X    60. Functions of multivectors
%            61. Functions of vectors, bivectors, blades and similitudes
%            62. Moving bodies and fits
%            63. Curved surfaces
%  Part XI   64. Linear filters
%            65. Nonlinear functions
%            66. A moving body
%            67. A voltage sag
%            68. Systems with a symmetry, and safe margins
%            69. Wrong measurements
%            70. Unknown noise
%  Part XII  71. A map between two spaces
%            72. The parts of a deformation
%            73. Measurements with different weights
%            74. The calibration of a camera
%            75. Equations, means and flows that depend on the time
%            76. Vibrations of a building
%  Part XIII 77. Lengths, areas and volumes
%            78. The inertia of a body from its surface
%            79. Work, potential and induced voltage
%            80. The area that a three-phase voltage sweeps

%% Conventions used throughout
% The MATLAB API follows the Python API name for name; |PORTING_CONVENTIONS.md|
% in the NuGA-MATLAB folder gives the complete mapping. The points that matter
% in this tutorial:
%
%  Topic             Convention
%  ----------------  ----------------------------------------------------------
%  Names             Python method get_metric_matrix -> getMetricMatrix;
%                    property metric_matrix -> MetricMatrix; classes keep
%                    their names inside the package: nuga.WittQuadraticSpace
%  Vectors           column vectors (n x 1); row vectors are accepted on input
%  Lists             a list of vectors is an n x k matrix of columns; a list
%                    of objects is a 1 x k cell array; Python None is []
%  Indices           1-based everywhere: basisSubspace(1, 2) is e1^e2
%  Objects           handle objects; compose, mapSubspace, slerp, ... return
%                    new objects; bivector methods named *InPlace change their
%                    object
%  Outer product     Python's a ^ b is a.gaOp(b) (^ is not overloaded);
%                    +, -, unary minus and scalar * and / are overloaded
%  Composition       a.compose(b) and a * b both give a o b: b acts first
%  Normals           a similitude's normals are the columns of
%                    ReflectionVectorsMatrix; the last column acts first
%  Tuples            several outputs: [sgn, logAbs] = B.pfaffian()
%  Angles            radians
%  Random numbers    pass a RandStream, e.g.
%                    RandStream('mt19937ar', 'Seed', 2026)
%  Errors            error identifiers nuga:<PythonError>, e.g.
%                    nuga:ValueError, nuga:RuntimeError
%
% *Random examples.* The notebook draws its random inputs from NumPy
% generators; this port draws them from MATLAB |RandStream| objects with the
% same seeds. The two streams differ, so every number that comes from a
% random input differs from the Python notebook. The deterministic examples
% give the same values in both languages (the test |tests/TutorialTest.m|
% checks this).

%% Requirements
% MATLAB R2024a or later. The library and this tutorial need no toolbox.
% The figures use base MATLAB graphics only.

%% 0. Setup
% Put the NuGA-MATLAB folder (the folder that contains |+nuga|) on the MATLAB
% path. The package is then reached as |nuga.ClassName|, or with
% |import nuga.*|. This tutorial always writes the full name.
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial'))));
end
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
disp(e3)

%%
% Every random example uses a |RandStream| with a fixed seed, passed
% explicitly to the library, so the tutorial is reproducible in MATLAB:
rs = RandStream('mt19937ar', 'Seed', 2026);
x = e3.randomVector(rs);
fprintf('a random vector blade (weight uniform in [-1, 1]): %s\n', x.toString());

%%
% The parts can be run one after the other:
%
%   for part = 1:12
%       run(sprintf('NuGA_Tutorial_Part%d', part));
%   end
