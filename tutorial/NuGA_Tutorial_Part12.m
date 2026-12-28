%% NuGA Tutorial, Part XII: Linear maps between spaces
% Sections 71-76 of the NuGA-MATLAB tutorial. This part has no counterpart in
% the NuGApy notebook. See |NuGA_Tutorial.m| for the contents and the
% conventions.
%
% An outermorphism extends a linear map x -> A x to blades by
% f(a ^ b) = f(a) ^ f(b). It is for maps between two spaces and for maps that
% are not similitudes, such as projections, stretches and cameras.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part12'))));
end

%% 71. A map between two spaces
% The input space has the signature (3, 1), and the output space is
% Euclidean.
space = nuga.CanonicalQuadraticSpace.fromSignature(3, 1, 0);
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
f = nuga.outermorphisms.Outermorphism.fromMatrix(space, [1 0 0 1; 0 2 0 0; 0 0 1 1], e3);
imageOfVector = f.mapVector([1; 2; 3; 4]);
fprintf('f(1, 2, 3, 4) = (%g, %g, %g)\n', imageOfVector);

planeOfSpace = space.subspace([1 0; 0 1; 0 1; 0 0]);
imagePlane = f.mapSubspace(planeOfSpace);
fprintf('image of a plane: grade %d, weight %.4f\n', imagePlane.Grade, imagePlane.Weight);
kernelGrade = f.kernel().Grade;
fprintf('rank %d, dimension of the kernel %d\n', f.Rank, kernelGrade);

% The adjoint moves the map to the other side of an inner product.
x = [1; 2; 3; 4];
y = [1; -1; 2];
bothSides = [e3.innerProduct(f.mapVector(x), y), space.innerProduct(x, f.adjoint().mapVector(y))];
fprintf('f(x).y = %g and x.adjoint(y) = %g\n', bothSides);

%% 72. The parts of a deformation
% A map that stretches and turns a sheet is split into its parts. The
% logarithm gives the constant velocity that produces it.
g = nuga.outermorphisms.Outermorphism.fromMatrix(nuga.EuclideanQuadraticSpace.euclidean(2), [1.2 0.5; 0 0.9]);
stretches = g.singularValueDecomposition().SingularValues;
areaFactor = g.determinant();
fprintf('stretches %.4f and %.4f, factor of the area %.4f\n', stretches, areaFactor);

parts = g.polarDecomposition();                             % first the stretch, then the isometry
turnMatrix = parts.Isometry.Matrix;
turnAngle = atan2d(turnMatrix(2, 1), turnMatrix(1, 1));
turn = parts.Isometry.toSimilitude();                       % the same turn as a versor
kinds = parts.Isometry.classify();
fprintf('turn by %.4f degrees with %d reflections, rotation: %d\n', turnAngle, turn.Count, kinds.Rotation);

velocity = g.log();
half = velocity.exp(0.5);
halfError = norm(half.Matrix * half.Matrix - g.Matrix);
fprintf('exp(trace) = %.4f, error of two halves %.1e\n', exp(velocity.trace()), halfError);

%% 73. Measurements with different weights
% The pseudoinverse uses the metric of the measurements. Here it holds the
% inverse variances of three sensors.
measured = nuga.SylvesterQuadraticSpace.sylvester(diag([100 100 1]));
sensors = nuga.outermorphisms.Outermorphism.fromMatrix(nuga.EuclideanQuadraticSpace.euclidean(2), [1 0; 1 1; 0 1], measured);
best = sensors.pseudoinverse().mapVector([1; 3; 5]);
fprintf('best estimate (%.4f, %.4f)\n', best);

%% 74. The calibration of a camera
% The corners and the face centres of a cube are seen with whole pixels. One
% corner has a wrong match. The data are simulated.
pga = nuga.geometry.PGaGeometricSpace.create(3);
imageSpace = nuga.geometry.PGaGeometricSpace.create(2);
camera = pga.pinholeCamera([800 0 320; 0 800 240; 0 0 1], eye(3), [0.1; -0.2; 6]);
[cz, cy, cx] = ndgrid([-1 1], [-1 1], [-1 1]);
cubePoints = [cx(:) cy(:) cz(:); eye(3); -eye(3)].';        % one point in each column
seen = round(camera.mapPoints(cubePoints));
seen(:, 4) = seen(:, 4) + [40; -25];

calibrated = nuga.estimation.ProjectiveMapFit(pga, imageSpace, 'Loss', nuga.filtering.StudentTLoss()).fit(cubePoints, seen);
found = calibrated.Map.cameraParameters();
fprintf('focal lengths %.1f and %.1f, position (%.3f, %.3f, %.3f)\n', found.Calibration(1, 1), found.Calibration(2, 2), found.Translation);
wrongWeight = calibrated.Weights(4);
fprintf('weight of the wrong match %.5f, deviation of a pixel %.2f\n', wrongWeight, calibrated.StandardDeviation);
originDeviations = sqrt(diag(calibrated.pointCovariance([0; 0; 0])));
fprintf('uncertainty of the image of the origin: %.2f and %.2f pixels\n', originDeviations);

%% 75. Equations, means and flows that depend on the time
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
deformation = nuga.outermorphisms.Outermorphism.fromMatrix(e3, [2 1 0; 0 1 0.5; 0 0 0.5]);
solution = deformation \ [3; 1.5; 0.5];
isometryDistance = deformation.distanceToIsometry();
fprintf('solution (%g, %g, %g), condition for areas %.3f, distance to the rotations %.4f\n', solution, ...
    deformation.conditionNumber(2), isometryDistance);

% The mean of three deformations keeps the mean of the logarithms of their volumes.
stretches3 = {diag([1.1 1 1]), diag([1 1.2 1]), diag([1 1 0.9])};
maps = cellfun(@(a) nuga.outermorphisms.Outermorphism.fromMatrix(e3, a), stretches3, 'UniformOutput', false);
meanMap = nuga.outermorphisms.Outermorphism.mean(maps, [2 1 1]);
fprintf('mean: %.4f %.4f %.4f\n', diag(meanMap.Matrix));

% The axis of a body moves on a cone, so its angular velocity changes during each step.
turning = @(t) nuga.outermorphisms.OuterDerivation.fromMatrix(e3, ...
    [0, -2, 3 * sin(5 * t); 2, 0, -3 * cos(5 * t); -3 * sin(5 * t), 3 * cos(5 * t), 0]);
coneExact = nuga.outermorphisms.OuterDerivation.magnusExp(turning, 0, 1, 200);
cone = nuga.outermorphisms.OuterDerivation.magnusExp(turning, 0, 1, 20);
coneError = norm(cone.Matrix - coneExact.Matrix);
fprintf('error with 20 steps: %.1e\n', coneError);

%% 76. Vibrations of a building
% Three floors. The masses are in tonnes and the stiffnesses in MN/m. The two
% forms have common axes, which are the modes of the vibration.
floorMass = nuga.forms.BilinearForm(e3, diag([20 20 15]));
stiffness = nuga.forms.BilinearForm(e3, [40 -20 0; -20 35 -15; 0 -15 15]);
modes = stiffness.principalAxes(floorMass);
frequencies = sqrt(1000 * modes.Values(:)) / (2 * pi);
fprintf('frequencies %.3f, %.3f and %.3f Hz\n', frequencies);

% Correlations that were measured one by one do not belong together. This is
% the nearest matrix that can be a covariance.
correlations = nuga.forms.BilinearForm(e3, [1 0.9 0.2; 0.9 1 0.9; 0.2 0.9 1]);
nearest = correlations.nearestPositive();
fprintf('signature (%d, %d, %d), first row of the nearest one: %.4f %.4f %.4f\n', correlations.signature(), nearest.Matrix(1, :));
