%% NuGA Tutorial, Part XI: Kalman filters
% Sections 64-70 of the NuGA-MATLAB tutorial. This part has no counterpart in
% the NuGApy notebook. See |NuGA_Tutorial.m| for the contents and the
% conventions.
%
% The filters of |nuga.filtering| are handle classes: |update| and |predict|
% change the filter. The error of a motor is a bivector, so every estimate of
% a pose is again a motor.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part11'))));
end

%% 64. Linear filters
% A covariance is stored as a square root, together with the directions about
% which nothing is known. No large number stands for a missing start value.
fprintf('--- linear filters ---\n');

walk = nuga.filtering.LinearKalmanFilter([0; 0], nuga.filtering.Covariance.unknownIn(2));
walk.update(3, [1 0], 1);                                   % a position with the variance 1
walk.predict([1 0.1; 0 1], 0);
walk.update(3.2, [1 0], 1);
walkMean = walk.Mean;                                       % [3.2; 2]
fprintf('position %.4f, velocity %.4f\n', walkMean);

golden = nuga.filtering.FilterStep(1, 1, 1, 1).steadyState();
goldenVariance = golden.Prediction.matrix();
fprintf('steady variance of a random walk: %.6f\n', goldenVariance);

% One update is a projection in a space with an axis for each source of uncertainty.
g = nuga.filtering.UpdateGeometry([1; 0], diag([2 1]), 1.6, [1 0], 0.5);
E = g.errorVectors();
geometryError = norm(E' * E - g.estimate().Covariance.matrix());
fprintf('the error vectors give the covariance to %.1e\n', geometryError);

%% 65. Nonlinear functions
% |KalmanFilter| computes the derivatives of your functions. The modes are
% |'iterated'| (the default), |'singleStep'|, |'invariant'|, |'unscented'| and
% |'quadrature'|. The function gets a |VectorTangent|; |x.components()| gives its
% numbers as a cell array of |ScalarJet| objects.
fprintf('--- nonlinear functions ---\n');

s = nuga.filtering.VectorStates(2);
range = nuga.filtering.KalmanFilter(nuga.filtering.Gaussian(s, [3; 4], 0.1));
range.update(nuga.filtering.StateMeasurement(@(x) sqrt(x.normSquared()), 5.2, 0.01));
rangeMean = range.Mean;
fprintf('estimate [%.6f %.6f]\n', rangeMean);

%% 66. A moving body
% The state is a motor of PGA. The covariance has the coordinates of the
% position and then of the angles.
fprintf('--- a moving body ---\n');

pga = nuga.geometry.PGaGeometricSpace.create(3);
poses = nuga.filtering.MotorStates(pga);
body = nuga.filtering.MotorFilter(nuga.filtering.Gaussian(poses, poses.identity(), poses.covarianceOf('Linear', 1, 'Angular', 0.7)));
marks = [4 0 0 -3; 0 5 0 2; 0 0 3 1];                       % known points of the world
body.update(body.Measurements.points(marks, marks - [1; 0; 0], 0.01));      % where the body sees them
turning = [0 -0.3 0; 0.3 0 0; 0 0 0];
small = poses.covarianceOf('Linear', 0.02, 'Angular', 0.02);
body.predictVelocity(poses.changeOf('Linear', [0.5; 0; 0], 'Angular', turning), 1, small);
result = body.update(body.Measurements.points(marks(:, 1), [2.4; -0.8; 0], 0.01), 'Gate', 0.999);
pose = pga.decodeMotion(body.Mean);
position = pose.Translation;
fprintf('accepted: %d, position [%.4f %.4f %.4f]\n', result.IsAccepted, position);
fprintf('deviations: %s\n', mat2str(body.Covariance.deviations().', 3));
history = body.smooth();                                    % the path, given all measurements
fprintf('smoothed estimates: %d\n', numel(history));

%% 67. A voltage sag
% Phase a falls to 40 % at 0.1 s. The tracker follows the zero, the negative
% and the positive sequence of the three phases.
fprintf('--- a voltage sag ---\n');

time = (0:399) / 2000;
volts = [1 - 0.6 * (time >= 0.1); ones(2, 400)] .* cos(2 * pi * (50 * time - (0:2)' / 3));
tracker = nuga.filtering.PolyphaseTracker(2000, 50, 'Noise', 0.0025, 'AmplitudeNoise', 1);
live = tracker.track(volts);                                % after each sample
later = tracker.smooth();                                   % with all samples
sag = later{301};
sequences = sag.Amplitudes;                                 % [0.2; 0.2; 0.8]
fprintf('zero, negative and positive sequence: %.4f %.4f %.4f\n', sequences);
[z, P] = sag.phasePhasors(1, 1);
ellipse = nuga.filtering.UncertainEllipse(z, P);
fprintf('semi-axes %.4f and %.4f\n', ellipse.SemiMajor, abs(ellipse.SemiMinor));

%% 68. Systems with a symmetry, and safe margins
% If a system does not change when its channels change places, its filter
% splits into one small filter for each mode of the symmetry group.
fprintf('--- systems with a symmetry ---\n');

group = nuga.symmetry.Dihedral.group(6);
ring = @(a, b) a * eye(6) + b * (circshift(eye(6), 1) + circshift(eye(6), -1));
modeFilter = nuga.filtering.SymmetricKalmanFilter(group, zeros(6, 1), eye(6));
fullFilter = nuga.filtering.LinearKalmanFilter(zeros(6, 1), eye(6));
modeFilter.predict(ring(0.8, 0.05), ring(0.3, 0.1));
fullFilter.predict(ring(0.8, 0.05), ring(0.3, 0.1));
modeFilter.update((1:6)', ring(1, 0.2), 0.4);
fullFilter.update((1:6)', ring(1, 0.2), 0.4);
filterDifference = norm(modeFilter.Mean - fullFilter.Mean);
fprintf('difference from the full filter: %.1e\n', filterDifference);

margin = nuga.symmetry.StabilityMargin([-1 20; 0 -1]);
safe = margin.Margin;
fprintf('the loop is safe for perturbations up to %.6f; its eigenvalues are at -1\n', safe);

%% 69. Wrong measurements
% A robust loss gives a wrong measurement a small weight. HuberLoss limits
% its influence, and with StudentTLoss it has almost none.
fprintf('--- wrong measurements ---\n');

points = [4 0 0 -3 2; 0 5 0 2 -3; 0 0 3 1 1];               % one point in each column
seenPoints = points - [0.5; 0; 0] + 0.05 * sin((1:3)' * (1:5));
seenPoints(:, 2) = seenPoints(:, 2) + [1; -2; 1];           % the second one is wrong
poseStates = nuga.filtering.MotorStates(pga);
first = nuga.filtering.Gaussian(poseStates, poseStates.identity(), poseStates.covarianceOf('Linear', 1, 'Angular', 0.3));
lossNames = {'normal', 'Huber', 'Student t'};
losses = {[], nuga.filtering.HuberLoss(), nuga.filtering.StudentTLoss()};
positionErrors = zeros(3, 1);
for k = 1:3
    robust = nuga.filtering.MotorFilter(first, 'Loss', losses{k});
    result = robust.update(robust.Measurements.points(points, seenPoints, 0.05 ^ 2));
    place = pga.decodeMotion(robust.Mean);
    positionErrors(k) = norm(place.Translation - [0.5; 0; 0]);
    fprintf('%-10s error of the position %.3f\n', lossNames{k}, positionErrors(k));
end
pointWeights = result.Weights;
fprintf('weights of the points: %s\n', mat2str(pointWeights(:).', 3));

%% 70. Unknown noise
% A NoiseEstimate takes the place of a noise covariance. The filter improves
% it with each measurement, and fit finds the most likely noise for all data.
fprintf('--- unknown noise ---\n');

stream = RandStream('mt19937ar', 'Seed', 1);
steps = cumsum(0.2 * randn(stream, 1, 500));                % a random walk with the variance 0.04
data = steps + 0.5 * randn(stream, 1, 500);                 % the sensor has the variance 0.25
walkNoise = nuga.filtering.NoiseEstimate(1);
sensorNoise = nuga.filtering.NoiseEstimate(1);
fitted = nuga.filtering.NoiseEstimate.fit(@() runWalk(data, walkNoise, sensorNoise), {walkNoise, sensorNoise});
found = [walkNoise.matrix(); sensorNoise.matrix()];
foundDeviations = [walkNoise.varianceDeviations(); sensorNoise.varianceDeviations()];
fprintf('variances %.3f and %.3f, with the deviations %.3f and %.3f\n', found, foundDeviations);

function filter = runWalk(data, q, r)
filter = nuga.filtering.LinearKalmanFilter(0, nuga.filtering.Covariance.unknownIn(1));
for z = data
    filter.predict(1, q);
    filter.update(z, 1, r);
end
end
