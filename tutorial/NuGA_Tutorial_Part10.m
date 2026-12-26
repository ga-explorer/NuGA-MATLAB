%% NuGA Tutorial, Part X: Geometric calculus and fits
% Sections 60-63 of the NuGA-MATLAB tutorial. This part has no counterpart in
% the NuGApy notebook. See |NuGA_Tutorial.m| for the contents and the
% conventions.
%
% |nuga.calculus| differentiates functions that you write with the usual
% methods. The function is called with an object that carries its rates, so
% the derivatives are exact up to rounding and there is no step size.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part10'))));
end

%% 60. Functions of multivectors
% |nuga.calculus.Operators| has the differential along a direction, the
% derivative by a multivector or a k-vector, the vector derivative with its
% two parts (divergence and curl), the Laplacian and the adjoint.
fprintf('--- functions of multivectors ---\n');

D = nuga.calculus.Operators;
ga = nuga.algebra.GeometricAlgebra.euclidean(3);
x = ga.vector(1, 2, 2);
a = ga.vector(0, 1, 0);

slope = D.differential(@(y) y * y, x, a);                   % 2 a.x = 4
unit = D.gradient(@(y) sqrt(sp(y, y)), x);                  % x / |x|
dimensionOfSpace = D.vectorDerivative(@(y) y, x);           % 3
third = D.higherDifferential(@(y) y * y * y, x, a, 3);      % 6 a^3 = 6 e2
fprintf('d(x x)       = %s\n', slope.toString());
fprintf('grad |x|     = %s\n', unit.toString());
fprintf('del x        = %s\n', dimensionOfSpace.toString());
fprintf('d^3 (x x x)  = %s\n', third.toString());

%% 61. Functions of vectors, bivectors, blades and similitudes
% |nuga.calculus.SpaceOperators| does the same for the objects of every
% space family. The rate of a blade is the turn of its subspace together
% with the change of its weight; the rate of a versor is a bivector.
fprintf('--- functions of objects of a space ---\n');

S = nuga.calculus.SpaceOperators;
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
p = [1; 2; 3];
spin = e3.bivectorFromOuterProduct([1; 0; 0], [0; 0; 1]);
velocity = S.differential(@(b) b.exp().mapVector(p), 0.5 * spin, spin);     % the velocity of a rotated point
velocity = velocity(:);
fprintf('velocity     = [%.6f %.6f %.6f]\n', velocity);

plane = e3.subspace([1 0; 0 1; 0 0]);
target = e3.subspace([1 0; 0 1; 0 1]);
path = nuga.calculus.Geodesics.logarithm(plane, target);                    % the shortest turn
halfway = nuga.calculus.Geodesics.exponential(plane, 0.5 * path);
halfAngle = max(halfway.getPrincipalAngles(target));                        % pi / 8
fprintf('half of the angle: %.6f\n', halfAngle);

%% 62. Moving bodies and fits
% The encoders of PGA and CGA also take arguments with rates, through
% |PGaCalculus| and |CGaCalculus|. |nuga.estimation| finds the motor that
% moves points, lines, planes or spheres to others, and the flat or the round
% that is closest to some points.
fprintf('--- moving bodies and fits ---\n');

pga = nuga.geometry.PGaGeometricSpace.create(3);
moving = nuga.geometry.PGaCalculus(pga, 1);
angle = nuga.calculus.ScalarJet.fromRates(0.8, 2);          % the angle is 0.8 and grows with 2 rad/s
motor = moving.screwMotion3d([0; 0; 0], [0; 0; 1], angle, 0.3);

points = [1 0 0 1; 0 2 0 1; 0 0 3 1];
moved = zeros(3, 4);
for k = 1:4
    moved(:, k) = pga.decodePoint(motor.Value.mapSubspace(pga.point(points(:, k))));
end
fit = nuga.estimation.TransformationFit(pga, 'rigid').points(points, moved);
motion = pga.decodeMotion(fit.Transformation);
fprintf('error of the fit: %.1e, translation [%.3f %.3f %.3f]\n', max(abs(fit.Residuals(:))), motion.Translation);

t = 1:7;
circle = nuga.estimation.FittedObjects.fitRound([1 + 2 * cos(t); 2 * sin(t)], 2);
fprintf('circle: centre [%.3f %.3f], radius %.3f\n', circle.Center, circle.Radius);

%% 63. Curved surfaces
% A surface is given by coordinates or by equations. At each point the class
% gives the tangent blade, the covariant derivatives and the curvatures.
fprintf('--- curved surfaces ---\n');

e1 = ga.vector(1, 0, 0); e2 = ga.vector(0, 1, 0); up = ga.vector(0, 0, 1);
torus = nuga.calculus.VectorManifold.fromParametrization( ...
    @(u, v) (cos(v) + 3) * (cos(u) * e1 + sin(u) * e2) + sin(v) * up, 2);
q = torus.at(0.4, 0.9);
gaussian = 0.5 * q.scalarCurvature();
fprintf('Gaussian curvature %.6f, expected %.6f\n', gaussian, cos(0.9) / (3 + cos(0.9)));
