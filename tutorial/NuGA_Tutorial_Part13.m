%% NuGA Tutorial, Part XIII: Integrals and differential forms
% Sections 77-80 of the NuGA-MATLAB tutorial. This part has no counterpart in
% the NuGApy notebook. See |NuGA_Tutorial.m| for the contents and the
% conventions.
%
% An integration domain is an oriented curve, surface or solid, or a mesh. A
% differential form is a function that such a domain can integrate, such as a
% force along a path or a flux through a surface. The numbers are only examples.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part13'))));
end
ga = nuga.algebra.GeometricAlgebra.euclidean(3);
u1 = ga.vector(1, 0, 0);
u2 = ga.vector(0, 1, 0);
u3 = ga.vector(0, 0, 1);
origin = ga.vector(0, 0, 0);

%% 77. Lengths, areas and volumes
% The function gets the coordinates and returns a vector. Both angles of a
% torus close on themselves, so they are periodic.
torus = nuga.calculus.IntegrationDomain.fromParametrization( ...
    @(s, t) (2 + cos(t)) * (cos(s) * u1 + sin(s) * u2) + sin(t) * u3, [0 2*pi; 0 2*pi], 'Periodic', [true true]);
% The functions of this torus are simple, so a low order is exact.
torusArea = torus.measure('Order', [2 2]);
fprintf('area of the torus %.6f, exact %.6f\n', torusArea, 8 * pi^2);

% The cone from a point to a closed surface is the solid inside.
solid = torus.cone(origin).moments([], 'Signed', true, 'Order', [3 2 2]);
torusVolume = abs(solid.Mass);
fprintf('volume of the torus %.6f, exact %.6f\n', torusVolume, 4 * pi^2);

% A function with a peak needs an adaptive integral, which also has an error
% estimate.
line = nuga.calculus.IntegrationDomain.curve(@(t) t * u1, -1, 2);
peak = line.integrateAdaptive(@(x) 1 / (1e-4 + sp(x, u1)^2));
fprintf('peak %.6f, estimated error %.0e\n', peak.Value, peak.Error);

%% 78. The inertia of a body from its surface
% A steel brick, given by the triangles of its surface. The points are columns,
% and the corners of each triangle turn around the outward normal.
corners = [0 0 0 0 1 1 1 1; 0 0 1 1 0 0 1 1; 0 1 0 1 0 1 0 1] .* [0.1; 0.2; 0.3];
triangles = [1 2 4; 1 4 3; 5 7 8; 5 8 6; 1 5 6; 1 6 2; 3 4 8; 3 8 7; 1 3 7; 1 7 5; 2 6 8; 2 8 4];
surface = nuga.calculus.IntegrationDomain.mesh(ga, corners, triangles);
isClosedSurface = isempty(surface.boundary());
brick = surface.cone(origin).moments(@(x) 7850, 'Signed', true);
inertia = brick.inertia(nuga.EuclideanQuadraticSpace.euclidean(3));
principalMoments = inertia.principalAxes().Values(:);
fprintf('closed %d, mass %.2f kg, principal moments %.5f %.5f %.5f kg m^2\n', isClosedSurface, brick.Mass, principalMoments);

%% 79. Work, potential and induced voltage
% The integral of a form of degree 1 along a curve is the work of a force.
force = nuga.forms.DifferentialForm.fromComponents(ga, 1, {1, @(x) x.coefficient(2); 2, @(x) x.coefficient(1); 3, -9.81});
helix = nuga.calculus.IntegrationDomain.curve(@(t) cos(t) * u1 + sin(t) * u2 + 0.1 * t * u3, 0, pi / 4);
work = force.integrate(helix);

% The force is closed, so the work is the difference of a potential.
isConservative = force.isClosed(ga.vectors([1 0; 0 1; 0 1]));     % at two points
potential = force.potential();
endPoint = ga.vector(sqrt(0.5), sqrt(0.5), 0.025 * pi);
workFromPotential = potential.at(endPoint).evaluate() - potential.at(u1).evaluate();
fprintf('work %.5f, closed %d, difference of the potential %.5f\n', work, isConservative, workFromPotential);

% Faraday's law for a ring of 10 cm, in a magnetic field along its axis that
% falls by 50*pi T/s. By Stokes' theorem the voltage along the ring is the
% integral of the exterior derivative over the disk.
electric = nuga.forms.DifferentialForm.fromComponents(ga, 1, {1, @(x) -25 * pi * x.coefficient(2); 2, @(x) 25 * pi * x.coefficient(1)});
disk = nuga.calculus.IntegrationDomain.fromParametrization( ...
    @(r, p) r * (cos(p) * u1 + sin(p) * u2), [0 0.1; 0 2*pi], 'Periodic', [false true]);
ringVoltage = electric.integrate(disk.boundary());
diskFlux = electric.exteriorDerivative().integrate(disk);
fprintf('along the ring %.4f V, through the disk %.4f V\n', ringVoltage, diskFlux);

%% 80. The area that a three-phase voltage sweeps
% During one period the vector of three voltages runs around a closed curve in a
% plane. For equal phases the axis of the plane is (1, 1, 1) / sqrt(3). If the
% second phase drops to 80%, the area becomes smaller and the plane tilts.
drops = [1, 0.8];
sweptAreas = zeros(1, 2);
for k = 1:2
    voltage = @(t) 325 * (cos(t) * u1 + drops(k) * cos(t - 2*pi/3) * u2 + cos(t + 2*pi/3) * u3);
    period = nuga.calculus.IntegrationDomain.curve(voltage, 0, 2*pi, 'Periodic', true);
    sweptArea = period.cone(origin).directedMeasure();
    sweptAreas(k) = sweptArea.norm();
    fprintf('phase 2 at %3.0f%%: %.0f V^2\n', 100 * drops(k), sweptAreas(k));
end
