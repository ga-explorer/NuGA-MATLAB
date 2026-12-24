%% NuGA Tutorial, Part V: Similitudes, rotations and reflections
% Sections 27-32 of the NuGA-MATLAB tutorial (a port of the NuGApy notebook).
% See |NuGA_Tutorial.m| for the contents and the conventions. Numbers that
% come from random inputs differ from the Python notebook, because MATLAB's
% |RandStream| and NumPy's generators produce different streams.
%
% A *similitude* is a scaled isometry, $S = \lambda (R_1 \cdots R_k)$, a
% product of $k$ reflections $R_i$ times a scale $\lambda$. Its matrix is
% $\lambda$ times an isometry matrix, and the determinant of an isometry is
% $\pm 1$. By the *Cartan-Dieudonne* theorem, every isometry of an
% $n$-dimensional quadratic space is a product of at most $n$ reflections
% $H(n_i)$. The similitude classes store exactly that: a scale $s$
% (|ScalingFactor|) and the reflection normals (the columns of
% |ReflectionVectorsMatrix|, the *last* column acting first). A similitude
% represents
%
% $$x \mapsto s R x, \qquad R = H(n_1) H(n_2) \cdots H(n_k), \qquad H(n) x = x - \frac{2 \langle n, x \rangle_M}{\langle n, n \rangle_M}\, n ,$$
%
% with $n_1, \dots, n_k$ the columns of |ReflectionVectorsMatrix| in order,
% so that $H(n_k)$, the last column, acts first (Section 35 checks this
% order). The scale and the reflection count control the group-theoretic
% invariants: $\det = s^n (-1)^k$ (|IsProperRotation| is true when $k$ is
% even), and the identity component also needs an even number of
% negative-norm normals (the orthochronous condition in indefinite metrics).
%
% *Composition order.* |a.compose(b)|, and the operator |a * b|, apply |b|
% first, then |a|.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part5'))));
end
rs = RandStream('mt19937ar', 'Seed', 2026);
I3 = eye(3);
e2 = nuga.EuclideanQuadraticSpace.euclidean(2);
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
mink2 = nuga.CanonicalQuadraticSpace.minkowski(2);                 % from Section 2
Bxy = e3.bivectorFromOuterProduct([1; 0; 0], [0; 1; 0]);           % from Section 21

%% 27. Reflections, rotations and composition
% For a normal $n$ in a Euclidean space, the reflection is
% $x \mapsto x - 2 \frac{n \cdot x}{n \cdot n}\, n$. Two reflections in lines
% at angles $\varphi_a$ and $\varphi_b$ compose to a rotation by
% $2 (\varphi_b - \varphi_a)$: the geometric reason why a rotation versor is
% "two half-angle reflections".
fprintf('--- two reflections compose to one rotation ---\n');

Ra = e2.reflection(lineAt(e2, 0.3));
Rb = e2.reflection(lineAt(e2, 0.9));
Rc = Rb.compose(Ra);             % applies Ra first, then Rb
Mc = Rc.getIsometryMatrix();
angleC = atan2(Mc(2, 1), Mc(1, 1));
fprintf('composition is a rotation: %s | proper: %s\n', string(Rc.isRotation()), string(Rc.IsProperRotation));
fprintf('rotation angle from the matrix: %.6f | 2(0.9 - 0.3) = %.6f\n', angleC, 2 * 0.6);
fprintf('matrix equals M_b * M_a (a applied first): %s\n', ...
    string(norm(Mc - Rb.getIsometryMatrix() * Ra.getIsometryMatrix(), 'fro') < 1e-12));
rotDirect = e2.rotation(e2.basisSubspace(1, 2), 2 * 0.6);
fprintf('rotation built directly by rotation(plane, angle) matches up to sign: %s\n', ...
    string(norm(abs(rotDirect.getIsometryMatrix()) - abs(Mc), 'fro') < 1e-12));

%%
% Reflections build everything in $\mathbf{R}^3$.
fprintf('--- reflections build everything (R^3) ---\n');

Sx = e3.similitude([1; 1; 0]);              % one reflection, mirror x + y = 0
fprintf('S(2, 0, 1) = %s\n', fmtv(Sx.mapVector([2; 0; 1])));
Hx = Sx.getIsometryMatrix();
fprintf('H^2 = I : %s  det = %g\n', string(norm(Hx * Hx - eye(3), 'fro') < 1e-12), round(det(Hx), 12));

r1 = e3.rotation(e3.subspace(I3(:, 1:2)), pi / 2);   % e1 -> e2
r2 = e3.rotation(e3.subspace(I3(:, 2:3)), pi / 2);   % e2 -> e3
r21 = r2 * r1;
fprintf('(r2 * r1) e1 = %s   (r1 first, then r2)\n', fmtv(r21.mapVector([1; 0; 0])));
fprintf('r1: primary angle = %.12f  reflections = %d  proper = %s\n', ...
    r1.getPrimaryRotationAngle(), r1.Count, string(r1.IsProperRotation));
% r1 * r1 is a rotation by pi (e1 -> -e1), and r1^4 is the identity.
r11 = r1 * r1;
r1111 = r1 * r1 * r1 * r1;
fprintf('(r1 * r1) e1 = %s   (rotation by pi)\n', fmtv(r11.mapVector([1; 0; 0])));
fprintf('(r1 * r1 * r1 * r1) e1 = %s   (four quarter-turns: identity)\n', fmtv(r1111.mapVector([1; 0; 0])));

comp = e3.compositeRotation({e3.subspace(I3(:, 1:2)), pi / 3}, {e3.subspace(I3(:, 2:3)), pi / 4});
fprintf('composite rotation e1 -> %s\n', fmtv(comp.mapVector([1; 0; 0])));

%%
% A triangle reflected in mirror a, then in mirror b: the result is the
% rotation of the triangle by twice the angle between the mirrors.
tri = [0.2, 0; 1.8, 0.4; 0.9, 1.6; 0.2, 0]';          % closed triangle, columns = points
afterA = Ra.mapColumnVectors(tri);
afterAB = Rb.mapColumnVectors(afterA);
figure('Name', 'Two reflections');
hold on;
plot([-3, 3] * cos(0.3), [-3, 3] * sin(0.3), '--', 'LineWidth', 1);
plot([-3, 3] * cos(0.9), [-3, 3] * sin(0.9), '--', 'LineWidth', 1);
plot(tri(1, :), tri(2, :), '-o', 'LineWidth', 2);
plot(afterA(1, :), afterA(2, :), '-o', 'LineWidth', 2);
plot(afterAB(1, :), afterAB(2, :), '-o', 'LineWidth', 2);
axis equal; xlim([-2.2, 2.2]); ylim([-2.2, 2.2]);
title('Two reflections compose to one rotation');
legend({'mirror a (0.3 rad)', 'mirror b (0.9 rad)', 'original', 'after reflection a', ...
    'after reflections a, then b'}, 'FontSize', 8, 'Location', 'southwest');
hold off;

%% 28. Acting on vectors, subspaces and bivectors
% A similitude with scale $\lambda$ multiplies every vector length by
% $\lambda$. It acts on every grade by the *outermorphism*: on a $k$-blade
% $A = w (q_1 \wedge \cdots \wedge q_k)$,
%
% $$S(A) = w\, s^k\, (R q_1) \wedge \cdots \wedge (R q_k),$$
%
% so $k$-volumes scale by $s^k$ (a plane by $s^2$, the pseudoscalar by
% $s^n$). Bivectors transform as $C \mapsto s^2 R C R^T$, the adjoint action
% of the group on its Lie algebra (|mapBivector|), and conjugation
% $g\, H(n)\, g^{-1} = H(g n)$ is |mapSimilitude|.
fprintf('--- the outermorphism: volumes scale by s^k ---\n');

R3 = e3.randomOrthonormalMatrix(rs);
S2 = e3.similitudeFromIsometryMatrix(R3, 2.0);
v3 = [0.5; -1; 2];
fprintf('scaling factor: %g\n', S2.ScalingFactor);
fprintf('mapVector = 2 R v: %s\n', string(norm(S2.mapVector(v3) - 2 * R3 * v3) < 1e-12));
fprintf('length ratio: %.6f\n', norm(S2.mapVector(v3)) / norm(v3));

P3 = e3.basisSubspace(1, 2);
P3Mapped = S2.mapSubspace(P3);
fprintf('plane weight before and after: %g %.6f | ratio = %.6f = 2^2\n', P3.Weight, P3Mapped.Weight, ...
    abs(P3Mapped.Weight / P3.Weight));
fprintf('mapSubspace preserves principal angles with the image of another plane: %s\n', ...
    string(norm(P3.getPrincipalAngles(e3.basisSubspace(2, 3)) - ...
    P3Mapped.getPrincipalAngles(S2.mapSubspace(e3.basisSubspace(2, 3)))) < 1e-10));

doubling = e3.identitySimilitude(2.0);
bigCube = doubling.mapSubspace(e3.pseudoscalar(1.0));
fprintf('pseudoscalar weight under scale 2: %g  (s^3 = 8)\n', round(bigCube.Weight, 6));

BxyMapped = doubling.mapBivector(Bxy);
fprintf('bivector norm scales by s^2: %g\n', round(BxyMapped.normSquared() / Bxy.normSquared(), 6));

%% 29. Identity component, logarithms and eigen-structure
% The isometries with $\det = +1$ and, in a Lorentzian metric,
% orientation-preserving time form the *identity component*. Every element
% of that component is a product of exponentials of bivectors, so it has a
% *logarithm* (a generator). A single Euclidean reflection has $\det = -1$,
% lies outside the component and has no logarithm.
%
% For a scaled rotation ($s > 0$, $R$ in the identity component) the
% logarithm $L = \log R$ is a metric-skew generator, read off the real Schur
% form in definite metrics, or obtained from a real matrix logarithm
% projected onto the metric-skew space otherwise and verified by the round
% trip $\exp L \approx R$. The *principal rotation angle* comes from the
% Schur form. Eigen-analysis of the isometry part finds the rotation planes
% (complex eigenvalue pairs $e^{\pm i\theta}$) and the *invariant bivector
% subspaces*.
fprintf('--- logarithms and eigen-structure of a rotation ---\n');

disp('log of r1 (generator matrix):');
disp(round(r1.getLogarithmMatrix(), 4) + 0);
logR1 = r1.getLogarithmBivector();
disp('as a bivector:');
disp(round(logR1.CoefficientsMatrix, 4) + 0);
fprintf('round trip exp(log R) = R: %s\n', string(norm(logR1.expAsMatrix() - r1.getIsometryMatrix(), 'fro') < 1e-12));
fprintf('in identity component : %s  has log: %s\n', string(r1.isInIdentityComponent()), ...
    string(r1.hasBivectorLogarithm()));

rot3d = e3.rotation(e3.subspace(I3(:, 1:2)), 2.0);
rot3dEigen = rot3d.getEigenvectors();               % struct array: Eigenvalue, Eigenvector
rot3dValues = sortrows([real([rot3dEigen.Eigenvalue]); imag([rot3dEigen.Eigenvalue])]')';
rot3dValues = complex(rot3dValues(1, :), rot3dValues(2, :));
fprintf('eigenvalues of 2 rad rotation: %s  (e^{+-2i} and 1)\n', ...
    strjoin(arrayfun(@(z) sprintf('%.6f%+.6fi', real(z), imag(z)), rot3dValues, 'UniformOutput', false), ', '));
invariantPlanes = rot3d.getInvariantBivectorSubspaces();
for k = 1:numel(invariantPlanes)
    fprintf('invariant plane (rotation plane) grade: %d\n', invariantPlanes{k}.SubspaceDimensions);
end

%%
% The identity component in Euclidean and Lorentzian metrics.
fprintf('--- identity component in Euclidean and Lorentzian metrics ---\n');

Rot2 = e2.rotation(e2.basisSubspace(1, 2), 0.7);
Refl2 = e2.reflection(lineAt(e2, 0.3));
fprintf('rotation in identity component: %s | reflection: %s\n', ...
    string(Rot2.isInIdentityComponent()), string(Refl2.isInIdentityComponent()));
fprintf('rotation has a logarithm: %s\n', string(Rot2.hasBivectorLogarithm()));
disp('log of the rotation (coefficients):');
disp(round(Rot2.getLogarithmBivector().CoefficientsMatrix, 4) + 0);

rapidity = 0.9;
BEta = [cosh(rapidity), sinh(rapidity); sinh(rapidity), cosh(rapidity)];
fprintf('boost is an isometry of diag(1,-1): %s\n', string(mink2.isIsometry(BEta)));
Boost = mink2.similitudeFromIsometryMatrix(BEta, 1.0);
fprintf('boost in identity component: %s\n', string(Boost.isInIdentityComponent()));
boostLog = Boost.getLogarithmMatrix();
disp('logarithm matrix:');
disp(round(boostLog, 4) + 0);
fprintf('logarithm equals rapidity * [0 1; 1 0]: %s\n', ...
    string(norm(abs(boostLog) - rapidity * [0, 1; 1, 0], 'fro') < 1e-12));

%% 30. Eigenvalues of similitudes
% For an isometry of a Euclidean space every eigenvalue has modulus 1, so the
% eigenvalues lie on the unit circle. A Lorentz boost is not Euclidean: its
% eigenvalues are $e^{\varphi}$ and $e^{-\varphi}$, real and off the circle.
Rot3 = e3.rotation(e3.basisSubspace(1, 2), 0.9);
rot3Eigen = Rot3.getEigenvectors();            % struct array: Eigenvalue, Eigenvector
boostEigen = Boost.getEigenvectors();
eigRot = [rot3Eigen.Eigenvalue];
eigBoost = [boostEigen.Eigenvalue];
fprintf('rotation eigenvalues: %s | moduli: %s\n', ...
    strjoin(arrayfun(@(z) sprintf('%.4f%+.4fi', real(z), imag(z)), eigRot, 'UniformOutput', false), ', '), ...
    fmtv(abs(eigRot), 6));
fprintf('boost eigenvalues   : %s | e^phi, e^-phi = %.6f %.6f\n', fmtv(sort(real(eigBoost)), 6), ...
    exp(rapidity), exp(-rapidity));

figure('Name', 'Eigenvalues');
phiCircle = linspace(0, 2 * pi, 300);
plot(cos(phiCircle), sin(phiCircle), 'Color', [0.7 0.7 0.7]);
hold on;
scatter(real(eigRot), imag(eigRot), 70, [0 0.45 0.74], 'filled');
scatter(real(eigBoost), imag(eigBoost), 70, [0.84 0.15 0.16], 's', 'filled');
xline(0, 'k'); yline(0, 'k');
axis equal; xlim([-2.6, 2.6]); ylim([-1.6, 1.6]);
xlabel('Re'); ylabel('Im');
title('Eigenvalues: Euclidean rotations on the circle, boosts on the real axis');
legend({'unit circle', 'rotation eigenvalues', 'boost eigenvalues'}, 'FontSize', 8, 'Location', 'northwest');
hold off;

%% 31. Scaled versors and versors from matrices
% A *scaled reflection* $s\, H(n)$ acts as
% $x \mapsto s (x - 2 \frac{\langle n, x \rangle}{\langle n, n \rangle} n)$;
% its inverse divides the scale out (|getInverse|). |isSimilarity| and
% |getSimilarityMatrix| test and extract the $A^T M A = s^2 M$ structure.
% The factorisation of an isometry into reflections is itself part of the
% API: |similitudeFromIsometryMatrix| factors, |similitudeFromSimilarityMatrix|
% accepts any $A$ with $A^T M A = s^2 M$, and |randomSimilitude| builds
% products of random reflections.
fprintf('--- scaled versors ---\n');

scaled = e3.similitude([1; 0; 0], 2.0);     % 2 * mirror in x = 0
fprintf('2 * reflection applied to (1,1,0): %s\n', fmtv(scaled.mapVector([1; 1; 0])));
fprintf('scale s = %g  inverse undoes it: %s\n', scaled.ScalingFactor, ...
    fmtv(scaled.getInverse().mapVector([-2; 2; 0])));
fprintf('is a scaled rotation: %s  is a rotation: %s\n', string(scaled.isScaledRotation()), ...
    string(scaled.isRotation()));

rsS = RandStream('mt19937ar', 'Seed', 0);
randomSim = e3.randomSimilitude(rsS, 2);              % product of 2 random reflections
fprintf('random similitude: proper = %s  log exists = %s\n', string(randomSim.IsProperRotation), ...
    string(randomSim.hasBivectorLogarithm()));
disp('its logarithm:');
disp(round(randomSim.getLogarithmMatrix(), 4) + 0);
[isSim, simSigma] = e3.isSimilarity(scaled.getSimilarityMatrix());
fprintf('similarity test of sR: [%s, %g]\n', string(isSim), simSigma);

%%
% Versors from matrices.
fprintf('--- versors from matrices ---\n');

R = r1.getIsometryMatrix();
back = e3.similitudeFromIsometryMatrix(R, 1.0);
fprintf('recovered reflections: %d  same map: %s\n', back.Count, ...
    string(norm(back.mapVector([1; 0; 0]) - r1.mapVector([1; 0; 0])) < 1e-12));

Asim = 2.0 * r1.getIsometryMatrix();               % a similarity: scale 2, rotation r1
simFromMatrix = e3.similitudeFromSimilarityMatrix(Asim);
fprintf('from similarity matrix: s = %.9f  map: %s\n', simFromMatrix.ScalingFactor, ...
    fmtv(simFromMatrix.mapVector([1; 0; 0])));

%% 32. Lorentz boosts and relativistic velocity addition
% Boosts with rapidities $\eta_1, \eta_2$ compose by adding rapidities. With
% speeds $v_i = \tanh\eta_i$, this gives the relativistic velocity addition
% law
%
% $$v = \frac{v_1 + v_2}{1 + v_1 v_2} = \tanh(\eta_1 + \eta_2),$$
%
% which never exceeds the speed of light $c = 1$. The Galilean sum
% $v_1 + v_2$ does exceed it. The *Witt boost* $\mathrm{diag}(e^t, e^{-t})$
% in null coordinates has the same eigenvalues; it is checked against the
% canonical boost through the Hadamard map.
eta1 = 0.8;
eta2 = 0.5;
Bo1 = mink2.similitudeFromIsometryMatrix(boostMatrix(eta1), 1.0);
Bo2 = mink2.similitudeFromIsometryMatrix(boostMatrix(eta2), 1.0);
BoSum = mink2.similitudeFromIsometryMatrix(boostMatrix(eta1 + eta2), 1.0);
composedBoost = Bo1.compose(Bo2).getIsometryMatrix();
fprintf('boosts compose by adding rapidities: %s\n', ...
    string(norm(composedBoost - BoSum.getIsometryMatrix(), 'fro') < 1e-12));

speed1 = tanh(eta1);
speed2 = tanh(eta2);
speedRel = (speed1 + speed2) / (1 + speed1 * speed2);
fprintf('v1 = %.6f, v2 = %.6f\n', speed1, speed2);
fprintf('relativistic: (v1+v2)/(1+v1 v2) = %.6f  vs  tanh(eta1+eta2) = %.6f\n', speedRel, tanh(eta1 + eta2));
fprintf('Galilean sum v1+v2 = %.6f (exceeds c = 1: %s)\n', speed1 + speed2, string(speed1 + speed2 > 1));

% Witt boost: diag(e^t, e^-t) preserves the null-pair form [0 1; 1 0].
MW = [0, 1; 1, 0];
tW = 0.6;
WBoost = diag([exp(tW), exp(-tW)]);
fprintf('Witt boost preserves the Witt metric: %s\n', string(norm(WBoost' * MW * WBoost - MW, 'fro') < 1e-12));
Wsp = nuga.WittQuadraticSpace.witt(1, 1);
Hw = Wsp.getHadamardMatrix();
BCan = Hw' * WBoost / Hw';
disp('canonical image of the Witt boost:');
disp(round(BCan, 4) + 0);
fprintf('canonical image is a Lorentz boost of rapidity t: %s\n', ...
    string(norm(abs(BCan) - abs(boostMatrix(tW)), 'fro') < 1e-12));
fprintf('isIsometry in the canonical Minkowski plane: %s\n', string(mink2.isIsometry(BCan)));

%%
% Velocity addition stays below $c = 1$ (dashed: the Galilean sum).
v2Grid = linspace(-0.95, 0.95, 200);
figure('Name', 'Velocity addition');
hold on;
for vFixed = [0.3, 0.6, 0.9]
    plot(v2Grid, (vFixed + v2Grid) ./ (1 + vFixed * v2Grid), 'LineWidth', 2, ...
        'DisplayName', sprintf('relativistic, v1 = %g', vFixed));
    plot(v2Grid, vFixed + v2Grid, '--', 'LineWidth', 1, 'Color', [0.5 0.5 0.5], 'HandleVisibility', 'off');
end
yline(1, 'k', 'HandleVisibility', 'off');
xlim([-1, 1]); ylim([-1.4, 1.6]); grid on;
xlabel('v2'); ylabel('composed speed');
title('Velocity addition stays below c = 1 (dashed: Galilean sum)');
legend('FontSize', 8, 'Location', 'northwest');
hold off;

%% Local functions
function s = fmtv(x, digits)
%FMTV Text of an array as a row, rounded to the given number of decimals (default 4).
if nargin < 2
    digits = 4;
end
s = mat2str(round(x(:).', digits) + 0);
end

function s = lineAt(space2, phi)
%LINEAT The line of the plane at angle phi, as a grade-1 subspace.
s = space2.subspace([cos(phi); sin(phi)]);
end

function m = boostMatrix(rapidity)
%BOOSTMATRIX The Lorentz boost [cosh sinh; sinh cosh] of the Minkowski plane.
m = [cosh(rapidity), sinh(rapidity); sinh(rapidity), cosh(rapidity)];
end
