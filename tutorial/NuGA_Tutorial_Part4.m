%% NuGA Tutorial, Part IV: Bivectors and the Lie algebra of isometries
% Sections 21-26 of the NuGA-MATLAB tutorial (a port of the NuGApy notebook).
% See |NuGA_Tutorial.m| for the contents and the conventions. Numbers that
% come from random inputs differ from the Python notebook, because MATLAB's
% |RandStream| and NumPy's generators produce different streams.
%
% A *bivector* $B$ is the grade-2 analogue of a blade: a skew-symmetric
% coefficient matrix $C = -C^T$ (|CoefficientsMatrix|), read as
% $B = \sum_{i<j} C_{ij}\, e_i \wedge e_j$. The outer product of two vectors
% is $C = u v^T - v u^T$. Its *generator* is $L = C M$ (|GeneratorMatrix|),
% which is *metric-skew*:
%
% $$L^T M + M L = 0,$$
%
% so $L$ generates isometries through $\exp(t L)$. Bivectors form the Lie
% algebra $o(M)$ of the isometry group $O(M) = \{A : A^T M A = M\}$. The
% correspondence inverts over non-degenerate pairs: for a diagonal metric
% $M = \mathrm{diag}(\eta)$, $C_{ij} = (\eta_j L_{ij} - \eta_i L_{ji}) / 2$.
% The natural inner product is
%
% $$\langle B_1, B_2 \rangle = -\frac{1}{2} \mathrm{tr}(L_1 L_2) = \sum_{i<j} \eta_i \eta_j\, C_{1,ij}\, C_{2,ij},$$
%
% computed with compensated summation; $\langle B, B \rangle$ is positive in
% Euclidean signature, where $\|B\|^2 = \sum_{i<j} C_{ij}^2 = \frac{1}{2}\|C\|_F^2$.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part4'))));
end
rs = RandStream('mt19937ar', 'Seed', 2026);
e2 = nuga.EuclideanQuadraticSpace.euclidean(2);
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
e4 = nuga.EuclideanQuadraticSpace.euclidean(4);
mink2 = nuga.CanonicalQuadraticSpace.minkowski(2);   % from Section 2
sta = nuga.CanonicalQuadraticSpace.minkowski(4);     % from Section 2

%% 21. Bivector coefficients and generators
% Bivectors built from coefficient matrices and from outer products, in a
% Euclidean plane, a Euclidean 3-space and Minkowski space, with the
% metric-skew condition checked for each generator.
fprintf('--- bivectors and generators ---\n');

% Euclidean plane: C is skew. With M = I the generator equals C.
theta = 0.7;
CRot = [0, theta; -theta, 0];
BRot = e2.bivector(CRot);
disp('coefficients C:');
disp(BRot.CoefficientsMatrix);
disp('generator L = C M:');
disp(BRot.GeneratorMatrix);
fprintf('generator equals C for the identity metric: %s\n', string(isequal(BRot.GeneratorMatrix, CRot)));

% Minkowski plane: M = diag(1,-1). The coefficient matrix C = [0 -1; 1 0] gives a boost generator.
MMk = diag([1, -1]);
CBoost = [0, -1; 1, 0];
BBoost = mink2.bivector(CBoost);
LBoost = BBoost.GeneratorMatrix;
disp('generator L = C M:');
disp(LBoost);
fprintf('isometry condition L''M + ML = 0: %s\n', string(norm(LBoost' * MMk + MMk * LBoost, 'fro') < 1e-14));

%%
% Bivectors from outer products. In Minkowski spacetime the same
% construction gives a boost generator.
fprintf('--- bivectors from outer products ---\n');

Bxy = e3.bivectorFromOuterProduct([1; 0; 0], [0; 1; 0]);
disp('C of e1^e2:');
disp(Bxy.CoefficientsMatrix);
disp('generator L = C M:');
disp(Bxy.GeneratorMatrix);
fprintf('metric-skew: %s\n', string(e3.isMetricSkewSymmetric(Bxy.GeneratorMatrix)));
fprintf('<B,B> = %g  magnitude = %g\n', round(Bxy.normSquared(), 12), round(Bxy.magnitude(), 12));

boostPlane = sta.bivectorFromOuterProduct([1; 0; 0; 0], [0; 0; 0; 1]);
disp('boost C:');
disp(boostPlane.CoefficientsMatrix);
disp('boost L = C M (time axis is last, eta = (1,1,1,-1)):');
disp(boostPlane.GeneratorMatrix);
fprintf('metric-skew: %s\n', string(sta.isMetricSkewSymmetric(boostPlane.GeneratorMatrix)));

%% 22. The Lie bracket, the Killing form and BCH
% For generators $L_1, L_2$ the bracket is $[L_1, L_2] = L_1 L_2 - L_2 L_1$.
% In coefficient form the library computes
%
% $$[B_1, B_2]_C = C_1 M C_2 - C_2 M C_1,$$
%
% and the result is again a valid bivector. For $so(3)$ with the
% outer-product basis $J_x = e_2 \wedge e_3$, $J_y = e_3 \wedge e_1$,
% $J_z = e_1 \wedge e_2$ this gives the structure constants with a sign,
% $[J_x, J_y] = -J_z$ (cyclic), because the coefficient convention
% $C(u, v) = u v^T - v u^T$ is the negative transpose of the usual physics
% generators.
%
% The *Killing form* of $o(M)$ is a multiple of the bivector inner product,
%
% $$K(B_1, B_2) = -2 (n - 2) \langle B_1, B_2 \rangle,$$
%
% zero in dimensions $n \le 2$, and a constant multiple of the trace form
% $\mathrm{tr}(L_1 L_2)$, which is negative definite on skew matrices in the
% Euclidean case.
%
% The *BCH formula* gives the group product of exponentials as a series in
% brackets:
%
% $$\log(e^X e^Y) = X + Y + \frac{1}{2}[X, Y] + \frac{1}{12}\big([X, [X, Y]] + [Y, [Y, X]]\big) + \cdots$$
%
% |bchCombinator| returns the truncated bracket series of $\log(e^X e^Y)$.
fprintf('--- the Lie algebra so(3) ---\n');

Jx = e3.bivectorFromOuterProduct([0; 1; 0], [0; 0; 1]);   % e2 ^ e3
Jy = e3.bivectorFromOuterProduct([0; 0; 1], [1; 0; 0]);   % e3 ^ e1
Jz = e3.bivectorFromOuterProduct([1; 0; 0], [0; 1; 0]);   % e1 ^ e2

JxyPlusJz = Jx.commutator(Jy) + Jz;
JyzPlusJx = Jy.commutator(Jz) + Jx;
JzxPlusJy = Jz.commutator(Jx) + Jy;
disp('[Jx, Jy] + Jz  (should be 0):');
disp(JxyPlusJz.CoefficientsMatrix);
fprintf('[Jy, Jz] + Jx == 0: %s\n', string(norm(JyzPlusJx.CoefficientsMatrix, 'fro') < 1e-14));
fprintf('[Jz, Jx] + Jy == 0: %s\n', string(norm(JzxPlusJy.CoefficientsMatrix, 'fro') < 1e-14));

X3 = e3.bivector(skew3(1, 0, 0));    % rotation generator about the x-axis
Y3 = e3.bivector(skew3(0, 1, 0));    % about the y-axis
disp('[X,Y] from the library:');
disp(X3.commutator(Y3).CoefficientsMatrix);
disp('[L_X, L_Y] from matrices:');
disp(X3.GeneratorMatrix * Y3.GeneratorMatrix - Y3.GeneratorMatrix * X3.GeneratorMatrix);

rs3 = RandStream('mt19937ar', 'Seed', 3);
U1 = e3.bivector(skew3(randn(rs3), randn(rs3), randn(rs3)));
U2 = e3.bivector(skew3(randn(rs3), randn(rs3), randn(rs3)));
XY = X3.commutator(Y3);
killingPairs = {X3, X3; Y3, Y3; XY, XY; U1, U2};
killingRatios = zeros(1, 4);
for k = 1:4
    Pk = killingPairs{k, 1};
    Qk = killingPairs{k, 2};
    killingRatios(k) = Pk.killingForm(Qk) / trace(Pk.GeneratorMatrix * Qk.GeneratorMatrix);
end
fprintf('Killing form / trace form for each pair: %s\n', fmtv(killingRatios, 6));
fprintf('the ratio is the same constant for all pairs: %s\n', string(max(abs(killingRatios - killingRatios(1))) < 1e-12));
fprintf('K(X,X) is negative: %s\n', string(X3.killingForm(X3) < 0));
fprintf('K(Jx, Jx) = %g  ( = -2(n-2)<B,B> = -2*1*1 )\n', round(Jx.killingForm(Jx), 12));

%%
% The error of |bchCombinator| against the exact product logarithm, for
% shrinking bivectors $tX$, $tY$.
fprintf('--- BCH: error against the exact product logarithm ---\n');

Abch = skew3(1.0, 0.4, -0.7);
Bbch = skew3(-0.3, 0.9, 0.5);
ts = logspace(-2, -0.5, 12);
errBch = zeros(size(ts));
errFirst = zeros(size(ts));
for k = 1:numel(ts)
    t = ts(k);
    exactLog = real(logm(expm(t * Abch) * expm(t * Bbch)));     % reference logarithm of the product
    bch = e3.bivector(t * Abch).bchCombinator(e3.bivector(t * Bbch)).GeneratorMatrix;
    errBch(k) = norm(bch - exactLog, 'fro');
    errFirst(k) = norm(t * (Abch + Bbch) - exactLog, 'fro');   % first order only: X + Y
end
slopeBch = polyfit(log(ts), log(errBch), 1);
slopeFirst = polyfit(log(ts), log(errFirst), 1);
fprintf('fitted error exponent: first order X+Y -> %.2f, bchCombinator -> %.2f\n', slopeFirst(1), slopeBch(1));

figure('Name', 'BCH error');
loglog(ts, errFirst, 'o-', ts, errBch, 's-');
grid on;
xlabel('size t of the bivectors tX, tY');
ylabel('error against log(e^{tX} e^{tY})');
title('BCH error decreases faster as the bivectors shrink');
legend({'X + Y (first order)', 'bchCombinator'}, 'Location', 'northwest');

%%
% The fitted exponents are about 2 for the first-order approximation, whose
% error comes from the commutator term, and about 5 for |bchCombinator|:
% $\log(e^{tX} e^{tY}) = t (X + Y) + \frac{t^2}{2}[X, Y] + O(t^3)$, while the
% bracket series carries the truncation error to $O(t^5)$.

%% 23. Simple bivectors, planes and Pfaffians
% A bivector is *simple* when it is a single plane,
% $B = w\, (q_1 \wedge q_2)$; equivalently $B \wedge B = 0$, or
% $\mathrm{rank}\, C \le 2$, or $C^3 = -\frac{1}{2}\|C\|_F^2\, C$. A general
% bivector is a sum of commuting simple planes. Every real skew matrix has a
% real Schur decomposition into mutually orthogonal rotation planes,
%
% $$C = \sum_k w_k\, (u_k v_k^T - v_k u_k^T),$$
%
% with eigenvalues $\pm i w_k$. |CanonicalPlaneList| returns the planes as a
% struct array with fields |U1|, |U2| and |W| (Python's tuples
% $(u_k, v_k, w_k)$), and |decomposeToBlades| returns them as blades of the
% space (a cell array).
%
% The *Pfaffian* satisfies $\mathrm{Pf}(C)^2 = \det C$. In dimension four,
% $\mathrm{Pf}(C) = C_{12} C_{34} - C_{13} C_{24} + C_{14} C_{23}$, and it
% vanishes exactly for simple bivectors.
fprintf('--- simple blades, plane decomposition, Pfaffians ---\n');

% A simple blade: the xy-plane of R^4.
plane12 = e4.basisSubspace(1, 2);
simpleB = e4.bivectorFromSubspace(plane12);
fprintf('simple blade from the xy-plane: isSimpleBlade = %s\n', string(simpleB.isSimpleBlade()));

% A rank-2 coefficient matrix vs two independent planes.
CSimple = zeros(4);
CSimple(1, 2) = 2;
CSimple(2, 1) = -2;
CDouble = CSimple;
CDouble(3, 4) = 0.5;
CDouble(4, 3) = -0.5;
BSimple = e4.bivector(CSimple);
BDouble = e4.bivector(CDouble);
fprintf('rank-2 coefficients: isSimpleBlade = %s\n', string(BSimple.isSimpleBlade()));
fprintf('two planes:          isSimpleBlade = %s\n', string(BDouble.isSimpleBlade()));
fprintf('Pfaffian of the two-plane bivector: %g (= 2 * 0.5 = 1)\n', round(BDouble.pfaffianValue(), 6));
fprintf('Pf(C)^2 == det C: %g == %g\n', round(BDouble.pfaffianValue()^2, 9), ...
    round(det(BDouble.CoefficientsMatrix), 9));
doublePlanes = BDouble.CanonicalPlaneList;
fprintf('canonical plane weights of BDouble: %s\n', fmtv([doublePlanes.W]));

% The double rotation: rates (1, 2) on two orthogonal planes.
C = zeros(4);
C(1, 2) = 1;
C(3, 4) = 2;
C = C - C';
doubleRot = e4.bivector(C);
fprintf('double rotation: simple? %s  Pfaffian = %g  |B| = %.9f\n', string(doubleRot.isSimpleBlade()), ...
    round(doubleRot.pfaffianValue(), 6), doubleRot.magnitude());
doubleRotPlanes = doubleRot.CanonicalPlaneList;
for k = 1:numel(doubleRotPlanes)
    fprintf('  plane: u = %s, v = %s, rate w = %g\n', fmtv(doubleRotPlanes(k).U1), ...
        fmtv(doubleRotPlanes(k).U2), doubleRotPlanes(k).W);
end

simple2 = e4.bivectorFromOuterProduct([1; 0; 0; 0], [0; 2; 0; 0]);
fprintf('simple blade: simple? %s  Pfaffian = %g\n', string(simple2.isSimpleBlade()), ...
    round(simple2.pfaffianValue(), 6));
simple2Blades = simple2.decomposeToBlades();
for k = 1:numel(simple2Blades)
    fprintf('decomposed to blades: grade %d, weight %g\n', simple2Blades{k}.SubspaceDimensions, ...
        round(simple2Blades{k}.Weight, 6));
end

%% 24. Exponentials: six routes to the same isometry
% The exponential $\exp(t L)$ can be computed in several ways, each with its
% own cost and accuracy:
%
%  Method                          Returns         Notes
%  ------------------------------  --------------  ------------------------------------------
%  expAsMatrix()                   exp(L)          full matrix, closed form over the Schur
%                                                  planes
%  applyExponential(t, v)          exp(tL) v       scaled Taylor series; default route for
%                                                  one vector
%  applyExponentialViaTaylor(v)    exp(L) v        Taylor series, t = 1
%  applyExponentialViaKrylov(v,    exp(tL) v       Arnoldi/Krylov subspace of dimension m
%    t, m)
%  applyExponentialClosedForm(t,   exp(tL) v       uses the plane structure of L, O(n^2)
%    v)
%  getCayleyTransformRotor()       rational        Cayley transform: an exact isometry near
%                                  approximation   the identity, not exp(L)
%
% A seventh route, |similitudeFromBivector(B)|, factors $\exp(L)$ into
% reflections (Part V). For a *single plane* $B = w\, (u \wedge v)$,
% Cayley-Hamilton on the plane gives $L^3 = -w^2 \det G \cdot L$ (with $G$
% the Gram matrix of $u, v$), so the exponential truncates exactly,
% $\exp(L) = I + F_1 L + F_2 L^2$, with three regimes, the classification of
% |nuga.PlaneExponential|:
%
%  Regime      Condition   F1          F2                 Geometry
%  ----------  ----------  ----------  -----------------  ---------------------------------
%  elliptic    det G > 0   sinc(phi)   sinc^2(phi/2) / 2  rotation by phi = w sqrt(det G)
%  hyperbolic  det G < 0   sinhc(phi)  sinhc^2(phi/2) / 2 boost of rapidity phi
%  parabolic   det G = 0   1           1/2                shear: I + L + L^2/2
%
% The timings below come from |timeit| on this machine; they show the
% relative cost only.
fprintf('--- six exponentials, one answer ---\n');

rs4 = RandStream('mt19937ar', 'Seed', 7);
C4 = randn(rs4, 4);
C4 = C4 - C4';
B4 = e4.bivector(0.6 * C4);
v4 = [1; -0.5; 0.25; 2];
refExp = expm(B4.GeneratorMatrix) * v4;

expNames = {'applyExponential(1, v)', 'viaTaylor(v)', 'viaKrylov(v, 1, 8)', ...
    'closedForm(1, v)', 'expAsMatrix() * v', 'Cayley rotor * v'};
expRoutes = {@() B4.applyExponential(1.0, v4), @() B4.applyExponentialViaTaylor(v4), ...
    @() B4.applyExponentialViaKrylov(v4, 1.0, 8), @() B4.applyExponentialClosedForm(1.0, v4), ...
    @() B4.expAsMatrix() * v4, @() B4.getCayleyTransformRotor() * v4};
expErrors = zeros(1, numel(expRoutes));
fprintf('%-26s %18s %15s\n', 'method', 'max error vs expm', 'time per call');
for k = 1:numel(expRoutes)
    expErrors(k) = max(abs(expRoutes{k}() - refExp));
    fprintf('%-26s %18.2e %12.1f us\n', expNames{k}, expErrors(k), 1e6 * timeit(expRoutes{k}));
end

% consistency of the Krylov and closed-form routes on the double rotation
v0 = [1; 0; 0; 0];
tGrid = linspace(0.25, 2.0, 4);
routeDeviation = 0;
for t = tGrid
    reference = doubleRot.applyExponential(t, v0);
    routeDeviation = max([routeDeviation, norm(doubleRot.applyExponentialViaKrylov(v0, t, 4) - reference), ...
        norm(doubleRot.applyExponentialClosedForm(t, v0) - reference)]);
end
fprintf('max deviation between methods on the double rotation: %.3g  (machine precision)\n', routeDeviation);

%%
% The Cayley transform is an exact isometry for every skew generator, but
% it is not the exponential. Its error above is large because this generator
% is not small. It is useful where a cheap exact isometry is needed rather
% than $\exp(L)$ itself.
%
% The *closed forms* for a single plane: the elliptic (rotation) and the
% hyperbolic (boost) cases.
fprintf('--- closed forms: rotation and boost ---\n');

RClosed = expm([0, theta; -theta, 0]);
fprintf('elliptic: closed form matches expm: %s\n', string(norm(BRot.expAsMatrix() - RClosed, 'fro') < 1e-12));

rapidity = 0.9;
fprintf('hyperbolic: closed form matches expm: %s\n', ...
    string(norm(expm(LBoost * rapidity) - [cosh(rapidity), sinh(rapidity); sinh(rapidity), cosh(rapidity)], 'fro') < 1e-12));
boostedE1 = BBoost.applyExponential(rapidity, [1; 0]);
fprintf('Minkowski bivector applyExponential(rapidity, e1) = %s | cosh, sinh = %s\n', ...
    fmtv(boostedE1), fmtv([cosh(rapidity), sinh(rapidity)]));

%%
% Orbits: rotations keep circles, boosts keep the hyperbolas
% $x^2 - t^2 = \mathrm{const}$.
Bcirc = e2.bivector([0, 1; -1, 0]);
tsCircle = linspace(0, 2 * pi, 240);
tsBoost = linspace(-1.6, 1.6, 240);
radii = [0.5, 1.0, 1.5];
figure('Name', 'Orbits');
subplot(1, 2, 1);
hold on;
for r = radii
    orbitC = zeros(2, numel(tsCircle));
    for k = 1:numel(tsCircle)
        orbitC(:, k) = Bcirc.applyExponential(tsCircle(k), [r; 0]);
    end
    plot(orbitC(1, :), orbitC(2, :), 'LineWidth', 2);
end
axis equal; title('Euclidean rotation: circular orbits');
hold off;
subplot(1, 2, 2);
hold on;
for r = radii
    orbitB = zeros(2, numel(tsBoost));
    for k = 1:numel(tsBoost)
        orbitB(:, k) = BBoost.applyExponential(tsBoost(k), [r; 0]);
    end
    plot(orbitB(1, :), orbitB(2, :), 'LineWidth', 2);
end
plot([-3, 3], [-3, 3], 'k:', [-3, 3], [3, -3], 'k:');
axis equal; xlim([-3, 3]); ylim([-3, 3]);
title('Minkowski boost: hyperbolic orbits');
hold off;

%% The double rotation in R^4
% The bivector with rates $(1, 2)$ rotates two orthogonal planes at angular
% speeds 1 and 2. A generic orbit $x(t) = \exp(t L) x_0$ is a curve on a
% *torus*: in suitable coordinates $(\cos t, \sin t, \cos 2t, \sin 2t)$, a
% Lissajous curve when projected.
Tq = linspace(0, 4 * pi, 600);
orbit4 = zeros(4, numel(Tq));
for k = 1:numel(Tq)
    orbit4(:, k) = doubleRot.applyExponential(Tq(k), v0);
end
figure('Name', 'Double rotation');
plot(orbit4(1, :), orbit4(2, :), orbit4(3, :), orbit4(4, :));
hold on;
plot(orbit4(1, :), orbit4(4, :), '--', 'LineWidth', 0.8, 'Color', [0.5 0.5 0.5]);
axis equal; xlabel('x'); ylabel('y');
legend({'plane 1: (cos t, sin t), rate 1', 'plane 2: (cos 2t, sin 2t), rate 2', ...
    'mixed view (x_1, x_4): a Lissajous curve'}, 'FontSize', 9);
title('Orbits of exp(tB): two commuting rotations at rates 1 and 2 in R^4');
hold off;

%% Boosts: the exponential in Minkowski space
% Exponentiating the $tx$-plane generator in $\mathbf{R}^{3,1}$ gives the
% *Lorentz boost*, the hyperbolic regime of the plane exponential. With
% rapidity $\varphi$, on the $tx$ plane,
%
% $$\exp(\varphi L) = \left(\begin{array}{cc}\cosh\varphi & -\sinh\varphi\\ -\sinh\varphi & \cosh\varphi\end{array}\right),$$
%
% an isometry of $M$ that moves events along the hyperbolas of Section 3.
% The library builds it as a similitude with scale 1; $\gamma = \cosh\varphi$
% appears in the matrix entries.
fprintf('--- a Lorentz boost as a similitude ---\n');

boost = sta.similitudeFromBivector(boostPlane * 0.5);     % rapidity 0.5
mBoost = boost.getIsometryMatrix();
disp(round(mBoost, 4) + 0);
fprintf('is an isometry of M: %s\n', string(sta.isMetricIsometry(mBoost)));
fprintf('proper rotation    : %s  reflections: %d\n', string(boost.IsProperRotation), boost.Count);
fprintf('gamma = cosh(0.5)  : %.6f  = m(1,1): %.6f\n', cosh(0.5), mBoost(1, 1));

boostedEvent = boost.mapVector([2; 0; 0; 0]);       % 2 units along x
fprintf('boosted event      : %s\n', fmtv(boostedEvent));

%%
% Boosts move the event $(2, 0, 0, 0)$ along its $q = +4$ hyperbola.
phiGrid = linspace(-2.2, 2.2, 200);
traj = zeros(4, numel(phiGrid));
for k = 1:numel(phiGrid)
    traj(:, k) = sta.similitudeFromBivector(boostPlane * phiGrid(k)).mapVector([2; 0; 0; 0]);
end
figure('Name', 'Boost trajectory');
plot(traj(1, :), traj(4, :), 'Color', [0.12 0.47 0.71], 'LineWidth', 2);
hold on;
plot([-6, 6], [-6, 6], 'k-', [-6, 6], [6, -6], 'k-', 'LineWidth', 1);
hq = linspace(0.5, 6, 100);
plot(sqrt(hq.^2 + 4), hq, '--', -sqrt(hq.^2 + 4), hq, '--', 'Color', [0.84 0.15 0.16]);
plot(2, 0, 'ko', 'MarkerSize', 6);
text(2.2, 0.15, '(2, 0, 0, 0)');
xlabel('x'); ylabel('t'); xlim([-7, 7]); ylim([0, 6]);
title('Lorentz boosts move the event along its q = +4 hyperbola (spacelike)');
hold off;

%% 25. Interpolating and transporting bivectors
% |slerp| moves between two bivectors along a geodesic, and |mapUsing(m)|
% transports a bivector by a matrix $m$. For an isometry $R$, transporting a
% plane must agree with the plane of the transported subspace.
fprintf('--- slerp and transport of bivectors ---\n');

BXY = e3.bivectorFromSubspace(e3.basisSubspace(1, 2));
BYZ = e3.bivectorFromSubspace(e3.basisSubspace(2, 3));
midBivector = BXY.slerp(BYZ, 0.5);
fprintf('slerp at t=0 reproduces BXY: %s\n', ...
    string(norm(BXY.slerp(BYZ, 0.0).CoefficientsMatrix - BXY.CoefficientsMatrix, 'fro') < 1e-12));
fprintf('slerp at t=1 reproduces BYZ: %s\n', ...
    string(norm(BXY.slerp(BYZ, 1.0).CoefficientsMatrix - BYZ.CoefficientsMatrix, 'fro') < 1e-12));
fprintf('midpoint is simple: %s\n', string(midBivector.isSimpleBlade()));

Rt = e3.randomOrthonormalMatrix(rs);
transported = BXY.mapUsing(Rt);
planeMapped = e3.similitudeFromIsometryMatrix(Rt, 1.0).mapSubspace(e3.basisSubspace(1, 2));
fprintf('mapUsing agrees with mapping the plane: %s\n', string(norm(transported.CoefficientsMatrix - ...
    e3.bivectorFromSubspace(planeMapped).CoefficientsMatrix, 'fro') < 1e-12));

%% 26. Bivector method summary
%
%  Task                 Methods
%  -------------------  ------------------------------------------------------------
%  Build                bivector(C), bivectorFromSubspace, bivectorFromOuterProduct,
%                       bivectorFromRotorSimilitude, zeroBivector
%  Algebra              plus, minus, mtimes (+, -, *); add, subtract, scale,
%                       normalize (Grassmann); addInPlace, scaleInPlace (quadratic)
%  Norms and products   normSquared, magnitude, innerProduct, killingForm,
%                       commutator, bchCombinator
%  Structure            isSimpleBlade, pfaffianValue, determinant,
%                       CanonicalPlaneList, decomposeToBlades,
%                       getCommutingSubspaces
%  Exponential          exp, expAsMatrix, applyExponential,
%                       applyExponentialViaTaylor, applyExponentialViaKrylov,
%                       applyExponentialClosedForm, getCayleyTransformRotor
%  Transport            slerp, mapUsing, reflectInHyperplane, reflectInSubspace,
%                       projectVector, rejectionOfVector

%% Local functions
function s = fmtv(x, digits)
%FMTV Text of an array as a row, rounded to the given number of decimals (default 4).
if nargin < 2
    digits = 4;
end
s = mat2str(round(x(:).', digits) + 0);
end

function m = skew3(a, b, c)
%SKEW3 The skew matrix [0 c -b; -c 0 a; b -a 0].
m = [0, c, -b; -c, 0, a; b, -a, 0];
end
