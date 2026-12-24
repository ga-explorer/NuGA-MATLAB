%% NuGA Tutorial, Part I: Quadratic spaces
% Sections 1-4 of the NuGA-MATLAB tutorial (a port of the NuGApy notebook).
% See |NuGA_Tutorial.m| for the contents and the conventions. Numbers that
% come from random inputs differ from the Python notebook, because MATLAB's
% |RandStream| and NumPy's generators produce different streams.
%
% A *quadratic space* is $V = \mathbf{R}^n$ with a *symmetric, possibly
% singular metric matrix* $M$. Its bilinear and quadratic forms are
%
% $$\langle u, v \rangle_M = u^{T} M v, \qquad q_M(v) = \langle v, v \rangle_M = v^{T} M v .$$
%
% A nonzero vector $v$ is *null* (isotropic, light-like) when $q_M(v) = 0$.
% The *radical* is $\mathrm{Rad}\, V = \ker M$, the vectors orthogonal to
% everything; the metric is *degenerate* when the radical is nontrivial, and a
% vector of the radical is null. By Sylvester's law of inertia every real
% symmetric $M$ is congruent to a diagonal matrix with entries in
% $\{-1, 0, +1\}$, and the counts $(p, q, r)$ of positive, negative and zero
% entries, with $p + q + r = n$, are invariants: the *signature*.
%
% A space is the factory of everything that lives in it: vectors, subspaces,
% bivectors and similitudes are created through its members, and every factory
% accepts an optional tolerances argument (Section 4).
%
%  Family          Signature  Metric                  Constructor
%  --------------  ---------  ----------------------  --------------------------------------------
%  Euclidean       (n,0,0)    I                       nuga.EuclideanQuadraticSpace.euclidean(n)
%  Anti-Euclidean  (0,n,0)    -I                      nuga.CanonicalQuadraticSpace.antiEuclidean(n)
%  Semi-Euclidean  (p,q,0)    diag(I_p, -I_q)         nuga.CanonicalQuadraticSpace.semiEuclidean(p, q)
%  Minkowski       (n-1,1,0)  diag(1, ..., 1, -1)     nuga.CanonicalQuadraticSpace.minkowski(n)
%  Lorentzian      (1,n-1,0)  diag(1, -1, ..., -1)    nuga.CanonicalQuadraticSpace.lorentzian(n)
%  Galilean        (n-1,0,1)  diag(1, ..., 1, 0)      nuga.CanonicalQuadraticSpace.galilean(n)
%  General         any        any diagonal            nuga.CanonicalQuadraticSpace.fromSignature(p, q, r)
%  Sylvester       any        M = Q diag(s.*eta) Q'   nuga.SylvesterQuadraticSpace.sylvester(M)  (Section 16)
%  Witt            (p,q,0)    null pairs [0 1; 1 0]   nuga.WittQuadraticSpace.witt(p, q)  (Section 18)
%
% The *Grassmann space* |nuga.GrassmannSpace.grassmann(n)| is the
% identity-metric engine that every space owns internally; it has no metric
% members beyond the identity matrix.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part1'))));
end
rs = RandStream('mt19937ar', 'Seed', 2026);

%% 1. Metrics and spaces
% The factories of the metric families, the diagonal of each metric, and the
% flags that classify it.
fprintf('--- space factories, their diagonals and their flags ---\n');

e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
familyNames = {'Euclidean   (3,0,0)', 'Minkowski   (3,1,0)', 'Lorentzian  (1,3,0)', ...
    'Semi-Eucl.  (2,1,0)', 'Galilean    (3,0,1)', 'Anti-Eucl.  (0,3,0)'};
familySpaces = {e3, ...
    nuga.CanonicalQuadraticSpace.minkowski(4), ...
    nuga.CanonicalQuadraticSpace.lorentzian(4), ...
    nuga.CanonicalQuadraticSpace.semiEuclidean(2, 1), ...
    nuga.CanonicalQuadraticSpace.galilean(4), ...
    nuga.CanonicalQuadraticSpace.antiEuclidean(3)};
for k = 1:numel(familySpaces)
    space = familySpaces{k};
    fprintf('%s  diag=%s  rank=%d  degenerate=%s  definite=%s  minkowski=%s  galilean=%s\n', ...
        familyNames{k}, fmtv(space.getMetricMatrixDiagonal(), 0), space.MetricRank, ...
        string(space.IsDegenerate), string(space.IsDefinite), ...
        string(space.IsMinkowski), string(space.IsGalilean));
end

%%
% Any signature $(p, q, r)$ can be built directly. Here $(2, 1, 1)$: two
% positive, one negative and one null direction. The identity-metric engine
% is a space of its own class.
mixedSignature = nuga.CanonicalQuadraticSpace.fromSignature(2, 1, 1);
fprintf('fromSignature(2,1,1): %s | dimensions = %d | degenerate = %s\n', ...
    fmtv(mixedSignature.getMetricMatrixDiagonal(), 0), mixedSignature.Dimensions, ...
    string(mixedSignature.IsDegenerate));

engine = nuga.GrassmannSpace.grassmann(3);
disp('GrassmannSpace identity metric:');
disp(engine.getMetricMatrix());

%% 2. Inner products, norms and null vectors
% Metric quantities are computed with fixed-order kernels, so the results
% are deterministic (Section 51); the indefinite diagonal metrics use
% compensated (error-free) kernels (Section 50). With
% $M = \mathrm{diag}(1, -1)$ (the Minkowski plane, time axis *last*), the
% vector $(x, t)$ has $q_M = x^2 - t^2$. Vectors with $q_M > 0$ are
% *spacelike*, those with $q_M < 0$ are *timelike*, and those with $q_M = 0$
% and $v \ne 0$ are *null*: they lie on the light cone. A vector of the
% radical of a degenerate metric is null in this sense too. |isNullVector|
% tests $|\langle v, v \rangle|$ against a tolerance: nullity is a numerical
% predicate.
fprintf('--- metric products in the Minkowski plane ---\n');

mink2 = nuga.CanonicalQuadraticSpace.minkowski(2);     % diag(1, -1): x first, t last
u = [2; 1];
v = [1; 3];
fprintf('<u,v>_M      = %g    check u''*M*v = %g\n', mink2.innerProduct(u, v), u' * diag([1, -1]) * v);
fprintf('q(u) = <u,u> = %g\n', mink2.normSquared(u));
fprintf('null (1,1)?   %s\n', string(mink2.isNullVector([1; 1])));
fprintf('null (1,0.5)? %s\n', string(mink2.isNullVector([1; 0.5])));

gal3 = nuga.CanonicalQuadraticSpace.galilean(3);        % the last basis vector spans the radical
fprintf('radical vector e3 null? %s | non-radical e1 null? %s\n', ...
    string(gal3.isNullVector([0; 0; 1])), string(gal3.isNullVector([1; 0; 0])));

%%
% Norms, distances and covectors in Minkowski spacetime $\mathbf{R}^{3,1}$.
fprintf('--- norms and covectors in Minkowski spacetime R^{3,1} ---\n');

sta = nuga.CanonicalQuadraticSpace.minkowski(4);       % diag(1, 1, 1, -1), time axis last
u4 = [1; 2; 0; 3];
v4 = [0; 1; 1; 1];
fprintf('<u, v>      = %g\n', sta.innerProduct(u4, v4));
fprintf('||u||^2     = %g   (negative: u is timelike)\n', sta.normSquared(u4));
fprintf('||u||       = %g   (sqrt(|q(v)|): the metric norm)\n', sta.norm(u4));
fprintf('dist^2(u,v) = %g\n', sta.distanceSquared(u4, v4));

light = [1; 0; 0; 1];
fprintf('isNullVector((1,0,0,1)) = %s   q = %g\n', string(sta.isNullVector(light)), sta.normSquared(light));

% the metric itself is available as a matrix; M*v is the "co-vector" of v
fprintf('M*u = %s\n', fmtv(sta.getMetricWeightedVector(u4)));

%% 3. The light cone
% In the $tx$-plane of Minkowski space the null vectors form the *light cone*
% $x^2 = t^2$. Vectors outside the cone are spacelike ($q > 0$), vectors
% inside are timelike ($q < 0$), and the level sets $\|v\|^2 = \pm c$ are
% hyperbolas, the curves along which Lorentz boosts move points (Section 24).
% The figure shows the sign of $q_M$ over the plane, the unit spacelike and
% timelike branches, and a few null rays confirmed by the library.

% The library computes q_M; check it against the formula on random points.
randomPoints = -3 + 6 * rand(rs, 2, 6);
for k = 1:size(randomPoints, 2)
    p = randomPoints(:, k);
    assert(abs(mink2.normSquared(p) - (p(1)^2 - p(2)^2)) <= 1e-12 * (1 + p' * p));
end

xs = linspace(-3, 3, 400);
[X, T] = meshgrid(xs, xs);
signQ = sign(X.^2 - T.^2);

figure('Name', 'Light cone');
imagesc(xs, xs, signQ);
axis xy equal tight;
colormap([0.788 0.875 0.961; 1 1 1; 0.973 0.843 0.710]);
clim([-1, 1]);
hold on;
s = linspace(-1.6, 1.6, 300);
hSpace = plot(cosh(s), sinh(s), 'Color', [0.85 0.33 0.10], 'LineWidth', 2);
plot(-cosh(s), sinh(s), 'Color', [0.85 0.33 0.10], 'LineWidth', 2);
hTime = plot(sinh(s), cosh(s), 'Color', [0 0.45 0.74], 'LineWidth', 2);
plot(sinh(s), -cosh(s), 'Color', [0 0.45 0.74], 'LineWidth', 2);
hCone = plot(xs, xs, 'k--', 'LineWidth', 1);
plot(xs, -xs, 'k--', 'LineWidth', 1);
% a few null rays, confirmed by the library before plotting
angles8 = linspace(0, 2 * pi, 9);
hNull = gobjects(0);
for ang = angles8(1:8)
    w = [cos(ang); sin(ang)];
    if mink2.isNullVector(w)
        hNull = plot([0, 2 * w(1)], [0, 2 * w(2)], 'o-', 'Color', [0.17 0.63 0.17], ...
            'MarkerSize', 4, 'LineWidth', 1.5);
    end
end
xlim([-3, 3]); ylim([-3, 3]);
xlabel('x (space)'); ylabel('t (time)');
title('Regions of q_M for M = diag(1, -1)');
legend([hSpace, hTime, hCone, hNull], {'q = +1 (spacelike unit)', 'q = -1 (timelike unit)', ...
    'light cone q = 0', 'null vectors (q = 0)'}, 'Location', 'northwest', 'FontSize', 8);
hold off;

%% 4. Tolerances
% Every factory accepts a tolerances argument. The default set depends on the
% dimension, and every decision in the library (null tests, rank cut-offs,
% convergence) uses one of its five fields:
%
%  Field        Default  Used for
%  -----------  -------  ------------------------------------------------------
%  Zero         1e-12    exact-zero tests, zero eigenvalues, zero weights, null
%                        tests in definite metrics
%  Geometric    1e-9     span/containment/isoclinicity predicates, CGA
%                        classification
%  Equivalence  1e-10    eigenvalue clustering, relative skew checks, isotropy,
%                        null tests in indefinite metrics
%  Convergence  1e-13    stopping test of the Newton polar and Karcher
%                        iterations
%  Rank         1e-10    pseudo-inverse cut-offs and singular-value rank tests
%
% Tolerances are *semantic*: they decide predicates such as nullness, so
% loosening a field changes answers. A number passed as tolerances sets only
% the zero tolerance. A full set is a |nuga.NumericalLinearAlgebraTolerances|
% value (Python |nuga.Tolerances|); its method |with| returns a copy with some
% fields replaced (Python |dataclasses.replace|).
fprintf('--- the tolerance model ---\n');

defaultTol = nuga.NumericalLinearAlgebraTolerances.fromDimensions(3);
fprintf('default set for n=3: %s\n', defaultTol.toString());
fprintf('defaults (Zero, Geometric, Equivalence, Convergence, Rank): %g %g %g %g %g\n', ...
    defaultTol.Zero, defaultTol.Geometric, defaultTol.Equivalence, ...
    defaultTol.Convergence, defaultTol.Rank);
fprintf('metricCheckTolerance(4): %g\n', ...
    nuga.NumericalLinearAlgebraTolerances.fromDimensions(4).metricCheckTolerance(4));

% A nearly null vector in the Minkowski plane: q = 1 - (1 + 1e-7)^2 is about -2e-7.
nearNull = [1; 1 + 1e-7];
strict = nuga.CanonicalQuadraticSpace.minkowski(2);                       % Equivalence 1e-10
looseTol = nuga.NumericalLinearAlgebraTolerances.fromDimensions(2).with('Equivalence', 1e-6);
loose = nuga.CanonicalQuadraticSpace.minkowski(2, looseTol);
nearNullQ = mink2.normSquared(nearNull);
fprintf('q(nearNull) = %.17g\n', nearNullQ);
fprintf('null with default tolerances?   %s\n', string(strict.isNullVector(nearNull)));
fprintf('null with widened Equivalence?  %s\n', string(loose.isNullVector(nearNull)));

% Widening the zero tolerance instead changes the nullness of ordinary vectors outright.
tol4 = nuga.NumericalLinearAlgebraTolerances.fromDimensions(4);
bigZero = nuga.CanonicalQuadraticSpace.minkowski(4, tol4.with('Zero', 0.5));
nearNull4 = [0.4; 0; 0; 0];                % squared norm 0.16 in Minkowski(4)
fprintf('isNullVector with Zero = 0.5   : %s  (0.16 < 0.5)\n', string(bigZero.isNullVector(nearNull4)));
fprintf('isNullVector with Zero = 1e-12 : %s\n', string(sta.isNullVector(nearNull4)));

%% Local functions
function s = fmtv(x, digits)
%FMTV Text of an array as a row, rounded to the given number of decimals (default 4).
if nargin < 2
    digits = 4;
end
s = mat2str(round(x(:).', digits) + 0);
end
