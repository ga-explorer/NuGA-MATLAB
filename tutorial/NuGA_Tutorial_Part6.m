%% NuGA Tutorial, Part VI: Optimal maps, factorisations and spectral tools
% Sections 33-39 of the NuGA-MATLAB tutorial (a port of the NuGApy notebook).
% See |NuGA_Tutorial.m| for the contents and the conventions. Numbers that
% come from random inputs differ from the Python notebook, because MATLAB's
% |RandStream| and NumPy's generators produce different streams.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part6'))));
end
rs = RandStream('mt19937ar', 'Seed', 2026);
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
mink2 = nuga.CanonicalQuadraticSpace.minkowski(2);                       % from Section 2
syl = nuga.SylvesterQuadraticSpace.sylvester([2, 1, 0; 1, -1, 0; 0, 0, 3]); % from Section 16
Rot3 = e3.rotation(e3.basisSubspace(1, 2), 0.9);                         % from Section 30

%% 33. Optimal frame rotations (orthogonal Procrustes)
% Given two frames $Q_A, Q_B$ of the same grade, the best orthogonal map $R$
% carries $\mathrm{span}(Q_A)$ onto $\mathrm{span}(Q_B)$ in the
% least-squares sense. This is the *orthogonal Procrustes problem*. Its
% solution is the polar factor of the cross matrix $Q_B^T Q_A$, and it is
% unique when the singular values of that matrix are distinct.
%
% The example builds $B = R_0 A$ from a known rotation $R_0$. The optimal
% map must then reproduce the target plane exactly.
fprintf('--- optimal subspace rotation ---\n');

A3 = e3.subspace(randn(rs, 3, 2));
R0 = e3.randomOrthonormalMatrix(rs);
B3 = e3.similitudeFromIsometryMatrix(R0, 1.0).mapSubspace(A3);

ROpt = e3.getOptimalSubspaceRotationMatrix(A3.BasisMatrix, B3.BasisMatrix);
fprintf('ROpt is orthogonal: %s\n', string(norm(ROpt' * ROpt - eye(3), 'fro') < 1e-12));
mappedA3 = e3.similitudeFromIsometryMatrix(ROpt, 1.0).mapSubspace(A3);
fprintf('optimal rotation maps A onto B: %s\n', string(mappedA3.isSameSpan(B3)));
fprintf('principal angles between mapped A and B: %s\n', fmtv(mappedA3.getPrincipalAngles(B3), 10));

%%
% Before and after: the optimal rotation carries the blue plane onto the
% orange one.
figure('Name', 'Optimal rotation');
panelSubspaces = {A3, mappedA3};
panelTitles = {'before: A (blue) and B (orange)', 'after optimal rotation: R A (blue) and B (orange)'};
for k = 1:2
    subplot(1, 2, k);
    hold on;
    [Xa, Ya, Za] = planeMesh(panelSubspaces{k});
    surf(Xa, Ya, Za, 'FaceColor', [0.12 0.47 0.71], 'FaceAlpha', 0.35, 'EdgeColor', 'none');
    [Xb, Yb, Zb] = planeMesh(B3);
    surf(Xb, Yb, Zb, 'FaceColor', [1 0.5 0.05], 'FaceAlpha', 0.35, 'EdgeColor', 'none');
    xlim([-1.3, 1.3]); ylim([-1.3, 1.3]); zlim([-1.3, 1.3]);
    view(3); grid on;
    title(panelTitles{k}, 'FontSize', 10);
    hold off;
end

%% 34. Isometries of the Minkowski plane
% The same method works in an indefinite metric, where a Newton polar
% iteration replaces the SVD. A Lorentz boost preserves the quadratic form
% $q(x) = x^T M x$ of every vector, so it maps a spacelike line onto another
% spacelike line with the same norm.
fprintf('--- optimal maps in the Minkowski plane ---\n');

uSp = [2; 1];                                   % spacelike: q = 4 - 1 = 3
Bo = boostMatrix(0.7);                          % from Section 32
BoSim = mink2.similitudeFromIsometryMatrix(Bo, 1.0);
fprintf('q(u) before the boost: %g | after: %g\n', mink2.normSquared(uSp), ...
    round(mink2.normSquared(BoSim.mapVector(uSp)), 12));

LMk = mink2.subspace(uSp);
LMk2 = BoSim.mapSubspace(LMk);
RMk = mink2.getOptimalSubspaceRotationMatrix(LMk.BasisMatrix, LMk2.BasisMatrix);
fprintf('optimal Minkowski map is an isometry: %s\n', string(mink2.isIsometry(RMk)));
fprintf('it maps the spacelike line onto the boosted line: %s\n', ...
    string(mink2.similitudeFromIsometryMatrix(RMk, 1.0).mapSubspace(LMk).isSameSpan(LMk2)));

%% 35. Factorisation into reflections
% The Cartan-Dieudonne theorem says that every isometry of a space of
% dimension $n$ is a product of at most $n$ reflections. A Householder
% reflection $H(n) = I - 2 n n^T / (n^T n)$ has determinant $-1$, so a
% product of $k$ of them has determinant $(-1)^k$. The library factorises an
% orthogonal matrix into reflection vectors (|getReflectionVectorsMatrix|),
% with the first column leftmost in the product. Because a reflection
% squares to the identity, the product $H(n) H(n) H(m)$ reduces to $H(m)$,
% and the factorisation holds a single reflection. |normalizeReflections|
% keeps that minimal count and scales the normals to unit metric norm.
fprintf('--- factorisation into reflections ---\n');

normals3 = randn(rs, 3, 3);
MThree = householder(normals3(:, 1)) * householder(normals3(:, 2)) * householder(normals3(:, 3));
fprintf('det of a product of three reflections: %g\n', round(det(MThree), 6));

SThree = e3.similitudeFromIsometryMatrix(MThree, 1.0);
NFac = SThree.getReflectionVectorsMatrix();
fprintf('library reflection count: %d | reflection vectors size: %s\n', SThree.Count, mat2str(size(NFac)));

forwardMatches = norm(productOfReflections(NFac) - MThree, 'fro') < 1e-12;
reversedMatches = norm(productOfReflections(fliplr(NFac)) - MThree, 'fro') < 1e-12;
fprintf('library vectors, forward product equals M: %s\n', string(forwardMatches));
fprintf('library vectors, reversed product equals M: %s\n', string(reversedMatches));

%%
% Duplicate reflections cancel.
fprintf('--- duplicate reflections normalise away ---\n');

MPair = householder(normals3(:, 1)) * householder(normals3(:, 1)) * householder(normals3(:, 2));
SPair = e3.similitudeFromIsometryMatrix(MPair, 1.0);
fprintf('H(n) H(n) H(m): count = %d | after normalizeReflections: %d\n', SPair.Count, ...
    SPair.normalizeReflections().Count);
fprintf('H(n) H(n) H(m) equals H(m): %s\n', string(norm(MPair - householder(normals3(:, 2)), 'fro') < 1e-12));
rot3Hyperplanes = Rot3.getReflectionHyperplanes();
fprintf('reflection hyperplanes of Rot3: grades %s\n', ...
    mat2str(cellfun(@(h) h.SubspaceDimensions, rot3Hyperplanes)));

%% 36. Exponential image and logarithms
% Not every isometry is the exponential of a bivector. In the Euclidean case
% the exponential image is exactly the rotation group, so the determinant
% must be $+1$. In an indefinite metric, the identity component also
% requires the orientation of time to be preserved. For an isometry $S$ in
% the identity component, $\exp(\log S) = S$.
fprintf('--- which isometries lie in the exponential image? ---\n');

euclideanTestNames = {'rotation about z by 0.9', 'product of 2 reflections', ...
    'Householder reflection (det -1)', '-I (det -1)', 'diag(-1,-1,1) (rotation by pi)'};
euclideanTestMatrices = {Rot3.getIsometryMatrix(), ...
    householder(normals3(:, 1)) * householder(normals3(:, 2)), ...
    householder(normals3(:, 1)), -eye(3), diag([-1, -1, 1])};
euclideanInExpImage = false(1, numel(euclideanTestMatrices));
for k = 1:numel(euclideanTestMatrices)
    euclideanInExpImage(k) = e3.isIsometryInExpImage(euclideanTestMatrices{k});
    fprintf('Euclidean    %-34s exp image: %s\n', euclideanTestNames{k}, string(euclideanInExpImage(k)));
end

minkowskiTestNames = {'boost (eta = 0.7)', 'x -> -x (space reversal)', 't -> -t, x -> -x (-I)'};
minkowskiTestMatrices = {Bo, diag([-1, 1]), -eye(2)};
minkowskiInExpImage = false(1, numel(minkowskiTestMatrices));
for k = 1:numel(minkowskiTestMatrices)
    minkowskiInExpImage(k) = mink2.isIsometryInExpImage(minkowskiTestMatrices{k});
    fprintf('Minkowski    %-34s exp image: %s\n', minkowskiTestNames{k}, string(minkowskiInExpImage(k)));
end

%%
% The round trip $\exp(\log S) = S$.
fprintf('--- exp(log S) = S ---\n');

Cc = skew3(0.2, -0.3, 0.25);
Bs = e3.bivector(Cc);
Sexp = e3.similitudeFromBivector(Bs, 1.0);
fprintf('similitude matrix equals expm(L): %s\n', ...
    string(norm(Sexp.getIsometryMatrix() - expm(Bs.GeneratorMatrix), 'fro') < 1e-12));
logB = Sexp.getLogarithmBivector();
fprintf('exp(log S) reproduces S: %s\n', string(norm(expm(logB.GeneratorMatrix) - Sexp.getIsometryMatrix(), 'fro') < 1e-12));
fprintf('recovered generator matches the original: %s\n', string(norm(logB.GeneratorMatrix - Bs.GeneratorMatrix, 'fro') < 1e-12));

%% 37. A degenerate logarithm: the Galilean shear
% The Galilean metric $M = \mathrm{diag}(1, 1, 0)$ is degenerate. The shear
%
% $$A = \left(\begin{array}{ccc}1&0&0\\0&1&0\\ 1/2&0&1\end{array}\right)$$
%
% satisfies $A^T M A = M$, so it is a Galilean isometry. Its generator
% $L = A - I$ is nilpotent, $L^2 = 0$, so $\exp(L) = I + L$. The logarithm
% is therefore a null (degenerate) bivector, not one that a definite metric
% would produce.
fprintf('--- the Galilean shear ---\n');

gal = nuga.CanonicalQuadraticSpace.galilean(3);
ASh = [1, 0, 0; 0, 1, 0; 0.5, 0, 1];
MGal = diag([1, 1, 0]);
fprintf('shear satisfies A''MA = M: %s\n', string(norm(ASh' * MGal * ASh - MGal, 'fro') < 1e-12));
fprintf('library accepts it as an isometry: %s\n', string(gal.isIsometry(ASh)));
fprintf('in the exponential image: %s\n', string(gal.isIsometryInExpImage(ASh)));

Gs = gal.similitudeFromIsometryMatrix(ASh, 1.0);
fprintf('has a bivector logarithm: %s\n', string(Gs.hasBivectorLogarithm()));
LSh = Gs.getLogarithmMatrix();
disp('logarithm matrix:');
disp(round(LSh, 4) + 0);
fprintf('expm(log) reproduces the shear: %s\n', string(norm(expm(LSh) - ASh, 'fro') < 1e-12));
fprintf('L^2 = 0: %s\n', string(norm(LSh * LSh, 'fro') < 1e-12));

%% 38. Spectral tools: eigenspaces, Jordan blocks and metric orthogonality
% For a linear map $T$ the *standard* eigenspaces are the kernels of
% $T - \lambda I$. The *generalised* eigenspaces are the kernels of
% $(T - \lambda I)^m$ for large $m$, and they have the full algebraic
% multiplicity. They differ exactly when $T$ has a Jordan block. Both are
% returned as struct arrays with fields |Eigenvalue| and |Subspace|.
%
% With a Sylvester metric $g$, an operator that is self-adjoint with respect
% to $g$ has $g$-orthogonal eigenspaces for distinct eigenvalues.
fprintf('--- Jordan blocks: standard vs generalised eigenspaces ---\n');

J = [2, 1, 0; 0, 2, 0; 0, 0, 3];                  % a 2x2 Jordan block for eigenvalue 2
stdEig = e3.getStandardEigenspaces(J);
genEig = e3.getGeneralizedEigenspaces(J);
stdDims = [real([stdEig.Eigenvalue]); arrayfun(@(e) e.Subspace.SubspaceDimensions, stdEig)];
genDims = [real([genEig.Eigenvalue]); arrayfun(@(e) e.Subspace.SubspaceDimensions, genEig)];
fprintf('standard eigenspace dimensions:    %s\n', strjoin(compose('%g: %d', sortrows(stdDims')), ', '));
fprintf('generalised eigenspace dimensions: %s\n', strjoin(compose('%g: %d', sortrows(genDims')), ', '));

%%
% Metric orthogonality of eigenspaces. The operator is self-adjoint with
% respect to the Sylvester metric $g$ because it is diagonal in the base
% coordinates.
fprintf('--- metric orthogonality of eigenspaces ---\n');

SOp = syl.mapOperatorFromBaseSpace(diag([2, -1, 0.5]));
eigSyl = syl.getInvariantEigenspaces(SOp);
[eigSylValues, order] = sort(real([eigSyl.Eigenvalue]));
eigSyl = eigSyl(order);
fprintf('eigenvalues: %s\n', fmtv(eigSylValues, 6));
eigSylOrthogonal = false(numel(eigSyl), numel(eigSyl));
for p = 1:numel(eigSyl)
    for q = p + 1:numel(eigSyl)
        eigSylOrthogonal(p, q) = eigSyl(p).Subspace.isOrthogonalTo(eigSyl(q).Subspace);
        fprintf('eigenspaces %d and %d are g-orthogonal: %s\n', p, q, string(eigSylOrthogonal(p, q)));
    end
end

%% 39. Random objects and determinism
% Every random factory takes an explicit |RandStream|, so a fixed seed
% reproduces an object exactly. (Without the argument the global stream is
% used.)
fprintf('--- random objects are seed-deterministic ---\n');

s1 = e3.randomSubspace(2, RandStream('mt19937ar', 'Seed', 99));
s2 = e3.randomSubspace(2, RandStream('mt19937ar', 'Seed', 99));
s3 = e3.randomSubspace(2, RandStream('mt19937ar', 'Seed', 100));
fprintf('same seed gives the same subspace: %s\n', string(s1.isSameSubspace(s2)));
fprintf('different seed gives a different subspace: %s\n', string(~s1.isSameSubspace(s3)));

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

function m = boostMatrix(rapidity)
%BOOSTMATRIX The Lorentz boost [cosh sinh; sinh cosh] of the Minkowski plane.
m = [cosh(rapidity), sinh(rapidity); sinh(rapidity), cosh(rapidity)];
end

function h = householder(n)
%HOUSEHOLDER The Euclidean reflection I - 2 n n' / (n' n).
h = eye(numel(n)) - 2 * (n * n') / (n' * n);
end

function p = productOfReflections(normals)
%PRODUCTOFREFLECTIONS H(c_1) * H(c_2) * ... for the columns c_k of normals.
p = eye(size(normals, 1));
for k = 1:size(normals, 2)
    p = p * householder(normals(:, k));
end
end

function [X, Y, Z] = planeMesh(sub)
%PLANEMESH Corner grid of the square [-1.2, 1.2]^2 of a plane through the origin.
[Xg, Yg] = meshgrid([-1.2, 1.2]);
q = sub.BasisMatrix;
X = Xg * q(1, 1) + Yg * q(1, 2);
Y = Xg * q(2, 1) + Yg * q(2, 2);
Z = Xg * q(3, 1) + Yg * q(3, 2);
end
