%% NuGA Tutorial, Part III: Other metric layouts
% Sections 16-20 of the NuGA-MATLAB tutorial (a port of the NuGApy notebook).
% See |NuGA_Tutorial.m| for the contents and the conventions.
%
% Any symmetric metric can be reduced to a diagonal one, so every algorithm
% of the earlier parts applies. The library offers two reductions:
%
% * *Sylvester*: $M = Q\, \mathrm{diag}(s \circ \eta)\, Q^T$ for an arbitrary
%   symmetric $M$, with an orthogonal frame $Q$ and positive scales $s$;
% * *Witt*: the metric written with null pairs in the basis
%   $\left(\begin{array}{cc}0&1\\1&0\end{array}\right)$, related to the
%   canonical diagonal by a Hadamard matrix.
%
% The package |nuga.converters| then changes coordinates between
% representations of one quadratic space and keeps weights and scales.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part3'))));
end

%% 16. Sylvester spaces: arbitrary symmetric metrics
% A *Sylvester space* accepts any symmetric metric and stores its inertia
% factorisation
%
% $$M = Q\, \mathrm{diag}(s \circ \eta)\, Q^T, \qquad s_i > 0, \quad \eta_i \in \{-1, 0, +1\},$$
%
% obtained by eigendecomposition (the signs $\eta$ are Sylvester's law of
% inertia at work). The linking map
%
% $$T = \mathrm{diag}(\sqrt{s})\, Q^T, \qquad T^T \mathrm{diag}(\eta)\, T = M,$$
%
% conjugates every algorithm to a *canonical base space* (|BaseMetricSpace|):
% the library maps inputs with the public |map*ToBaseSpace| members, runs the
% canonical algorithm there, and maps the results back. Inner products and
% metric products run directly in user coordinates on the stored $M$.
%
%  Member (each has a matching ...FromBaseSpace)  Map
%  ---------------------------------------------  ------------------
%  mapVectorToBaseSpace(v)                        v -> T v
%  mapColumnVectorsToBaseSpace(V)                 V -> T V
%  mapOperatorToBaseSpace(A)                      A -> T A T^-1
%  mapBilinearFormToBaseSpace(G)                  G -> T^-T G T^-1
%  mapBivectorToBaseSpace(B)                      B -> T B T^T
%
% |mapToDiagonal| and |mapFromDiagonal| are short names for the vector and
% column-vector maps.
fprintf('--- a Sylvester space from an arbitrary metric ---\n');

g = [2, 1, 0; 1, -1, 0; 0, 0, 3];
syl = nuga.SylvesterQuadraticSpace.sylvester(g);

fprintf('M is reproduced to rounding: %s\n', string(norm(syl.MetricMatrix - g, 'fro') < 1e-12));
etaSyl = syl.BaseMetricSpace.getMetricMatrixDiagonal();
sSq = syl.SquaredScalingVector;
fprintf('canonical signs eta : %s\n', fmtv(etaSyl, 0));
fprintf('squared scalings s  : %s\n', fmtv(sSq));
fprintf('metric signature    : definite = %s | Euclidean = %s | Minkowski = %s\n', ...
    string(syl.IsDefinite), string(syl.IsEuclidean), string(syl.IsMinkowski));

Qo = syl.OrthogonalFrame;
rebuilt = Qo * diag(sSq .* etaSyl) * Qo';
fprintf('reconstruction error |Q diag(s o eta) Q'' - M| = %.3g\n', max(abs(rebuilt - g), [], 'all'));
disp('orthogonal frame Q (the signs of its columns are LAPACK''s choice):');
disp(round(Qo, 4) + 0);

%%
% Inner products and operators through the base space.
fprintf('--- inner products and operators through the base space ---\n');

xPt = [1; 1; 1];
yPt = [0.5; -2; 1];
xb = syl.mapVectorToBaseSpace(xPt);
yb = syl.mapVectorToBaseSpace(yPt);
fprintf('<x,y>_g                = %g\n', round(syl.innerProduct(xPt, yPt), 10));
fprintf('<Tx,Ty> in base space  = %g\n', round(syl.BaseMetricSpace.innerProduct(xb, yb), 10));

Aop = [1, 2, 0; 0, 1, 0.5; 1, 0, 1];
AopBase = syl.mapOperatorToBaseSpace(Aop);
fprintf('operator round trip: %s\n', string(norm(syl.mapOperatorFromBaseSpace(AopBase) - Aop, 'fro') < 1e-12));

% Diagonal metrics with arbitrary entries are accepted by diagonal().
diagSpace = nuga.SylvesterQuadraticSpace.diagonal([1, -2, 0]);
disp('diagonal([1,-2,0]) metric:');
disp(diagSpace.getMetricMatrix());

%%
% Conjugating an isometry through the base space: a rotation in the
% $(e_2, e_3)$ plane of the base space (both signs $+1$) becomes an isometry
% of $g$ in user coordinates. Bivectors map as $C \mapsto T^{-1} C T^{-T}$.
fprintf('--- conjugating an isometry through the base space ---\n');

base = syl.BaseMetricSpace;
Rb = base.similitudeFromBivector(base.bivectorFromOuterProduct([0; 1; 0], [0; 0; 1]) * 0.3);

RUser = syl.mapOperatorFromBaseSpace(Rb.getIsometryMatrix());
fprintf('conjugated matrix is an isometry of M: %s\n', string(syl.isMetricIsometry(RUser)));

Bb = base.bivectorFromOuterProduct([0; 1; 0], [0; 0; 1]);
Cb = syl.mapBivectorFromBaseSpace(Bb.CoefficientsMatrix);
disp('bivector mapped to user coordinates:');
disp(round(Cb, 4) + 0);

%% 17. Metric-orthogonal bases
% Given arbitrary columns, |getMetricOrthogonalBasis| produces an
% $M$-orthogonal basis of their span from the eigendecomposition of the Gram
% matrix. It never divides by a metric norm, so null vectors are safe; the
% Gram-Schmidt variant |getMetricOrthogonalBasisViaMgs| raises an error on an
% isotropic vector.
fprintf('--- metric-orthogonal bases ---\n');

V = [1, 0; 1, 1; 0, 2];
Borth = syl.getMetricOrthogonalBasis(V);
disp('Gram before:');
disp(round(V' * g * V, 4) + 0);
disp('Gram after (diagonal in the same metric):');
disp(round(Borth' * g * Borth, 4) + 0);

%% 18. Witt layout and the Hadamard map
% A *Witt space* of signature $(p, q)$ uses $r = \min(p, q)$ *null pairs*:
% from a hyperbolic pair $e_+, e_-$ (with
% $\langle e_\pm, e_\pm \rangle = \pm 1$) it builds
%
% $$u = e_+ + e_-, \quad v = e_+ - e_- \quad \Longrightarrow \quad \langle u, v \rangle = 1, \quad \langle u, u \rangle = \langle v, v \rangle = 0,$$
%
% (up to the normalisation by $1/\sqrt{2}$ that keeps the change of basis
% orthogonal), so the metric matrix is $r$ blocks
% $\left(\begin{array}{cc}0&1\\1&0\end{array}\right)$ followed by a definite
% tail of $|p - q|$ entries. Null vectors, the basic objects of conformal
% geometry (Part VII), are then simply basis vectors. The *Hadamard matrix*
%
% $$H_2 = \frac{1}{\sqrt{2}}\left(\begin{array}{cc}1&1\\1&-1\end{array}\right), \qquad H_2^T\, \mathrm{diag}(1, -1)\, H_2 = \left(\begin{array}{cc}0&1\\1&0\end{array}\right)$$
%
% is the orthogonal change of coordinates to the canonical space:
% |CanonicalSpace|, |mapVectorToCanonical| and their inverses are exact.
fprintf('--- the Witt layout ---\n');

w21 = nuga.WittQuadraticSpace.witt(2, 1);
disp('Witt metric (2,1):');
disp(w21.MetricMatrix);
fprintf('null pairs: %d | tail dimensions: %d | tail sign: %g\n', ...
    w21.NullPairCount, w21.TailDimensions, w21.TailSign);

fprintf('e1 null?       %s\n', string(w21.isNullVector([1; 0; 0])));
fprintf('(1,1,0) null?  %s\n', string(w21.isNullVector([1; 1; 0])));
fprintf('(1,-1,0) null? %s\n', string(w21.isNullVector([1; -1; 0])));

H = w21.getHadamardMatrix();
D = w21.CanonicalSpace.getMetricMatrixDiagonal();
fprintf('canonical diagonal D: %s\n', fmtv(D, 0));
fprintf('H D H'' reproduces M_W: %s\n', string(norm(H * diag(D) * H' - w21.MetricMatrix, 'fro') < 1e-12));

xw = [1; 2; 3];
yw = [-1; 0.5; 2];
fprintf('<x,y> Witt      = %g\n', w21.innerProduct(xw, yw));
fprintf('<x,y> canonical = %g\n', w21.CanonicalSpace.innerProduct(w21.mapVectorToCanonical(xw), ...
    w21.mapVectorToCanonical(yw)));

%%
% Minkowski space $\mathbf{R}^{3,1}$ in the Witt layout.
fprintf('--- Minkowski(4) in the Witt layout ---\n');

wmk4 = nuga.WittQuadraticSpace.minkowski(4);
disp('metric matrix:');
disp(wmk4.getMetricMatrix());
fprintf('null pairs r = %d  tail t = %d  tail sign = %g\n', wmk4.NullPairCount, ...
    wmk4.TailDimensions, wmk4.TailSign);

uw = wmk4.basisVector(1);
vw = wmk4.basisVector(2);
fprintf('<u, v> = %g   <u, u> = %g   <v, v> = %g\n', wmk4.innerProduct(uw, vw), ...
    wmk4.normSquared(uw), wmk4.normSquared(vw));
fprintf('u is null: %s\n', string(wmk4.isNullVector(uw)));

H4 = wmk4.getHadamardMatrix();
fprintf('H'' M_W H = canonical diagonal: %s\n', ...
    string(norm(H4' * wmk4.getMetricMatrix() * H4 - wmk4.CanonicalSpace.getMetricMatrix(), 'fro') < 1e-12));
uCanonical = wmk4.mapVectorToCanonical(uw);
fprintf('u in canonical coordinates: %s   still null: %s\n', fmtv(uCanonical), ...
    string(wmk4.CanonicalSpace.isNullVector(uCanonical)));

%% 19. Null vectors in the Witt plane
% The 2D Witt plane with metric $\left(\begin{array}{cc}0&1\\1&0\end{array}\right)$
% makes the light cone *linear*: $q(x, y) = 2 x y$, so the null directions
% are the coordinate axes. Every vector $(a, 0)$ is null; $(a, b)$ has norm
% $2 a b$. Here the plane is the null pair of |wmk4|.
fprintf('--- quadratic form on the Witt plane ---\n');

wittPlaneVectors = [1, 0; 2, 0.5; 1, 1]';
wittPlaneQ = zeros(1, 3);
for k = 1:3
    vec = wittPlaneVectors(:, k);
    wittPlaneQ(k) = wmk4.normSquared([vec; 0; 0]);
    fprintf('q(%g, %g) = %g\n', vec(1), vec(2), wittPlaneQ(k));
end

%% 20. Converters between representations
% The package |nuga.converters| changes coordinates between representations
% of one quadratic space and keeps weights and scales:
%
%  Converter                      Maps                             Requirement
%  -----------------------------  -------------------------------  ------------------------
%  WittMetricConverter            Witt <-> canonical <-> Sylvester exact; signature (p, q)
%  SymmetricToDiagonalConverter   Sylvester -> canonical           metric eigenvalues in
%                                                                  {-1, 0, +1}
%  SymmetricToInertiaConverter    Sylvester -> inertia form, a     any symmetric metric
%                                 diagonal in {-1, 0, +1}
%  SymmetricToEuclideanConverter  Sylvester -> Euclidean           all eigenvalues +1
%  BilinearSpaceConverter         Sylvester -> Sylvester, by a     any invertible map
%                                 linear change of coordinates
%
% |WittMetricConverter| owns the three spaces of one signature (Witt,
% canonical "metric", Sylvester "quadratic") and moves *vectors*
% ($v \mapsto S v$), *matrices* ($X \mapsto S X S^T$), *subspaces* (basis
% mapped, weight kept), *bivectors* and *similitudes* (normals mapped, scale
% kept) between them with closed-form Hadamard formulas. A computation can
% thus be done in whichever layout is convenient and moved back.
fprintf('--- the Witt metric converter ---\n');

wc = nuga.converters.WittMetricConverter.minkowski(4);
vW = [1; 0; 0; 0];
vM = wc.wittToMetricVector(vW);
fprintf('Witt e0 -> canonical coordinates: %s\n', fmtv(vM));
fprintf('round trip recovers the input: %s\n', string(norm(wc.metricToWittVector(vM) - vW) < 1e-12));

uW = [0.3; -1; 2; 0.5];
vW2 = [1.2; 0.4; -0.7; 1];
lhs = wc.BaseWittSpace.innerProduct(uW, vW2);
rhs = wc.BaseMetricSpace.innerProduct(wc.wittToMetricVector(uW), wc.wittToMetricVector(vW2));
fprintf('inner product preserved by the Witt -> canonical converter: %s\n', string(abs(lhs - rhs) < 1e-12));

sw = wc.BaseWittSpace.subspace([1, 0; 0, 1; 0, 0; 0, 0]);
sc = wc.wittToMetricSubspace(sw);
fprintf('subspace converted: %d %g | round trip same span: %s\n', sc.SubspaceDimensions, sc.Weight, ...
    string(wc.metricToWittSubspace(sc).isSameSpan(sw)));

Cw = zeros(4);
Cw(1, 3) = 1;
Cw = Cw - Cw';
CwMetric = wc.wittToMetricBivectorCoefficients(Cw);
disp('bivector coefficients (C -> S C S''):');
disp(round(CwMetric, 4) + 0);

%%
% The inertia form, and the requirement of the diagonal converter.
fprintf('--- inertia form and the diagonal converter''s requirement ---\n');

% Inertia form: any symmetric metric is congruent to a diagonal matrix with entries in {-1, 0, +1}.
inertia = nuga.converters.SymmetricToInertiaConverter(syl);
fprintf('inertia form diagonal: %s\n', fmtv(inertia.InertiaSpaceBase.getMetricMatrixDiagonal(), 0));
xIn = inertia.toInertia(xPt);
fprintf('norm preserved: %s\n', string(abs(syl.normSquared(xPt) - inertia.InertiaSpaceBase.normSquared(xIn)) < 1e-12));

% The diagonal converter only accepts metrics whose eigenvalues are -1, 0 or +1.
try
    nuga.converters.SymmetricToDiagonalConverter(syl);
catch err
    diagonalConverterError = err;
    fprintf('%s: %s\n', err.identifier, err.message);
end

% The Euclidean converter requires all eigenvalues +1 (a rotated identity metric).
euConv = nuga.converters.SymmetricToEuclideanConverter(nuga.SylvesterQuadraticSpace.sylvester(eye(3)));
xE = euConv.toEuclidean(xPt);
fprintf('Euclidean converter preserves norms: %s\n', ...
    string(abs(euConv.EuclideanSpaceBase.normSquared(xE) - euConv.SymmetricSpaceBase.normSquared(xPt)) < 1e-12));

%%
% The bilinear converter: $M_2 = A^{-T} M_1 A^{-1}$ means that $A$ is an
% isometry from $(V, M_1)$ to $(V, M_2)$.
fprintf('--- the bilinear converter ---\n');

ALin = [1, 0.5, 0; 0, 1, 0.3; 0.2, 0, 1];
M2 = ALin' \ g / ALin;
source = syl;
target = nuga.SylvesterQuadraticSpace.sylvester(M2);
bil = nuga.converters.BilinearSpaceConverter(source, target, ALin);
fprintf('IsIsometry: %s\n', string(bil.IsIsometry));
pSrc = [1; -1; 2];
qSrc = [0.5; 0.5; -1];
fprintf('source inner product : %g\n', round(source.innerProduct(pSrc, qSrc), 10));
fprintf('target inner product : %g\n', round(target.innerProduct(bil.toTarget(pSrc), bil.toTarget(qSrc)), 10));

%% Local functions
function s = fmtv(x, digits)
%FMTV Text of an array as a row, rounded to the given number of decimals (default 4).
if nargin < 2
    digits = 4;
end
s = mat2str(round(x(:).', digits) + 0);
end
