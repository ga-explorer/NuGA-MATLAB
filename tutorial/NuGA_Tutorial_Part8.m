%% NuGA Tutorial, Part VIII: Numerical machinery and errors
% Sections 50-53 of the NuGA-MATLAB tutorial (a port of the NuGApy notebook).
% See |NuGA_Tutorial.m| for the contents and the conventions. Numbers that
% come from random inputs differ from the Python notebook, because MATLAB's
% |RandStream| and NumPy's generators produce different streams.

%% Setup
if isempty(which('nuga.GrassmannSpace'))
    addpath(fileparts(fileparts(which('NuGA_Tutorial_Part8'))));
end
rs = RandStream('mt19937ar', 'Seed', 2026);
e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
sta = nuga.CanonicalQuadraticSpace.minkowski(4);                         % from Section 2
syl = nuga.SylvesterQuadraticSpace.sylvester([2, 1, 0; 1, -1, 0; 0, 0, 3]); % from Section 16

%% 50. Error-free transforms and compensated kernels
% The accuracy-critical kernels are built on *error-free transforms*.
% |twoSum| (Knuth) splits a floating-point addition $a + b = s + e$
% exactly; |twoProduct| splits a product $a b = p + e$ exactly, with
% $p = fl(a b)$. NumPy uses a fused multiply-add for the error term; MATLAB
% has no general FMA, so the port uses Dekker's splitting, which is exact
% for this pattern. Chaining these transforms gives the *Dot2* scheme of
% Ogita, Rump and Oishi: the dot product is computed as if in twice the
% working precision. The kernels are the static methods of
% |nuga.kernels.Accuracy| and |nuga.kernels.Utils|.
fprintf('--- error-free transforms ---\n');

[sumHi, sumLo] = nuga.kernels.Accuracy.twoSum(1e16, 1.0);   % 1.0 is below one ulp of 1e16
fprintf('fl(1e16 + 1)     = %.17g\n', sumHi);
fprintf('the lost part e  = %.17g   (a + b == s + e exactly)\n', sumLo);

[prodHi, prodLo] = nuga.kernels.Accuracy.twoProduct(1.0 / 3.0, 3.0);
fprintf('fl((1/3) * 3)    = %.17g, exact remainder q = %.17g\n', prodHi, prodLo);

%%
% Compensated dot products and sums. The exact dot product of the vectors
% below is 1, and the exact sum of the 3000 terms is 1000. MATLAB's |sum|
% and NumPy's |np.sum| add in different orders and so lose different
% amounts; |nuga.kernels.Utils.numpySum| reproduces NumPy's pairwise order
% (the notebook prints 66), and |neumaierSum| is compensated.
fprintf('--- compensated dot products and sums ---\n');

aC = [1e8; 1.0; -1e8];
bC = [1e8; 1.0; 1e8];
dotPlain = aC' * bC;
dotDot2 = nuga.kernels.Utils.dot2(aC, bC);
dotCompensated = nuga.kernels.Accuracy.compensatedDot(aC, bC);
fprintf('exact dot product = 1\n');
fprintf('  a'' * b             : %g\n', dotPlain);
fprintf('  Utils.dot2          : %g\n', dotDot2);
fprintf('  Accuracy.compensatedDot: %g\n', dotCompensated);

vals = repmat([1e16, 1.0, -1e16], 1, 1000);
sumNumpyOrder = nuga.kernels.Utils.numpySum(vals);
sumNeumaier = nuga.kernels.Utils.neumaierSum(vals);
fprintf('sum of 3000 terms (exact 1000):\n');
fprintf('  sum (MATLAB order)     : %g\n', sum(vals));
fprintf('  Utils.numpySum (NumPy) : %g\n', sumNumpyOrder);
fprintf('  Utils.neumaierSum      : %g\n', sumNeumaier);

%%
% The payoff. The reference values below are exactly rounded: every
% product is split exactly by |twoProduct|, and the $2n$ parts are summed
% exactly by the local function |exactSum| (Shewchuk's algorithm, as in
% Python's |math.fsum|). Note that the Euclidean inner product of the
% library uses the fixed lane-order dot product (deterministic, Section 51),
% not Dot2; the compensated kernels are |nuga.kernels.Utils.dot2| and
% |nuga.kernels.Accuracy.compensatedDot|, used by the indefinite canonical
% metrics and by the accuracy-critical algorithms.
%
% Two cases: (a) $v^T v$ for entries from $10^{-8}$ to $10^{8}$, which is
% well conditioned (all terms positive); (b) an ill-conditioned dot product:
% $x = (v; 1)$ and $y = (w; -fl(v^T w))$, whose exact value is the rounding
% error of the plain product $v^T w$, about $10^{-16}$ of the size of the
% terms (condition number about $10^{16}$).
fprintf('--- the payoff: wide-range and ill-conditioned dot products ---\n');

rsAcc = RandStream('mt19937ar', 'Seed', 0);
vAcc = randn(rsAcc, 101, 1) .* 10.^randi(rsAcc, [-8, 7], 101, 1);
wAcc = randn(rsAcc, 101, 1) .* 10.^randi(rsAcc, [-8, 7], 101, 1);
e101 = nuga.EuclideanQuadraticSpace.euclidean(101);
e102 = nuga.EuclideanQuadraticSpace.euclidean(102);
xIll = [vAcc; 1];
yIll = [wAcc; -(vAcc' * wAcc)];

caseNames = {'(a) v''*v', '(b) ill-conditioned'};
caseX = {vAcc, xIll};
caseY = {vAcc, yIll};
caseSpaces = {e101, e102};
dotErrors = zeros(2, 3);
fprintf('%-21s %-24s %-11s %-11s %-11s\n', 'case', 'exact value', 'plain', 'innerProd', 'dot2');
for k = 1:2
    [pHi, pLo] = nuga.kernels.Utils.twoProduct(caseX{k}, caseY{k});
    exactDot = exactSum([pHi; pLo]);
    candidates = [caseX{k}' * caseY{k}, caseSpaces{k}.innerProduct(caseX{k}, caseY{k}), ...
        nuga.kernels.Utils.dot2(caseX{k}, caseY{k})];
    dotErrors(k, :) = abs(candidates - exactDot) / abs(exactDot);
    fprintf('%-21s %-24.17g %-11.2e %-11.2e %-11.2e\n', caseNames{k}, exactDot, dotErrors(k, :));
end
fprintf('(relative errors; a value of 1 or more means that no digit is correct)\n');

figure('Name', 'Compensated dot product');
bar(categorical({'plain v''*w', 'innerProduct', 'dot2'}, {'plain v''*w', 'innerProduct', 'dot2'}), ...
    max(dotErrors(2, :), 1e-24));
set(gca, 'YScale', 'log');
yline(2^-52, 'k--', 'machine epsilon 2^{-52}');
ylabel('relative error vs exact (floor 10^{-24})');
title('An ill-conditioned dot product (102 terms)');

%% 51. Determinism
% The kernels use a *fixed lane order* (four interleaved accumulation lanes
% combined in a fixed pattern), never a BLAS reduction whose order depends on
% the library and the machine. Repeated calls are bitwise identical, and
% match the C# original and NuGApy. Decompositions (|eig|, |svd|, |schur|)
% come from LAPACK: eigenvectors are unique only up to sign, so compare
% subspaces and invariants rather than columns.
fprintf('--- bitwise determinism ---\n');

repeats = zeros(1, 5);
for k = 1:5
    repeats(k) = e101.innerProduct(vAcc, wAcc);
end
fprintf('bitwise identical over repeats: %s\n', string(all(repeats == repeats(1))));
fprintf('same value as the lane-order kernel nuga.kernels.Utils.dot: %s\n', ...
    string(repeats(1) == nuga.kernels.Utils.dot(vAcc, wAcc)));

%% 52. Performance
% Timings depend on the machine and differ between MATLAB and Python, so
% this port does not reproduce the timing table of the notebook. The
% guidance carries over:
%
% * Build a space *once* and reuse it: Gram data, Schur forms and Hadamard
%   matrices are cached on first use.
% * Prefer the matrix members (|mapColumnVectors|, |getIsometryMatrix|,
%   |expAsMatrix|) when applying the same transformation to many vectors;
%   per-vector members re-run the compensated kernels.
% * |applyExponentialViaKrylov(v, t, m)| with small $m$ is a cheap way to
%   apply the exponential of a large bivector to one vector.
% * In the geometry classes, decode *once* with |decodeOpnsBlade| or
%   |decodeIpnsBlade| and read the record instead of calling several
%   |decode*| members (each repeats the contractions).
% * The library targets small and medium dimensions; the validation suites
%   run $n \le 13$.
%
% A small measurement with |timeit|: one similitude applied to 2000 vectors,
% vector by vector and as one matrix call.
fprintf('--- timing one similitude on 2000 vectors ---\n');

S6 = nuga.EuclideanQuadraticSpace.euclidean(6).randomSimilitude(rs, 4);
points6 = randn(rs, 6, 2000);
tPerVector = timeit(@() mapEachColumn(S6, points6));
tMatrix = timeit(@() S6.mapColumnVectors(points6));
fprintf('mapVector in a loop : %8.2f ms\n', 1e3 * tPerVector);
fprintf('mapColumnVectors    : %8.2f ms\n', 1e3 * tMatrix);
fprintf('same result: %s\n', string(norm(mapEachColumn(S6, points6) - S6.mapColumnVectors(points6), 'fro') < 1e-10));

%% 53. Errors and how to read them
% The library raises an error when an input breaks a mathematical
% precondition, rather than returning a wrong answer. The error identifiers
% carry the Python exception names (|nuga:<PythonError>|), and the messages
% are those of NuGApy (indices in messages are 1-based):
%
%  Identifier              Raised for
%  ----------------------  ------------------------------------------------------
%  nuga:ValueError         wrong shape or dimension, non-finite entries, a
%                          non-skew "bivector", mixed grades, out-of-range counts
%  nuga:IndexError         coordinate indices outside 1..n
%  nuga:RuntimeError       a non-isometry input, null or zero reflection normals,
%                          a grade requirement, a degenerate decoded CGA element,
%                          a wrong signature for CGA/PGA, dimension-specific
%                          members used in another dimension
%  nuga:OverflowError      a bivector exponential not representable in double
%                          precision
%  nuga:ZeroDivisionError  inverting a similitude whose scale is zero
%  nuga:NotImplementedError  Euclidean-only alignment members in a
%                          non-Euclidean metric
%
% A few optimal-frame members do *not* raise on failure: they return a
% fallback, so check the result with |isMetricIsometry| when correctness
% matters. Catch errors by identifier:
%
%   try
%       ...
%   catch err
%       if ~strcmp(err.identifier, 'nuga:ValueError'), rethrow(err); end
%   end
fprintf('--- error handling ---\n');

errorLabels = {'rotation in a plane given by a line', 'PGA space from a non-Galilean metric', ...
    'CGA space from a non-Minkowski metric', 'diagonal converter on a general metric', ...
    'subspace from a 4 x 2 array in R^3', 'bivector from a non-skew matrix', ...
    'subspace with a NaN entry', 'reflection along a null normal (Minkowski)'};
errorCalls = {@() e3.rotation(e3.basisSubspace(1), 0.3), ...
    @() nuga.geometry.PGaGeometricSpace.create(nuga.CanonicalQuadraticSpace.euclidean(4)), ...
    @() nuga.geometry.CanonicalCGaGeometricSpace.create(nuga.CanonicalQuadraticSpace.euclidean(5)), ...
    @() nuga.converters.SymmetricToDiagonalConverter(syl), ...
    @() e3.subspace(ones(4, 2)), ...
    @() e3.bivector(ones(3)), ...
    @() e3.subspace([NaN; 0; 0]), ...
    @() sta.similitude([1; 0; 0; 1])};
errorIdentifiers = cell(1, numel(errorCalls));
errorMessages = cell(1, numel(errorCalls));
for k = 1:numel(errorCalls)
    [errorIdentifiers{k}, errorMessages{k}] = tryCall(errorLabels{k}, errorCalls{k});
end

%% Local functions
function s = exactSum(x)
%EXACTSUM Correctly rounded sum of the entries of x (Shewchuk's partials, as Python's math.fsum).
partials = zeros(1, 0);
for xi = x(:).'
    value = xi;
    count = 0;
    for partial = partials
        y = partial;
        if abs(value) < abs(y)
            [value, y] = deal(y, value);
        end
        hi = value + y;
        lo = y - (hi - value);
        if lo ~= 0
            count = count + 1;
            partials(count) = lo;
        end
        value = hi;
    end
    partials = [partials(1:count), value];
end
% Sum the partials from the largest down, with the half-way correction of math.fsum.
n = numel(partials);
s = 0;
if n > 0
    s = partials(n);
    lo = 0;
    while n > 1
        value = s;
        n = n - 1;
        y = partials(n);
        s = value + y;
        lo = y - (s - value);
        if lo ~= 0
            break;
        end
    end
    if n > 1 && ((lo < 0 && partials(n - 1) < 0) || (lo > 0 && partials(n - 1) > 0))
        y = 2 * lo;
        value = s + y;
        if y == value - s
            s = value;
        end
    end
end
end

function y = mapEachColumn(similitude, points)
%MAPEACHCOLUMN The similitude applied to the columns of points one by one.
y = zeros(size(points));
for k = 1:size(points, 2)
    y(:, k) = similitude.mapVector(points(:, k));
end
end

function [identifier, message] = tryCall(label, fn)
%TRYCALL Call fn and print the error identifier and message it raises (if any).
identifier = '';
message = '';
try
    fn();
    fprintf('%s: no error\n', label);
catch err
    identifier = err.identifier;
    message = err.message;
    fprintf('%s: %s: %s\n', label, identifier, message(1:min(100, end)));
end
end
