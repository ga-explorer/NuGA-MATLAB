classdef Utils
    %UTILS Small numerical kernels (port of nuga.kernels.utils / C# QuadraticSpacesUtils).
    %   The fixed-lane-order kernels (dot, laneReduce, crossProduct, symmetricGram,
    %   symmetricCongruenceLane, symmetricMultiply, diagonalDot) are bit-identical to
    %   NuGApy and to the C# kernels. The compensated kernels (*2 variants) use
    %   Dekker's error-free product instead of an FMA instruction.

    properties (Constant)
        MACHINE_EPSILON = 2.220446049250313e-16
        INV_SQRT2 = 0.70710678118654752440
        SPLITTER = 134217729.0   % 2^27 + 1 (Dekker/Veltkamp splitting)
    end

    methods (Static)
        % ------------------------------------------------------------ shapes

        function x = asVector(v, n)
            %ASVECTOR Column vector of doubles; checks the length when n is given.
            x = double(v);
            if ~isvector(x) && ~isempty(x)
                error('nuga:ValueError', 'expected a vector, got shape %s', mat2str(size(x)));
            end
            x = x(:);
            if nargin >= 2 && ~isempty(n) && numel(x) ~= n
                error('nuga:ValueError', 'Vector dimension mismatch.');
            end
        end

        function x = asMatrix(m, rows, cols)
            %ASMATRIX Matrix of doubles (a vector becomes one column); checks the shape.
            x = double(m);
            if isvector(x) && size(x, 1) == 1 && size(x, 2) ~= 1
                x = x(:);
            end
            if ~ismatrix(x)
                error('nuga:ValueError', 'expected a matrix, got shape %s', mat2str(size(x)));
            end
            if nargin >= 2 && ~isempty(rows) && size(x, 1) ~= rows
                error('nuga:ValueError', 'expected %d rows, got %d', rows, size(x, 1));
            end
            if nargin >= 3 && ~isempty(cols) && size(x, 2) ~= cols
                error('nuga:ValueError', 'expected %d columns, got %d', cols, size(x, 2));
            end
        end

        % ------------------------------------------------ fixed lane order

        function t = laneReduce(P)
            %LANEREDUCE Sum along dimension 1 in the fixed lane order of the C# kernels.
            %   Element i (1-based) goes to lane mod(i-1, 4) (sequential accumulation per
            %   lane), the lanes are combined as (l0 + l1) + (l2 + l3) and the last
            %   mod(n, 4) terms are added one at a time. Returns size [1, size(P, 2:end)].
            sz = size(P);
            n = sz(1);
            P = reshape(P, n, []);
            m = floor(n / 4);
            if m > 0
                lanes = zeros(4, size(P, 2));
                for k = 1:m
                    lanes = lanes + P(4 * k - 3:4 * k, :);
                end
                t = (lanes(1, :) + lanes(2, :)) + (lanes(3, :) + lanes(4, :));
            else
                t = zeros(1, size(P, 2));
            end
            for i = 4 * m + 1:n
                t = t + P(i, :);
            end
            t = reshape(t, [1, sz(2:end)]);
        end

        function s = dot(a, b)
            %DOT Sum of a_i*b_i in the fixed lane order (bit-identical to C# Dot).
            a = a(:); b = b(:);
            if numel(a) ~= numel(b)
                error('nuga:ValueError', 'Vector lengths differ.');
            end
            s = nuga.kernels.Utils.laneReduce(a .* b);
        end

        function s = diagonalDot(a, b, d)
            %DIAGONALDOT Sum of a_i*(d_i*b_i) in the fixed lane order.
            a = a(:); b = b(:); d = d(:);
            if numel(a) ~= numel(b) || numel(a) ~= numel(d)
                error('nuga:ValueError', 'Vector lengths differ.');
            end
            s = nuga.kernels.Utils.laneReduce(a .* (d .* b));
        end

        function C = crossProduct(A, X)
            %CROSSPRODUCT C(i, j) = Dot(A(:, i), X(:, j)) in the fixed lane order.
            %   (C# QuadraticSpacesUtils.CrossProduct.) Computed with per-row outer
            %   products accumulated in four lanes, so no n x k x k temporary is built.
            [n, ka] = size(A);
            kx = size(X, 2);
            if ka == 0 || kx == 0
                C = zeros(ka, kx);
                return;
            end
            if size(X, 1) ~= n
                error('nuga:ValueError', 'Row counts differ.');
            end
            m = floor(n / 4);
            if m > 0
                L1 = zeros(ka, kx); L2 = L1; L3 = L1; L4 = L1;
                for k = 1:m
                    r = 4 * k - 3;
                    L1 = L1 + A(r, :).' .* X(r, :);
                    L2 = L2 + A(r + 1, :).' .* X(r + 1, :);
                    L3 = L3 + A(r + 2, :).' .* X(r + 2, :);
                    L4 = L4 + A(r + 3, :).' .* X(r + 3, :);
                end
                C = (L1 + L2) + (L3 + L4);
            else
                C = zeros(ka, kx);
            end
            for r = 4 * m + 1:n
                C = C + A(r, :).' .* X(r, :);
            end
        end

        function G = symmetricGram(B, MB)
            %SYMMETRICGRAM G(i, j) = Dot(MB(:, i), B(:, j)) for j <= i, mirrored (exactly symmetric).
            k = size(B, 2);
            if k == 0
                G = zeros(0, 0);
                return;
            end
            F = nuga.kernels.Utils.crossProduct(MB, B);
            G = tril(F) + tril(F, -1).';
        end

        function G = symmetricOuterGram(B)
            %SYMMETRICOUTERGRAM B*B', exactly symmetric.
            G = nuga.kernels.Utils.symmetrize(B * B.');
        end

        function R = symmetricCongruence(Q, d)
            %SYMMETRICCONGRUENCE Q*diag(d)*Q', exactly symmetric (BLAS order).
            R = nuga.kernels.Utils.symmetrize((Q .* d(:).') * Q.');
        end

        function R = symmetricCongruenceLane(Q, d)
            %SYMMETRICCONGRUENCELANE C# SymmetricCongruence: Q*diag(d)*Q' in lane order.
            %   Entry (i, j), j <= i, is Dot(Q(i, :).*d, Q(j, :)), mirrored to the upper triangle.
            n = size(Q, 1);
            if n == 0
                R = zeros(0, 0);
                return;
            end
            scaled = Q .* d(:).';
            F = nuga.kernels.Utils.crossProduct(scaled.', Q.');
            R = tril(F) + tril(F, -1).';
        end

        function Y = symmetricMultiply(M, X)
            %SYMMETRICMULTIPLY C# SymmetricMultiply: Y(:, j)(i) = Dot(M(:, i), X(:, j)) (M symmetric).
            if isvector(X) && size(X, 2) ~= 1
                X = X(:);
            end
            Y = nuga.kernels.Utils.crossProduct(M, X);
        end

        function R = symmetricSpectralFunction(V, f)
            %SYMMETRICSPECTRALFUNCTION V*diag(f)*V', exactly symmetric.
            R = nuga.kernels.Utils.symmetricCongruence(V, f);
        end

        function A = symmetrize(A)
            %SYMMETRIZE Copy whose upper triangle mirrors the lower one exactly.
            A = tril(A) + tril(A, -1).';
        end

        function y = applyWittMetric(x, nullPairs, tailSign)
            %APPLYWITTMETRIC Apply the Witt metric (swap each null pair, scale the tail) to rows of x.
            y = x;
            p = 2 * nullPairs;
            y(1:2:p, :) = x(2:2:p, :);
            y(2:2:p, :) = x(1:2:p, :);
            y(p + 1:end, :) = tailSign .* x(p + 1:end, :);
        end

        % --------------------------------------------------------- norms

        function c = columnNorms(A)
            %COLUMNNORMS Euclidean norm of every column (row vector).
            c = sqrt(sum(A .* A, 1));
        end

        function m = maxAbs(values)
            %MAXABS Largest absolute entry (0 for an empty array, NaN propagates).
            if isempty(values)
                m = 0.0;
            else
                m = max(abs(values(:)), [], 'includenan');
            end
        end

        function r = safeNorm(x)
            %SAFENORM Euclidean norm that rescales to avoid underflow/overflow.
            x = x(:);
            s = x.' * x;
            if isfinite(s) && s > 1e-280
                r = sqrt(s);
                return;
            end
            scale = nuga.kernels.Utils.maxAbs(x);
            if ~(scale > 0.0) || ~isfinite(scale)
                r = scale;
                return;
            end
            y = x / scale;
            r = scale * sqrt(y.' * y);
        end

        function tf = isNearSkewSymmetric(A, relativeTolerance)
            %ISNEARSKEWSYMMETRIC |A + A'| <= relativeTolerance * max|A| entrywise (finite A).
            m = nuga.kernels.Utils.maxAbs(A);
            if ~isfinite(m)
                tf = false;
            elseif m == 0.0
                tf = true;
            else
                tf = all(abs(A + A.') <= relativeTolerance * m, 'all');
            end
        end

        % ---------------------------------------------- compensated sums

        function s = neumaierSum(values)
            %NEUMAIERSUM Neumaier's compensated sum, sequential.
            s = 0.0;
            c = 0.0;
            values = values(:);
            for k = 1:numel(values)
                v = values(k);
                t = s + v;
                if abs(s) >= abs(v)
                    c = c + ((s - t) + v);
                else
                    c = c + ((v - t) + s);
                end
                s = t;
            end
            s = s + c;
        end

        function s = numpySum(x)
            %NUMPYSUM Sum of a vector in NumPy's order (pairwise_sum over the whole vector).
            %   Used where NuGApy calls np.sum inside a compensated kernel, so the error
            %   terms are added in the same order (verified bit for bit, n = 1..400).
            s = nuga.kernels.Utils.pairwiseSum(x(:));
        end

        function s = pairwiseSum(x)
            %PAIRWISESUM NumPy's pairwise_sum for a contiguous float64 vector.
            n = numel(x);
            if n < 8
                s = 0.0;
                for i = 1:n
                    s = s + x(i);
                end
            elseif n <= 128
                r = x(1:8);
                last = n - mod(n, 8);
                for i = 9:8:last
                    r = r + x(i:i + 7);
                end
                s = ((r(1) + r(2)) + (r(3) + r(4))) + ((r(5) + r(6)) + (r(7) + r(8)));
                for i = last + 1:n
                    s = s + x(i);
                end
            else
                n2 = floor(n / 2);
                n2 = n2 - mod(n2, 8);
                s = nuga.kernels.Utils.pairwiseSum(x(1:n2)) + nuga.kernels.Utils.pairwiseSum(x(n2 + 1:end));
            end
        end

        % ------------------------------------- error-free transformations

        function [s, e] = twoSum(a, b)
            %TWOSUM Knuth's error-free sum: a + b = s + e exactly (elementwise).
            s = a + b;
            bv = s - a;
            e = (a - (s - bv)) + (b - bv);
        end

        function [hi, lo] = split(a)
            %SPLIT Veltkamp splitting a = hi + lo with 26-bit halves (elementwise).
            c = nuga.kernels.Utils.SPLITTER .* a;
            hi = c - (c - a);
            lo = a - hi;
        end

        function [p, e] = twoProduct(a, b)
            %TWOPRODUCT Dekker's error-free product: a*b = p + e exactly (elementwise).
            %   Equal to (a*b, fma(a, b, -a*b)) unless the splitting overflows (|x| > ~1e300).
            p = a .* b;
            [ah, al] = nuga.kernels.Utils.split(a);
            [bh, bl] = nuga.kernels.Utils.split(b);
            e = ((ah .* bh - p) + ah .* bl + al .* bh) + al .* bl;
        end

        function r = fma(a, b, c)
            %FMA Emulated fused multiply-add round(a*b + c) (elementwise).
            %   Exact for the error-free pattern fma(a, b, -a*b); otherwise within one
            %   rounding of the exact value. Use it wherever NuGApy calls math.fma.
            [p, e] = nuga.kernels.Utils.twoProduct(a, b);
            [s, se] = nuga.kernels.Utils.twoSum(p, c);
            r = s + (se + e);
        end

        function d = determinant2x2Symmetric(a, d, b)
            %DETERMINANT2X2SYMMETRIC a*d - b*b with compensation for the b*b rounding.
            w = b * b;
            e = nuga.kernels.Utils.fma(-b, b, w);
            f = nuga.kernels.Utils.fma(a, d, -w);
            d = f + e;
        end

        function s = dot2(a, b)
            %DOT2 Compensated dot product (Ogita-Rump-Oishi Dot2), sequential.
            a = a(:); b = b(:);
            s = 0.0;
            c = 0.0;
            for i = 1:numel(a)
                [p, pe] = nuga.kernels.Utils.twoProduct(a(i), b(i));
                nxt = s + p;
                z = nxt - s;
                c = c + ((s - (nxt - z)) + (p - z) + pe);
                s = nxt;
            end
            s = s + c;
        end

        function s = diagonalDot2(a, b, d)
            %DIAGONALDOT2 Compensated sum of a_i*d_i*b_i (Dot2 on a and d.*b).
            a = a(:); b = b(:); d = d(:);
            s = 0.0;
            c = 0.0;
            for i = 1:numel(a)
                db = d(i) * b(i);
                [p, pe] = nuga.kernels.Utils.twoProduct(a(i), db);
                nxt = s + p;
                z = nxt - s;
                c = c + ((s - (nxt - z)) + (p - z) + pe);
                s = nxt;
            end
            s = s + c;
        end

        function s = diagonalDistanceSquared2(a, b, d)
            %DIAGONALDISTANCESQUARED2 Compensated sum of d_i*(a_i - b_i)^2 (d_i in {-1, 0, 1}).
            a = a(:); b = b(:); d = d(:);
            s = 0.0;
            c = 0.0;
            for i = 1:numel(a)
                di = d(i);
                if di == 0.0
                    continue;
                end
                ai = a(i);
                mb = -b(i);
                x = ai + mb;
                z0 = x - ai;
                xe = (ai - (x - z0)) + (mb - z0);
                [sq, sqe0] = nuga.kernels.Utils.twoProduct(x, x);
                sqe = sqe0 + 2.0 * x * xe;
                if di < 0.0
                    sq = -sq;
                    sqe = -sqe;
                end
                nxt = s + sq;
                z = nxt - s;
                c = c + ((s - (nxt - z)) + (sq - z) + sqe);
                s = nxt;
            end
            s = s + c;
        end

        % ------------------------------------------------- determinants

        function [sgn, logAbs] = determinantSignInPlace(M, pivotTolerance)
            %DETERMINANTSIGNINPLACE Sign and log|det| of a square matrix.
            %   Returns (0, -Inf) when a pivot is not larger than pivotTolerance. The name is
            %   that of the C# method; the argument is not changed here.
            d = nuga.kernels.DeterminantData.fromSquareMatrix(M, pivotTolerance);
            sgn = d.Sign;
            logAbs = d.LogAbs;
        end

        function [sgn, logAbs] = slogdet(A)
            %SLOGDET Sign and natural log of |det(A)| (numpy.linalg.slogdet).
            d = nuga.kernels.DeterminantData.fromSquareMatrix(A);
            sgn = d.Sign;
            logAbs = d.LogAbs;
        end

        function s = permutationSign(p)
            %PERMUTATIONSIGN Sign (+1 or -1) of the permutation given as an index vector.
            n = numel(p);
            visited = false(1, n);
            s = 1;
            for i = 1:n
                % A cycle of length m is a product of m - 1 transpositions.
                j = p(i);
                while ~visited(i) && j ~= i
                    visited(j) = true;
                    s = -s;
                    j = p(j);
                end
            end
        end

        function d = columnMinors(Q, rows)
            %COLUMNMINORS Determinants of many k x k row selections of an n x k matrix.
            %   d(i) = det(Q(rows(i, :), :)) for an m x k index matrix rows. These are the
            %   Pluecker coordinates of the column span. All minors are eliminated together,
            %   with partial pivoting in each of them, so there is no loop over the rows.
            [m, k] = size(rows);
            switch k
                case 0
                    d = ones(m, 1);
                case 1
                    d = Q(rows);
                    d = d(:);
                case 2
                    a = Q(:, 1);
                    b = Q(:, 2);
                    d = a(rows(:, 1)) .* b(rows(:, 2)) - b(rows(:, 1)) .* a(rows(:, 2));
                otherwise
                    % A(i, r, c) is entry (r, c) of minor i.
                    A = zeros(m, k, k);
                    for c = 1:k
                        q = Q(:, c);
                        A(:, :, c) = reshape(q(rows), m, k);
                    end
                    d = ones(m, 1);
                    index = (1:m).';
                    for c = 1:k
                        [~, p] = max(abs(A(:, c:k, c)), [], 2);
                        p = p + c - 1;
                        moved = p ~= c;
                        d(moved) = -d(moved);
                        for j = c:k                              % swap rows c and p of each minor
                            at = index + (p - 1) * m + (j - 1) * m * k;
                            pivotRow = A(at);
                            A(at) = A(:, c, j);
                            A(:, c, j) = pivotRow;
                        end
                        pivot = A(:, c, c);
                        d = d .* pivot;
                        pivot(pivot == 0.0) = 1.0;               % the minor is already zero
                        if c < k
                            factors = A(:, c + 1:k, c) ./ pivot;
                            A(:, c + 1:k, c + 1:k) = A(:, c + 1:k, c + 1:k) - factors .* A(:, c, c + 1:k);
                        end
                    end
            end
        end

        % ----------------------------------------------- linear algebra

        function [w, V] = eigh(G)
            %EIGH Eigen-decomposition of a symmetric matrix, ascending (numpy.linalg.eigh).
            %   Returns the eigenvalues as a column vector and the eigenvectors as columns.
            if isempty(G)
                w = zeros(0, 1);
                V = zeros(size(G));
                return;
            end
            G = (G + G.') / 2;
            [V, D] = eig(G);
            [w, idx] = sort(real(diag(D)));
            V = V(:, idx);
        end

        function X = pinv(A, rcond)
            %PINV Moore-Penrose pseudo-inverse with NumPy's cut (s > rcond*max(s), rcond = 1e-15).
            if nargin < 2 || isempty(rcond)
                rcond = 1e-15;
            end
            [m, n] = size(A);
            if m == 0 || n == 0
                X = zeros(n, m);
                return;
            end
            [U, S, V] = svd(A, 'econ');
            s = diag(S);
            cutoff = rcond * max(s);
            large = s > cutoff;
            inv = zeros(size(s));
            inv(large) = 1 ./ s(large);
            X = (V .* inv.') * U.';
        end

        function [x, residuals, rankA, s] = lstsq(A, b, rcond)
            %LSTSQ Minimum-norm least-squares solution (numpy.linalg.lstsq, rcond=None default).
            [m, n] = size(A);
            if nargin < 3 || isempty(rcond)
                rcond = nuga.kernels.Utils.MACHINE_EPSILON * max(m, n);
            end
            [U, S, V] = svd(A, 'econ');
            s = diag(S);
            if isempty(s)
                x = zeros(n, size(b, 2));
                residuals = zeros(0, 1);
                rankA = 0;
                return;
            end
            cutoff = rcond * s(1);
            keep = s > cutoff;
            rankA = sum(keep);
            inv = zeros(size(s));
            inv(keep) = 1 ./ s(keep);
            x = V * (inv .* (U.' * b));
            if rankA == n && m > n
                residuals = sum((A * x - b).^2, 1).';
            else
                residuals = zeros(0, 1);
            end
        end

        % --------------------------------------------------- misc

        function y = sinc(x)
            %SINC sin(x)/x with sinc(0) = 1.
            if x == 0.0
                y = 1.0;
            else
                y = sin(x) / x;
            end
        end

        function y = sinhc(x)
            %SINHC sinh(x)/x with sinhc(0) = 1 (Inf on overflow, as .NET).
            if x == 0.0
                y = 1.0;
            else
                y = sinh(x) / x;
                if isinf(sinh(x))
                    y = Inf;
                end
            end
        end

        function tf = reverseIsNegativeOfGrade(grade)
            %REVERSEISNEGATIVEOFGRADE True when the reverse of a grade-k blade is its negative (k mod 4 in {2, 3}).
            tf = mod(grade, 4) >= 2;
        end

        function y = csExp(x)
            %CSEXP exp with .NET overflow behaviour (MATLAB already returns Inf).
            y = exp(x);
        end

        function y = csCosh(x)
            %CSCOSH cosh with .NET overflow behaviour.
            y = cosh(x);
        end

        function y = csSinh(x)
            %CSSINH sinh with .NET overflow behaviour.
            y = sinh(x);
        end
    end
end
