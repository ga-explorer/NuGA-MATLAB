classdef Linalg
    %LINALG Dense linear-algebra helpers (port of nuga.kernels.linalg).
    %   Real Schur form and its reordering, skew exponentials, orthogonal logarithms,
    %   pseudo-inverses, null spaces, Procrustes frames and principal angles. Like the
    %   Python module these re-implement GAFL / MathNet helpers.

    methods (Static)
        % --------------------------------------------------------- Schur form

        function [T, Q] = realSchur(A)
            %REALSCHUR Real Schur form A = Q*T*Q'. Returns [T, Q] (Python order).
            [Q, T] = schur(double(A), 'real');
        end

        function sizes = elementaryBlockSizes(T)
            %ELEMENTARYBLOCKSIZES Sizes (1 or 2) of the diagonal blocks of a quasi-triangular matrix.
            n = size(T, 1);
            sizes = zeros(1, 0);
            i = 1;
            while i <= n
                if i + 1 <= n && T(i + 1, i) ~= 0.0
                    sizes(end + 1) = 2; %#ok<AGROW>
                    i = i + 2;
                else
                    sizes(end + 1) = 1; %#ok<AGROW>
                    i = i + 1;
                end
            end
        end

        function [Qs, Ts] = orderRealSchur(T, Q, select)
            %ORDERREALSCHUR Reorder a real Schur form so the selected blocks come first (LAPACK dtrsen).
            %   select is a logical per column; for a 2x2 block marking either column moves
            %   it. Returns [Q', T']. Raises nuga:RuntimeError if a block swap is rejected.
            sel = logical(select(:));
            n = size(T, 1);
            i = 1;
            while i <= n
                if i + 1 <= n && T(i + 1, i) ~= 0.0
                    flag = sel(i) || sel(i + 1);
                    sel(i) = flag;
                    sel(i + 1) = flag;
                    i = i + 2;
                else
                    i = i + 1;
                end
            end
            try
                [Qs, Ts] = ordschur(Q, T, sel);
            catch ME
                error('nuga:RuntimeError', 'Schur reordering failed (block swap rejected): %s', ME.message);
            end
        end

        % --------------------------------------------------- skew exponentials

        function A = enforceSkewSymmetry(A)
            %ENFORCESKEWSYMMETRY Skew part 0.5*(A - A').
            A = 0.5 * (A - A.');
        end

        function planes = skewPlanes(skew, frame)
            %SKEWPLANES Invariant planes of a skew matrix K = sum_p W_p (U1 U2' - U2 U1'), W_p > 0.
            %   Port of SkewSymmetricPlanes.Decompose. Returns a struct array with fields
            %   U1, U2 (column vectors) and W (positive weight). Optional frame maps U1, U2.
            planes = struct('U1', {}, 'U2', {}, 'W', {});
            m = size(skew, 1);
            if m < 2
                return;
            end
            K = nuga.kernels.Linalg.enforceSkewSymmetry(skew);
            scale = norm(K, 'fro');
            if ~isfinite(scale)
                error('nuga:ValueError', 'Matrix contains NaN or infinity.');
            end
            if scale == 0.0
                return;
            end
            blockTol = 64.0 * nuga.kernels.Utils.MACHINE_EPSILON * scale;
            if m == 2
                Q = eye(2);
                T = K;
            else
                [T, Q] = nuga.kernels.Linalg.realSchur(K);
            end
            i = 1;
            while i <= m
                if i + 1 <= m && abs(T(i + 1, i)) > blockTol
                    w = 0.5 * (T(i, i + 1) - T(i + 1, i));
                    u1 = Q(:, i);
                    u2 = Q(:, i + 1);
                    if nargin >= 2 && ~isempty(frame)
                        u1 = frame * u1;
                        u2 = frame * u2;
                    end
                    if w < 0.0
                        [u1, u2] = deal(u2, u1);
                        w = -w;
                    end
                    if w > blockTol
                        planes(end + 1) = struct('U1', u1, 'U2', u2, 'W', w); %#ok<AGROW>
                    end
                    i = i + 2;
                else
                    i = i + 1;
                end
            end
        end

        function X = matrixExponential(A)
            %MATRIXEXPONENTIAL exp(A) by scaling, the Pade approximation of degree 13 and squaring.
            %   It scales to the 1-norm 2 or less. Methods that scale less can lose three digits for norms between 3 and 20.
            n = size(A, 1);
            largest = max([0, sum(abs(A), 1)]);
            if ~isfinite(largest), error('nuga:ValueError', 'The matrix must be finite.'); end
            [~, e] = log2(largest);
            squarings = max(e - 1, 0);
            A = A / 2 ^ squarings;
            k = 1:13;
            p = cumprod([1, (14 - k) ./ (k .* (27 - k))]);     % the coefficients of the numerator
            one = eye(n);
            A2 = A * A;
            even = p(13) * one; odd = p(14) * one;
            for k = 11:-2:1
                even = even * A2 + p(k) * one;
                odd = odd * A2 + p(k + 1) * one;
            end
            odd = A * odd;
            % This form of (V - U) \ (V + U) has smaller rounding errors, because the matrix of the system is near the identity.
            X = one + 2 * ((even - odd) \ odd);
            for k = 1:squarings, X = X * X; end
        end

        function R = expMatrixFromSkewPlanes(planes, n)
            %EXPMATRIXFROMSKEWPLANES exp(K) from the planes of K.
            %   I + sum sin(w)(a b' - b a') - 2 sin^2(w/2)(a a' + b b').
            R = eye(n);
            for p = 1:numel(planes)
                a = planes(p).U1;
                b = planes(p).U2;
                w = planes(p).W;
                sine = sin(w);
                hs = sin(0.5 * w);
                damping = -2.0 * hs * hs;
                R = R + (sine * (a * b.' - b * a.') + damping * (a * a.' + b * b.'));
            end
        end

        function R = expOfSkewSymmetric(A, tolerance) %#ok<INUSD>
            %EXPOFSKEWSYMMETRIC Exponential of a skew-symmetric matrix, orthogonal to working precision.
            K = nuga.kernels.Linalg.enforceSkewSymmetry(A);
            R = nuga.kernels.Linalg.expMatrixFromSkewPlanes(nuga.kernels.Linalg.skewPlanes(K), size(K, 1));
        end

        function L = logOfOrthogonal(R, tolerance) %#ok<INUSD>
            %LOGOFORTHOGONAL Principal logarithm of a rotation matrix (in SO(n)) as a skew matrix.
            %   Computed from the invariant planes of R; see
            %   nuga.kernels.OrthogonalMatrixDecomposition. The tolerance is accepted for
            %   compatibility and not used. Raises nuga:ValueError for det(R) = -1.
            L = nuga.kernels.OrthogonalMatrixDecomposition.logOfOrthogonal(R);
        end

        % ------------------------------------------------ inverses/null spaces

        function X = symmetricPseudoInverse(G, rankTolerance)
            %SYMMETRICPSEUDOINVERSE Pseudo-inverse of a symmetric matrix by eigen-decomposition.
            G = 0.5 * (G + G.');
            if isempty(G)
                X = zeros(size(G));
                return;
            end
            [w, V] = nuga.kernels.Utils.eigh(G);
            cut = rankTolerance * max(1.0, max(abs(w)));
            safe = w;
            safe(w == 0.0) = 1.0;
            inv = zeros(size(w));
            keep = abs(w) > cut;
            inv(keep) = 1.0 ./ safe(keep);
            X = (V .* inv.') * V.';
            X = 0.5 * (X + X.');
        end

        function N = nullSpaceBasis(A, rankTolerance)
            %NULLSPACEBASIS Orthonormal basis of the numerical null space (relative singular-value cut).
            A = double(A);
            n = size(A, 2);
            if isempty(A)
                N = eye(n);
                return;
            end
            [~, S, V] = svd(A);
            r0 = min(size(S));
            s = S(sub2ind(size(S), 1:r0, 1:r0)).';   % diag(S) would build a matrix for 1 x n or n x 1 S
            if isempty(s)
                cut = rankTolerance;
            else
                cut = rankTolerance * max(1.0, s(1));
            end
            r = sum(s > cut);
            N = V(:, r + 1:end);
        end

        function F = orthonormalFrame(A, rankTolerance)
            %ORTHONORMALFRAME Orthonormal basis of the column span (SVD with rank cut).
            A = double(A);
            if size(A, 2) == 0
                F = A;
                return;
            end
            [U, S, ~] = svd(A, 'econ');
            s = diag(S);
            if nargin < 2 || isempty(rankTolerance)
                rankTolerance = nuga.kernels.Utils.MACHINE_EPSILON * max(size(A));
            end
            if isempty(s)
                r = 0;
            else
                r = sum(s > rankTolerance * s(1));
            end
            F = U(:, 1:r);
        end

        % ------------------------------------------------- Procrustes frames

        function R = refineFrameIsometry(R, frameA, frameB)
            %REFINEFRAMEISOMETRY Newton refinement of a Procrustes solution with small residuals.
            %   The SVD of the cross-covariance B*A' loses accuracy in proportion to the
            %   square of the condition number of the frame. A Newton step uses only the
            %   residual E = B - R*A and removes that error. With A = P*S*K' the correction is
            %   exp(W)*R, where in the basis R*P the skew matrix W has the entries
            %       (F(i,j)*s(j) - s(i)*F(j,i)) / (s(i)^2 + s(j)^2),   F = (R*P)'*E*K.
            %   Frames with large residuals are returned unchanged.
            n = size(frameA, 1);
            if size(frameA, 2) == 0
                return;
            end
            [P, S, K] = svd(frameA);
            s = S(1:n + 1:end);
            s = s(1:min(size(S))).';
            rankA = sum(s > 1e-12 * s(1));
            if rankA == 0
                return;
            end
            sigma = zeros(n, 1);
            sigma(1:rankA) = s(1:rankA);
            K = K(:, 1:rankA);
            total = sigma .^ 2 + (sigma .^ 2).';
            total(total == 0.0) = Inf;                   % directions the frame does not see
            for pass = 1:2
                basis = R * P;
                F = zeros(n, n);
                F(:, 1:rankA) = basis.' * ((frameB - R * frameA) * K);
                % Valid only while the residual is small against the frame in each direction.
                if ~all(nuga.kernels.Utils.columnNorms(F(:, 1:rankA)) <= 1e-3 * sigma(1:rankA).')
                    return;
                end
                X = F .* sigma.';
                W = (X - X.') ./ total;
                if ~all(isfinite(W(:)))
                    return;
                end
                updated = (basis + basis * (W + 0.5 * (W * W))) * P.';
                % One step back to the nearest orthogonal matrix.
                R = updated + 0.5 * updated * (eye(n) - updated.' * updated);
                if max(abs(W(:))) <= 1e-9
                    return;
                end
            end
        end

        function x = refineSmallestSingularVector(A, v)
            %REFINESMALLESTSINGULARVECTOR One step of inverse iteration, x = (A'A) \ v, normalised.
            %   v is the last right singular vector of A. The SVD finds it with an absolute
            %   error, which can hide its small components if the columns of A have very
            %   different lengths. The triangular solves with A = Q*R keep them.
            x = v;
            k = size(A, 2);
            if size(A, 1) < k
                return;
            end
            [~, R] = qr(A, 'econ');
            if any(R(1:k + 1:end) == 0.0)
                return;
            end
            lower.LT = true;
            upper.UT = true;
            % R is nearly singular on purpose. The second output turns off MATLAB's warning about it.
            [z, ~] = linsolve(R.', v, lower);
            [y, ~] = linsolve(R, z, upper);
            if ~(norm(y) > 0.0) || ~isfinite(norm(y))
                m = max(abs(y));
                if ~(m > 0.0) || ~isfinite(m)
                    return;
                end
                y = y / m;
            end
            x = y / norm(y);
        end

        function R = optimalEuclideanFrameIsometry(frameA, frameB)
            %OPTIMALEUCLIDEANFRAMEISOMETRY Orthogonal R minimising ||R*A - B||_F (orthogonal Procrustes).
            nuga.kernels.Linalg.checkFramePair(frameA, frameB);
            [U, ~, V] = svd(frameB * frameA.');
            R = nuga.kernels.Linalg.refineFrameIsometry(U * V.', frameA, frameB);
        end

        function R = optimalEuclideanFrameRotation(frameA, frameB)
            %OPTIMALEUCLIDEANFRAMEROTATION Rotation R in SO(n) minimising ||R*A - B||_F (Kabsch).
            nuga.kernels.Linalg.checkFramePair(frameA, frameB);
            [U, ~, V] = svd(frameB * frameA.');
            R = U * V.';
            if det(R) < 0.0
                % Not the unconstrained minimum, so the refinement does not apply to it.
                U(:, end) = -U(:, end);
                R = U * V.';
            else
                R = nuga.kernels.Linalg.refineFrameIsometry(R, frameA, frameB);
            end
        end

        function checkFramePair(frameA, frameB)
            %CHECKFRAMEPAIR Raise nuga:ValueError when two frames cannot be multiplied (NumPy matmul error).
            if size(frameA, 1) ~= size(frameB, 1) || size(frameA, 2) ~= size(frameB, 2)
                error('nuga:ValueError', 'matmul: frames of shape %s and %s do not match.', ...
                    mat2str(size(frameA)), mat2str(size(frameB)));
            end
        end

        function [aligned, S] = alignOrthonormalFrame(source, target, zeroTolerance)
            %ALIGNORTHONORMALFRAME Align source to target with an orthogonal map of the ambient space.
            %   Returns [S*source, S] with S the n x n orthogonal matrix minimising
            %   ||S*source - target||_F. Frames that already agree give S = I.
            if ~isequal(size(source), size(target))
                error('nuga:ValueError', 'Frames must have the same shape.');
            end
            n = size(source, 1);
            if size(source, 2) == 0 || norm(target - source, 'fro') <= zeroTolerance * max(1.0, norm(source, 'fro'))
                aligned = source;
                S = eye(n);
                return;
            end
            S = nuga.kernels.Linalg.optimalEuclideanFrameIsometry(source, target);
            aligned = S * source;
        end

        function X = reciprocalFrame(F, rankTolerance, inverseGramProduct)
            %RECIPROCALFRAME X in span(F) with X'*M*F = I, or [] if F is not independent enough.
            %   F = Q*R gives X = L/R' with L = Q*inv(Q'*M*Q). The function handle
            %   inverseGramProduct computes L from Q (leave it out for M = I, where L = Q).
            %   The Gram matrix of F itself would square its condition number.
            X = [];
            [n, k] = size(F);
            if k > n
                return;
            end
            if k == 0
                X = F;
                return;
            end
            lengths = nuga.kernels.Utils.columnNorms(F);
            if ~all(lengths > 0.0) || ~all(isfinite(lengths))
                return;
            end
            % Exact scaling by powers of two, so that columns of very different lengths do
            % not look dependent.
            [~, e] = log2(lengths);
            [Q, R] = qr(pow2(F, -repmat(e, n, 1)), 'econ');
            if ~all(abs(R(1:k + 1:end)) > rankTolerance)
                return;
            end
            if nargin >= 3 && ~isempty(inverseGramProduct)
                Q = inverseGramProduct(Q);
                if isempty(Q)
                    return;
                end
            end
            X = pow2(Q / R.', -repmat(e, n, 1));
        end

        % ---------------------------------------------------- random helpers

        function A = randomSkewMatrix(rng, n, lo, hi)
            %RANDOMSKEWMATRIX Skew matrix with upper entries uniform in [lo, hi].
            if nargin < 3 || isempty(lo), lo = -1.0; end
            if nargin < 4 || isempty(hi), hi = 1.0; end
            A = zeros(n, n);
            mask = triu(true(n), 1);
            A(mask) = lo + (hi - lo) * rand(rng, nnz(mask), 1);
            A = A - A.';
        end

        function Q = randomOrthogonalMatrix(rng, n, k)
            %RANDOMORTHOGONALMATRIX Haar-distributed n x k matrix with orthonormal columns.
            if nargin < 3 || isempty(k)
                k = n;
            end
            Z = randn(rng, n, k);
            [Q, R] = qr(Z, 'econ');
            d = diag(R);
            d(d == 0.0) = 1.0;
            Q = Q .* sign(d).';
        end

        function v = randomVector(rng, n, scale)
            %RANDOMVECTOR Random direction scaled to length |scale| (GAFL GetMathNetRealVector(n, scale)).
            if nargin < 3 || isempty(scale)
                scale = 1.0;
            end
            v = -1.0 + 2.0 * rand(rng, n, 1);
            nv = norm(v);
            while nv == 0.0
                v = -1.0 + 2.0 * rand(rng, n, 1);
                nv = norm(v);
            end
            v = v * (scale / nv);
        end

        % ------------------------------------------------- principal angles

        function noise = principalSineNoiseFloor(n, angleCount, largeCount)
            %PRINCIPALSINENOISEFLOOR Largest sine that rounding alone can give to a shared direction.
            %   noise = principalSineNoiseFloor(n, angleCount, largeCount) bounds the singular
            %   values of the refined residual of an angleCount-frame against a largeCount-frame
            %   of R^n in a direction that belongs to both spans.
            noise = 8.0 * (sqrt(n) + sqrt(angleCount)) * (largeCount + 1) * nuga.kernels.Utils.MACHINE_EPSILON;
        end

        function angles = euclideanPrincipalAngles(Qa, Qb)
            %EUCLIDEANPRINCIPALANGLES Principal angles (ascending column) between two orthonormal frames.
            %   Cosines from svd(Qlarge'*Qsmall) give the large angles and sines from the
            %   residual the small ones (Knyazev-Argentati), so both ends are accurate. The
            %   residual is projected twice, which removes the rounding error left in
            %   span(Qlarge) by the first pass. A sine at the rounding-noise floor is a shared
            %   direction: its angle is exactly 0. Two lines use theta = 2*asin(|b -+ a|/2),
            %   which keeps full relative accuracy on all of [0, pi/2].
            if size(Qa, 2) <= size(Qb, 2)
                small = Qa;
                large = Qb;
            else
                small = Qb;
                large = Qa;
            end
            k = size(small, 2);
            if k == 0
                angles = zeros(0, 1);
                return;
            end
            if size(large, 2) == 1
                if large.' * small >= 0.0
                    d = small - large;
                else
                    d = small + large;
                end
                angles = 2.0 * asin(min(1.0, norm(d) / 2.0));
                return;
            end
            C = large.' * small;
            cosines = min(max(svd(C), 0.0), 1.0);                 % descending
            resid = small - large * C;
            resid = resid - large * (large.' * resid);
            sines = sort(min(max(svd(resid), 0.0), 1.0));         % ascending: same angle order
            sines(sines <= nuga.kernels.Linalg.principalSineNoiseFloor(size(small, 1), k, size(large, 2))) = 0.0;
            angles = asin(sines);
            wide = cosines .^ 2 < 0.5;
            angles(wide) = acos(cosines(wide));
            angles = sort(angles);
        end

        function s = largestPrincipalSine(Qa, Qb)
            %LARGESTPRINCIPALSINE Sine of the largest principal angle between two orthonormal frames.
            %   Largest singular value of the twice-projected residual, exactly 0 when it is at
            %   the rounding-noise floor. Two lines use sin(theta) = |b -+ a|*sqrt((1+|a.b|)/2),
            %   accurate to relative eps for every angle.
            if size(Qa, 2) == 1 && size(Qb, 2) == 1
                c = Qa.' * Qb;
                if c >= 0.0
                    d = Qb - Qa;
                else
                    d = Qb + Qa;
                end
                s = min(1.0, norm(d) * sqrt(0.5 * (1.0 + min(1.0, abs(c)))));
                return;
            end
            resid = Qb - Qa * (Qa.' * Qb);
            resid = resid - Qa * (Qa.' * resid);
            if isempty(resid)
                s = 0.0;
                return;
            end
            s = min(1.0, norm(resid, 2));
            if s <= nuga.kernels.Linalg.principalSineNoiseFloor(size(Qa, 1), min(size(Qa, 2), size(Qb, 2)), size(Qa, 2))
                s = 0.0;
            end
        end

        function R = optimalEuclideanSubspaceRotation(Qa, Qb, weights) %#ok<INUSD>
            %OPTIMALEUCLIDEANSUBSPACEROTATION Direct rotation taking span(Qa) to span(Qb) through the principal planes.
            %   Each principal pair (u_j, v_j) is rotated by its principal angle inside the
            %   plane span{u_j, v_j}; the complement of all those planes is fixed.
            n = size(Qa, 1);
            if size(Qa, 2) == 0
                R = eye(n);
                return;
            end
            [U, ~, V] = svd(Qa.' * Qb, 'econ');
            ua = Qa * U;
            vb = Qb * V;
            R = eye(n);
            for j = 1:size(ua, 2)
                a = ua(:, j);
                b = vb(:, j);
                c = min(max(a.' * b, -1.0), 1.0);
                w = b - c * a;
                sn = norm(w);
                if sn <= 1e-15
                    continue;
                end
                w = w / sn;
                R = R + (c - 1.0) * (a * a.' + w * w.') + sn * (w * a.' - a * w.');
            end
        end

        function R = optimalEuclideanFrameRotationWeighted(fa, fb, weights)
            %OPTIMALEUCLIDEANFRAMEROTATIONWEIGHTED Kabsch rotation with optional column weights.
            %   Minimises sum_i weights(i) * |R*a_i - b_i|^2 over the columns of the frames.
            if nargin >= 3 && ~isempty(weights)
                w = sqrt(weights(:).');
                R = nuga.kernels.Linalg.optimalEuclideanFrameRotation(fa .* w, fb .* w);
            else
                R = nuga.kernels.Linalg.optimalEuclideanFrameRotation(fa, fb);
            end
        end

        function R = optimalEuclideanFrameIsometryWeighted(fa, fb, weights)
            %OPTIMALEUCLIDEANFRAMEISOMETRYWEIGHTED Procrustes isometry with optional column weights.
            %   Minimises sum_i weights(i) * |R*a_i - b_i|^2 over the columns of the frames.
            if nargin >= 3 && ~isempty(weights)
                w = sqrt(weights(:).');
                R = nuga.kernels.Linalg.optimalEuclideanFrameIsometry(fa .* w, fb .* w);
            else
                R = nuga.kernels.Linalg.optimalEuclideanFrameIsometry(fa, fb);
            end
        end

        function Q = orthonormalizeColumns(A)
            %ORTHONORMALIZECOLUMNS Euclidean-orthonormal basis of the column span (thin QR, sign-normalised).
            A = double(A);
            if size(A, 2) == 0
                Q = A;
                return;
            end
            [Q, R] = qr(A, 'econ');
            d = sign(diag(R));
            d(d == 0.0) = 1.0;
            Q = Q .* d.';
        end

        function R = optimalEuclideanSubspaceRotationOfFrames(fa, fb, weights)
            %OPTIMALEUCLIDEANSUBSPACEROTATIONOFFRAMES GAFL GetOptimalEuclideanSubspaceRotationMatrix on arbitrary frames.
            if nargin < 3
                weights = [];
            end
            R = nuga.kernels.Linalg.optimalEuclideanSubspaceRotation( ...
                nuga.kernels.Linalg.orthonormalizeColumns(fa), ...
                nuga.kernels.Linalg.orthonormalizeColumns(fb), weights);
        end
    end
end
