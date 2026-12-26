classdef Reflections
    %REFLECTIONS Factorization of a metric isometry into the smallest number of reflections (port of nuga.kernels.reflections).
    %   The kernel is shared by every space. It works in canonical coordinates, where the metric is M = diag(eta) with
    %   entries +-1 and 0, and it returns normals with A = H(n1)*H(n2)*...
    %
    %   How many reflections are needed. Let r = rank(A - I), and let d be the dimension of the part of im(A - I) that
    %   lies in the radical of the metric. The smallest number of reflections is r + d, or r + d + 2 if A ~= I and the
    %   span of the normals is totally isotropic. For a non-degenerate metric d = 0, and this is Scherk's theorem, the
    %   sharp form of the Cartan-Dieudonne theorem. The minimum is at most the dimension n, with one exception: a
    %   translation along a null direction in the signature (1, 1, 1) needs 4 reflections, with n = 3.
    %
    %   Algorithm.
    %   1. Elimination. The normal A*e_j - e_j maps A*e_j to e_j and lowers the rank of A - I by one. The column with the
    %      best pivot is used in each step. This is always sufficient for a definite metric.
    %   2. Schur form. If a pivot is almost null, the kernel uses A = I - U*inv(S)*U'*M, where U is an orthonormal basis
    %      of the span of the normals and S + S' = U'*M*U. A basis in which S is triangular consists of reflection
    %      normals. The real Schur form gives such a basis up to 2x2 blocks, and each block is split into two normals.
    %   3. Two more reflections. If the map cannot be reproduced accurately, or if S is skew, one reflection in a basis
    %      vector is split off first. This is only done while the number of reflections stays at most n.
    %
    %   The product of the normals is compared with A before a result of an indefinite or degenerate metric is accepted.

    properties (Constant, Hidden)
        MIXING_TRIES = 12
        MAX_SPLIT_VECTORS = 8
    end

    methods (Static)
        function normals = factorizeIsometryIntoReflections(a, eta, dim, nullTolerance)
            %FACTORIZEISOMETRYINTOREFLECTIONS Normals with A = H(n1)*H(n2)*... for an isometry A of diag(eta).
            %   normals = nuga.kernels.Reflections.factorizeIsometryIntoReflections(a, eta, dim, nullTolerance)
            %   returns the normals as the columns of an n x k matrix (n x 0 for the identity).
            %
            %   k is the smallest possible number, unless that would lose accuracy and a longer list with at most dim
            %   normals does not. It is larger than dim only if no shorter list reproduces A to about sqrt(eps)*norm(A).
            %   Normals with |<n, n>| <= nullTolerance*norm(n)^2 are not used, because similitudes reject them
            %   (default: 0). nuga:RuntimeError is raised if A does not fix the radical pointwise or is not an isometry.
            if ~all(isfinite(a), 'all')
                error('nuga:ValueError', 'Matrix contains NaN or infinity.');
            end
            if nargin < 4 || isempty(nullTolerance)
                nullTolerance = 0.0;
            end
            epsilon = nuga.kernels.Utils.MACHINE_EPSILON;
            eta = eta(:);
            regular = find(eta ~= 0.0);
            radical = find(eta == 0.0);

            if ~isempty(radical)
                columns = a(:, radical);
                deviation = columns;
                deviation(radical, :) = deviation(radical, :) - eye(numel(radical));
                if any(sqrt(sum(deviation .^ 2, 1)) > sqrt(epsilon) * max(1.0, sqrt(sum(columns .^ 2, 1))))
                    error('nuga:RuntimeError', ['Cannot decompose isometry: it does not fix the ' ...
                        'radical (null) subspace pointwise; such maps are not products of reflections.']);
                end
                a(:, radical) = 0.0;
                a(radical, radical) = eye(numel(radical));
            end
            normals = zeros(dim, 0);
            if isempty(regular)
                return;
            end

            % Rescaling the radical coordinates is a symmetry of the metric. It keeps far translations well scaled.
            radicalScale = 1.0;
            if ~isempty(radical)
                radicalScale = max(1.0, max(abs(a(radical, regular)), [], 'all'));
                a(radical, regular) = a(radical, regular) / radicalScale;
            end

            % The deviation of the columns from <a_j, a_j> = eta_j measures the errors of the input.
            squares = a(:, regular) .^ 2;
            normA = max(1.0, sqrt(max(sum(squares, 1))));
            defect = max(abs(eta.' * squares - eta(regular).'));
            if ~isfinite(normA) || ~isfinite(defect)
                nuga.kernels.Reflections.raiseIllConditioned(normA);
            end
            noise = 2.0 * sqrt(dim) * defect / normA;
            tolerance = 8.0 * epsilon * dim * normA + noise;
            acceptedError = min((16.0 * epsilon * dim * normA + 4.0 * noise) * normA, 1e-2 * normA);

            [normals, isComplete] = nuga.kernels.Reflections.eliminate(a, eta, tolerance, min(0.1, 1.0 / normA));
            if ~isComplete || ~(all(eta > 0.0) || all(eta < 0.0))
                % Weights of the Euclidean norm in the original scale of the radical coordinates.
                weights = nullTolerance * ones(1, dim);
                weights(radical) = nullTolerance * radicalScale ^ 2;
                best = struct('A', a, 'Eta', eta, 'Norm', normA, 'Accepted', acceptedError, 'Weights', weights, ...
                    'Normals', [], 'Error', Inf, 'HasNullNormals', false);
                if isComplete
                    best = nuga.kernels.Reflections.offer(best, normals);
                end
                best = nuga.kernels.Reflections.search(best, tolerance, dim);
                % For normA > 1e12 the rounding errors allow any result, so an error above 1% of the norm is never accepted.
                limit = min(1e-2 * normA, max(1e-4 * normA, 100.0 * acceptedError));
                if ~(best.Error <= limit)
                    if normA * normA * epsilon > 1.0
                        nuga.kernels.Reflections.raiseIllConditioned(normA);
                    end
                    if isinf(best.Error) && best.HasNullNormals
                        error('nuga:RuntimeError', ['Cannot decompose isometry: a reflection normal is null to ' ...
                            'working precision, for example because of a very long translation.']);
                    end
                    error('nuga:RuntimeError', 'Cannot decompose isometry: the input is not a metric isometry.');
                end
                normals = best.Normals;
            end
            normals(radical, :) = normals(radical, :) * radicalScale;
        end
    end

    methods (Static, Hidden)
        function raiseIllConditioned(normA)
            %RAISEILLCONDITIONED Error for a matrix whose rounding errors are larger than its small singular values.
            error('nuga:RuntimeError', ['Cannot decompose isometry: its condition number (about %.1e) ' ...
                'exceeds 1/eps, so it cannot be factorized into reflections in double precision.'], normA * normA);
        end

        function value = productError(normals, eta, a)
            %PRODUCTERROR Largest entry of |H(n1)*H(n2)*... - A|, or Inf if a normal is null.
            p = eye(numel(eta));
            covectors = (normals .* eta).';
            metricSquares = sum(normals .* (normals .* eta), 1);
            for k = size(normals, 2):-1:1
                p = p - normals(:, k) * ((2.0 / metricSquares(k)) * (covectors(k, :) * p));
            end
            value = max(abs(p(:) - a(:)));
            if ~all(isfinite(p), 'all')
                value = Inf;
            end
        end

        function [normals, isComplete] = eliminate(a, eta, tolerance, minQuality)
            %ELIMINATE Pivoted reduction of a to the identity with one reflection for each step.
            %   isComplete is false if the best pivot is almost null, that is, if |<n, n>| < minQuality*norm(n)^2.
            n = numel(eta);
            active = find(eta ~= 0.0);
            radical = find(eta == 0.0);
            normals = zeros(n, numel(active));
            count = 0;
            isComplete = true;
            % s holds the active columns of a. Its rows are the active ones, followed by the radical ones.
            s = a([active; radical], active);
            while ~isempty(active)
                m = numel(active);
                e = eta(active).';
                diagonal = (0:m - 1) * size(s, 1) + (1:m);
                head = s(diagonal);
                squares = s .^ 2;
                squares(diagonal) = 0.0;
                tailEuclid = sum(squares, 1);
                tailMetric = e * squares(1:m, :);
                % a_jj - 1, without cancellation for a_jj near 1: eta_j*(a_jj^2 - 1) = -tailMetric.
                dj = head - 1.0;
                positive = head > 0.0;
                dj(positive) = -e(positive) .* tailMetric(positive) ./ (head(positive) + 1.0);
                q = e .* dj .^ 2 + tailMetric;
                sizes = dj .^ 2 + tailEuclid;
                if sqrt(max(sizes)) <= tolerance
                    break;
                end
                score = zeros(1, m);
                usable = sizes > tolerance ^ 2;
                score(usable) = q(usable) .^ 2 ./ sizes(usable);
                [~, t] = max(score);
                if q(t) == 0 || ~(abs(q(t)) >= minQuality * sizes(t))
                    % What is left may be a translation x + z*<w, x>, which is a product of two reflections.
                    rest = sizes - sum(squares(m + 1:end, :), 1);
                    if isscalar(radical) && max(rest) <= tolerance ^ 2
                        w = zeros(n, 1);
                        w(active) = s(m + 1, :) .* e;
                        qw = sum(eta .* w .^ 2);
                        if abs(qw) >= minQuality * sum(w .^ 2)
                            w = w / sqrt(abs(qw));
                            normals(:, count + 1:count + 2) = [w, w];
                            normals(radical, count + 1:count + 2) = [0.25, -0.25] * (qw / sqrt(abs(qw)));
                            count = count + 2;
                            break;
                        end
                    end
                    isComplete = false;
                    break;
                end
                v = s(:, t);
                v(t) = dj(t);
                v = v / sqrt(abs(q(t)));
                count = count + 1;
                normals([active; radical], count) = v;
                s = s - (2.0 * sign(q(t)) * v) * ((v(1:m).' .* e) * s(1:m, :));
                s(t, :) = [];
                s(:, t) = [];
                active(t) = [];
            end
            normals = normals(:, 1:count);
        end

        function best = search(best, tolerance, dim)
            %SEARCH Try the Schur forms until a factorization reproduces the matrix with the accepted error.
            coarse = sqrt(nuga.kernels.Utils.MACHINE_EPSILON) * best.Norm;
            if best.Error <= best.Accepted
                return;
            end
            best = nuga.kernels.Reflections.addSchur(best, best.A, zeros(dim, 0), tolerance, dim);
            if best.Error <= best.Accepted
                return;
            end
            best = nuga.kernels.Reflections.addSplit(best, tolerance, dim);
            if best.Error <= max(best.Accepted, coarse)
                return;
            end
            % Treat smaller deviations from the identity as zero, and only then allow more than n reflections.
            best = nuga.kernels.Reflections.addSchur(best, best.A, zeros(dim, 0), coarse, dim);
            if ~(best.Error <= coarse)
                best = nuga.kernels.Reflections.addSplit(best, tolerance, dim + 2);
            end
        end

        function best = offer(best, normals)
            %OFFER Keep the normals if they reproduce the matrix more accurately than the best ones so far.
            squares = normals .^ 2;
            if ~all(abs(best.Eta.' * squares) > best.Weights * squares)
                best.HasNullNormals = true;
                return;
            end
            value = nuga.kernels.Reflections.productError(normals, best.Eta, best.A);
            if value < best.Error
                best.Normals = normals;
                best.Error = value;
            end
        end

        function best = addSplit(best, tolerance, limit)
            %ADDSPLIT Split off a reflection in a basis vector, then factorize the rest.
            n = numel(best.Eta);
            for j = find(best.Eta ~= 0.0, nuga.kernels.Reflections.MAX_SPLIT_VECTORS).'
                v = zeros(n, 1);
                v(j) = 1.0;
                b = best.A;
                b(j, :) = -b(j, :);
                best = nuga.kernels.Reflections.addSchur(best, b, v, tolerance, limit);
                if best.Error <= best.Accepted
                    return;
                end
            end
        end

        function best = addSchur(best, b, prefix, tolerance, limit)
            %ADDSCHUR Offer the normals of b after those of prefix, if there are at most limit of them.
            e = nuga.kernels.Reflections.wallMatrix(b, best.Eta, tolerance);
            if ~all(isfinite(e), 'all')
                return;
            end
            [u, sigma, w] = svd(e);
            sigma = diag(sigma);
            r = sum(sigma > tolerance);
            if r + size(prefix, 2) > limit
                return;
            end
            if r == 0
                best = nuga.kernels.Reflections.offer(best, prefix);
                return;
            end
            u = u(:, 1:r);
            sInverse = u.' * e * u;
            % E has the same row space and column space, so the inverse follows from its singular value decomposition.
            s = (u.' * w(:, 1:r)) ./ sigma(1:r).';
            % The symmetric part of S is known. Using it removes the errors that small rotation angles amplify.
            gram = u.' * (best.Eta .* u);
            s = 0.5 * (s - s.') + 0.25 * (gram + gram.');

            if best.Norm > 2.0
                order = [true, false];
            else
                order = [false, true];
            end
            for isInverse = order
                if isInverse
                    normals = nuga.kernels.Reflections.schurNormals(u, sInverse, true);
                else
                    normals = nuga.kernels.Reflections.schurNormals(u, s, false);
                end
                if ~isempty(normals)
                    best = nuga.kernels.Reflections.offer(best, [prefix, normals]);
                    if best.Error <= best.Accepted
                        return;
                    end
                end
            end
            if r <= 2
                return;
            end
            % A skew block is mixed with the other blocks by splitting off a general normal first. The directions are
            % fixed, so that the result does not depend on the state of a random number generator.
            for k = 1:nuga.kernels.Reflections.MIXING_TRIES
                c = sin(sqrt(2.0) * k * (1:r).' .^ 2);
                c = c / norm(c);
                sc = s * c;
                if abs(c.' * sc) < 1e-3 / best.Norm
                    continue;
                end
                [y, ~] = qr(sc);
                y = y(:, 2:end);
                normals = nuga.kernels.Reflections.schurNormals(u * y, y.' * s * y, false);
                if ~isempty(normals)
                    best = nuga.kernels.Reflections.offer(best, [prefix, u * c, normals]);
                    if best.Error <= best.Accepted
                        return;
                    end
                end
            end
        end

        function e = wallMatrix(a, eta, tolerance)
            %WALLMATRIX The matrix E with A = I - E*M whose row space and column space are both the span of the normals.
            %   For a non-degenerate metric it is (I - A)*M. The radical columns of E are not determined by A. They
            %   follow from the extension of A to an isometry of a larger, non-degenerate space. The free skew part of
            %   that extension is chosen so that the rank of E is as small as possible.
            w = find(eta ~= 0.0);
            z = find(eta == 0.0);
            metricDiagonal = eta(w).';
            b = a(w, w);
            y = (eye(numel(w)) - b) .* metricDiagonal;
            e = zeros(size(a));
            e(w, w) = y;
            if isempty(z)
                return;
            end
            c = a(z, w);
            ce = c .* metricDiagonal;
            g = b * ce.';
            corner = 0.5 * (ce * c.');
            if numel(z) > 1 && any(y, 'all')
                k = ce * (nuga.kernels.Utils.pinv(y, min(1.0, tolerance / norm(y))) * g);
                corner = corner - 0.5 * (k - k.');
            end
            e(z, w) = -ce;
            e(w, z) = g;
            e(z, z) = corner;
        end

        function normals = schurNormals(basis, matrix, isInverse)
            %SCHURNORMALS Normals from the real Schur form of S, or of inv(S) if isInverse; [] if a block is skew.
            normals = [];
            if ~all(isfinite(matrix), 'all')
                return;
            end
            [q, t] = schur(matrix, 'real');
            vectors = basis * q;
            i = 1;
            while i <= size(t, 1)
                if i < size(t, 1) && t(i + 1, i) ~= 0.0
                    block = t(i:i + 1, i:i + 1);
                    if isInverse
                        block = [block(2, 2), -block(1, 2); -block(2, 1), block(1, 1)] / ...
                            (block(1, 1) * block(2, 2) - block(1, 2) * block(2, 1));
                    end
                    c = nuga.kernels.Reflections.splitBlock(block);
                    if isempty(c)
                        return;
                    end
                    vectors(:, i:i + 1) = vectors(:, i:i + 1) * c;
                    i = i + 2;
                else
                    i = i + 1;
                end
            end
            normals = vectors;
        end

        function c = splitBlock(s)
            %SPLITBLOCK Columns c1, c2 with c2'*S*c1 = 0 for a 2x2 block S, or [] if S is skew.
            %   They are chosen to keep |c'*S*c|/norm(c)^2 large.
            c = [];
            if ~all(isfinite(s), 'all')
                return;
            end
            determinant = abs(s(1, 1) * s(2, 2) - s(1, 2) * s(2, 1));
            [v, ~] = eig(0.5 * (s + s.'));
            candidates = [v, eye(2), v * [1.0, 1.0; 1.0, -1.0] / sqrt(2.0)];
            % The directions with norm(S*c)^2 = |det S| give two pivots of the same size.
            square = s.' * s;
            [u, g] = eig(0.5 * (square + square.') - determinant * eye(2));
            if g(1, 1) < 0.0 && g(2, 2) > 0.0
                x = sqrt(g(2, 2)) * u(:, 1);
                y = sqrt(-g(1, 1)) * u(:, 2);
                candidates = [candidates, [x + y, x - y] / sqrt(g(2, 2) - g(1, 1))];
            end
            images = s * candidates;
            pivots = abs(sum(candidates .* images, 1));
            qualities = min(pivots, determinant * pivots ./ sum(images .^ 2, 1));
            qualities(isnan(qualities)) = 0.0;
            [quality, k] = max(qualities);
            if quality > 0.0
                second = [images(2, k); -images(1, k)];
                c = [candidates(:, k), second / norm(second)];
            end
        end
    end
end
