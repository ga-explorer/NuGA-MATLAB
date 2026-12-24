classdef QuadraticForm
    %QUADRATICFORM Symmetric bilinear form on R^n, the metric of a nuga.algebra.GeometricAlgebra.
    %   Q = nuga.algebra.QuadraticForm(M) stores the symmetric metric matrix M, so that
    %   B(u, v) = u' * M * v. Any symmetric matrix is allowed: definite, indefinite, degenerate,
    %   not diagonal. The methods work on the columns of matrices.
    %
    %   Q = nuga.algebra.QuadraticForm(M, zero, equivalence) sets the tolerances: zero for the
    %   eigenvalues of the metric and the length of vectors (default 1e-12 * n), and equivalence
    %   for the symmetry of M and the null test of vectors (default 1e-10 * n).
    %
    %   Named forms (static): fromDiagonal, fromSignature, euclidean, antiEuclidean,
    %   semiEuclidean, minkowski, lorentzian, galilean.
    %
    %   This class is small on purpose. The classes nuga.QuadraticSpace and its relatives offer
    %   many more operations on the same metrics.
    %
    %   Example
    %     q = nuga.algebra.QuadraticForm.minkowski(4);
    %     q.normSquared([1; 0; 0; 1])        % 0, a null vector
    %     q.Signature                        % [3 1 0]
    %
    %   See also nuga.algebra.GeometricAlgebra, nuga.QuadraticSpace.

    properties (SetAccess = immutable)
        Metric          % n x n symmetric metric matrix
        Tolerances      % struct with the fields Zero and Equivalence
        Signature       % [p q r]: numbers of positive, negative and zero eigenvalues
        IsDiagonal      % true if Metric is diagonal
    end

    properties (Dependent)
        Dimension           % dimension n of the space
        IsDegenerate        % true if Metric is singular
        IsEuclidean         % true if Metric is the identity
        IsPositiveDefinite  % true if all eigenvalues are positive
        IsMinkowski         % true for any metric with the signature [n-1, 1, 0], n >= 2
    end

    methods
        function obj = QuadraticForm(metric, zeroTolerance, equivalenceTolerance)
            %QUADRATICFORM QuadraticForm(metric, zeroTolerance, equivalenceTolerance).
            if nargin == 0, metric = []; end
            M = double(metric);
            n = size(M, 1);
            if ~ismatrix(M) || size(M, 2) ~= n
                error('nuga:ValueError', 'The metric must be a square matrix.');
            end
            if nargin < 2 || isempty(zeroTolerance), zeroTolerance = 1e-12 * max(1, n); end
            if nargin < 3 || isempty(equivalenceTolerance), equivalenceTolerance = 1e-10 * max(1, n); end
            if ~(zeroTolerance > 0 && equivalenceTolerance > 0)
                error('nuga:ValueError', 'Tolerances must be positive.');
            end
            scale = max([1.0; abs(M(:))]);
            if ~all(abs(M - M.') <= equivalenceTolerance * scale, 'all')
                error('nuga:ValueError', 'The metric matrix must be symmetric.');
            end
            M = 0.5 * (M + M.');            % removes the asymmetry of rounding errors
            obj.Metric = M;
            obj.Tolerances = struct('Zero', zeroTolerance, 'Equivalence', equivalenceTolerance);
            obj.IsDiagonal = isequal(M, diag(diag(M)));
            if obj.IsDiagonal
                values = diag(M);
            else
                values = eig(M);
            end
            cut = zeroTolerance * scale;
            obj.Signature = [sum(values > cut), sum(values < -cut), sum(abs(values) <= cut)];
        end

        function n = get.Dimension(obj), n = size(obj.Metric, 1); end
        function tf = get.IsDegenerate(obj), tf = obj.Signature(3) > 0; end
        function tf = get.IsEuclidean(obj), tf = isequal(obj.Metric, eye(obj.Dimension)); end
        function tf = get.IsPositiveDefinite(obj), tf = obj.Signature(1) == obj.Dimension; end
        function tf = get.IsMinkowski(obj), tf = obj.Dimension >= 2 && isequal(obj.Signature(2:3), [1, 0]); end

        function b = bilinearForm(obj, U, V)
            %BILINEARFORM u' * M * v for the columns of U and V (1 x N; one column expands).
            b = sum(obj.columns(U) .* (obj.Metric * obj.columns(V)), 1);
        end

        function b = innerProduct(obj, U, V)
            %INNERPRODUCT The same as bilinearForm.
            b = obj.bilinearForm(U, V);
        end

        function q = normSquared(obj, V)
            %NORMSQUARED v' * M * v for the columns of V; it may be negative or zero.
            q = obj.bilinearForm(V, V);
        end

        function r = norm(obj, V)
            %NORM sqrt(|v' * M * v|) for the columns of V.
            r = sqrt(abs(obj.normSquared(V)));
        end

        function q = distanceSquared(obj, U, V)
            %DISTANCESQUARED normSquared(u - v) for the columns of U and V.
            q = obj.normSquared(obj.columns(U) - obj.columns(V));
        end

        function d = distance(obj, U, V)
            %DISTANCE sqrt(|normSquared(u - v)|) for the columns of U and V.
            d = sqrt(abs(obj.distanceSquared(U, V)));
        end

        function tf = isNullVector(obj, V)
            %ISNULLVECTOR True where v' * M * v is zero relative to the sizes of v and M; the zero vector counts as null.
            V = obj.columns(V);
            size2 = sum(V .* V, 1);
            scale = max([1.0; abs(obj.Metric(:))]);
            tf = size2 <= obj.Tolerances.Zero ^ 2 ...
                | abs(obj.normSquared(V)) <= obj.Tolerances.Equivalence * scale * size2;
        end

        function W = metricWeightedVector(obj, V)
            %METRICWEIGHTEDVECTOR M * V (lowers the index of the vectors).
            W = obj.Metric * obj.columns(V);
        end

        function G = gramMatrix(obj, basis)
            %GRAMMATRIX B' * M * B for the columns of B, exactly symmetric.
            B = obj.columns(basis);
            G = B.' * obj.Metric * B;
            G = 0.5 * (G + G.');
        end

        function R = reciprocalFrame(obj, frame)
            %RECIPROCALFRAME Columns r_i in the span of the frame with B(r_i, f_j) = delta_ij (non-degenerate span).
            F = obj.columns(frame);
            G = obj.gramMatrix(F);
            R = F * pinv(G, obj.Tolerances.Zero * norm(G));
        end

        function e = basisVector(obj, i)
            %BASISVECTOR The i-th coordinate vector (1-based).
            if i < 1 || i > obj.Dimension
                error('nuga:IndexError', 'Basis index %d is out of range for the dimension %d.', i, obj.Dimension);
            end
            e = double((1:obj.Dimension).' == i);
        end

        function tf = eq(a, b)
            %EQ True if both metric matrices are equal.
            tf = isa(b, 'nuga.algebra.QuadraticForm') && isequal(a.Metric, b.Metric);
        end

        function tf = ne(a, b)
            %NE The negation of a == b.
            tf = ~eq(a, b);
        end

        function s = toString(obj)
            %TOSTRING Short description.
            if obj.IsDiagonal
                s = sprintf('QuadraticForm.fromDiagonal(%s)', mat2str(diag(obj.Metric).', 6));
            else
                s = sprintf('QuadraticForm(%s)', mat2str(obj.Metric, 6));
            end
        end

        function disp(obj)
            %DISP Print the description.
            fprintf('  %s\n', obj.toString());
        end
    end

    methods (Static)
        function q = fromDiagonal(diagonal)
            %FROMDIAGONAL Metric diag(diagonal) with any real entries.
            q = nuga.algebra.QuadraticForm(diag(double(diagonal(:))));
        end

        function q = fromSignature(p, q, r)
            %FROMSIGNATURE p entries +1, then q entries -1, then r entries 0 (q and r default to 0).
            if nargin < 2, q = 0; end
            if nargin < 3, r = 0; end
            if min([p, q, r]) < 0
                error('nuga:ValueError', 'Signature counts must not be negative.');
            end
            q = nuga.algebra.QuadraticForm.fromDiagonal([ones(1, p), -ones(1, q), zeros(1, r)]);
        end

        function q = euclidean(n)
            %EUCLIDEAN diag(1, ..., 1).
            q = nuga.algebra.QuadraticForm.fromSignature(n);
        end

        function q = antiEuclidean(n)
            %ANTIEUCLIDEAN diag(-1, ..., -1).
            q = nuga.algebra.QuadraticForm.fromSignature(0, n);
        end

        function q = semiEuclidean(p, q)
            %SEMIEUCLIDEAN p entries +1, then q entries -1.
            q = nuga.algebra.QuadraticForm.fromSignature(p, q);
        end

        function q = minkowski(n)
            %MINKOWSKI diag(1, ..., 1, -1): the last axis is time-like.
            q = nuga.algebra.QuadraticForm.fromDiagonal([ones(1, nuga.algebra.QuadraticForm.positive(n) - 1), -1]);
        end

        function q = lorentzian(n)
            %LORENTZIAN diag(1, -1, ..., -1): the first axis is time-like.
            q = nuga.algebra.QuadraticForm.fromDiagonal([1, -ones(1, nuga.algebra.QuadraticForm.positive(n) - 1)]);
        end

        function q = galilean(n)
            %GALILEAN diag(1, ..., 1, 0): degenerate in the last axis.
            q = nuga.algebra.QuadraticForm.fromDiagonal([ones(1, nuga.algebra.QuadraticForm.positive(n) - 1), 0]);
        end
    end

    methods (Hidden)
        function V = columns(obj, V)
            %COLUMNS V as an n x N matrix; a row of n numbers is accepted as one vector.
            V = double(V);
            if isrow(V) && numel(V) == obj.Dimension
                V = V.';
            elseif ~ismatrix(V) || size(V, 1) ~= obj.Dimension
                error('nuga:ValueError', 'A matrix with %d rows is required.', obj.Dimension);
            end
        end
    end

    methods (Static, Hidden)
        function n = positive(n)
            %POSITIVE n, or an error for n < 1.
            if n < 1
                error('nuga:ValueError', 'The dimension must be at least 1.');
            end
        end
    end
end
