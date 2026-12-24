classdef OrthogonalMatrixDecomposition
    %ORTHOGONALMATRIXDECOMPOSITION Rotation planes and reflection normal of an orthogonal matrix.
    %   Every orthogonal matrix is a product of commuting rotations in mutually orthogonal
    %   planes and at most one hyperplane reflection:
    %
    %     D = nuga.kernels.OrthogonalMatrixDecomposition(R);
    %     D.U, D.V             n x p matrices; rotation j takes U(:,j) towards V(:,j)
    %     D.Cosines, D.Sines   1 x p rows, with Sines >= 0
    %     D.Angles             1 x p row of angles in (0, pi]
    %     D.ReflectionNormal   unit normal of the reflection, or [] if det(R) = 1
    %     D.toMatrix()         the matrix rebuilt from these parts
    %     D.getLogarithm()     sum over the planes of angle * (V U' - U V')
    %
    %   Method. A general eigen-solver is not suitable here: for repeated eigenvalues it can
    %   return dependent vectors, and it does not say how the eigenvalues -1 pair up into
    %   half turns. This class uses orthogonal transformations only. The eigenvalues cos(t) of
    %   the symmetric part split the space into three invariant subspaces. Near t = 0 and
    %   t = pi the planes come from the skew part, whose values sin(t) are well conditioned
    %   there. Between them, a plane is spanned by an eigenvector x of the symmetric part and
    %   R*x, and is then deflated.
    %
    %   The static methods logOfOrthogonal, logOfSmallIsometry and logOfPlaneIsometry
    %   compute matrix logarithms of isometries; the last two also accept isometries of
    %   indefinite metrics.
    %
    %   Example
    %     R = expm([0 -1 0; 1 0 0; 0 0 0]);
    %     D = nuga.kernels.OrthogonalMatrixDecomposition(R);
    %     D.Angles                       % 1
    %     norm(D.toMatrix() - R)         % about 1e-16
    %
    %   See also nuga.kernels.Linalg.

    properties (SetAccess = private)
        Dimensions = 0              % size n of the matrix
        U = zeros(0, 0)             % first unit vectors of the planes (columns)
        V = zeros(0, 0)             % second unit vectors of the planes (columns)
        Cosines = zeros(1, 0)       % cosines of the rotation angles
        Sines = zeros(1, 0)         % sines of the rotation angles (never negative)
        ReflectionNormal = []       % unit normal of the reflection, or []
    end

    properties (Dependent)
        Angles                      % rotation angles in (0, pi]
        IsHalfTurn                  % logical row, true for planes with angle pi
    end

    methods
        function obj = OrthogonalMatrixDecomposition(R)
            %ORTHOGONALMATRIXDECOMPOSITION Decompose a square orthogonal matrix.
            if nargin == 0
                return;
            end
            R = double(R);
            n = size(R, 1);
            if ~ismatrix(R) || size(R, 2) ~= n
                error('nuga:ValueError', 'The matrix must be square.');
            end
            obj.Dimensions = n;
            obj.U = zeros(n, 0);
            obj.V = zeros(n, 0);
            if n == 0
                return;
            end
            [cosines, vectors] = nuga.kernels.Utils.eigh(0.5 * (R + R.'));
            upper = nuga.kernels.OrthogonalMatrixDecomposition.splittingThreshold(cosines, 0.2, 0.8);
            lower = nuga.kernels.OrthogonalMatrixDecomposition.splittingThreshold(cosines, -0.8, -0.2);
            obj = obj.addOuterPlanes(R, vectors(:, cosines >= upper), false);
            obj = obj.addMiddlePlanes(R, vectors(:, cosines < upper & cosines >= lower));
            obj = obj.addOuterPlanes(R, vectors(:, cosines < lower), true);
        end

        function a = get.Angles(obj)
            a = atan2(obj.Sines, obj.Cosines);
        end

        function tf = get.IsHalfTurn(obj)
            tf = obj.Cosines < 0.0 & obj.Sines == 0.0;
        end

        function R = toMatrix(obj)
            %TOMATRIX The orthogonal matrix rebuilt from the planes and the reflection normal.
            c = obj.Cosines - 1.0;
            S = (obj.V .* obj.Sines) * obj.U.';
            R = eye(obj.Dimensions) + (obj.U .* c) * obj.U.' + (obj.V .* c) * obj.V.' + (S - S.');
            if ~isempty(obj.ReflectionNormal)
                R = R - 2.0 * (obj.ReflectionNormal * obj.ReflectionNormal.');
            end
        end

        function L = getLogarithm(obj)
            %GETLOGARITHM Skew matrix L with expm(L) = R. A reflection has no real logarithm.
            if ~isempty(obj.ReflectionNormal)
                error('nuga:ValueError', 'Real logarithm does not exist for an orthogonal matrix with det = -1.');
            end
            X = (obj.V .* obj.Angles) * obj.U.';
            L = X - X.';
        end
    end

    methods (Access = private)
        function obj = addPlanes(obj, R, u, v)
            % Add the rotations in span(u(:,j), v(:,j)); the angles are read from R itself.
            Ru = R * u;
            Rv = R * v;
            c = 0.5 * (sum(u .* Ru, 1) + sum(v .* Rv, 1));
            s = 0.5 * (sum(v .* Ru, 1) - sum(u .* Rv, 1));
            len = hypot(c, s);
            c = c ./ len;
            s = s ./ len;
            % Angles at the level of rounding errors cannot be told from 0 or pi.
            tiny = abs(s) <= 0.5e-16 * obj.Dimensions;
            c(tiny & c < 0.0) = -1.0;
            s(tiny) = 0.0;
            keep = ~(tiny & c > 0.0);
            u = u(:, keep);
            v = v(:, keep);
            c = c(keep);
            s = s(keep);
            % A negative sine means that the plane has the opposite orientation.
            flip = s < 0.0;
            old = u;
            u(:, flip) = v(:, flip);
            v(:, flip) = old(:, flip);
            obj.U = [obj.U, u];
            obj.V = [obj.V, v];
            obj.Cosines = [obj.Cosines, c];
            obj.Sines = [obj.Sines, abs(s)];
        end

        function obj = addOuterPlanes(obj, R, basis, isLower)
            % Planes with angles near 0, or near pi if isLower, from the skew part of R.
            if isempty(basis)
                return;
            end
            [u, v, kernel] = nuga.kernels.OrthogonalMatrixDecomposition.skewCanonicalPlanes(basis.' * (R * basis));
            obj = obj.addPlanes(R, basis * u, basis * v);
            if isLower && ~isempty(kernel)
                obj.ReflectionNormal = basis * kernel;
            end
        end

        function obj = addMiddlePlanes(obj, R, basis)
            % Planes with angles well away from 0 and pi, one at a time with deflation.
            while size(basis, 2) >= 2
                r = basis.' * (R * basis);
                [~, W] = nuga.kernels.Utils.eigh(0.5 * (r + r.'));
                u = W(:, 1);
                v = r * u;
                for pass = 1:2                      % twice, for orthogonality to rounding
                    v = v - (v.' * u) * u;
                    v = v / norm(v);
                end
                obj = obj.addPlanes(R, basis * u, basis * v);
                if size(basis, 2) == 2
                    return;
                end
                [Q, ~] = qr([u, v]);
                basis = basis * Q(:, 3:end);
            end
        end
    end

    methods (Static)
        function tf = isNearOrthogonal(A, tolerance)
            %ISNEARORTHOGONAL True if every entry of A'*A - I is within tolerance (default 1e-10).
            if nargin < 2
                tolerance = 1e-10;
            end
            tf = ismatrix(A) && size(A, 1) == size(A, 2) && ...
                all(all(abs(A.' * A - eye(size(A, 1))) <= tolerance));
        end

        function L = logOfOrthogonal(R)
            %LOGOFORTHOGONAL Principal logarithm of a rotation matrix, exactly skew-symmetric.
            %   Raises nuga:ValueError for det(R) = -1, which has no real logarithm.
            R = double(R);
            n = size(R, 1);
            if n == 0
                L = zeros(0, 0);
                return;
            end
            if det(R) < 0.0
                error('nuga:ValueError', 'Real logarithm does not exist for an orthogonal matrix with det = -1.');
            end
            if n == 1
                L = 0.0;
                return;
            end
            L = nuga.kernels.OrthogonalMatrixDecomposition.logOfSmallIsometry(0.5 * (R - R.'), R);
            if isempty(L)
                D = nuga.kernels.OrthogonalMatrixDecomposition(R);
                L = D.getLogarithm();
            end
            L = 0.5 * (L - L.');
        end

        function L = logOfSmallIsometry(skewPart, M)
            %LOGOFSMALLISOMETRY Logarithm of an isometry close to the identity, or [] if it is not close.
            %   skewPart is the metric-skew part S = (M - inv(M))/2, which equals sinh(L), so
            %   L = asinh(S) by its power series. A logarithm of M itself has an error
            %   relative to the norm of M; this series has one relative to the norm of L.
            L = [];
            limit = 0.0625;
            I = eye(size(M, 1));
            if ~(norm(skewPart, 'fro') <= limit)
                return;
            end
            % sinh(L) is also small near half turns, so the symmetric part must be near I too.
            if ~(norm(M - skewPart - I, 'fro') <= limit)
                return;
            end
            % Coefficients of asinh(x)/x in x^2, from the highest order down to the first.
            coefficients = [231/13312, -63/2816, 35/1152, -5/112, 3/40, -1/6];
            S2 = skewPart * skewPart;
            C = zeros(size(M));
            for a = coefficients
                C = S2 * (C + a * I);
            end
            L = skewPart + skewPart * C;
        end

        function L = logOfPlaneIsometry(skewPart, M)
            %LOGOFPLANEISOMETRY Logarithm of a 2-D or 3-D isometry with determinant 1, or [] otherwise.
            %   Such an isometry moves only the vectors of one plane, so S = (M - inv(M))/2 is
            %   a multiple of L, and the factor is a smooth function of c, half the trace of
            %   the map in the plane. The eigenvalues of a boost differ by exp(2*lambda),
            %   which is the error factor of a logarithm computed from them; S avoids it.
            L = [];
            n = size(M, 1);
            if (n ~= 2 && n ~= 3) || ~all(isfinite(skewPart(:)))
                return;
            end
            c = 0.5 * (trace(M) - (n - 2));
            % S does not define the plane near c = -1 (a half turn), and below -1 there is no
            % real logarithm.
            if ~(c > -0.9) || ~(det(M) > 0.0)
                return;
            end
            if c > 2.0
                factor = acosh(c) / sqrt((c - 1.0) * (c + 1.0));
            else
                t2 = (c - 1.0) / (c + 1.0);         % tan(angle/2)^2 with a minus sign
                t = sqrt(abs(t2));
                if t == 0.0
                    ratio = 1.0;
                elseif t2 > 0.0
                    ratio = atanh(t) / t;
                else
                    ratio = atan(t) / t;
                end
                factor = 2.0 * ratio / (c + 1.0);
            end
            L = skewPart * factor;
        end
    end

    methods (Static, Access = private)
        function t = splittingThreshold(cosines, lo, hi)
            % Middle of the widest gap of the cosines in (lo, hi). It never separates the two
            % equal cosines of one rotation plane.
            c = cosines(:);
            points = [lo; sort(c(c > lo & c < hi)); hi];
            [~, k] = max(diff(points));
            t = 0.5 * (points(k) + points(k + 1));
        end

        function [u, v, kernel] = skewCanonicalPlanes(M)
            % Orthonormal columns with A*u = v.*s and A*v = -u.*s for the skew part A of M, and
            % the remaining kernel vector if the size is odd ([] otherwise).
            n = size(M, 1);
            A = 0.5 * (M - M.');
            % The Hessenberg form of a skew matrix is tridiagonal. It maps the odd-numbered
            % coordinates to the even-numbered ones by a bidiagonal matrix, whose singular
            % vectors span the invariant planes.
            if n > 2
                [Q, T] = hess(A);
            else
                Q = eye(n);
                T = A;
            end
            nFirst = ceil(n / 2);
            nSecond = floor(n / 2);
            QFirst = Q(:, 1:2:n);
            QSecond = Q(:, 2:2:n);
            if nSecond == 0
                u = zeros(n, 0);
                v = zeros(n, 0);
                kernel = QFirst;
                return;
            end
            B = 0.5 * (T(2:2:n, 1:2:n) - T(1:2:n, 2:2:n).');
            % Only the main diagonal and the first superdiagonal are not rounding noise.
            B = triu(tril(B, 1));
            [W, ~, Z] = svd(B);
            u = QFirst * Z(:, 1:nSecond);
            v = QSecond * W;
            if nFirst > nSecond
                kernel = QFirst * Z(:, end);
            else
                kernel = [];
            end
        end
    end
end
