classdef Geodesics
    %GEODESICS Geodesics between the subspaces of a space with a positive definite metric, with derivatives.
    %   The direction of a geodesic is a bivector W: the curve exp(tW) A exp(-tW) turns the blade A along the shortest path.
    %   Such a bivector is tangent at A: each of its planes has one vector in A and one vector orthogonal to A.
    %
    %     tangentBivector logarithm exponential parallelTransport sectionalCurvature
    %
    %   Each method accepts plain objects of the library and tangents. If an argument is a tangent, the result has rates. The
    %   methods use the metric of the space. slerp and getKarcherMean of the blades use the Euclidean metric of the
    %   coordinates, and so do their derivatives.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(4);
    %     a = s.subspace(eye(4, 2)); b = s.subspace([1 0; 0 1; 0.2 0; 0 0.5]);
    %     W = nuga.calculus.Geodesics.logarithm(a, b);
    %     c = nuga.calculus.Geodesics.exponential(a, W);     % the span of b
    %
    %   See also nuga.calculus.SubspaceTangent, nuga.calculus.BivectorTangent.

    properties (Constant, Hidden)
        RIGHT_ANGLE = 1e-10
    end

    methods (Static)
        function w = tangentBivector(start, change)
            %TANGENTBIVECTOR The part of a change that turns the blade start, as a bivector that is tangent at start.
            %   change is a bivector, or the nuga.calculus.QuadraticSubspaceRate of the blade start.
            if isa(change, 'nuga.calculus.QuadraticSubspaceRate')
                space = start.BaseSpace;
                R = nuga.calculus.Geodesics.euclideanFactor(space);
                [Q, N] = nuga.calculus.Geodesics.flatBasis(R, nuga.calculus.SubspaceTangent(change.Subspace, 0, change.BasisRate));
                w = nuga.calculus.Geodesics.flatBivector(space, R, nuga.calculus.MatrixFunctions.twiceSkew(N * Q.'), zeros([size(Q, 1), size(Q, 1), 1]));
                w = w.Value;
                return;
            end
            w = nuga.calculus.Geodesics.withRates(@evaluate, start, change);
            function r = evaluate(a, b)
                R = nuga.calculus.Geodesics.euclideanFactor(a.Space);
                [Q, N] = nuga.calculus.Geodesics.flatBasis(R, a);
                [W, dW] = nuga.calculus.Geodesics.flatGenerator(R, b);
                [W, dW] = nuga.calculus.Geodesics.tangentPart(Q, N, W, dW);
                r = nuga.calculus.Geodesics.flatBivector(a.Space, R, W, dW);
            end
        end

        function w = logarithm(start, target)
            %LOGARITHM The tangent bivector W at start for which exp(W) turns the span of start to the span of target.
            %   The planes of W are the principal planes of the two subspaces, and their angles are the principal angles. The
            %   weights have no influence, but both blades need the same orientation. It is an error at a right angle, where the
            %   shortest geodesic is not unique.
            w = nuga.calculus.Geodesics.withRates(@evaluate, start, target);
            function r = evaluate(a, b)
                R = nuga.calculus.Geodesics.euclideanFactor(a.Space);
                [Q, N, s] = nuga.calculus.Geodesics.flatBasis(R, a);
                [Q2, N2, s2] = nuga.calculus.Geodesics.flatBasis(R, b);
                if size(Q, 2) ~= size(Q2, 2)
                    error('nuga:ValueError', 'A geodesic needs two subspaces with the same dimension.');
                end
                l = nuga.calculus.Geodesics.logarithmData(Q, Q2);
                if ~isempty(Q) && l.SameOrientation ~= (s == s2)
                    error('nuga:ValueError', 'The blades have opposite orientations. Use the negative of one of them.');
                end
                r = nuga.calculus.Geodesics.flatBivector(a.Space, R, l.Generator, nuga.calculus.Geodesics.generatorRates(l, N, N2));
            end
        end

        function c = exponential(start, direction)
            %EXPONENTIAL The blade exp(W) A exp(-W) at the end of the geodesic from A = start. W is the tangent part of direction.
            c = nuga.calculus.Geodesics.withRates(@evaluate, start, direction);
            function r = evaluate(a, b)
                E = exp(nuga.calculus.Geodesics.tangentBivector(a, b));
                r = E.mapSubspace(a);
            end
        end

        function c = parallelTransport(start, direction, moved)
            %PARALLELTRANSPORT The tangent bivector moved after its transport along exponential(start, tW) from t = 0 to t = 1.
            c = nuga.calculus.Geodesics.withRates(@evaluate, start, direction, moved);
            function r = evaluate(a, b, m)
                E = exp(nuga.calculus.Geodesics.tangentBivector(a, b));
                r = E.mapBivector(nuga.calculus.Geodesics.tangentBivector(a, m));
            end
        end

        function s = sectionalCurvature(start, a, b)
            %SECTIONALCURVATURE The curvature of the manifold of subspaces at start in the plane of the tangent bivectors a and b.
            %   The length of a tangent bivector is the root of the sum of the squared angles, so the planes in a space of
            %   dimension n have curvatures from 0 to 2, and the lines have the curvature 1.
            s = nuga.calculus.Geodesics.withRates(@evaluate, start, a, b);
            function r = evaluate(at, a, b)
                R = nuga.calculus.Geodesics.euclideanFactor(at.Space);
                [Q, N] = nuga.calculus.Geodesics.flatBasis(R, at);
                [X, dX] = nuga.calculus.Geodesics.flatGenerator(R, a);
                [Y, dY] = nuga.calculus.Geodesics.flatGenerator(R, b);
                [X, dX] = nuga.calculus.Geodesics.tangentPart(Q, N, X, dX);
                [Y, dY] = nuga.calculus.Geodesics.tangentPart(Q, N, Y, dY);
                dot2 = @(x, y) sum(sum(x .* y));
                sx = 0.5 * dot2(X, X); sy = 0.5 * dot2(Y, Y);
                % The curvature does not change if a multiple of a is added to b, so the factor counts as a constant.
                f = 0;
                if sx > 0, f = 0.5 * dot2(X, Y) / sx; end
                Y = Y - f * X; dY = dY - f * dX;
                rest = 0.5 * dot2(Y, Y);
                if sx == 0 || sy == 0 || rest <= 1e-24 * sy
                    error('nuga:ValueError', 'The curvature needs two independent tangent bivectors.');
                end
                B = X * Y - Y * X;
                v = 0.5 * dot2(B, B) / (sx * rest);
                r = nuga.calculus.ScalarJet.fromRates(v, nuga.calculus.MatrixFunctions.numbers( ...
                    @(d, e) dot2(B, nuga.calculus.MatrixFunctions.twiceSkew(d * Y + X * e)) / (sx * rest) ...
                    - v * (dot2(X, d) / sx + dot2(Y, e) / rest), dX, dY));
            end
        end
    end

    methods (Static, Hidden)
        function r = withRates(f, varargin)
            %WITHRATES Call f with tangents. If no argument has rates, the result is a plain object again.
            i = find(cellfun(@(x) isa(x, 'nuga.calculus.Tangent'), varargin), 1);
            if isempty(i)
                space = varargin{1}.BaseSpace;
                like = nuga.calculus.VectorTangent(space, zeros(space.Dimensions, 1), zeros(space.Dimensions, 0));
            else
                like = varargin{i};
            end
            list = cellfun(@(x) like.constant(x), varargin, 'UniformOutput', false);
            r = f(list{:});
            if isempty(i), r = r.Value; end
        end

        function l = logarithmData(Q, Q2)
            %LOGARITHMDATA The matrix H with Q'H = 0 for which the rotation by H Q' - Q H' takes span Q to span Q2.
            l = struct('Q', Q, 'Q2', Q2, 'H', zeros(size(Q)), 'SameOrientation', true, 'Generator', zeros(size(Q, 1)));
            if isempty(Q), return; end
            [U, S, V] = svd(Q.' * Q2);
            c = diag(S).';
            if c(end) <= nuga.calculus.Geodesics.RIGHT_ANGLE
                error('nuga:ValueError', 'A principal angle is a right angle, so the shortest geodesic is not unique.');
            end
            X = Q2 * V - (Q * U) .* c;
            l.H = (X .* nuga.calculus.Geodesics.angleRatio(X, c)) * U.';
            l.SameOrientation = det(U) * det(V) > 0;
            l.Generator = nuga.calculus.MatrixFunctions.twiceSkew(l.H * Q.');
        end

        function r = angleRatio(X, c)
            %ANGLERATIO angle / sine for the columns of X, whose lengths are sines, and the cosines c.
            s = sqrt(sum(X .^ 2, 1));
            r = ones(size(s));
            big = s > 0;
            r(big) = atan2(s(big), c(big)) ./ s(big);
        end

        function y = sinc(x)
            %SINC sin(x) / x.
            y = ones(size(x));
            y(x ~= 0) = sin(x(x ~= 0)) ./ x(x ~= 0);
        end

        function J = jacobi(f, l, X)
            %JACOBI The function f of the root of the curvature operator of the geodesic, for pages X with Q'X = 0.
            %   In the singular vectors of H the operator acts on the symmetric and antisymmetric parts of X. Its eigenvalues are
            %   the differences and the sums of the principal angles.
            [n, k] = size(l.H);
            if n * k == 0, J = X; return; end
            [U, S, V] = svd(l.H);
            m = min(n, k);
            s = zeros(1, k); s(1:m) = diag(S(1:m, 1:m));
            J = nuga.calculus.MatrixFunctions.pages(@one, X);
            function y = one(x)
                y = U.' * x * V;
                top = y(1:k, :);
                both = 0.5 * (top + top.');
                y = U * [both .* f(s.' - s) + (top - both) .* f(s.' + s); y(k + 1:end, :) .* f(s)] * V.';
            end
        end

        function P = pullBack(l, N2)
            %PULLBACK The rates of Q2, turned back along the geodesic to Q.
            A = l.Q2.' * expm(l.Generator) * l.Q;
            B = expm(-l.Generator);
            P = nuga.calculus.MatrixFunctions.pages(@(n) (eye(size(l.Q, 1)) - l.Q * l.Q.') * (B * n * A), N2);
        end

        function dW = generatorRates(l, N1, N2)
            %GENERATORRATES The rates of the generator when the bases have the rates N1 and N2.
            T = nuga.calculus.MatrixFunctions.pages(@(n) nuga.calculus.MatrixFunctions.twiceSkew(n * l.Q.'), N1);   % moves Q; the logarithm turns with it
            P = eye(size(l.Q, 1)) - l.Q2 * l.Q2.';
            rest = nuga.calculus.MatrixFunctions.pages(@(n, t) P * (n - t * l.Q2), N2, T);
            D = nuga.calculus.Geodesics.jacobi(@(x) 1 ./ nuga.calculus.Geodesics.sinc(x), l, nuga.calculus.Geodesics.pullBack(l, rest));
            dW = nuga.calculus.MatrixFunctions.pages(@(d, t) nuga.calculus.MatrixFunctions.twiceSkew(d * l.Q.' + t * l.Generator), D, T);
        end

        function R = euclideanFactor(space)
            %EUCLIDEANFACTOR The factor R with R'R = M, or [] for the Euclidean metric.
            if nuga.calculus.Tangent.isFlat(space), R = []; return; end
            if ~space.IsPositiveDefinite
                error('nuga:ValueError', 'The geodesics between subspaces need a positive definite metric.');
            end
            R = chol(space.getMetricMatrix());
        end

        function [Q, N, s] = flatBasis(R, a)
            %FLATBASIS An orthonormal basis of the blade in the coordinates R x, its rates, and the sign of its orientation.
            Q = a.Value.BasisMatrix; N = a.BasisRates;
            s = 2 * (a.Value.Weight >= 0) - 1;
            if isempty(R) || a.Grade == 0, return; end
            [Q, T] = qr(R * Q, 0);
            s = s * sign(det(T));
            P = eye(size(Q, 1)) - Q * Q.';
            N = nuga.calculus.MatrixFunctions.pages(@(n) P * (R * n / T), N);
        end

        function [W, dW] = flatGenerator(R, b)
            %FLATGENERATOR The coefficient matrix of a bivector and its rates in the coordinates R x.
            W = b.Value.CoefficientsMatrix; dW = b.Rates;
            if isempty(R), return; end
            W = R * W * R.';
            dW = nuga.calculus.MatrixFunctions.pages(@(r) R * r * R.', dW);
        end

        function b = flatBivector(space, R, W, dW)
            %FLATBIVECTOR The inverse of flatGenerator.
            if ~isempty(R)
                W = R \ W / R.';
                dW = nuga.calculus.MatrixFunctions.pages(@(r) R \ r / R.', dW);
            end
            b = nuga.calculus.BivectorTangent(space.bivector(nuga.calculus.MatrixFunctions.skewPart(W)), dW);
        end

        function [T, dT] = tangentPart(Q, N, W, dW)
            %TANGENTPART P W (1 - P) + (1 - P) W P for the projection P onto span Q, and its rates.
            P = Q * Q.';
            T = nuga.calculus.MatrixFunctions.twiceSkew(W * P - P * W * P);
            dT = nuga.calculus.MatrixFunctions.pages(@one, N, dW);
            function r = one(n, d)
                dP = n * Q.' + Q * n.';
                r = d * P + W * dP;
                r = nuga.calculus.MatrixFunctions.twiceSkew(r - P * r - dP * (W * P));
            end
        end

        function [rho, N] = slerpRates(a, b, t, dt, value)
            %SLERPRATES The rates of the weight and of the basis of a.slerp(b, t).
            floor_ = a.Space.Tolerances.Zero;
            sa = max(floor_, abs(a.Value.Weight)); sb = max(floor_, abs(b.Value.Weight));
            rho = (1 - t) * a.WeightRates + t * b.WeightRates + dt * log(sb / sa);
            if a.Grade == 0, N = a.BasisRates; return; end
            Q = a.Value.BasisMatrix;
            l = nuga.calculus.Geodesics.logarithmData(Q, b.Value.BasisMatrix);
            W = l.Generator;
            dW = t * nuga.calculus.Geodesics.generatorRates(l, a.BasisRates, b.BasisRates) + nuga.calculus.MatrixFunctions.byNumbers(W, dt);
            E = expm(t * W);
            V = value.BasisMatrix;
            turn = (E * Q).' * V;
            D = nuga.calculus.MatrixFunctions.exponentialRates(t * W, dW);
            N = nuga.calculus.MatrixFunctions.pages(@(d, n) (eye(size(V, 1)) - V * V.') * ((d * (E * Q) + E * n) * turn), D, a.BasisRates);
        end

        function r = distanceRates(a, b, d)
            %DISTANCERATES The rates of a.getGeodesicDistance(b).
            if d == 0, error('nuga:ValueError', 'The distance has no derivative where it is zero.'); end
            Qa = a.Value.BasisMatrix; Qb = b.Value.BasisMatrix;
            [U, S, V] = svd(Qa.' * Qb, 'econ');
            c = reshape(diag(S), 1, []);
            if c(end) <= nuga.calculus.Geodesics.RIGHT_ANGLE
                error('nuga:ValueError', 'The distance has no derivative where a principal angle is a right angle.');
            end
            Xa = Qb * V - (Qa * U) .* c;
            Xb = Qa * U - (Qb * V) .* c;
            Xa = Xa .* nuga.calculus.Geodesics.angleRatio(Xa, c);
            Xb = Xb .* nuga.calculus.Geodesics.angleRatio(Xb, c);
            r = -nuga.calculus.MatrixFunctions.numbers(@(x, y) sum(sum((x * U) .* Xa)) + sum(sum((y * V) .* Xb)), a.BasisRates, b.BasisRates) ...
                / (d * max(size(Qa, 2), size(Qb, 2)));
        end

        function [rho, N] = karcherMeanRates(blades, value)
            %KARCHERMEANRATES The rates of the mean of several blades. The sum of the logarithms at the mean stays zero.
            p = blades{1}.DirectionCount;
            if value.Grade == 0, rho = blades{1}.WeightRates; N = blades{1}.BasisRates; return; end   % the mean of scalars is the first one
            rho = zeros(1, p); total = 0;
            for i = 1:numel(blades)
                w = abs(blades{i}.Value.Weight);
                rho = rho + w * blades{i}.WeightRates; total = total + w;
            end
            rho = rho / total;
            Q = value.BasisMatrix;
            [n, k] = size(Q);
            if k == n, N = zeros(n, k, p); return; end
            V = nuga.calculus.MatrixFunctions.complementBasis(Q);
            m = (n - k) * k;
            units = nuga.calculus.MatrixFunctions.pages(@(x) V * x, reshape(eye(m), n - k, k, m));
            A = zeros(m); B = zeros(m, p); balance = zeros(n, k);
            sinc = @nuga.calculus.Geodesics.sinc;
            flat = @(X) reshape(nuga.calculus.MatrixFunctions.pages(@(x) V.' * x, X), m, []);
            for i = 1:numel(blades)
                l = nuga.calculus.Geodesics.logarithmData(Q, blades{i}.Value.BasisMatrix);
                balance = balance + l.H;
                A = A + flat(nuga.calculus.Geodesics.jacobi(@(x) cos(x) ./ sinc(x), l, units));
                B = B + flat(nuga.calculus.Geodesics.jacobi(@(x) 1 ./ sinc(x), l, nuga.calculus.Geodesics.pullBack(l, blades{i}.BasisRates)));
            end
            if norm(balance, 'fro') > 1e-7 * numel(blades)
                error('nuga:ValueError', 'The iteration for the mean did not converge, so the mean has no derivative.');
            end
            if cond(A) > 1e10, error('nuga:ValueError', 'The mean is not unique, so it has no derivative.'); end
            N = nuga.calculus.MatrixFunctions.pages(@(x) V * x, reshape(A \ B, n - k, k, p));
        end
    end
end
