classdef OperatorOutermorphism < nuga.outermorphisms.Outermorphism
    %OPERATOROUTERMORPHISM The outermorphism of a linear operator, which maps a space to itself.
    %   f = nuga.outermorphisms.OperatorOutermorphism(space, A)
    %
    %   It has all methods of nuga.outermorphisms.Outermorphism and these ones:
    %     f ^ p                  power for an integer p, and fractionalPower for other numbers
    %     power fractionalPower log
    %     trace characteristicCoefficients getInvariantEigenspaces volumePreservingPart
    %     getOrder isFiniteOrder conjugateBy boostAndRotation
    %     symmetricPart skewPart skewBivector
    %     isProjection isOrthogonalProjection isInvolution isSelfAdjoint isSkewAdjoint isNormal
    %     toMultivectorOutermorphism, fromMultivectorOutermorphism (static)
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     f = nuga.outermorphisms.OperatorOutermorphism(s, [2 1 0; 0 1 0; 0 0 3]);
    %     f.characteristicCoefficients().'     % 1, the trace 6, 11 and the determinant 6
    %     g = f ^ 0.5;                         % g * g is f
    %
    %   See also nuga.outermorphisms.Outermorphism, nuga.outermorphisms.OuterDerivation.

    properties (Dependent)
        Space       % the space, which is both InputSpace and OutputSpace
    end

    methods
        function obj = OperatorOutermorphism(space, matrix, inverse)
            %OPERATOROUTERMORPHISM OperatorOutermorphism(space, matrix, inverse). The inverse matrix is optional.
            if nargin == 0, args = {}; elseif nargin < 3, args = {space, space, matrix}; else, args = {space, space, matrix, inverse}; end
            obj@nuga.outermorphisms.Outermorphism(args{:});
        end

        function s = get.Space(obj), s = obj.InputSpace; end

        function f = toMultivectorOutermorphism(obj)
            %TOMULTIVECTOROUTERMORPHISM The same map as a nuga.algebra.Outermorphism in GeometricAlgebra.fromSpace(Space).
            f = nuga.algebra.Outermorphism(nuga.algebra.GeometricAlgebra.fromSpace(obj.InputSpace), obj.Matrix);
        end

        % --------------------------------------------------------- classification

        function k = classify(obj)
            %CLASSIFY All properties of the operator in one step, as a struct of true and false.
            k = classify@nuga.outermorphisms.Outermorphism(obj);
            k.Projection = obj.isProjection();
            k.OrthogonalProjection = obj.isOrthogonalProjection();
            k.Involution = obj.isInvolution();
            k.SelfAdjoint = obj.isSelfAdjoint();
            k.SkewAdjoint = obj.isSkewAdjoint();
            if ~obj.InputSpace.IsDegenerate, k.Normal = obj.isNormal(); end
        end

        function tf = isProjection(obj)
            %ISPROJECTION True if f(f(x)) = f(x).
            A = obj.Matrix; s = norm(A, 'fro');
            tf = obj.isNear(A * A - A, max(s, s ^ 2));
        end

        function tf = isOrthogonalProjection(obj)
            %ISORTHOGONALPROJECTION True for a projection along the directions that are orthogonal to its image.
            tf = obj.isProjection() && obj.isSelfAdjoint();
        end

        function tf = isInvolution(obj)
            %ISINVOLUTION True if f(f(x)) = x, as for every reflection.
            A = obj.Matrix;
            tf = obj.isNear(A * A - eye(size(A, 1)), max(1, norm(A, 'fro') ^ 2));
        end

        function tf = isSelfAdjoint(obj)
            %ISSELFADJOINT True if f(x).y = x.f(y). This also has a meaning in a degenerate metric.
            G = obj.InputSpace.getMetricWeightedColumnVectors(obj.Matrix);
            tf = obj.isNear(G - G.', obj.InputSpace.MetricEntryScale * norm(obj.Matrix, 'fro'));
        end

        function tf = isSkewAdjoint(obj)
            %ISSKEWADJOINT True if f(x).y = -x.f(y), so that the map is x -> B.x for a bivector B.
            G = obj.InputSpace.getMetricWeightedColumnVectors(obj.Matrix);
            tf = obj.isNear(G + G.', obj.InputSpace.MetricEntryScale * norm(obj.Matrix, 'fro'));
        end

        function tf = isNormal(obj)
            %ISNORMAL True if the map commutes with its adjoint. The metric must not be degenerate.
            A = obj.Matrix; B = obj.adjoint().Matrix;
            tf = obj.isNear(A * B - B * A, norm(A, 'fro') * norm(B, 'fro'));
        end

        % ------------------------------------------------------------- invariants

        function t = trace(obj)
            %TRACE The sum of the eigenvalues.
            t = trace(obj.Matrix);
        end

        function c = characteristicCoefficients(obj)
            %CHARACTERISTICCOEFFICIENTS The traces of the map on the k-vectors for k = 0, ..., n, as a column.
            %   They do not depend on the coordinates. The first ones are 1 and the trace, and the last one is the determinant.
            %   They are the coefficients in det(1 + t f) = sum c_k t^k.
            n = size(obj.Matrix, 1);
            c = [1; zeros(n, 1)];
            % The sums stay accurate if the eigenvalues come by size, because the largest products then come last.
            values = eig(obj.Matrix);
            [~, order] = sort(abs(values));
            for v = values(order).'
                c(2:end) = c(2:end) + v * c(1:end - 1);
            end
            c = real(c);
            c(end) = obj.determinant();
        end

        function s = getInvariantEigenspaces(obj)
            %GETINVARIANTEIGENSPACES The subspaces that the map keeps, by eigenvalue. A complex pair has one real subspace.
            s = obj.InputSpace.getInvariantEigenspaces(obj.Matrix);
        end

        function g = symmetricPart(obj)
            %SYMMETRICPART The self-adjoint part (f + f')/2. The metric must not be degenerate.
            g = nuga.outermorphisms.OperatorOutermorphism(obj.InputSpace, 0.5 * (obj.Matrix + obj.adjoint().Matrix));
        end

        function g = skewPart(obj)
            %SKEWPART The part (f - f')/2, which is x -> B.x for the bivector B of skewBivector.
            g = nuga.outermorphisms.OperatorOutermorphism(obj.InputSpace, 0.5 * (obj.Matrix - obj.adjoint().Matrix));
        end

        function b = skewBivector(obj)
            %SKEWBIVECTOR The bivector B with f(x) = S(x) + B.x for the self-adjoint part S.
            b = obj.InputSpace.bivectorFromIsometryGeneratorMatrix(obj.skewPart().Matrix);
        end

        function g = volumePreservingPart(obj)
            %VOLUMEPRESERVINGPART The map f / |det f|^(1/n), whose determinant is 1 or -1.
            %   In mechanics it is the isochoric part of a deformation.
            [s, logAbs] = obj.signAndLogDeterminant();
            if s == 0, error('nuga:ValueError', 'The map is singular, so it has no volume-preserving part.'); end
            factor = exp(-logAbs / size(obj.Matrix, 1));
            inverse = [];
            if ~isempty(obj.KnownInverse), inverse = obj.KnownInverse / factor; end
            g = nuga.outermorphisms.OperatorOutermorphism(obj.InputSpace, factor * obj.Matrix, inverse);
        end

        function k = getOrder(obj, maxOrder)
            %GETORDER The smallest k > 0 with f^k = 1, or [] if there is none up to maxOrder (default 120).
            if nargin < 2, maxOrder = 120; end
            A = obj.Matrix; k = [];
            % All powers of a map of finite order are bounded, so an eigenvalue with another size settles it.
            if any(abs(abs(eig(A)) - 1) > 1e-3), return; end
            one = eye(size(A, 1)); P = A; size0 = norm(A, 'fro'); largest = size0;
            for i = 1:maxOrder
                if obj.isNear(P - one, max(1, largest * size0)), k = i; return; end
                P = P * A; largest = max(largest, norm(P, 'fro'));
            end
        end

        function tf = isFiniteOrder(obj, maxOrder)
            %ISFINITEORDER True if the map returns to the identity after at most maxOrder steps (default 120). See getOrder.
            if nargin < 2, maxOrder = 120; end
            tf = ~isempty(obj.getOrder(maxOrder));
        end

        function g = conjugateBy(obj, change)
            %CONJUGATEBY The same map for another observer, change * f * change^-1.
            %   change is an invertible map from this space to the one of the observer.
            g = change.compose(obj).compose(change.inverse());
        end

        function p = boostAndRotation(obj, observer)
            %BOOSTANDROTATION The parts f = boost * rotation of a Lorentz transformation for an observer.
            %   p = f.boostAndRotation(observer), where observer is the vector of the time axis. f must be an isometry of a space with
            %   one time dimension that does not reverse the time direction. The rotation acts first and keeps the vector, and the
            %   boost turns the vector into its image. The fields of the struct p are
            %     Observer   the unit vector of the time axis
            %     Boost, Rotation
            %     Rapidity   the angle of the boost, which is not negative
            %     Velocity   the velocity of the image of the observer in units of the speed of light. It is orthogonal to the
            %                observer and has the length tanh(Rapidity).
            %     Bivector   the generator of the boost
            space = obj.InputSpace;
            u = nuga.kernels.Utils.asVector(observer, space.Dimensions);
            dot = @(a, b) a.' * space.getMetricWeightedColumnVectors(b);
            [p, q, r] = nuga.outermorphisms.OperatorOutermorphism.signatureOf(space);
            square = dot(u, u);
            if r > 0 || ~((q == 1 && square < 0) || (p == 1 && square > 0))
                error('nuga:ValueError', 'The observer must be a timelike vector of a space with one time dimension.');
            end
            if ~obj.isIsometry(), error('nuga:ValueError', 'The map is not an isometry.'); end
            u = u / sqrt(abs(square));
            v = obj.Matrix * u;
            if ~(sign(square) * dot(u, v) > 0)
                error('nuga:ValueError', 'The map reverses the time direction of the observer.');
            end
            rapidity = 2 * asinh(0.5 * sqrt(max(-sign(square) * dot(v - u, v - u), 0)));
            % Two reflections, first in the hyperplane of u and then in the one of u + v, take u to v and keep all vectors
            % orthogonal to both. The last column acts first.
            versor = space.similitude([u + v, u], 1.0);
            boost = nuga.outermorphisms.Outermorphism.fromSimilitude(versor);
            p = struct('Observer', u, 'Boost', boost, 'Rotation', boost.inverse().compose(obj), 'Rapidity', rapidity, ...
                'Velocity', v / cosh(rapidity) - u, 'Bivector', versor.getLogarithmBivector());
        end

        % --------------------------------------------------- logarithm and powers

        function g = power(obj, exponent)
            %POWER The map applied several times. A negative exponent needs an inverse.
            if exponent ~= fix(exponent)
                error('nuga:ValueError', 'The exponent must be an integer. Use fractionalPower for other numbers.');
            end
            base = obj;
            if exponent < 0, base = obj.inverse(); end
            k = abs(exponent);
            inverse = [];
            if ~isempty(base.KnownInverse), inverse = base.KnownInverse ^ k; end
            g = nuga.outermorphisms.OperatorOutermorphism(obj.InputSpace, base.Matrix ^ k, inverse);
        end

        function g = mpower(obj, exponent)
            %MPOWER f ^ p is power for an integer p, and fractionalPower for other numbers.
            if exponent == fix(exponent), g = obj.power(exponent); else, g = obj.fractionalPower(exponent); end
        end

        function d = log(obj)
            %LOG The principal logarithm: the nuga.outermorphisms.OuterDerivation D whose exponential is the map.
            %   It is an error if a real eigenvalue is negative or 0, because there is no principal logarithm then. A rotation by
            %   180 degrees is an exception, because the logarithm of a similitude covers it.
            d = nuga.outermorphisms.OuterDerivation(obj.InputSpace, obj.principalLogarithm());
        end

        function g = fractionalPower(obj, exponent)
            %FRACTIONALPOWER The map exp(p log f). The square root is the one for p = 1/2.
            g = obj.log().exp(exponent);
        end
    end

    methods (Static)
        function f = fromMultivectorOutermorphism(outermorphism, space)
            %FROMMULTIVECTOROUTERMORPHISM From a nuga.algebra.Outermorphism whose algebra has the metric of the space.
            n = space.Dimensions;
            if ~isequal(outermorphism.Algebra.metricMatrix(n), nuga.algebra.GeometricAlgebra.fromSpace(space).metricMatrix(n))
                error('nuga:ValueError', 'The algebra and the space have different metrics.');
            end
            f = nuga.outermorphisms.OperatorOutermorphism(space, outermorphism.toMatrix(n));
        end
    end

    methods (Static, Access = private)
        function [p, q, r] = signatureOf(space)
            [~, back] = nuga.outermorphisms.Outermorphism.canonicalCoordinates(space);
            d = diag(back.' * space.getMetricWeightedColumnVectors(back));
            p = sum(d > 0.5); q = sum(d < -0.5); r = numel(d) - p - q;
        end
    end

    methods (Access = private)
        function L = principalLogarithm(obj)
            A = obj.Matrix; n = size(A, 1);
            if ~obj.IsInvertible, error('nuga:ValueError', 'The map is singular, so it has no logarithm.'); end
            values = eig(A);
            % Rounding errors split a double eigenvalue into a pair with a distance of about the root of the precision.
            if any(real(values) <= 0 & abs(imag(values)) <= 1e-7 * abs(values))
                similitude = obj.tryToSimilitude();
                if ~isempty(similitude)
                    try
                        L = similitude.getLogarithmMatrix() + log(similitude.ScalingFactor) * eye(n);
                        return;
                    catch problem
                        if ~nuga.filtering.Support.isDomainError(problem), rethrow(problem); end
                    end
                end
                error('nuga:ValueError', 'The map has a negative eigenvalue, so it has no principal logarithm.');
            end
            largest = max(abs(A(:)));
            L = real(logm(A / largest)) + log(largest) * eye(n);
            if ~all(isfinite(L(:))) || norm(nuga.kernels.Linalg.matrixExponential(L) - A, 'fro') > 1e-6 * norm(A, 'fro')
                error('nuga:ValueError', ['The logarithm of the map is not accurate, because the map is nearly singular or has a ' ...
                    'nearly negative eigenvalue.']);
            end
        end
    end
end
