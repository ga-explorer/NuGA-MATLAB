classdef (InferiorClasses = {?nuga.calculus.ScalarJet, ?nuga.calculus.VectorTangent, ?nuga.GrassmannBivector, ?nuga.QuadraticBivector, ...
        ?nuga.EuclideanBivector, ?nuga.CanonicalBivector, ?nuga.SylvesterBivector, ?nuga.WittBivector}) BivectorTangent < nuga.calculus.Tangent
    %BIVECTORTANGENT A bivector of a quadratic space and the rates of its coefficient matrix.
    %   Rates is an n x n x p array with a page for each direction.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     J = [0 1 0; -1 0 0; 0 0 0];
    %     b = nuga.calculus.BivectorTangent(s.bivector(0.3 * J), J);
    %     R = exp(b);         % a nuga.calculus.SimilitudeTangent
    %     R.derivative()
    %
    %   See also nuga.calculus.SpaceOperators, nuga.calculus.SimilitudeTangent.

    properties (SetAccess = private)
        Value   % the bivector
        Rates   % n x n x p, exactly skew-symmetric pages
    end

    properties (Dependent)
        Space            % the space
        DirectionCount   % p
    end

    methods
        function obj = BivectorTangent(bivector, rates)
            %BIVECTORTANGENT BivectorTangent(bivector, rates) with pages, or a cell array of matrices or bivectors.
            rates = nuga.calculus.Tangent.asPages(rates);
            n = bivector.BaseSpace.Dimensions;
            if size(rates, 1) ~= n || size(rates, 2) ~= n
                error('nuga:ValueError', 'Each rate needs the size of the coefficient matrix.');
            end
            obj.Value = bivector;
            obj.Rates = nuga.calculus.MatrixFunctions.pages(@nuga.calculus.MatrixFunctions.skewPart, rates);
        end

        function s = get.Space(obj), s = obj.Value.BaseSpace; end
        function p = get.DirectionCount(obj), p = size(obj.Rates, 3); end

        function d = derivative(obj, k)
            %DERIVATIVE The rate along direction k (default 1), a bivector.
            if nargin < 2, k = 1; end
            space = obj.Space;
            d = space.bivector(obj.Rates(:, :, k));
        end

        function s = component(obj, i, j)
            %COMPONENT The coefficient of e_i ^ e_j as a ScalarJet.
            s = nuga.calculus.Tangent.jet(obj.Value.CoefficientsMatrix(i, j), reshape(obj.Rates(i, j, :), 1, []));
        end

        function c = plus(a, b)
            %PLUS a + b.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            c = nuga.calculus.BivectorTangent(a.Value + b.Value, a.Rates + b.Rates);
        end

        function c = uminus(a), c = a * -1; end

        function c = minus(a, b)
            %MINUS a - b.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            c = nuga.calculus.BivectorTangent(a.Value - b.Value, a.Rates - b.Rates);
        end

        function c = mtimes(a, s)
            %MTIMES The product with a number or a ScalarJet.
            if ~isa(a, 'nuga.calculus.BivectorTangent'), [a, s] = deal(s, a); end
            [v, d] = nuga.calculus.Tangent.split(s, a.DirectionCount);
            c = nuga.calculus.BivectorTangent(a.Value * v, a.Rates * v + ...
                nuga.calculus.MatrixFunctions.byNumbers(a.Value.CoefficientsMatrix, d));
        end

        function c = mrdivide(a, s), c = a * (1 / s); end

        function c = mapUsing(obj, m)
            %MAPUSING The image under a similitude, or under a matrix A: A C A'.
            if isnumeric(m)
                c = nuga.calculus.BivectorTangent(obj.Value.mapUsing(m), nuga.calculus.MatrixFunctions.pages(@(r) m * r * m.', obj.Rates));
            else
                f = obj.constant(m);
                c = f.mapBivector(obj);
            end
        end

        function c = commutator(a, b)
            %COMMUTATOR The bivector (a b - b a) / 2 with the scale of nuga.QuadraticBivector.commutator.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            M = a.Space.getMetricMatrix();
            x = a.Value.CoefficientsMatrix; y = b.Value.CoefficientsMatrix;
            c = nuga.calculus.BivectorTangent(a.Value.commutator(b.Value), nuga.calculus.MatrixFunctions.pages( ...
                @(dx, dy) nuga.calculus.MatrixFunctions.twiceSkew(dx * M * y + x * M * dy), a.Rates, b.Rates));
        end

        function s = innerProduct(a, b)
            %INNERPRODUCT The inner product of nuga.QuadraticBivector.innerProduct.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            la = a.Value.GeneratorMatrix; lb = b.Value.GeneratorMatrix;
            T = @nuga.calculus.MatrixFunctions.traceOfProduct;
            s = nuga.calculus.Tangent.jet(a.Value.innerProduct(b.Value), ...
                nuga.calculus.MatrixFunctions.numbers(@(x, y) -0.5 * (T(x, lb) + T(la, y)), a.generatorRates(), b.generatorRates()));
        end

        function s = normSquared(a)
            %NORMSQUARED The squared norm of nuga.QuadraticBivector.normSquared.
            L = a.Value.GeneratorMatrix;
            s = nuga.calculus.Tangent.jet(a.Value.normSquared(), nuga.calculus.MatrixFunctions.numbers( ...
                @(x) -nuga.calculus.MatrixFunctions.traceOfProduct(L, x), a.generatorRates()));
        end

        function s = magnitude(a)
            %MAGNITUDE sqrt(|normSquared|).
            s = sqrt(abs(a.normSquared()));
        end

        function y = applyMatrix(obj, x)
            %APPLYMATRIX The vector L x for the generator L = C M.
            x = obj.constant(x);
            D = obj.generatorRates();
            rates = obj.Value.GeneratorMatrix * x.Rates;
            for k = 1:obj.DirectionCount, rates(:, k) = rates(:, k) + D(:, :, k) * x.Value; end
            y = nuga.calculus.VectorTangent(x.Space, obj.Value.applyMatrix(x.Value), rates);
        end

        function y = leftContractionWithVector(obj, x), y = -obj.applyMatrix(x); end
        function y = rightContractionWithVector(obj, x), y = obj.applyMatrix(x); end

        function f = exp(obj)
            %EXP The rotation exp(b) as a nuga.calculus.SimilitudeTangent.
            f = nuga.calculus.SimilitudeTangent(obj.Value.exp(), zeros(1, obj.DirectionCount), ...
                nuga.calculus.MatrixFunctions.exponentialRates(obj.Value.GeneratorMatrix, obj.Rates));
        end

        function f = cayley(obj)
            %CAYLEY The similitude with the matrix (1 + L)^-1 (1 - L) of getCayleyTransformRotor.
            space = obj.Space;
            value = space.similitudeFromIsometryMatrix(obj.Value.getCayleyTransformRotor(), 1);
            Z = inv(eye(space.Dimensions) + obj.Value.GeneratorMatrix);
            f = nuga.calculus.SimilitudeTangent(value, zeros(1, obj.DirectionCount), ...
                nuga.calculus.MatrixFunctions.pages(@(r) -2 * Z * r * Z.', obj.Rates));
        end

        function planes = getInvariantSubspaces(obj)
            %GETINVARIANTSUBSPACES The invariant planes of a bivector of a Euclidean space, a cell array of SubspaceTangents.
            %   A plane has a derivative only if its angular velocity differs from all others and from zero. If two are equal,
            %   every pair of planes in their sum is invariant, which is an error.
            if ~nuga.calculus.Tangent.isFlat(obj.Space)
                error('nuga:ValueError', 'The derivatives of invariant planes are available in Euclidean spaces only.');
            end
            blades = obj.Value.getInvariantSubspaces();
            planes = cell(size(blades));
            for i = 1:numel(blades), planes{i} = obj.plane(blades, i); end
        end
    end

    methods (Hidden)
        function D = generatorRates(obj)
            %GENERATORRATES The rates of the generator L = C M.
            M = obj.Space.getMetricMatrix();
            D = nuga.calculus.MatrixFunctions.pages(@(r) r * M, obj.Rates);
        end

        function t = plane(obj, blades, i)
            %PLANE One invariant plane with its rates.
            J = [0 1; -1 0];
            big = max(cellfun(@(a) abs(a.Weight), blades));
            a = blades{i}; Q = a.BasisMatrix; w = a.Weight;
            N = nuga.calculus.MatrixFunctions.pages(@basisRate, obj.Rates);
            rho = nuga.calculus.MatrixFunctions.numbers(@(r) Q(:, 1).' * r * Q(:, 2) / w, obj.Rates);
            t = nuga.calculus.SubspaceTangent(a, rho, N);
            function n = basisRate(r)
                rest = -r * Q;
                D = rest;
                n = zeros(size(D));
                for j = 1:numel(blades)
                    P = blades{j}.BasisMatrix; wp = blades{j}.Weight;
                    d = P.' * D;
                    rest = rest - P * d;
                    if j == i, continue; end
                    gap = (abs(w) - abs(wp)) * (abs(w) + abs(wp));
                    if abs(gap) <= 1e-10 * big ^ 2
                        error('nuga:ValueError', 'An invariant plane has no derivative where two angular velocities coincide.');
                    end
                    % A Z - Z T = D with A^2 = -wp^2 and T^2 = -w^2 gives (w^2 - wp^2) Z = A D + D T
                    n = n + P * (wp * J * d + d * w * J) / gap;
                end
                n = n + rest * J / w;
            end
        end
    end
end
