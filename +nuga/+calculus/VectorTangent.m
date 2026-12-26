classdef (InferiorClasses = {?nuga.calculus.ScalarJet}) VectorTangent < nuga.calculus.Tangent
    %VECTORTANGENT A vector of a quadratic space and its rates.
    %   Rates is an n x p matrix with a column for each direction.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     x = nuga.calculus.VectorTangent(s, [1; 2; 2], [1 0; 0 1; 0 0]);
    %     r = norm(x);
    %     r.Coefficients      % the length and its derivatives along the two directions
    %
    %   See also nuga.calculus.SpaceOperators, nuga.calculus.SubspaceTangent.

    properties (SetAccess = private)
        Space   % the space
        Value   % the vector (n x 1)
        Rates   % n x p
    end

    properties (Dependent)
        DirectionCount   % p
    end

    methods
        function obj = VectorTangent(space, x, rates)
            %VECTORTANGENT VectorTangent(space, x, rates), or VectorTangent(space, {jet, jet, ...}) for n numbers or ScalarJets.
            if iscell(x)
                p = 1;
                for i = 1:numel(x)
                    if ~isnumeric(x{i}), p = numel(x{i}.Coefficients) - 1; end
                end
                rates = zeros(numel(x), p);
                v = zeros(numel(x), 1);
                for i = 1:numel(x), [v(i), rates(i, :)] = nuga.calculus.Tangent.split(x{i}, p); end
                x = v;
            end
            if numel(x) ~= space.Dimensions || size(rates, 1) ~= space.Dimensions
                error('nuga:ValueError', 'A vector and each of its rates need one entry per dimension.');
            end
            obj.Space = space;
            obj.Value = double(x(:));
            obj.Rates = double(rates);
        end

        function p = get.DirectionCount(obj), p = size(obj.Rates, 2); end

        function d = derivative(obj, k)
            %DERIVATIVE The rate along direction k (default 1).
            if nargin < 2, k = 1; end
            d = obj.Rates(:, k);
        end

        function s = component(obj, i)
            %COMPONENT Component i as a ScalarJet.
            s = nuga.calculus.Tangent.jet(obj.Value(i), obj.Rates(i, :));
        end

        function c = components(obj)
            %COMPONENTS All components as a cell array of ScalarJets.
            c = arrayfun(@(i) obj.component(i), 1:numel(obj.Value), 'UniformOutput', false);
        end

        function z = plus(x, y)
            %PLUS x + y.
            [x, y] = nuga.calculus.Tangent.pair(x, y);
            z = x.with(x.Value + y.Value, x.Rates + y.Rates);
        end

        function z = uminus(x), z = x.with(-x.Value, -x.Rates); end

        function z = minus(x, y)
            %MINUS x - y.
            [x, y] = nuga.calculus.Tangent.pair(x, y);
            z = x.with(x.Value - y.Value, x.Rates - y.Rates);
        end

        function z = mtimes(x, y)
            %MTIMES x * s and s * x for a number or a ScalarJet, and A * x for a matrix.
            if ~isa(x, 'nuga.calculus.VectorTangent')
                if isnumeric(x) && ~isscalar(x), z = y.mapUsing(x); return; end
                [x, y] = deal(y, x);
            end
            [v, d] = nuga.calculus.Tangent.split(y, x.DirectionCount);
            z = x.with(x.Value * v, x.Rates * v + x.Value * d);
        end

        function z = mrdivide(x, s), z = x * (1 / s); end

        function y = mapUsing(obj, A)
            %MAPUSING A * x. A rectangular matrix maps to another Euclidean space.
            space = obj.Space;
            if size(A, 1) ~= space.Dimensions && nuga.calculus.Tangent.isFlat(space)
                space = nuga.EuclideanQuadraticSpace.euclidean(size(A, 1));
            end
            y = nuga.calculus.VectorTangent(space, A * obj.Value, A * obj.Rates);
        end

        function s = innerProduct(x, y)
            %INNERPRODUCT x . y in the metric of the space.
            [x, y] = nuga.calculus.Tangent.pair(x, y);
            space = x.Space;
            d = space.getMetricWeightedVector(y.Value).' * x.Rates + space.getMetricWeightedVector(x.Value).' * y.Rates;
            s = nuga.calculus.Tangent.jet(space.innerProduct(x.Value, y.Value), d);
        end

        function s = normSquared(x)
            %NORMSQUARED x . x in the metric of the space.
            space = x.Space;
            s = nuga.calculus.Tangent.jet(space.normSquared(x.Value), 2 * space.getMetricWeightedVector(x.Value).' * x.Rates);
        end

        function s = norm(x)
            %NORM sqrt(|x . x|).
            s = sqrt(abs(x.normSquared()));
        end

        function s = dot(x, y)
            %DOT The sum of the products of the components, without the metric.
            [x, y] = nuga.calculus.Tangent.pair(x, y);
            s = nuga.calculus.Tangent.jet(x.Value.' * y.Value, y.Value.' * x.Rates + x.Value.' * y.Rates);
        end

        function b = outerProduct(x, y)
            %OUTERPRODUCT The bivector x ^ y.
            [x, y] = nuga.calculus.Tangent.pair(x, y);
            R = zeros(numel(x.Value), numel(x.Value), x.DirectionCount);
            for k = 1:x.DirectionCount
                R(:, :, k) = nuga.calculus.MatrixFunctions.twiceSkew(x.Rates(:, k) * y.Value.' + x.Value * y.Rates(:, k).');
            end
            space = x.Space;
            b = nuga.calculus.BivectorTangent(space.bivector(nuga.calculus.MatrixFunctions.twiceSkew(x.Value * y.Value.')), R);
        end

        function a = toSubspace(x)
            %TOSUBSPACE The vector as a blade of grade 1.
            a = nuga.calculus.SubspaceTangent.fromVectors({x});
        end
    end

    methods (Hidden)
        function y = with(obj, v, rates)
            %WITH A vector of the same space.
            y = obj;
            y.Value = v;
            y.Rates = rates;
        end
    end
end
