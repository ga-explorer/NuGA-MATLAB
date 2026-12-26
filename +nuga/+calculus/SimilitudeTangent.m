classdef (InferiorClasses = {?nuga.calculus.ScalarJet, ?nuga.calculus.VectorTangent, ?nuga.calculus.BivectorTangent, ?nuga.calculus.SubspaceTangent, ...
        ?nuga.GrassmannSimilitude, ?nuga.QuadraticSimilitude, ?nuga.EuclideanSimilitude, ?nuga.CanonicalSimilitude, ?nuga.SylvesterSimilitude, ...
        ?nuga.WittSimilitude}) SimilitudeTangent < nuga.calculus.Tangent
    %SIMILITUDETANGENT A similitude S = s R and its rates: S' = (sigma + W M) S.
    %   ScaleRates holds the relative rates sigma of the scale, and the pages of BivectorRates are the skew-symmetric matrices W.
    %   nuga.calculus.QuadraticSimilitudeRate describes both. The methods have the names of nuga.QuadraticSimilitude.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     n = nuga.calculus.VectorTangent(s, [1; 0; 0], [0; 1; 0]);
    %     H = nuga.calculus.SimilitudeTangent.fromNormals({n});   % the reflection with a moving normal
    %     y = H.mapVector([1; 2; 3]);
    %     y.Rates
    %
    %   See also nuga.calculus.BivectorTangent, nuga.calculus.SpaceOperators, nuga.QuadraticSimilitude.

    properties (SetAccess = private)
        Value           % the similitude
        ScaleRates      % 1 x p, s'/s for each direction
        BivectorRates   % n x n x p
    end

    properties (Dependent)
        Space            % the space
        DirectionCount   % p
        ScalingFactor    % the scale as a ScalarJet
    end

    methods
        function obj = SimilitudeTangent(similitude, scaleRates, bivectorRates)
            %SIMILITUDETANGENT SimilitudeTangent(similitude, scaleRates, bivectorRates); see also fromNormals.
            bivectorRates = nuga.calculus.Tangent.asPages(bivectorRates);
            n = similitude.BaseSpace.Dimensions;
            if size(bivectorRates, 1) ~= n || size(bivectorRates, 2) ~= n || size(bivectorRates, 3) ~= numel(scaleRates)
                error('nuga:ValueError', 'Each direction needs a number and a matrix of the size of the space.');
            end
            obj.Value = similitude;
            obj.ScaleRates = reshape(double(scaleRates), 1, []);
            obj.BivectorRates = nuga.calculus.MatrixFunctions.pages(@nuga.calculus.MatrixFunctions.skewPart, bivectorRates);
        end

        function s = get.Space(obj), s = obj.Value.BaseSpace; end
        function p = get.DirectionCount(obj), p = numel(obj.ScaleRates); end
        function s = get.ScalingFactor(obj), s = nuga.calculus.Tangent.jet(obj.Value.ScalingFactor, obj.Value.ScalingFactor * obj.ScaleRates); end

        function r = derivative(obj, k)
            %DERIVATIVE The nuga.calculus.QuadraticSimilitudeRate along direction k (default 1).
            if nargin < 2, k = 1; end
            r = nuga.calculus.QuadraticSimilitudeRate(obj.Value);
            r = r.with(obj.ScaleRates(k), obj.BivectorRates(:, :, k));
        end

        function h = compose(f, g)
            %COMPOSE The similitude f g, which applies g first.
            [f, g] = nuga.calculus.Tangent.pair(f, g);
            R = f.Value.getIsometryMatrix();
            h = nuga.calculus.SimilitudeTangent(f.Value.compose(g.Value), f.ScaleRates + g.ScaleRates, ...
                f.BivectorRates + nuga.calculus.MatrixFunctions.pages(@(w) R * w * R.', g.BivectorRates));
        end

        function h = mtimes(f, g), h = compose(f, g); end

        function h = mrdivide(f, g)
            %MRDIVIDE f times the inverse of g.
            [f, g] = nuga.calculus.Tangent.pair(f, g);
            h = f.compose(g.getInverse());
        end

        function g = getInverse(f)
            %GETINVERSE The inverse.
            value = f.Value.getInverse();
            R = value.getIsometryMatrix();
            g = nuga.calculus.SimilitudeTangent(value, -f.ScaleRates, nuga.calculus.MatrixFunctions.pages(@(w) -R * w * R.', f.BivectorRates));
        end

        function g = withScalingFactor(f, s)
            %WITHSCALINGFACTOR The similitude with the scale s, a number or a ScalarJet.
            [v, d] = nuga.calculus.Tangent.split(s, f.DirectionCount);
            if v == 0, error('nuga:ValueError', 'A similitude needs a scaling factor other than zero.'); end
            g = nuga.calculus.SimilitudeTangent(f.Value.withScalingFactor(v), d / v, f.BivectorRates);
        end

        function h = mapSimilitude(f, g)
            %MAPSIMILITUDE The similitude f g f^-1.
            g = f.constant(g);
            value = f.Value.mapSimilitude(g.Value);
            R = f.Value.getIsometryMatrix(); R2 = value.getIsometryMatrix();
            h = nuga.calculus.SimilitudeTangent(value, g.ScaleRates, nuga.calculus.MatrixFunctions.pages( ...
                @(a, b) a + R * b * R.' - R2 * a * R2.', f.BivectorRates, g.BivectorRates));
        end

        function b = getLogarithmBivector(f)
            %GETLOGARITHMBIVECTOR The bivector b with exp(b) = R, for a similitude in the image of the exponential.
            %   It is an error at a half turn, where the logarithm jumps.
            value = f.Value.getLogarithmBivector();
            L = value.GeneratorMatrix;
            R = f.Value.getIsometryMatrix();
            % In a dense metric the stored logarithm can have an error of some tens of eps. One Newton step removes it from the
            % rates. For a boost with a large R the residual has no accurate digits, so the step is left out.
            if ~nuga.calculus.Tangent.isFlat(f.Space) && norm(R, Inf) < 10
                L = L + nuga.calculus.MatrixFunctions.logarithmDerivative(L, R - expm(L));
            end
            b = nuga.calculus.BivectorTangent(value, nuga.calculus.MatrixFunctions.logarithmRates(L, f.BivectorRates));
        end

        function y = mapVector(f, x)
            %MAPVECTOR The image of a vector.
            x = f.constant(x);
            v = f.Value.mapVector(x.Value);
            U = f.velocities();
            rates = f.Value.getSimilarityMatrix() * x.Rates;
            for k = 1:f.DirectionCount, rates(:, k) = rates(:, k) + U(:, :, k) * v; end
            y = nuga.calculus.VectorTangent(x.Space, v, rates);
        end

        function b = mapSubspace(f, a)
            %MAPSUBSPACE The image of a blade.
            a = f.constant(a);
            F = f.Value.mapColumnVectors(a.Value.BasisMatrix);
            S = f.Value.getSimilarityMatrix();
            b = nuga.calculus.SubspaceTangent.fromFrame(f.Value.mapSubspace(a.Value), a.Value.Weight, F, ...
                nuga.calculus.MatrixFunctions.pages(@(u, n) u * F + S * n, f.velocities(), a.BasisRates), a.WeightRates);
        end

        function c = mapBivector(f, b)
            %MAPBIVECTOR The image of a bivector.
            b = f.constant(b);
            value = f.Value.mapBivector(b.Value);
            S = f.Value.getSimilarityMatrix(); C = value.CoefficientsMatrix;
            c = nuga.calculus.BivectorTangent(value, nuga.calculus.MatrixFunctions.pages( ...
                @(u, r) S * r * S.' + nuga.calculus.MatrixFunctions.twiceSkew(u * C), f.velocities(), b.Rates));
        end
    end

    methods (Static)
        function f = fromNormals(normals, scale)
            %FROMNORMALS fromNormals({n1, n2, ...}, s) is the product of the reflections with these normals.
            %   At least one normal is a VectorTangent. The scale s (default 1) can be a ScalarJet.
            if nargin < 2, scale = 1; end
            i = find(cellfun(@(v) isa(v, 'nuga.calculus.VectorTangent'), normals), 1);
            if isempty(i), error('nuga:ValueError', 'At least one normal must be a VectorTangent.'); end
            lead = normals{i};
            space = lead.Space; n = space.Dimensions; p = lead.DirectionCount;
            [s, ds] = nuga.calculus.Tangent.split(scale, p);
            if s == 0, error('nuga:ValueError', 'A similitude needs a scaling factor other than zero.'); end
            M = space.getMetricMatrix();
            W = zeros(n, n, p); A = zeros(n, numel(normals));
            % The velocity of H S is W_H + H W_S H', so the last normal comes first. A skew W has m'W m = 0, and for
            % H = 1 - f x m' this leaves H W H' = W + f (x a' - a x') with a = W m. No term has f^2, which would lose digits for
            % a nearly null normal.
            for i = numel(normals):-1:1
                v = lead.constant(normals{i});
                A(:, i) = v.Value;
                % The scale is a power of two, so u has no rounding error, and normSquared keeps the square of a nearly null
                % vector accurate.
                [~, e] = log2(max(abs(v.Value)));
                u = v.Value / 2 ^ e;
                g = 2 / space.normSquared(u);
                for k = 1:p
                    a = v.Rates(:, k) / 2 ^ e - W(:, :, k) * (M * u);
                    W(:, :, k) = W(:, :, k) + nuga.calculus.MatrixFunctions.twiceSkew(a * (g * u).');
                end
            end
            f = nuga.calculus.SimilitudeTangent(space.similitude(A, s), ds / s, W);
        end
    end

    methods (Hidden)
        function U = velocities(f)
            %VELOCITIES The matrices sigma + W M.
            M = f.Space.getMetricMatrix();
            U = nuga.calculus.MatrixFunctions.pages(@(w) w * M, f.BivectorRates) + ...
                nuga.calculus.MatrixFunctions.byNumbers(eye(size(M)), f.ScaleRates);
        end
    end
end
