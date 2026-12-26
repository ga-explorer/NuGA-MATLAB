classdef QuadraticSimilitudeRate
    %QUADRATICSIMILITUDERATE The derivative of a similitude S = s R along a curve: S' = (sigma + W M) S.
    %   RelativeScaleRate is sigma = s'/s, and BivectorRate the skew-symmetric coefficient matrix W of the angular velocity.
    %   M is the metric matrix. Rates of the same similitude can be added and multiplied by numbers.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     r = nuga.calculus.QuadraticSimilitudeRate(s.identitySimilitude(), 0, [0 1 0; -1 0 0; 0 0 0]);
    %     r.moveBy(pi / 2)
    %
    %   See also nuga.calculus.SimilitudeTangent, nuga.calculus.SpaceOperators.

    properties (SetAccess = private)
        Similitude          % the similitude
        RelativeScaleRate   % sigma = s'/s
        BivectorRate        % W (n x n, skew-symmetric)
    end

    methods
        function obj = QuadraticSimilitudeRate(similitude, relativeScaleRate, bivectorRate)
            %QUADRATICSIMILITUDERATE QuadraticSimilitudeRate(S, sigma, W). W is a matrix or a bivector; the defaults are zero.
            n = similitude.SpaceDimensions;
            if nargin < 2, relativeScaleRate = 0; end
            if nargin < 3, bivectorRate = zeros(n); end
            if ~isnumeric(bivectorRate), bivectorRate = bivectorRate.CoefficientsMatrix; end
            if ~isequal(size(bivectorRate), [n n])
                error('nuga:ValueError', 'The bivector rate must be a %d x %d matrix.', n, n);
            end
            if norm(bivectorRate + bivectorRate.', 'fro') > 1e-9 * norm(bivectorRate, 'fro')
                error('nuga:ValueError', 'The bivector rate must be skew-symmetric.');
            end
            obj.Similitude = similitude;
            obj.RelativeScaleRate = relativeScaleRate;
            obj.BivectorRate = 0.5 * (bivectorRate - bivectorRate.');
        end

        function r = plus(a, b)
            %PLUS The sum of two rates of the same similitude.
            nuga.calculus.QuadraticSimilitudeRate.same(a, b);
            r = a.with(a.RelativeScaleRate + b.RelativeScaleRate, a.BivectorRate + b.BivectorRate);
        end

        function r = minus(a, b), r = a + (-b); end
        function r = uminus(a), r = a * -1; end

        function r = mtimes(a, b)
            %MTIMES The rate times a number.
            if isa(b, 'nuga.calculus.QuadraticSimilitudeRate'), [a, b] = deal(b, a); end
            r = a.with(a.RelativeScaleRate * b, a.BivectorRate * b);
        end

        function r = mrdivide(a, b), r = a * (1 / b); end

        function s = innerProduct(a, b)
            %INNERPRODUCT sigma_1 sigma_2 plus the sum of W_1(i, j) W_2(i, j) over i < j.
            nuga.calculus.QuadraticSimilitudeRate.same(a, b);
            s = a.RelativeScaleRate * b.RelativeScaleRate + 0.5 * sum(sum(a.BivectorRate .* b.BivectorRate));
        end

        function s = norm(a)
            %NORM The root of innerProduct(a, a).
            s = hypot(a.RelativeScaleRate, sqrt(0.5) * norm(a.BivectorRate, 'fro'));
        end

        function y = moveBy(obj, t)
            %MOVEBY The similitude exp(t (sigma + W M)) S.
            space = obj.Similitude.BaseSpace;
            turn = space.similitudeFromBivector(space.bivector(obj.BivectorRate * t), exp(obj.RelativeScaleRate * t));
            y = turn.compose(obj.Similitude);
        end

        function c = coordinates(obj)
            %COORDINATES sigma, then the entries W(i, j) with i < j.
            c = [obj.RelativeScaleRate; nuga.calculus.MatrixFunctions.skewCoordinates(obj.BivectorRate)];
        end

        function D = getSimilarityMatrixRate(obj)
            %GETSIMILARITYMATRIXRATE The derivative of getSimilarityMatrix().
            S = obj.Similitude.getSimilarityMatrix();
            space = obj.Similitude.BaseSpace;
            D = obj.RelativeScaleRate * S + obj.BivectorRate * (space.getMetricMatrix() * S);
        end
    end

    methods (Hidden)
        function r = with(obj, sigma, W)
            %WITH A rate of the same similitude, for a skew-symmetric matrix W.
            r = obj;
            r.RelativeScaleRate = sigma;
            r.BivectorRate = W;
        end
    end

    methods (Static, Hidden)
        function same(a, b)
            %SAME Check that two rates belong to the same similitude.
            x = a.Similitude; y = b.Similitude;
            if ~(isequal(x.ReflectionVectorsMatrix, y.ReflectionVectorsMatrix) && x.ScalingFactor == y.ScalingFactor)
                error('nuga:ValueError', 'The rates belong to different similitudes.');
            end
        end
    end
end
