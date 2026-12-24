classdef (Hidden) WittMetricQuadraticRand < nuga.validations.CsRandom
    %WITTMETRICQUADRATICRAND The random source of the metric / quadratic validations (Python _Rand).
    %   Port of witt_metric_quadratic_validations._Rand, a nuga.validations.CsRandom with the
    %   GAFL helpers GetFloat64, GetInt32 and GetMathNetRealSkewSymmetricDenseMatrix. Used by
    %   nuga.validations.WittMetricQuadraticValidations and EuclideanMetricQuadraticValidations
    %   (a Hidden helper class: the Python class is private to its module).
    %
    %   rand = nuga.validations.WittMetricQuadraticRand(42 + n);
    %   k = rand.getInt32(1, n + 1);   x = rand.getFloat64(0.1, 3.1);   s = rand.skewMatrix(n);

    methods
        function obj = WittMetricQuadraticRand(seed)
            %WITTMETRICQUADRATICRAND A source seeded with seed ([] = shuffled).
            if nargin < 1
                seed = [];
            end
            obj@nuga.validations.CsRandom(seed);
        end

        function x = getFloat64(obj, lo, hi)
            %GETFLOAT64 lo + (hi - lo) * nextDouble().
            x = lo + (hi - lo) * obj.nextDouble();
        end

        function k = getInt32(obj, lo, hi)
            %GETINT32 nextIn(lo, hi): uniform in [lo, hi), lo when the range is empty.
            k = obj.nextIn(lo, hi);
        end

        function m = skewMatrix(obj, n)
            %SKEWMATRIX GetMathNetRealSkewSymmetricDenseMatrix: uniform [-1, 1) above the diagonal, a - a'.
            a = triu(obj.realMatrix(n, n), 1);
            m = a - a.';
        end
    end
end
