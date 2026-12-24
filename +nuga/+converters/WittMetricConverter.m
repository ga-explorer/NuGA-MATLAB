classdef WittMetricConverter < handle
    %WITTMETRICCONVERTER Exact coordinate converter between the Witt, canonical (metric) and Sylvester forms.
    %   Port of WittMetricConverter (converters/witt_metric.py, C# Converters/WittMetricConverter.cs)
    %   for one non-degenerate quadratic space of signature (p, q).
    %
    %   Layouts (r = min(p, q) null pairs, t = |p - q| tail entries, ts = r + t):
    %     Witt coordinates:     (e0, f0, e1, f1, ..., u0, ..., u_{t-1})
    %     Metric coordinates:   (s0 .. s_{r-1}, u0 .. u_{t-1}, tau0 .. tau_{r-1})
    %     Sylvester coordinates coincide with Witt coordinates (identity bridge).
    %
    %   All conversions use the closed-form Hadamard formulas of the C# class (the same
    %   rounded 1/sqrt(2) constant both ways, the same order of operations). Vectors
    %   convert as v -> S*v; operators, Gram matrices and bivector coefficient matrices as
    %   X -> S*X*S'; similitudes convert their reflection normals and keep the scale.
    %
    %   c = nuga.converters.WittMetricConverter.witt(p, q)    (or (p, q, tolerances))
    %   c = nuga.converters.WittMetricConverter.euclidean(n), .antiEuclidean(n), .minkowski(n)

    properties (Constant)
        INV_SQRT2 = nuga.WittQuadraticSpace.INV_SQRT2     % rounded 1/sqrt(2), shared with the Witt space
    end

    properties (SetAccess = protected)
        BaseWittSpace           % nuga.WittQuadraticSpace.witt(p, q)
        BaseMetricSpace         % its canonical space (toCanonicalSpace)
        BaseQuadraticSpace      % its Sylvester space (toSylvesterSpace)
        Dimensions              % n = p + q
        PositiveDimensions      % p
        NegativeDimensions      % q
    end

    properties (SetAccess = protected, Hidden)
        R                       % null pairs r = min(p, q)
        T                       % tail entries t = |p - q|
        Ts                      % r + t
    end

    % ================================================================== factories
    methods (Static)
        function c = euclidean(dimensions, tolerances)
            %EUCLIDEAN Converter of signature (n, 0).
            if nargin < 2
                tolerances = [];
            end
            c = nuga.converters.WittMetricConverter(dimensions, 0, tolerances);
        end

        function c = antiEuclidean(dimensions, tolerances)
            %ANTIEUCLIDEAN Converter of signature (0, n).
            if nargin < 2
                tolerances = [];
            end
            c = nuga.converters.WittMetricConverter(0, dimensions, tolerances);
        end

        function c = minkowski(dimensions, tolerances)
            %MINKOWSKI Converter of signature (n - 1, 1), n >= 2.
            if nargin < 2
                tolerances = [];
            end
            if dimensions < 2
                error('nuga:ValueError', 'Minkowski space requires at least two dimensions.');
            end
            c = nuga.converters.WittMetricConverter(dimensions - 1, 1, tolerances);
        end

        function c = witt(positiveDimensions, negativeDimensions, tolerances)
            %WITT Converter of signature (p, q).
            if nargin < 3
                tolerances = [];
            end
            c = nuga.converters.WittMetricConverter(positiveDimensions, negativeDimensions, tolerances);
        end
    end

    % =============================================================== construction
    methods
        function obj = WittMetricConverter(positiveDimensions, negativeDimensions, tolerances)
            %WITTMETRICCONVERTER Converter of signature (p, q); tolerances: [] (defaults), a set, or a Zero value.
            if nargin < 3
                tolerances = [];
            end
            p = double(fix(positiveDimensions));
            q = double(fix(negativeDimensions));
            if p < 0 || q < 0 || p + q < 1
                error('nuga:ValueError', 'Invalid signature.');
            end
            if isnumeric(tolerances) && ~isempty(tolerances)
                tolerances = nuga.NumericalLinearAlgebraTolerances.fromDimensions(p + q, double(tolerances));
            elseif ~isempty(tolerances)
                tolerances = tolerances.setDimensions(p + q);
            end
            obj.BaseWittSpace = nuga.WittQuadraticSpace.witt(p, q, tolerances);
            obj.BaseMetricSpace = obj.BaseWittSpace.toCanonicalSpace();
            obj.BaseQuadraticSpace = obj.BaseWittSpace.toSylvesterSpace();
            obj.PositiveDimensions = p;
            obj.NegativeDimensions = q;
            obj.R = min(p, q);
            obj.T = abs(p - q);
            obj.Ts = obj.R + obj.T;
            obj.Dimensions = p + q;
        end
    end

    % ============================================================ row transforms
    methods (Hidden)
        function v = checkVector(obj, v)
            %CHECKVECTOR A vector of length n, as a column.
            v = double(v);
            if ~isvector(v) || numel(v) ~= obj.Dimensions
                if isvector(v)
                    len = numel(v);
                else
                    len = size(v, 1);
                end
                error('nuga:ValueError', 'Vector dimension (%d) must match space dimension (%d).', ...
                    len, obj.Dimensions);
            end
            v = v(:);
        end

        function m = checkRows(obj, m)
            %CHECKROWS A matrix of n rows (column vectors).
            m = double(m);
            if ~ismatrix(m) || size(m, 1) ~= obj.Dimensions
                error('nuga:ValueError', 'Column-vector matrix must have %d rows.', obj.Dimensions);
            end
        end

        function m = checkSquare(obj, m)
            %CHECKSQUARE An n x n matrix.
            m = double(m);
            n = obj.Dimensions;
            if ~isequal(size(m), [n, n])
                error('nuga:ValueError', 'Matrix must be square (%dx%d).', n, n);
            end
        end

        function out = w2mRows(obj, x)
            %W2MROWS S*x for an n x k block (Witt rows to metric rows).
            r = obj.R;
            t = obj.T;
            ts = obj.Ts;
            s = nuga.converters.WittMetricConverter.INV_SQRT2;
            out = zeros(size(x));
            a = x(1:2:2 * r, :);
            b = x(2:2:2 * r, :);
            out(1:r, :) = (a + b) * s;
            out(ts + 1:ts + r, :) = (a - b) * s;
            out(r + 1:r + t, :) = x(2 * r + 1:2 * r + t, :);
        end

        function out = m2wRows(obj, x)
            %M2WROWS S'*x for an n x k block (metric rows to Witt rows).
            r = obj.R;
            t = obj.T;
            ts = obj.Ts;
            s = nuga.converters.WittMetricConverter.INV_SQRT2;
            out = zeros(size(x));
            sp = x(1:r, :);
            tau = x(ts + 1:ts + r, :);
            out(1:2:2 * r, :) = (sp + tau) * s;
            out(2:2:2 * r, :) = (sp - tau) * s;
            out(2 * r + 1:2 * r + t, :) = x(r + 1:r + t, :);
        end
    end

    methods
        % ---------------------------------------------------------------- vectors

        function y = wittToMetricVector(obj, vector)
            %WITTTOMETRICVECTOR S*v.
            y = obj.w2mRows(obj.checkVector(vector));
        end

        function y = metricToWittVector(obj, vector)
            %METRICTOWITTVECTOR S'*v.
            y = obj.m2wRows(obj.checkVector(vector));
        end

        function y = wittToQuadraticVector(obj, vector) %#ok<INUSL>
            %WITTTOQUADRATICVECTOR Copy of v (Sylvester and Witt coordinates coincide).
            y = nuga.converters.WittMetricConverter.copyArray(vector);
        end

        function y = quadraticToWittVector(obj, vector) %#ok<INUSL>
            %QUADRATICTOWITTVECTOR Copy of v.
            y = nuga.converters.WittMetricConverter.copyArray(vector);
        end

        function y = metricToQuadraticVector(obj, vector)
            %METRICTOQUADRATICVECTOR S'*v.
            y = obj.metricToWittVector(vector);
        end

        function y = quadraticToMetricVector(obj, vector)
            %QUADRATICTOMETRICVECTOR S*v.
            y = obj.wittToMetricVector(vector);
        end

        % --------------------------------------------------------- column vectors

        function y = wittToMetricColumnVectors(obj, columnVectors)
            %WITTTOMETRICCOLUMNVECTORS S*X.
            y = obj.w2mRows(obj.checkRows(columnVectors));
        end

        function y = metricToWittColumnVectors(obj, columnVectors)
            %METRICTOWITTCOLUMNVECTORS S'*X.
            y = obj.m2wRows(obj.checkRows(columnVectors));
        end

        function y = wittToQuadraticColumnVectors(obj, columnVectors) %#ok<INUSL>
            %WITTTOQUADRATICCOLUMNVECTORS Copy of X.
            y = double(columnVectors);
        end

        function y = quadraticToWittColumnVectors(obj, columnVectors) %#ok<INUSL>
            %QUADRATICTOWITTCOLUMNVECTORS Copy of X.
            y = double(columnVectors);
        end

        function y = metricToQuadraticColumnVectors(obj, columnVectors)
            %METRICTOQUADRATICCOLUMNVECTORS S'*X.
            y = obj.metricToWittColumnVectors(columnVectors);
        end

        function y = quadraticToMetricColumnVectors(obj, columnVectors)
            %QUADRATICTOMETRICCOLUMNVECTORS S*X.
            y = obj.wittToMetricColumnVectors(columnVectors);
        end

        % ----------------------------------------------------- two-sided matrices

        function y = wittToMetricMatrix(obj, matrix)
            %WITTTOMETRICMATRIX X_m = S*X_w*S' (rows first, then columns, as in C#).
            m = obj.checkSquare(matrix);
            if obj.R == 0
                y = m;
                return;
            end
            temp = obj.w2mRows(m);
            y = obj.w2mRows(temp.').';
        end

        function y = metricToWittMatrix(obj, matrix)
            %METRICTOWITTMATRIX X_w = S'*X_m*S.
            m = obj.checkSquare(matrix);
            if obj.R == 0
                y = m;
                return;
            end
            temp = obj.m2wRows(m);
            y = obj.m2wRows(temp.').';
        end

        function y = wittToQuadraticMatrix(obj, matrix) %#ok<INUSL>
            %WITTTOQUADRATICMATRIX Copy of X.
            y = double(matrix);
        end

        function y = quadraticToWittMatrix(obj, matrix) %#ok<INUSL>
            %QUADRATICTOWITTMATRIX Copy of X.
            y = double(matrix);
        end

        function y = metricToQuadraticMatrix(obj, matrix)
            %METRICTOQUADRATICMATRIX S'*X*S.
            y = obj.metricToWittMatrix(matrix);
        end

        function y = quadraticToMetricMatrix(obj, matrix)
            %QUADRATICTOMETRICMATRIX S*X*S'.
            y = obj.wittToMetricMatrix(matrix);
        end

        % --------------------------------------- bivector coefficient matrices

        function cm = wittToMetricBivectorCoefficients(obj, coefficients)
            %WITTTOMETRICBIVECTORCOEFFICIENTS C_m = S*C_w*S' with the C# 2x2 block formulas (0.5 * four-term sums).
            cw = obj.checkSquare(coefficients);
            r = obj.R;
            t = obj.T;
            ts = obj.Ts;
            s = nuga.converters.WittMetricConverter.INV_SQRT2;
            cm = zeros(obj.Dimensions, obj.Dimensions);
            e = 1:2:2 * r;
            f = 2:2:2 * r;
            tw = 2 * r + 1:2 * r + t;
            tm = r + 1:r + t;
            sp = 1:r;
            tl = ts + 1:ts + r;
            c00 = cw(e, e);
            c01 = cw(e, f);
            c10 = cw(f, e);
            c11 = cw(f, f);
            cm(sp, sp) = 0.5 * (c00 + c01 + c10 + c11);
            cm(sp, tl) = 0.5 * (c00 - c01 + c10 - c11);
            cm(tl, sp) = 0.5 * (c00 + c01 - c10 - c11);
            cm(tl, tl) = 0.5 * (c00 - c01 - c10 + c11);
            c0 = cw(e, tw);
            c1 = cw(f, tw);
            cm(sp, tm) = (c0 + c1) * s;
            cm(tl, tm) = (c0 - c1) * s;
            c0 = cw(tw, e);
            c1 = cw(tw, f);
            cm(tm, sp) = (c0 + c1) * s;
            cm(tm, tl) = (c0 - c1) * s;
            cm(tm, tm) = cw(tw, tw);
        end

        function cw = metricToWittBivectorCoefficients(obj, coefficients)
            %METRICTOWITTBIVECTORCOEFFICIENTS C_w = S'*C_m*S with the C# 2x2 block formulas.
            cm = obj.checkSquare(coefficients);
            r = obj.R;
            t = obj.T;
            ts = obj.Ts;
            s = nuga.converters.WittMetricConverter.INV_SQRT2;
            cw = zeros(obj.Dimensions, obj.Dimensions);
            e = 1:2:2 * r;
            f = 2:2:2 * r;
            tw = 2 * r + 1:2 * r + t;
            tm = r + 1:r + t;
            sp = 1:r;
            tl = ts + 1:ts + r;
            sS = cm(sp, sp);
            sT = cm(sp, tl);
            tS = cm(tl, sp);
            tT = cm(tl, tl);
            cw(e, e) = 0.5 * (sS + sT + tS + tT);
            cw(e, f) = 0.5 * (sS - sT + tS - tT);
            cw(f, e) = 0.5 * (sS + sT - tS - tT);
            cw(f, f) = 0.5 * (sS - sT - tS + tT);
            c0 = cm(sp, tm);
            c1 = cm(tl, tm);
            cw(e, tw) = (c0 + c1) * s;
            cw(f, tw) = (c0 - c1) * s;
            c0 = cm(tm, sp);
            c1 = cm(tm, tl);
            cw(tw, e) = (c0 + c1) * s;
            cw(tw, f) = (c0 - c1) * s;
            cw(tw, tw) = cm(tm, tm);
        end

        % ---------------------------------------------------------------- objects

        function s = wittToMetricSubspace(obj, subspace)
            %WITTTOMETRICSUBSPACE Blade of the base Witt space mapped to the base metric space.
            if ~nuga.converters.WittMetricConverter.isSameObject(subspace.BaseSpace, obj.BaseWittSpace)
                error('nuga:ValueError', 'Subspace does not belong to the base Witt space.');
            end
            s = obj.BaseMetricSpace.subspace(obj.wittToMetricColumnVectors(subspace.BasisMatrix), ...
                subspace.Weight, true);
        end

        function s = metricToWittSubspace(obj, subspace)
            %METRICTOWITTSUBSPACE Blade of the base metric space mapped to the base Witt space.
            if ~nuga.converters.WittMetricConverter.isSameObject(subspace.BaseSpace, obj.BaseMetricSpace)
                error('nuga:ValueError', 'Subspace does not belong to the base metric space.');
            end
            s = obj.BaseWittSpace.subspace(obj.metricToWittColumnVectors(subspace.BasisMatrix), ...
                subspace.Weight, true);
        end

        function b = wittToMetricBivector(obj, bivector)
            %WITTTOMETRICBIVECTOR Bivector of the base Witt space mapped to the base metric space.
            if ~nuga.converters.WittMetricConverter.isSameObject(bivector.BaseSpace, obj.BaseWittSpace)
                error('nuga:ValueError', 'Bivector does not belong to the base Witt space.');
            end
            b = obj.BaseMetricSpace.bivectorFromCoefficientsMatrix( ...
                obj.wittToMetricBivectorCoefficients(bivector.CoefficientsMatrix));
        end

        function b = metricToWittBivector(obj, bivector)
            %METRICTOWITTBIVECTOR Bivector of the base metric space mapped to the base Witt space.
            if ~nuga.converters.WittMetricConverter.isSameObject(bivector.BaseSpace, obj.BaseMetricSpace)
                error('nuga:ValueError', 'Bivector does not belong to the base metric space.');
            end
            b = obj.BaseWittSpace.bivectorFromCoefficientsMatrix( ...
                obj.metricToWittBivectorCoefficients(bivector.CoefficientsMatrix));
        end

        function b = wittToQuadraticBivector(obj, bivector)
            %WITTTOQUADRATICBIVECTOR Same coefficients in the base Sylvester space.
            b = obj.BaseQuadraticSpace.bivectorFromCoefficientsMatrix(bivector.CoefficientsMatrix);
        end

        function b = quadraticToWittBivector(obj, bivector)
            %QUADRATICTOWITTBIVECTOR Same coefficients in the base Witt space.
            b = obj.BaseWittSpace.bivectorFromCoefficientsMatrix(bivector.CoefficientsMatrix);
        end

        function s = wittToMetricSimilitude(obj, similitude)
            %WITTTOMETRICSIMILITUDE Similitude of the base Witt space with its normals mapped by S.
            if ~nuga.converters.WittMetricConverter.isSameObject(similitude.BaseSpace, obj.BaseWittSpace)
                error('nuga:ValueError', 'Similitude does not belong to the base Witt space.');
            end
            s = obj.BaseMetricSpace.similitude( ...
                obj.wittToMetricColumnVectors(similitude.ReflectionVectorsMatrix), similitude.ScalingFactor);
        end

        function s = metricToWittSimilitude(obj, similitude)
            %METRICTOWITTSIMILITUDE Similitude of the base metric space with its normals mapped by S'.
            if ~nuga.converters.WittMetricConverter.isSameObject(similitude.BaseSpace, obj.BaseMetricSpace)
                error('nuga:ValueError', 'Similitude does not belong to the base metric space.');
            end
            s = obj.BaseWittSpace.similitude( ...
                obj.metricToWittColumnVectors(similitude.ReflectionVectorsMatrix), similitude.ScalingFactor);
        end
    end

    methods (Static, Hidden)
        function tf = isSameObject(a, b)
            %ISSAMEOBJECT Python "a is b" for two handle objects.
            tf = isa(a, 'handle') && isa(b, 'handle') && isscalar(a) && isscalar(b) && ...
                strcmp(class(a), class(b)) && a == b;
        end

        function y = copyArray(x)
            %COPYARRAY np.array(x, dtype=float): a copy (a vector as a column).
            y = double(x);
            if isvector(y)
                y = y(:);
            end
        end
    end
end
