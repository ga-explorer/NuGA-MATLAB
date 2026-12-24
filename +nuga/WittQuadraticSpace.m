classdef WittQuadraticSpace < nuga.QuadraticSpace
    %WITTQUADRATICSPACE A non-degenerate metric of signature (p, q) in the Witt basis.
    %   Port of WittQuadraticSpace (spaces/witt.py, C# Spaces/WittQuadraticSpace.cs):
    %
    %       M = diag([[0, 1], [1, 0]] x r, +-1 x t),   r = min(p, q),  t = |p - q|,
    %
    %   i.e. r hyperbolic null pairs followed by a definite tail of sign +1 (p >= q) or -1.
    %   M = inv(M). The Hadamard map H carries the Witt coordinates to the canonical space
    %   diag(+1 x r, tail, -1 x r) (CanonicalQuadraticSpace.fromSignature(p, q, 0)); every
    %   metric algorithm that needs the spectrum (exp, log, factorization, blades) runs
    %   there and is mapped back.
    %
    %   The coordinate transforms keep the C# arithmetic exactly: (a + b)*(1/sqrt(2)) and
    %   (a - b)*(1/sqrt(2)), with the rounded constant INV_SQRT2.
    %
    %   s = nuga.WittQuadraticSpace.witt(p, q)          default tolerances
    %   s = nuga.WittQuadraticSpace.witt(p, q, tol)     a tolerance set or a Zero value
    %   s = nuga.WittQuadraticSpace.euclidean(n), .minkowski(n), .antiEuclidean(n), .lorentzian(n),
    %       .semiEuclidean(p, q), .fromSignature(p, q)
    %
    %   The Python helpers that mutate an array in place (applyMetricInPlaceToColumns,
    %   rightMultiplyByMetricInPlace, applyMetricInPlace) return the new array here.
    %   Module helper _tol is the Static, Hidden method tol.
    %
    %   Example
    %     w = nuga.WittQuadraticSpace.witt(2, 1);            % one null pair and one positive axis
    %     w.MetricMatrix                                     % [0 1 0; 1 0 0; 0 0 1]
    %     w.innerProduct([1; 0; 0], [0; 1; 0])               % 1
    %
    %   See also nuga.CanonicalQuadraticSpace, nuga.converters.WittMetricConverter.

    properties (Constant)
        INV_SQRT2 = 0.70710678118654752440     % rounded 1/sqrt(2) of the C# transforms
    end

    properties (SetAccess = protected)
        PositiveDimensions      % p
        NegativeDimensions      % q
        NullPairCount           % r = min(p, q)
        TailDimensions          % t = |p - q|
        EuclideanDimensions     % t (C# alias)
        TailSign                % +1 when p >= q, otherwise -1
    end

    properties (SetAccess = protected, Hidden)
        Metric                  % M (Python _metric)
    end

    properties (Access = protected, Hidden, Transient)
        Canonical = []          % cache of CanonicalSpace (Python _canonical)
        Hadamard = []           % cache of getHadamardMatrix (Python _hadamard)
        HadamardInverse = []    % cache of getHadamardMatrixInverse (Python _hadamard_inverse)
    end

    properties (Dependent, SetAccess = protected)
        CanonicalSpace          % the Hadamard canonical space diag(+1 x r, tail, -1 x r), built once
        BaseMetricSpace         % same as CanonicalSpace (the name used by the Sylvester space)
    end

    % Abstract (SetAccess = protected) in nuga.QuadraticSpaceBase
    properties (Dependent, SetAccess = protected)
        MetricMatrixKind        % nuga.QuadraticSpaceMetricMatrixKind.WITT
        MetricMatrix            % M
        MetricMatrixInverse     % M (M is its own inverse)
        MetricMatrixDeterminant % [sign, log|det|, det] = [+-1, 0, +-1]
        IsPositiveDefinite      % q == 0
        IsNegativeDefinite      % p == 0
        IsDefinite              % q == 0 or p == 0
        IsEuclidean             % q == 0
        IsGalilean              % false
        IsMinkowski             % r == 0 and p == 0 and n == 1 (as in NuGApy)
        IsDiagonal              % r == 0
        IsCanonical             % r == 0
        IsPseudoEuclidean       % true
    end

    % ================================================================== factories
    methods (Static)
        function space = euclidean(dimensions, tolerances)
            %EUCLIDEAN Witt space of signature (n, 0).
            if nargin < 2
                tolerances = [];
            end
            space = nuga.WittQuadraticSpace(dimensions, 0, ...
                nuga.WittQuadraticSpace.tol(dimensions, tolerances));
        end

        function space = minkowski(dimensions, tolerances)
            %MINKOWSKI Witt space of signature (n - 1, 1).
            if nargin < 2
                tolerances = [];
            end
            space = nuga.WittQuadraticSpace(dimensions - 1, 1, ...
                nuga.WittQuadraticSpace.tol(dimensions, tolerances));
        end

        function space = witt(positiveDimensions, negativeDimensions, tolerances)
            %WITT Witt space of signature (p, q).
            if nargin < 3
                tolerances = [];
            end
            space = nuga.WittQuadraticSpace(positiveDimensions, negativeDimensions, ...
                nuga.WittQuadraticSpace.tol(positiveDimensions + negativeDimensions, tolerances));
        end

        function space = antiEuclidean(dimensions, tolerances)
            %ANTIEUCLIDEAN Witt space of signature (0, n).
            if nargin < 2, tolerances = []; end
            space = nuga.WittQuadraticSpace.witt(0, dimensions, tolerances);
        end

        function space = lorentzian(dimensions, tolerances)
            %LORENTZIAN Witt space of signature (1, n - 1).
            if nargin < 2, tolerances = []; end
            space = nuga.WittQuadraticSpace.witt(1, dimensions - 1, tolerances);
        end

        function space = semiEuclidean(p, q, tolerances)
            %SEMIEUCLIDEAN Witt space of an indefinite signature (p, q), p, q >= 1.
            if nargin < 3, tolerances = []; end
            if p < 1 || q < 1
                error('nuga:ValueError', ['p and q must be at least 1 (use euclidean/antiEuclidean ' ...
                    'for a definite metric).']);
            end
            space = nuga.WittQuadraticSpace.witt(p, q, tolerances);
        end

        function space = fromSignature(p, q, r, tolerances)
            %FROMSIGNATURE Witt space of signature (p, q); r must be 0 (Witt spaces are non-degenerate).
            if nargin < 3 || isempty(r), r = 0; end
            if nargin < 4, tolerances = []; end
            if r ~= 0
                error('nuga:ValueError', ['A Witt space is non-degenerate (r must be 0); use the canonical ' ...
                    'or Sylvester family for a degenerate metric.']);
            end
            space = nuga.WittQuadraticSpace.witt(p, q, tolerances);
        end
    end

    methods (Static, Hidden)
        function t = tol(dimensions, tolerances)
            %TOL Module helper _tol: [] -> defaults, a number -> Zero tolerance, a set -> its copy for n.
            if nargin < 2 || nuga.WittQuadraticSpace.isNone(tolerances)
                t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(dimensions);
            elseif isnumeric(tolerances)
                t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(dimensions, double(tolerances));
            else
                t = tolerances.setDimensions(dimensions);
            end
        end

        function tf = isNone(x)
            %ISNONE True for the MATLAB stand-in of Python None ([], a 0 x 0 numeric array).
            tf = isnumeric(x) && isequal(size(x), [0 0]);
        end

        function name = subspaceType()
            %SUBSPACETYPE Name of the subspace class of this space (Python returns the class itself).
            name = 'nuga.WittSubspace';
        end
    end

    % =============================================================== construction
    methods
        function obj = WittQuadraticSpace(positiveDimensions, negativeDimensions, tolerances)
            %WITTQUADRATICSPACE Witt space of signature (p, q), p, q >= 0, p + q >= 1.
            if nargin < 3
                tolerances = [];
            end
            if negativeDimensions < 0
                error('nuga:ValueError', 'negativeDimensions');
            end
            if positiveDimensions < 0
                error('nuga:ValueError', 'positiveDimensions');
            end
            if positiveDimensions == 0 && negativeDimensions == 0
                error('nuga:ValueError', 'At least one dimension must be positive.');
            end
            n = double(positiveDimensions) + double(negativeDimensions);
            obj@nuga.QuadraticSpace(n, nuga.WittQuadraticSpace.tol(n, tolerances));
            p = double(fix(positiveDimensions));
            q = double(fix(negativeDimensions));
            obj.PositiveDimensions = p;
            obj.NegativeDimensions = q;
            obj.NullPairCount = min(p, q);
            obj.TailDimensions = abs(p - q);
            obj.EuclideanDimensions = obj.TailDimensions;
            if p >= q
                obj.TailSign = 1.0;
            else
                obj.TailSign = -1.0;
            end
            r = obj.NullPairCount;
            obj.Metric = blkdiag(kron(eye(r), [0.0, 1.0; 1.0, 0.0]), obj.TailSign * eye(obj.TailDimensions));
            obj.Canonical = [];
            obj.Hadamard = [];
            obj.HadamardInverse = [];
        end

        function s = toString(obj)
            %TOSTRING Text form (Python repr): WittQuadraticSpace(p=.., q=..).
            s = sprintf('WittQuadraticSpace(p=%d, q=%d)', obj.PositiveDimensions, obj.NegativeDimensions);
        end

        function disp(obj)
            %DISP One line of text, as NuGApy prints the object.
            fprintf('  %s\n', obj.toString());
        end

        % ------------------------------------------------------------- properties

        function c = get.CanonicalSpace(obj)
            if isempty(obj.Canonical)
                obj.Canonical = obj.toCanonicalSpace();
            end
            c = obj.Canonical;
        end

        function c = get.BaseMetricSpace(obj)
            c = obj.CanonicalSpace;
        end

        function k = get.MetricMatrixKind(obj) %#ok<MANU>
            k = nuga.QuadraticSpaceMetricMatrixKind.WITT;
        end

        function m = get.MetricMatrix(obj)
            m = obj.Metric;
        end

        function m = get.MetricMatrixInverse(obj)
            m = obj.Metric;
        end

        function d = get.MetricMatrixDeterminant(obj)
            if mod(obj.NegativeDimensions, 2) == 0
                d = [1, 0.0, 1.0];
            else
                d = [-1, 0.0, -1.0];
            end
        end

        function tf = get.IsPositiveDefinite(obj)
            tf = obj.NegativeDimensions == 0;
        end

        function tf = get.IsNegativeDefinite(obj)
            tf = obj.PositiveDimensions == 0;
        end

        function tf = get.IsDefinite(obj)
            tf = obj.NegativeDimensions == 0 || obj.PositiveDimensions == 0;
        end

        function tf = get.IsEuclidean(obj)
            tf = obj.NegativeDimensions == 0;
        end

        function tf = get.IsGalilean(obj) %#ok<MANU>
            tf = false;
        end

        function tf = get.IsMinkowski(obj)
            tf = obj.NullPairCount == 0 && obj.PositiveDimensions == 0 && obj.Dimensions == 1;
        end

        function tf = get.IsDiagonal(obj)
            tf = obj.NullPairCount == 0;
        end

        function tf = get.IsCanonical(obj)
            tf = obj.NullPairCount == 0;
        end

        function tf = get.IsPseudoEuclidean(obj) %#ok<MANU>
            tf = true;
        end
    end

    % ============================================================ coordinate maps
    methods (Hidden)
        function s = signatureImpl(obj)
            %SIGNATUREIMPL [p, q, r] (hook of the property Signature).
            s = [obj.PositiveDimensions, obj.NegativeDimensions, 0];
        end

        function y = wittToCanonical(obj, x)
            %WITTTOCANONICAL Row transform H'*x on the leading axis (vector or column block).
            r = obj.NullPairCount;
            t = obj.TailDimensions;
            s = nuga.WittQuadraticSpace.INV_SQRT2;
            y = zeros(size(x));
            a = x(1:2:2 * r, :);
            b = x(2:2:2 * r, :);
            y(1:r, :) = (a + b) * s;
            y(r + t + 1:end, :) = (a - b) * s;
            y(r + 1:r + t, :) = x(2 * r + 1:2 * r + t, :);
        end

        function y = canonicalToWitt(obj, x)
            %CANONICALTOWITT Row transform H*x on the leading axis.
            r = obj.NullPairCount;
            t = obj.TailDimensions;
            s = nuga.WittQuadraticSpace.INV_SQRT2;
            y = zeros(size(x));
            a = x(1:r, :);
            b = x(r + t + 1:end, :);
            y(1:2:2 * r, :) = (a + b) * s;
            y(2:2:2 * r, :) = (a - b) * s;
            y(2 * r + 1:end, :) = x(r + 1:r + t, :);
        end

        function sim = fromCanonicalSimilitude(obj, canonical)
            %FROMCANONICALSIMILITUDE Witt similitude with the canonical normals mapped by H.
            normals = canonical.ReflectionVectorsMatrix;
            if size(normals, 2) == 0
                sim = obj.identitySimilitude(canonical.ScalingFactor);
                return;
            end
            sim = obj.similitude(obj.canonicalToWitt(normals), canonical.ScalingFactor);
        end

        function y = applyMetricRows(obj, x)
            %APPLYMETRICROWS M*x on the leading axis: swap each null pair, negate a negative tail.
            r = obj.NullPairCount;
            y = double(x);
            y(1:2:2 * r, :) = x(2:2:2 * r, :);
            y(2:2:2 * r, :) = x(1:2:2 * r, :);
            if obj.TailSign < 0
                y(2 * r + 1:end, :) = -y(2 * r + 1:end, :);
            end
        end

        function [ua, va] = checkPair(obj, u, v)
            %CHECKPAIR Both vectors as columns of length n.
            if nuga.WittQuadraticSpace.isNone(u) || nuga.WittQuadraticSpace.isNone(v)
                error('nuga:ValueError', 'Vectors must not be None.');
            end
            ua = nuga.kernels.Utils.asVector(u);
            va = nuga.kernels.Utils.asVector(v);
            n = obj.Dimensions;
            if size(ua, 1) ~= n || size(va, 1) ~= n
                error('nuga:ValueError', 'Vector dimension mismatch.');
            end
        end

        function s = createSubspace(obj, basis, weight, assumeOrthonormal)
            %CREATESUBSPACE A nuga.WittSubspace of this space.
            s = feval(obj.subspaceType(), obj, basis, weight, assumeOrthonormal);
        end
    end

    methods
        function m = mapMatrixToCanonical(obj, matrix)
            %MAPMATRIXTOCANONICAL H'*A*H: rows then columns, as C# MapMatrixToCanonical.
            a = nuga.kernels.Utils.asMatrix(matrix);
            rows = obj.wittToCanonical(a);
            m = obj.wittToCanonical(rows.').';
        end

        function m = mapMatrixFromCanonical(obj, matrix)
            %MAPMATRIXFROMCANONICAL H*A*H'.
            a = nuga.kernels.Utils.asMatrix(matrix);
            rows = obj.canonicalToWitt(a);
            m = obj.canonicalToWitt(rows.').';
        end

        function y = mapColumnVectorsToCanonical(obj, columns)
            %MAPCOLUMNVECTORSTOCANONICAL H'*X for an n x k matrix of column vectors.
            c = nuga.kernels.Utils.asMatrix(columns);
            if size(c, 1) ~= obj.Dimensions
                error('nuga:ValueError', 'Row count must match the space dimensions.');
            end
            y = obj.wittToCanonical(c);
        end

        function y = mapColumnVectorsFromCanonical(obj, columns)
            %MAPCOLUMNVECTORSFROMCANONICAL H*X for an n x k matrix of column vectors.
            c = nuga.kernels.Utils.asMatrix(columns);
            if size(c, 1) ~= obj.Dimensions
                error('nuga:ValueError', 'Row count must match the space dimensions.');
            end
            y = obj.canonicalToWitt(c);
        end

        function y = mapVectorToCanonical(obj, v)
            %MAPVECTORTOCANONICAL H'*v.
            y = obj.wittToCanonical(nuga.kernels.Utils.asVector(v, obj.Dimensions));
        end

        function y = mapVectorFromCanonical(obj, v)
            %MAPVECTORFROMCANONICAL H*v.
            y = obj.canonicalToWitt(nuga.kernels.Utils.asVector(v, obj.Dimensions));
        end

        function y = mapVectorToBaseSpace(obj, v)
            %MAPVECTORTOBASESPACE mapVectorToCanonical, under the name used by the Sylvester space.
            y = obj.mapVectorToCanonical(v);
        end

        function y = mapVectorFromBaseSpace(obj, v)
            %MAPVECTORFROMBASESPACE mapVectorFromCanonical, under the Sylvester space's name.
            y = obj.mapVectorFromCanonical(v);
        end

        function y = mapColumnVectorsToBaseSpace(obj, columns)
            %MAPCOLUMNVECTORSTOBASESPACE mapColumnVectorsToCanonical, under the Sylvester space's name.
            y = obj.mapColumnVectorsToCanonical(columns);
        end

        function y = mapColumnVectorsFromBaseSpace(obj, columns)
            %MAPCOLUMNVECTORSFROMBASESPACE mapColumnVectorsFromCanonical, under the Sylvester space's name.
            y = obj.mapColumnVectorsFromCanonical(columns);
        end

        function y = mapToDiagonal(obj, x)
            %MAPTODIAGONAL H'*x for a vector or a matrix of column vectors (Sylvester naming).
            if isvector(x)
                y = obj.mapVectorToCanonical(x);
            else
                y = obj.mapColumnVectorsToCanonical(x);
            end
        end

        function y = mapFromDiagonal(obj, x)
            %MAPFROMDIAGONAL H*x for a vector or a matrix of column vectors (Sylvester naming).
            if isvector(x)
                y = obj.mapVectorFromCanonical(x);
            else
                y = obj.mapColumnVectorsFromCanonical(x);
            end
        end

        % --------------------------------------------------------- metric kernels

        function m = rightMultiplyByMetric(obj, matrix)
            %RIGHTMULTIPLYBYMETRIC A*M: swap column pairs, negate a negative tail's columns.
            m = obj.applyMetricRows(nuga.kernels.Utils.asMatrix(matrix).').';
        end

        function out = transposeMetricMultiply(obj, a, b)
            %TRANSPOSEMETRICMULTIPLY A'*M*B with the C# summation order (pairs first, then the tail).
            %   A vector B gives a column vector.
            a = nuga.kernels.Utils.asMatrix(a);
            n = obj.Dimensions;
            r = obj.NullPairCount;
            bm = nuga.kernels.Utils.asMatrix(b);
            if size(a, 1) ~= n || size(bm, 1) ~= n
                error('nuga:ValueError', 'Row counts must match Dimensions.');
            end
            % The two products of a null pair are added first, so an exact cancellation inside a
            % pair stays exact; the pages are then summed over the pairs and the tail.
            out = zeros(size(a, 2), size(bm, 2));
            for idx = 1:2:2 * r - 1
                out = out + (a(idx, :).' * bm(idx + 1, :) + a(idx + 1, :).' * bm(idx, :));
            end
            for k = 2 * r + 1:n
                out = out + obj.TailSign * (a(k, :).' * bm(k, :));
            end
        end

        function m = transposeMultiplyMetric(obj, a)
            %TRANSPOSEMULTIPLYMETRIC A'*M (k x n): pair columns swapped, tail columns negated when TailSign < 0.
            a = nuga.kernels.Utils.asMatrix(a);
            if size(a, 1) ~= obj.Dimensions
                error('nuga:ValueError', 'A row count must equal Dimensions.');
            end
            m = obj.applyMetricRows(a).';
        end

        function m = applyMetricInPlaceToColumns(obj, m)
            %APPLYMETRICINPLACETOCOLUMNS m <- M*m (returns the new array; Python mutates m).
            if isvector(m)
                m(:) = obj.applyMetricRows(m(:));
            else
                m(:) = obj.applyMetricRows(m);
            end
        end

        function m = rightMultiplyByMetricInPlace(obj, m)
            %RIGHTMULTIPLYBYMETRICINPLACE m <- m*M (returns the new array; Python mutates m).
            m(:) = obj.rightMultiplyByMetric(m);
        end

        function values = applyMetricInPlace(obj, values)
            %APPLYMETRICINPLACE v <- M*v (returns the new array; Python mutates v).
            if isvector(values)
                values(:) = obj.applyMetricRows(values(:));
            else
                values(:) = obj.applyMetricRows(values);
            end
        end

        function l = enforceWittMetricSkewSymmetry(obj, generator)
            %ENFORCEWITTMETRICSKEWSYMMETRY Project L onto the metric-skew generators.
            %   K = L*M, K <- (K - K')/2, L = K*M. The C# extension
            %   EnforceWittMetricSkewSymmetryInPlace lives outside the QuadraticSpaces
            %   folder; this is its defining projection.
            k = obj.rightMultiplyByMetric(generator);
            k = 0.5 * (k - k.');
            l = obj.rightMultiplyByMetric(k);
        end

        % ----------------------------------------------------------------- metric

        function t = getMetricCoordinateTransform(obj)
            %GETMETRICCOORDINATETRANSFORM Identity for a positive-definite space, otherwise [] (None).
            if obj.IsPositiveDefinite
                t = eye(obj.Dimensions);
            else
                t = [];
            end
        end

        function tf = isIsometryInExpImage(obj, isometry)
            %ISISOMETRYINEXPIMAGE True when the isometry is the exponential of a generator.
            %   Definite spaces use the determinant test; otherwise the canonical space decides.
            if obj.NullPairCount == 0
                tf = obj.isIsometryInExpImageCore(isometry, true);
                return;
            end
            tf = obj.CanonicalSpace.isIsometryInExpImage(obj.mapMatrixToCanonical(isometry));
        end

        function m = expOfIsometryGeneratorCore(obj, generator)
            %EXPOFISOMETRYGENERATORCORE exp(L), computed in the canonical space.
            if nuga.WittQuadraticSpace.isNone(generator)
                error('nuga:ValueError', 'generator');
            end
            m = obj.mapMatrixFromCanonical(obj.CanonicalSpace.expOfGeneratorCore( ...
                obj.mapMatrixToCanonical(generator)));
        end

        function tf = isValid(obj) %#ok<MANU>
            %ISVALID Always true.
            tf = true;
        end

        function tf = isSameMetric(obj, metric)
            %ISSAMEMETRIC True for this space or a Witt space of the same signature.
            if isa(metric, 'handle') && isscalar(metric) && metric == obj
                tf = true;
                return;
            end
            tf = isa(metric, 'nuga.WittQuadraticSpace') && ...
                metric.Dimensions == obj.Dimensions && ...
                metric.PositiveDimensions == obj.PositiveDimensions && ...
                metric.NegativeDimensions == obj.NegativeDimensions;
        end

        function x = metricMatrixItem(obj, i, j)
            %METRICMATRIXITEM Entry (i, j) of M (1-based).
            n = obj.Dimensions;
            if ~(1 <= i && i <= n && 1 <= j && j <= n)
                error('nuga:IndexError', 'Index out of range.');
            end
            if i <= 2 * obj.NullPairCount
                % partner of i in its null pair (Python (i ^ 1) == j on 0-based indices)
                if bitxor(i - 1, 1) == j - 1
                    x = 1.0;
                else
                    x = 0.0;
                end
                return;
            end
            if i == j
                x = obj.TailSign;
            else
                x = 0.0;
            end
        end

        function x = metricMatrixDiagonalItem(obj, i)
            %METRICMATRIXDIAGONALITEM Entry (i, i) of M (1-based): 0 in a null pair, TailSign in the tail.
            if ~(1 <= i && i <= obj.Dimensions)
                error('nuga:IndexError', 'Index out of range.');
            end
            if i <= 2 * obj.NullPairCount
                x = 0.0;
            else
                x = obj.TailSign;
            end
        end

        function d = getMetricMatrixDiagonal(obj)
            %GETMETRICMATRIXDIAGONAL Diagonal of M (column): zeros on the null pairs, TailSign on the tail.
            d = zeros(obj.Dimensions, 1);
            d(2 * obj.NullPairCount + 1:end) = obj.TailSign;
        end

        function w = getMetricWeightedVector(obj, vector)
            %GETMETRICWEIGHTEDVECTOR M*v.
            if nuga.WittQuadraticSpace.isNone(vector)
                error('nuga:ValueError', 'vector');
            end
            w = obj.applyMetricRows(nuga.kernels.Utils.asVector(vector));
        end

        function w = getMetricWeightedColumnVectors(obj, columnVectorMatrix)
            %GETMETRICWEIGHTEDCOLUMNVECTORS M*X.
            if nuga.WittQuadraticSpace.isNone(columnVectorMatrix)
                error('nuga:ValueError', 'columnVectorMatrix');
            end
            w = obj.applyMetricRows(nuga.kernels.Utils.asMatrix(columnVectorMatrix));
        end

        function s = innerProduct(obj, u, v)
            %INNERPRODUCT u'*M*v in the fixed lane order.
            [ua, va] = obj.checkPair(u, v);
            s = nuga.kernels.Utils.dot(ua, nuga.kernels.Utils.applyWittMetric(va, obj.NullPairCount, obj.TailSign));
        end

        function s = normSquared(obj, v)
            %NORMSQUARED v'*M*v.
            s = obj.innerProduct(v, v);
        end

        function s = distanceSquared(obj, u, v)
            %DISTANCESQUARED (u - v)'*M*(u - v).
            [ua, va] = obj.checkPair(u, v);
            w = ua - va;
            s = nuga.kernels.Utils.dot(w, nuga.kernels.Utils.applyWittMetric(w, obj.NullPairCount, obj.TailSign));
        end

        function w = inversePseudoscalarWeight(obj)
            %INVERSEPSEUDOSCALARWEIGHT Weight of the inverse unit pseudoscalar (+-1).
            if bitand(obj.NegativeDimensions, 1) == 0
                detInverse = 1.0;
            else
                detInverse = -1.0;
            end
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(obj.Dimensions)
                w = -detInverse;
            else
                w = detInverse;
            end
        end

        % --------------------------------------------------------------- elements

        function s = scalar(obj, weight)
            %SCALAR Grade-0 blade of a weight (default 1).
            if nargin < 2
                weight = 1.0;
            end
            s = feval(obj.subspaceType(), obj, zeros(obj.Dimensions, 0), weight, true);
        end

        function s = pseudoscalar(obj, weight)
            %PSEUDOSCALAR Grade-n blade of a weight (default 1).
            if nargin < 2
                weight = 1.0;
            end
            s = feval(obj.subspaceType(), obj, eye(obj.Dimensions), weight, true);
        end

        function b = bivectorFromCoefficientsMatrix(obj, coefficientMatrix)
            %BIVECTORFROMCOEFFICIENTSMATRIX A nuga.WittBivector of a skew coefficient matrix.
            b = nuga.WittBivector(obj, coefficientMatrix);
        end

        function s = similitude(obj, normalVectors, scalingFactor)
            %SIMILITUDE A nuga.WittSimilitude from reflection normals (columns) and a scale (default 1).
            if nargin < 3
                scalingFactor = 1.0;
            end
            s = nuga.WittSimilitude(obj, normalVectors, scalingFactor);
        end

        % ------------------------------------------------------------- generators

        function l = bivectorIsometryGeneratorFromCoefficientsMatrix(obj, bivector)
            %BIVECTORISOMETRYGENERATORFROMCOEFFICIENTSMATRIX L = C*M.
            l = obj.rightMultiplyByMetric(bivector);
        end

        function c = bivectorCoefficientsFromIsometryGeneratorMatrix(obj, bivector)
            %BIVECTORCOEFFICIENTSFROMISOMETRYGENERATORMATRIX C = skew part of L*M.
            %   C# writes c_ij = (k_ij - k_ji)/2 for i < j and c_ji = -c_ij (exact negation).
            if nuga.WittQuadraticSpace.isNone(bivector)
                error('nuga:ValueError', 'bivector');
            end
            n = obj.Dimensions;
            b = nuga.kernels.Utils.asMatrix(bivector);
            if ~isequal(size(b), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the space dimensions.');
            end
            k = obj.rightMultiplyByMetric(b);
            c = 0.5 * (k - k.');
            c(1:n + 1:end) = 0.0;
            lower = tril(true(n), -1);
            negatedTranspose = -c.';
            c(lower) = negatedTranspose(lower);
        end

        function l = bivectorIsometryGeneratorMatrixFromRotorMatrix(obj, rotor)
            %BIVECTORISOMETRYGENERATORMATRIXFROMROTORMATRIX Logarithm of a rotor, through the canonical space.
            if nuga.WittQuadraticSpace.isNone(rotor)
                error('nuga:ValueError', 'rotor');
            end
            n = obj.Dimensions;
            r = nuga.kernels.Utils.asMatrix(rotor);
            if ~isequal(size(r), [n, n])
                error('nuga:ValueError', 'Rotor matrix must match the space dimensions.');
            end
            canonicalLog = obj.CanonicalSpace.bivectorIsometryGeneratorMatrixFromRotorMatrix( ...
                obj.mapMatrixToCanonical(r));
            l = obj.enforceWittMetricSkewSymmetry(obj.mapMatrixFromCanonical(canonicalLog));
        end

        % ------------------------------------------------------------ similitudes

        function sim = similitudeFromBivectorIsometryGeneratorMatrix(obj, bivector)
            %SIMILITUDEFROMBIVECTORISOMETRYGENERATORMATRIX exp(L) as a similitude (scale 1).
            if nuga.WittQuadraticSpace.isNone(bivector)
                error('nuga:ValueError', 'bivector');
            end
            l = nuga.kernels.Utils.asMatrix(bivector);
            n = obj.Dimensions;
            if ~isequal(size(l), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the space dimensions.');
            end
            if ~obj.isMetricSkewSymmetric(l)
                error('nuga:ValueError', ...
                    'Matrix is not a bivector isometry generator (metric skew-symmetric) of this space.');
            end
            canonRotor = obj.CanonicalSpace.expOfGeneratorCore(obj.mapMatrixToCanonical(l));
            sim = obj.fromCanonicalSimilitude(obj.CanonicalSpace.similitudeFromIsometryCore(canonRotor, 1.0));
        end

        function sim = similitudeFromIsometryMatrix(obj, matrix, scalingFactor)
            %SIMILITUDEFROMISOMETRYMATRIX Similitude s*A of a metric isometry A, factorized in the canonical space.
            if nuga.WittQuadraticSpace.isNone(matrix)
                error('nuga:ValueError', 'matrix');
            end
            a = nuga.kernels.Utils.asMatrix(matrix);
            n = obj.Dimensions;
            if ~isequal(size(a), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the space dimensions.');
            end
            if ~isfinite(scalingFactor)
                error('nuga:ValueError', 'Scaling factor must be finite.');
            end
            if ~obj.isMetricIsometry(a)
                error('nuga:ValueError', 'Matrix is not a metric isometry of this space.');
            end
            sim = obj.fromCanonicalSimilitude(obj.CanonicalSpace.similitudeFromIsometryCore( ...
                obj.mapMatrixToCanonical(a), scalingFactor));
        end

        function sim = similitudeFromBivectorCoefficientsMatrix(obj, bivector)
            %SIMILITUDEFROMBIVECTORCOEFFICIENTSMATRIX exp(C*M) as a similitude (scale 1).
            if nuga.WittQuadraticSpace.isNone(bivector)
                error('nuga:ValueError', 'bivector');
            end
            c = nuga.kernels.Utils.asMatrix(bivector);
            n = obj.Dimensions;
            if ~isequal(size(c), [n, n])
                error('nuga:ValueError', 'Bivector matrix must match the space dimensions.');
            end
            if ~nuga.kernels.Utils.isNearSkewSymmetric(c, obj.Tolerances.Zero)
                error('nuga:ValueError', 'Not skew-symmetric.');
            end
            c = nuga.kernels.Linalg.enforceSkewSymmetry(c);
            generator = obj.rightMultiplyByMetric(c);
            canonRotor = obj.CanonicalSpace.expOfGeneratorCore(obj.mapMatrixToCanonical(generator));
            sim = obj.fromCanonicalSimilitude(obj.CanonicalSpace.similitudeFromIsometryCore(canonRotor, 1.0));
        end

        function result = getInvariantEigenspaces(obj, linearMap)
            %GETINVARIANTEIGENSPACES The generalized eigenspaces of a linear map (struct array Eigenvalue, Subspace).
            result = obj.getGeneralizedEigenspaces(linearMap);
        end

        % ----------------------------------------------------------------- random

        function m = randomOrthonormalMatrix(obj, rng, minValue, maxValue)
            %RANDOMORTHONORMALMATRIX Random metric isometry (canonical one mapped by H).
            if nargin < 2
                rng = [];
            end
            if nargin < 3 || isempty(minValue)
                minValue = -1.0;
            end
            if nargin < 4 || isempty(maxValue)
                maxValue = 1.0;
            end
            m = obj.mapMatrixFromCanonical(obj.CanonicalSpace.randomOrthonormalMatrix(rng, minValue, maxValue));
        end

        function l = randomBivectorIsometryGeneratorMatrix(obj, rng, minValue, maxValue)
            %RANDOMBIVECTORISOMETRYGENERATORMATRIX C*M for a random skew C (entries in [minValue, maxValue]).
            if nargin < 2 || isempty(rng)
                rng = RandStream.getGlobalStream();
            end
            if nargin < 3 || isempty(minValue)
                minValue = -1.0;
            end
            if nargin < 4 || isempty(maxValue)
                maxValue = 1.0;
            end
            c = nuga.kernels.Linalg.randomSkewMatrix(rng, obj.Dimensions, minValue, maxValue);
            l = obj.rightMultiplyByMetric(c);
        end

        function l = randomBivectorMatrix(obj, rng, minValue, maxValue)
            %RANDOMBIVECTORMATRIX Same as randomBivectorIsometryGeneratorMatrix.
            if nargin < 2
                rng = [];
            end
            if nargin < 3
                minValue = -1.0;
            end
            if nargin < 4
                maxValue = 1.0;
            end
            l = obj.randomBivectorIsometryGeneratorMatrix(rng, minValue, maxValue);
        end

        % ------------------------------------------------------------ conversions

        function c = toCanonicalSpace(obj)
            %TOCANONICALSPACE CanonicalQuadraticSpace.fromSignature(p, q, 0): diag(+1 x p, -1 x q).
            c = nuga.CanonicalQuadraticSpace.fromSignature(obj.PositiveDimensions, ...
                obj.NegativeDimensions, 0, obj.Tolerances);
        end

        function h = getHadamardMatrix(obj)
            %GETHADAMARDMATRIX H with M_witt = H * M_canonical * H' (built once).
            if isempty(obj.Hadamard)
                n = obj.Dimensions;
                r = obj.NullPairCount;
                t = obj.TailDimensions;
                s = nuga.WittQuadraticSpace.INV_SQRT2;
                h = zeros(n, n);
                for c = 1:r
                    h(2 * c - 1, c) = s;
                    h(2 * c, c) = s;
                end
                for c = 1:t
                    h(2 * r + c, r + c) = 1.0;
                end
                for c = 1:r
                    h(2 * c - 1, r + t + c) = s;
                    h(2 * c, r + t + c) = -s;
                end
                obj.Hadamard = h;
            end
            h = obj.Hadamard;
        end

        function hi = getHadamardMatrixInverse(obj)
            %GETHADAMARDMATRIXINVERSE H' (H is orthogonal; built once).
            if isempty(obj.HadamardInverse)
                obj.HadamardInverse = obj.getHadamardMatrix().';
            end
            hi = obj.HadamardInverse;
        end

        function s = toSylvesterSpace(obj, orthogonalMatrix)
            %TOSYLVESTERSPACE Sylvester space over the canonical space with frame H, or H applied to U's columns.
            %   toSylvesterSpace() uses Q = H; toSylvesterSpace(U) uses the Hadamard transform
            %   of U's column pairs.
            metricSpace = obj.toCanonicalSpace();
            if nargin < 2 || nuga.WittQuadraticSpace.isNone(orthogonalMatrix)
                s = nuga.SylvesterQuadraticSpace.sylvester(metricSpace, obj.getHadamardMatrix());
                return;
            end
            u = nuga.kernels.Utils.asMatrix(orthogonalMatrix);
            n = obj.Dimensions;
            r = obj.NullPairCount;
            t = obj.TailDimensions;
            if ~isequal(size(u), [n, n])
                error('nuga:ValueError', 'Orthogonal matrix must match the space dimensions.');
            end
            sq = nuga.WittQuadraticSpace.INV_SQRT2;
            q = zeros(n, n);
            a = u(:, 1:2:2 * r);
            b = u(:, 2:2:2 * r);
            q(:, 1:r) = (a + b) * sq;
            q(:, r + t + 1:end) = (a - b) * sq;
            q(:, r + 1:r + t) = u(:, 2 * r + 1:2 * r + t);
            s = nuga.SylvesterQuadraticSpace.sylvester(metricSpace, q);
        end

        % ------------------------------------- Grassmann-style aliases (shared evaluators)

        function tf = isIsometry(obj, matrix)
            %ISISOMETRY Alias of isMetricIsometry.
            tf = obj.isMetricIsometry(matrix);
        end

        function tf = isAntiIsometry(obj, matrix)
            %ISANTIISOMETRY Alias of isAntiIsometryMap.
            tf = obj.isAntiIsometryMap(matrix);
        end

        function [tf, sigma] = isSimilarity(obj, matrix)
            %ISSIMILARITY Alias of isSimilarityMap: [is a similarity, sigma].
            [tf, sigma] = obj.isSimilarityMap(matrix);
        end

        function tf = isSkewSymmetric(obj, matrix)
            %ISSKEWSYMMETRIC Alias of isMetricSkewSymmetric.
            tf = obj.isMetricSkewSymmetric(matrix);
        end

        function tf = isOrthonormal(obj, basis)
            %ISORTHONORMAL Alias of isMetricOrthonormal.
            tf = obj.isMetricOrthonormal(basis);
        end
    end
end
