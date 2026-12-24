classdef CanonicalQuadraticSpace < nuga.QuadraticSpace
    %CANONICALQUADRATICSPACE A quadratic space with diagonal metric M = diag(eta), eta_i in {-1, 0, +1}.
    %   Port of CanonicalQuadraticSpace (spaces/canonical.py, C# CanonicalQuadraticSpace):
    %   Euclidean, anti-Euclidean, Minkowski, Lorentzian, Galilean, any signature and the
    %   "Witt-ordered" diagonal layouts.
    %
    %   s = nuga.CanonicalQuadraticSpace.canonical(eta)              default tolerances
    %   s = nuga.CanonicalQuadraticSpace.canonical(eta, tolerances)  a tolerance set or a Zero value
    %   s = nuga.CanonicalQuadraticSpace.minkowski(n), .lorentzian(n), .galilean(n), .euclidean(n),
    %       .antiEuclidean(n), .semiEuclidean(p, q), .fromSignature(p, q, r), .witt(p, q, r),
    %       .wittMinkowski(n), .wittLorentzian(n)
    %
    %   C# helpers outside the QuadraticSpaces folder are replaced as in NuGApy: ExpViaPade ->
    %   expm, LogOfMetricOrthogonal -> the real principal logm followed by the metric-skew
    %   projection, the MathNet random extensions -> C*diag(eta) with uniform skew C and exp of
    %   such a generator.
    %
    %   The module-level helpers of spaces/canonical.py are Static, Hidden methods:
    %   tolerancesInternal (Python _tolerances), submatrixDeterminant, logOfMetricOrthogonal,
    %   factorizeIsometryIntoReflections, factorizeIsometryToNormals ([] for the identity),
    %   projectGeneratorInPlace (returns the projected array), randomMetricOrthogonalMatrix,
    %   expOfProjectedGenerator.
    %
    %   MetricMatrixDeterminant is the row [sign, logAbs, value] (Python tuple).
    %
    %   Example
    %     s = nuga.CanonicalQuadraticSpace.canonical([1 1 -1]);
    %     s.innerProduct([1; 0; 1], [1; 0; 1])               % 0: a null vector
    %     boost = s.randomBivector(RandStream('mt19937ar', 'Seed', 1)).expAsMatrix();
    %     s.isMetricIsometry(boost)                          % true
    %
    %   See also nuga.SylvesterQuadraticSpace, nuga.WittQuadraticSpace.

    properties (Constant, Hidden)
        MACHINE_EPSILON = 2.220446049250313e-16
    end

    properties (SetAccess = protected)
        Eta                         % metric diagonal eta (column vector)
    end

    properties (Dependent)
        MetricMatrixDiagonal        % same as Eta
    end

    % Python abstract properties of QuadraticSpaceBase (Abstract in nuga.QuadraticSpaceBase).
    properties (Dependent, SetAccess = protected)
        MetricMatrixKind            % QuadraticSpaceMetricMatrixKind.DIAGONAL
        MetricMatrix                % diag(eta)
        MetricMatrixInverse         % diag(eta) (its own (pseudo-)inverse)
        MetricMatrixDeterminant     % [sign, logAbs, value] of diag(eta)
        IsPositiveDefinite
        IsNegativeDefinite
        IsDefinite
        IsEuclidean
        IsGalilean
        IsMinkowski
        IsDiagonal
        IsPseudoEuclidean
        IsCanonical
    end

    % Python private fields
    properties (Hidden, SetAccess = protected)
        Metric                              % _metric = diag(eta)
        IsEuclideanInternal = false         % _is_euclidean
        IsPositiveDefiniteInternal = false  % _is_positive_definite
        IsNegativeDefiniteInternal = false  % _is_negative_definite
        IsDefiniteInternal = false          % _is_definite
        IsPseudoEuclideanInternal = false   % _is_pseudo_euclidean
        IsGalileanInternal = false          % _is_galilean
        IsMinkowskiInternal = false         % _is_minkowski
    end

    properties (Hidden, Transient, SetAccess = protected)
        Det = []                            % _det cache ([sign, logAbs, value])
    end

    % ============================================================== factories
    methods (Static)
        function space = canonical(metricMatrixDiagonal, tolerances)
            %CANONICAL Canonical space of a metric diagonal; tolerances: [] (defaults), a set, or a Zero value.
            if nargin < 2
                tolerances = [];
            end
            eta = nuga.CanonicalQuadraticSpace.ravel(metricMatrixDiagonal);
            space = nuga.CanonicalQuadraticSpace(eta, ...
                nuga.CanonicalQuadraticSpace.tolerancesInternal(numel(eta), tolerances));
        end

        function space = euclidean(dimensions, tolerances)
            %EUCLIDEAN eta = (+1, ..., +1).
            if nargin < 2
                tolerances = [];
            end
            space = nuga.CanonicalQuadraticSpace.canonical(ones(dimensions, 1), ...
                nuga.CanonicalQuadraticSpace.tolerancesInternal(dimensions, tolerances));
        end

        function space = antiEuclidean(dimensions, tolerances)
            %ANTIEUCLIDEAN eta = (-1, ..., -1).
            if nargin < 2
                tolerances = [];
            end
            space = nuga.CanonicalQuadraticSpace.canonical(-ones(dimensions, 1), ...
                nuga.CanonicalQuadraticSpace.tolerancesInternal(dimensions, tolerances));
        end

        function space = semiEuclidean(p, q, tolerances)
            %SEMIEUCLIDEAN p entries +1 then q entries -1 (p, q >= 1).
            if nargin < 3
                tolerances = [];
            end
            if p < 1 || q < 1
                error('nuga:ValueError', 'p and q must be at least 1.');
            end
            space = nuga.CanonicalQuadraticSpace.canonical([ones(p, 1); -ones(q, 1)], ...
                nuga.CanonicalQuadraticSpace.tolerancesInternal(p + q, tolerances));
        end

        function space = minkowski(dimensions, tolerances)
            %MINKOWSKI eta = (+1, ..., +1, -1).
            if nargin < 2
                tolerances = [];
            end
            eta = [ones(dimensions - 1, 1); -ones(min(dimensions, 1), 1)];
            space = nuga.CanonicalQuadraticSpace.canonical(eta, ...
                nuga.CanonicalQuadraticSpace.tolerancesInternal(dimensions, tolerances));
        end

        function space = lorentzian(dimensions, tolerances)
            %LORENTZIAN eta = (+1, -1, ..., -1).
            if nargin < 2
                tolerances = [];
            end
            eta = [ones(min(dimensions, 1), 1); -ones(dimensions - 1, 1)];
            space = nuga.CanonicalQuadraticSpace.canonical(eta, ...
                nuga.CanonicalQuadraticSpace.tolerancesInternal(dimensions, tolerances));
        end

        function space = galilean(dimensions, tolerances)
            %GALILEAN eta = (+1, ..., +1, 0).
            if nargin < 2
                tolerances = [];
            end
            eta = [ones(dimensions - 1, 1); zeros(min(dimensions, 1), 1)];
            space = nuga.CanonicalQuadraticSpace.canonical(eta, ...
                nuga.CanonicalQuadraticSpace.tolerancesInternal(dimensions, tolerances));
        end

        function space = fromSignature(p, q, r, tolerances)
            %FROMSIGNATURE p entries +1, q entries -1, r entries 0 (r default 0).
            if nargin < 3 || isempty(r)
                r = 0;
            end
            if nargin < 4
                tolerances = [];
            end
            if p < 0 || q < 0 || r < 0
                error('nuga:ValueError', 'Signature counts must be non-negative.');
            end
            space = nuga.CanonicalQuadraticSpace.canonical([ones(p, 1); -ones(q, 1); zeros(r, 1)], ...
                nuga.CanonicalQuadraticSpace.tolerancesInternal(p + q + r, tolerances));
        end

        function space = witt(p, q, r, tolerances)
            %WITT Diagonal layout matching the Witt ordering: (+1, -1) pairs, then the +-1 tail, then radicals.
            if nargin < 3 || isempty(r)
                r = 0;
            end
            if nargin < 4
                tolerances = [];
            end
            if p < 0 || q < 0 || r < 0
                error('nuga:ValueError', 'Signature counts must be non-negative.');
            end
            m = min(p, q);
            eta = [repmat([1.0; -1.0], m, 1); ones(p - m, 1); -ones(q - m, 1); zeros(r, 1)];
            space = nuga.CanonicalQuadraticSpace.canonical(eta, ...
                nuga.CanonicalQuadraticSpace.tolerancesInternal(p + q + r, tolerances));
        end

        function space = wittMinkowski(dimensions, tolerances)
            %WITTMINKOWSKI witt(n - 1, 1, 0).
            if nargin < 2
                tolerances = [];
            end
            space = nuga.CanonicalQuadraticSpace.witt(dimensions - 1, 1, 0, tolerances);
        end

        function space = wittLorentzian(dimensions, tolerances)
            %WITTLORENTZIAN witt(1, n - 1, 0).
            if nargin < 2
                tolerances = [];
            end
            space = nuga.CanonicalQuadraticSpace.witt(1, dimensions - 1, 0, tolerances);
        end
    end

    % =========================================================== construction
    methods
        function obj = CanonicalQuadraticSpace(metricMatrixDiagonal, tolerances)
            %CANONICALQUADRATICSPACE Space of a metric diagonal and a tolerance set.
            %   The entries must be -1, 0 or +1: every algorithm of this class relies on it. Use
            %   nuga.SylvesterQuadraticSpace.diagonal for a general diagonal metric.
            eta = nuga.CanonicalQuadraticSpace.ravel(metricMatrixDiagonal);
            if ~all(eta == 1.0 | eta == -1.0 | eta == 0.0)
                error('nuga:ValueError', ['A canonical metric diagonal must contain only -1, 0 and +1; ' ...
                    'use SylvesterQuadraticSpace.diagonal for a general diagonal metric.']);
            end
            obj@nuga.QuadraticSpace(numel(eta), tolerances);
            obj.Eta = eta;
            obj.Metric = diag(eta);
            n = numel(eta);
            allPositive = all(eta == 1.0);
            allNegative = all(eta == -1.0);
            nonDegenerate = all(eta ~= 0.0);
            prefixOnes = n > 0 && all(eta(1:n - 1) == 1.0);
            obj.IsEuclideanInternal = allPositive;
            obj.IsPositiveDefiniteInternal = allPositive;
            obj.IsNegativeDefiniteInternal = allNegative;
            obj.IsDefiniteInternal = allPositive || allNegative;
            obj.IsPseudoEuclideanInternal = nonDegenerate;
            obj.IsGalileanInternal = n > 0 && eta(n) == 0.0 && prefixOnes;
            obj.IsMinkowskiInternal = n > 0 && eta(n) == -1.0 && prefixOnes;
            obj.Det = [];
        end

        function s = toString(obj)
            %TOSTRING Text form (Python repr), e.g. 'CanonicalQuadraticSpace([1.0, -1.0, 0.0])'.
            parts = arrayfun(@nuga.PlaneExponential.pyFloatRepr, obj.Eta, 'UniformOutput', false);
            s = ['CanonicalQuadraticSpace([', strjoin(parts(:).', ', '), '])'];
        end

        function disp(obj)
            %DISP One line of text, as NuGApy prints the object.
            fprintf('  %s\n', obj.toString());
        end

        % ------------------------------------------------------------ properties

        function d = get.MetricMatrixDiagonal(obj)
            d = obj.Eta;
        end

        function k = get.MetricMatrixKind(obj) %#ok<MANU>
            k = nuga.QuadraticSpaceMetricMatrixKind.DIAGONAL;
        end

        function m = get.MetricMatrix(obj)
            m = obj.Metric;
        end

        function m = get.MetricMatrixInverse(obj)
            m = obj.Metric;
        end

        function d = get.MetricMatrixDeterminant(obj)
            % [sign, logAbs, value] of diag(eta); entries up to the Zero tolerance count as zero.
            if isempty(obj.Det)
                e = obj.Eta(:);
                e(abs(e) <= obj.Tolerances.Zero) = 0.0;
                det = nuga.kernels.DeterminantData.fromProduct(e);
                obj.Det = det.toRow();
            end
            d = obj.Det;
        end

        function tf = get.IsPositiveDefinite(obj)
            tf = obj.IsPositiveDefiniteInternal;
        end

        function tf = get.IsNegativeDefinite(obj)
            tf = obj.IsNegativeDefiniteInternal;
        end

        function tf = get.IsDefinite(obj)
            tf = obj.IsDefiniteInternal;
        end

        function tf = get.IsEuclidean(obj)
            tf = obj.IsEuclideanInternal;
        end

        function tf = get.IsGalilean(obj)
            tf = obj.IsGalileanInternal;
        end

        function tf = get.IsMinkowski(obj)
            tf = obj.IsMinkowskiInternal;
        end

        function tf = get.IsDiagonal(obj) %#ok<MANU>
            tf = true;
        end

        function tf = get.IsPseudoEuclidean(obj)
            tf = obj.IsPseudoEuclideanInternal;
        end

        function tf = get.IsCanonical(obj) %#ok<MANU>
            tf = true;
        end

        % ----------------------------------------------------------- metric data

        function tf = isValid(obj)
            %ISVALID True when every eta_i is -1, 0 or +1.
            tf = all((obj.Eta == 0.0) | (obj.Eta == 1.0) | (obj.Eta == -1.0));
        end

        function tf = isSameMetric(obj, metric)
            %ISSAMEMETRIC True for a quadratic space with the same metric matrix.
            %   Canonical spaces compare eta exactly; for any other representation the metric
            %   matrices must agree to the Equivalence tolerance.
            if nuga.CanonicalQuadraticSpace.isSameHandle(metric, obj)
                tf = true;
            elseif ~isa(metric, 'nuga.QuadraticSpaceBase') || metric.Dimensions ~= obj.Dimensions
                tf = false;
            elseif isa(metric, 'nuga.CanonicalQuadraticSpace')
                tf = isequal(obj.Eta, metric.Eta);
            else
                other = metric.MetricMatrix;
                scale = max([1.0, obj.MetricEntryScale, nuga.kernels.Utils.maxAbs(other)]);
                tf = nuga.kernels.Utils.maxAbs(obj.Metric - other) <= obj.Tolerances.Equivalence * scale;
            end
        end

        function d = getMetricMatrixDiagonal(obj)
            %GETMETRICMATRIXDIAGONAL Copy of eta (column).
            d = obj.Eta;
        end

        function x = metricMatrixItem(obj, i, j)
            %METRICMATRIXITEM Entry (i, j) of M (1-based).
            n = obj.Dimensions;
            if ~(1 <= i && i <= n && 1 <= j && j <= n)
                error('nuga:IndexError', '(%d, %d)', i, j);
            end
            if i == j
                x = obj.Eta(i);
            else
                x = 0.0;
            end
        end

        function x = metricMatrixDiagonalItem(obj, i)
            %METRICMATRIXDIAGONALITEM eta_i (1-based).
            n = obj.Dimensions;
            if ~(1 <= i && i <= n)
                error('nuga:IndexError', 'index %d is out of bounds for axis 0 with size %d', i, n);
            end
            x = obj.Eta(i);
        end

        function t = getMetricCoordinateTransform(obj)
            %GETMETRICCOORDINATETRANSFORM Identity for a positive-definite metric, otherwise [] (None).
            if obj.IsPositiveDefiniteInternal
                t = eye(obj.Dimensions);
            else
                t = [];
            end
        end

        function w = getMetricWeightedVector(obj, vector)
            %GETMETRICWEIGHTEDVECTOR M*v = eta .* v.
            v = nuga.kernels.Utils.asVector(vector, obj.Dimensions);
            if obj.IsEuclideanInternal
                w = v;
                return;
            end
            w = v .* obj.Eta;
        end

        function out = getMetricWeightedColumnVectors(obj, columnVectorMatrix)
            %GETMETRICWEIGHTEDCOLUMNVECTORS M*X: rows with eta = -1 negated, rows with eta = 0 cleared.
            m = nuga.kernels.Utils.asMatrix(columnVectorMatrix);
            if size(m, 1) ~= obj.Dimensions
                error('nuga:ValueError', 'Matrix row count (%d) must match metric dimensions (%d).', ...
                    size(m, 1), obj.Dimensions);
            end
            if obj.IsEuclideanInternal
                out = m;
                return;
            end
            eta = obj.Eta;
            out = -m;
            out(eta > 0.0, :) = m(eta > 0.0, :);
            out(eta == 0.0, :) = 0.0;
        end

        % -------------------------------------------------------------- products

        function s = normSquared(obj, v)
            %NORMSQUARED innerProduct(v, v).
            s = obj.innerProduct(v, v);
        end

        function s = innerProduct(obj, u, v)
            %INNERPRODUCT u'*diag(eta)*v (lane order if definite, compensated DiagonalDot2 otherwise).
            [ua, va] = obj.checkPair(u, v);
            if obj.IsEuclideanInternal
                s = nuga.kernels.Utils.dot(ua, va);
                return;
            end
            if obj.IsDefiniteInternal
                s = nuga.kernels.Utils.diagonalDot(ua, va, obj.Eta);
            else
                s = nuga.kernels.Utils.diagonalDot2(ua, va, obj.Eta);
            end
        end

        function s = distanceSquared(obj, u, v)
            %DISTANCESQUARED (u - v)'*diag(eta)*(u - v) (compensated for indefinite metrics).
            [ua, va] = obj.checkPair(u, v);
            if ~obj.IsDefiniteInternal
                s = nuga.kernels.Utils.diagonalDistanceSquared2(ua, va, obj.Eta);
                return;
            end
            w = ua - va;
            if obj.IsEuclideanInternal
                s = nuga.kernels.Utils.dot(w, w);
            else
                s = nuga.kernels.Utils.diagonalDot(w, w, obj.Eta);
            end
        end

        % ---------------------------------------------------------- constructors

        function s = scalar(obj, weight)
            %SCALAR Grade-0 CanonicalSubspace of a weight (default 1).
            if nargin < 2 || isempty(weight)
                weight = 1.0;
            end
            s = feval(obj.subspaceType(), obj, zeros(obj.Dimensions, 0), weight, true);
        end

        function s = pseudoscalar(obj, weight)
            %PSEUDOSCALAR Grade-n CanonicalSubspace of a weight (default 1).
            if nargin < 2 || isempty(weight)
                weight = 1.0;
            end
            s = feval(obj.subspaceType(), obj, eye(obj.Dimensions), weight, true);
        end

        function b = bivectorFromCoefficientsMatrix(obj, coefficientMatrix)
            %BIVECTORFROMCOEFFICIENTSMATRIX CanonicalBivector of a coefficient matrix.
            b = nuga.CanonicalBivector(obj, coefficientMatrix);
        end

        function s = similitude(obj, normalVectors, scalingFactor)
            %SIMILITUDE CanonicalSimilitude from reflection normals (columns) and a scaling factor (default 1).
            if nargin < 3 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            s = nuga.CanonicalSimilitude(obj, normalVectors, scalingFactor);
        end

        % ------------------------------------------------------------ generators

        function out = bivectorIsometryGeneratorFromCoefficientsMatrix(obj, bivector)
            %BIVECTORISOMETRYGENERATORFROMCOEFFICIENTSMATRIX L = C*diag(eta) (radical columns cleared).
            c = nuga.kernels.Utils.asMatrix(bivector);
            nuga.CanonicalQuadraticSpace.checkBroadcast(size(c, 2), numel(obj.Eta), size(c), [1, numel(obj.Eta)]);
            out = c .* obj.Eta.';
            out(:, obj.Eta == 0.0) = 0.0;
        end

        function c = bivectorCoefficientsFromIsometryGeneratorMatrix(obj, bivector)
            %BIVECTORCOEFFICIENTSFROMISOMETRYGENERATORMATRIX Skew coefficient matrix C of a generator L.
            l = nuga.kernels.Utils.asMatrix(bivector);
            n = obj.Dimensions;
            if ~isequal(size(l), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the metric space dimensions.');
            end
            % With A = L*diag(eta), C(i,j) is half of A(i,j) - A(j,i). In a radical direction one of the
            % two terms is zero by definition, and the other one counts fully.
            eta = obj.Eta(:);
            regular = double(eta ~= 0.0);
            a = l .* eta.';
            a(:, eta == 0.0) = 0.0;
            c = (a - a.') ./ max(regular + regular.', 1.0);
        end

        function l = bivectorIsometryGeneratorMatrixFromRotorMatrix(obj, rotor)
            %BIVECTORISOMETRYGENERATORMATRIXFROMROTORMATRIX Metric-skew logarithm L of a rotor (exp(L) = R).
            r = nuga.kernels.Utils.asMatrix(rotor);
            dim = obj.Dimensions;
            if ~isequal(size(r), [dim, dim])
                error('nuga:ValueError', 'Rotor matrix must be square and match the space dimensions.');
            end
            if obj.IsPositiveDefiniteInternal || obj.IsNegativeDefiniteInternal
                l = nuga.kernels.Linalg.enforceSkewSymmetry(nuga.kernels.Linalg.logOfOrthogonal(r, obj.Tolerances.Zero));
                return;
            end
            if ~obj.IsPseudoEuclideanInternal
                l = obj.logOfRadicalFixingIsometry(r);
                return;
            end
            eta = obj.Eta;
            lg = [];
            if all(eta ~= 0.0)
                % The closed forms are more accurate than a general logarithm where they apply.
                skewPart = 0.5 * (r - (eta(:) * eta(:).') .* r.');       % (R - inv(R)) / 2
                lg = nuga.kernels.OrthogonalMatrixDecomposition.logOfSmallIsometry(skewPart, r);
                if isempty(lg)
                    lg = nuga.kernels.OrthogonalMatrixDecomposition.logOfPlaneIsometry(skewPart, r);
                end
            end
            if isempty(lg)
                lg = nuga.CanonicalQuadraticSpace.logOfMetricOrthogonal(r);
            end
            % Metric-skew part; the radical rows are free, and the radical columns are zero.
            eta = eta(:);
            l = 0.5 * (lg - (eta * eta.') .* lg.');
            l(eta == 0.0, :) = lg(eta == 0.0, :);
            l(:, eta == 0.0) = 0.0;
        end

        function r = expOfGeneratorCore(obj, generator)
            %EXPOFGENERATORCORE exp of the metric-skew projection of a generator.
            projected = nuga.kernels.Utils.asMatrix(generator);
            projected = nuga.CanonicalQuadraticSpace.projectGeneratorInPlace(projected, obj.Eta, obj.Dimensions);
            r = nuga.CanonicalQuadraticSpace.expOfProjectedGenerator(projected, obj.IsDefiniteInternal, obj.Tolerances.Zero);
        end

        function r = expOfIsometryGeneratorCore(obj, generator)
            %EXPOFISOMETRYGENERATORCORE Same as expOfGeneratorCore.
            r = obj.expOfGeneratorCore(generator);
        end

        function s = similitudeFromIsometryCore(obj, isometry, scale)
            %SIMILITUDEFROMISOMETRYCORE Similitude of an isometry (reflection factorization) and a scale.
            normals = nuga.CanonicalQuadraticSpace.factorizeIsometryToNormals( ...
                isometry, obj.Eta, obj.Dimensions, obj.Tolerances.Zero);
            if isempty(normals)
                s = obj.identitySimilitude(scale);
            else
                s = obj.similitude(normals, scale);
            end
        end

        function tf = isIsometryInExpImage(obj, isometry)
            %ISISOMETRYINEXPIMAGE True when the isometry is the exponential of a bivector generator.
            if obj.IsDefiniteInternal
                tf = obj.isIsometryInExpImageCore(isometry, true);
                return;
            end
            n = obj.Dimensions;
            a = nuga.kernels.Utils.asMatrix(isometry);
            if ~isequal(size(a), [n, n])
                tf = false;
                return;
            end
            eta = obj.Eta;
            tol = obj.MetricCheckTolerance;
            positive = zeros(1, 0);
            negative = zeros(1, 0);
            for r = 1:n
                if eta(r) > 0.0
                    positive(end + 1) = r; %#ok<AGROW>
                    continue;
                end
                if eta(r) < 0.0
                    negative(end + 1) = r; %#ok<AGROW>
                    continue;
                end
                col = a(:, r);
                normSq = sum(col .* col);
                delta = col;
                delta(r) = delta(r) - 1.0;
                if ~(sqrt(sum(delta .* delta)) <= tol * max(1.0, sqrt(normSq)))
                    tf = false;
                    return;
                end
            end
            if isempty(positive) || isempty(negative)
                if isempty(positive)
                    nonRadical = negative;
                else
                    nonRadical = positive;
                end
                tf = isempty(nonRadical) || nuga.CanonicalQuadraticSpace.submatrixDeterminant(a, nonRadical) > 0.0;
                return;
            end
            if ~(nuga.CanonicalQuadraticSpace.submatrixDeterminant(a, positive) > 0.0) || ...
                    ~(nuga.CanonicalQuadraticSpace.submatrixDeterminant(a, negative) > 0.0)
                tf = false;
                return;
            end
            tf = obj.isIsometryInExpImageCore(a, false);
        end

        % ----------------------------------------------------------- similitudes

        function s = similitudeFromBivectorCoefficientsMatrix(obj, bivector)
            %SIMILITUDEFROMBIVECTORCOEFFICIENTSMATRIX exp of the generator of a skew coefficient matrix.
            c = nuga.kernels.Utils.asMatrix(bivector);
            dim = obj.Dimensions;
            if ~isequal(size(c), [dim, dim])
                error('nuga:ValueError', 'Bivector matrix must match the space dimensions.');
            end
            if ~nuga.kernels.Utils.isNearSkewSymmetric(c, obj.Tolerances.Zero)
                error('nuga:ValueError', 'Input matrix is not skew-symmetric');
            end
            c = nuga.kernels.Linalg.enforceSkewSymmetry(c);
            generator = obj.bivectorIsometryGeneratorFromCoefficientsMatrix(c);
            s = obj.similitudeFromIsometryCore(obj.expOfGeneratorCore(generator), 1.0);
        end

        function s = similitudeFromBivectorIsometryGeneratorMatrix(obj, bivector)
            %SIMILITUDEFROMBIVECTORISOMETRYGENERATORMATRIX exp of a metric-skew generator L.
            l = nuga.kernels.Utils.asMatrix(bivector);
            dim = obj.Dimensions;
            if ~isequal(size(l), [dim, dim])
                error('nuga:ValueError', 'Matrix must be square and match the metric space dimensions.');
            end
            if ~obj.isMetricSkewSymmetric(l)
                error('nuga:ValueError', 'Matrix is not a bivector isometry generator (metric skew-symmetric) of this space.');
            end
            s = obj.similitudeFromIsometryCore(obj.expOfGeneratorCore(l), 1.0);
        end

        function s = similitudeFromIsometryMatrix(obj, matrix, scalingFactor)
            %SIMILITUDEFROMISOMETRYMATRIX Similitude of a metric isometry and a finite scaling factor.
            %   It has the smallest possible number of reflections, see nuga.kernels.Reflections.
            a = nuga.kernels.Utils.asMatrix(matrix);
            dim = obj.Dimensions;
            if ~isequal(size(a), [dim, dim])
                error('nuga:ValueError', 'Matrix must be square and match the metric space dimensions.');
            end
            if ~isfinite(scalingFactor)
                error('nuga:ValueError', 'Scaling factor must be finite.');
            end
            if ~obj.isMetricIsometry(a)
                error('nuga:ValueError', 'Matrix is not a metric isometry of this space.');
            end
            s = obj.similitudeFromIsometryCore(a, scalingFactor);
        end

        function result = getInvariantEigenspaces(obj, linearMap)
            %GETINVARIANTEIGENSPACES Same as getGeneralizedEigenspaces.
            result = obj.getGeneralizedEigenspaces(linearMap);
        end

        % ---------------------------------------------------------------- random

        function m = randomBivectorIsometryGeneratorMatrix(obj, rng, minValue, maxValue)
            %RANDOMBIVECTORISOMETRYGENERATORMATRIX C*diag(eta) for a random skew C (entries in [min, max]).
            if nargin < 2, rng = []; end
            if nargin < 3 || isempty(minValue), minValue = -1.0; end
            if nargin < 4 || isempty(maxValue), maxValue = 1.0; end
            c = nuga.kernels.Linalg.randomSkewMatrix(nuga.GrassmannSpace.resolveRng(rng), obj.Dimensions, minValue, maxValue);
            m = obj.bivectorIsometryGeneratorFromCoefficientsMatrix(c);
        end

        function m = randomBivectorMatrix(obj, rng, minValue, maxValue)
            %RANDOMBIVECTORMATRIX Same as randomBivectorIsometryGeneratorMatrix.
            if nargin < 2, rng = []; end
            if nargin < 3, minValue = []; end
            if nargin < 4, maxValue = []; end
            m = obj.randomBivectorIsometryGeneratorMatrix(rng, minValue, maxValue);
        end

        function m = randomOrthonormalMatrix(obj, rng, minValue, maxValue) %#ok<INUSD>
            %RANDOMORTHONORMALMATRIX Random metric isometry (shared metric-orthogonal kernel).
            %   minValue / maxValue are accepted for signature compatibility and not used, as in C#.
            if nargin < 2, rng = []; end
            m = nuga.CanonicalQuadraticSpace.randomMetricOrthogonalMatrix(nuga.GrassmannSpace.resolveRng(rng), ...
                obj.Eta, obj.Tolerances.Zero);
        end

        % ----------------------------------------------------------- conversions

        function s = toCanonicalSpace(obj)
            %TOCANONICALSPACE The space itself.
            s = obj;
        end

        function s = toSylvesterSpace(obj, orthogonalMatrix)
            %TOSYLVESTERSPACE SylvesterQuadraticSpace of this base and an orthogonal matrix (default I).
            if nargin < 2 || isempty(orthogonalMatrix)
                q = eye(obj.Dimensions);
            else
                q = nuga.kernels.Utils.asMatrix(orthogonalMatrix);
            end
            s = nuga.SylvesterQuadraticSpace.sylvester(obj, q);
        end

        % ------------------------------- Grassmann-style aliases used by the evaluators

        function tf = isIsometry(obj, matrix)
            %ISISOMETRY Same as isMetricIsometry.
            tf = obj.isMetricIsometry(matrix);
        end

        function tf = isAntiIsometry(obj, matrix)
            %ISANTIISOMETRY Same as isAntiIsometryMap.
            tf = obj.isAntiIsometryMap(matrix);
        end

        function [tf, sigma] = isSimilarity(obj, matrix)
            %ISSIMILARITY Same as isSimilarityMap: [tf, sigma].
            [tf, sigma] = obj.isSimilarityMap(matrix);
        end

        function tf = isSkewSymmetric(obj, matrix)
            %ISSKEWSYMMETRIC Same as isMetricSkewSymmetric.
            tf = obj.isMetricSkewSymmetric(matrix);
        end

        function tf = isOrthonormal(obj, basis)
            %ISORTHONORMAL Same as isMetricOrthonormal.
            tf = obj.isMetricOrthonormal(basis);
        end
    end

    % ========================================================= private members
    methods (Hidden)
        function s = signatureImpl(obj)
            %SIGNATUREIMPL [p, q, r] (hook of the property Signature).
            s = [sum(obj.Eta > 0.0), sum(obj.Eta < 0.0), sum(obj.Eta == 0.0)];
        end

        function [ua, va] = checkPair(obj, u, v)
            %CHECKPAIR Both arguments as vectors of the space dimension (Python _check_pair).
            ua = nuga.kernels.Utils.asVector(u);
            va = nuga.kernels.Utils.asVector(v);
            n = obj.Dimensions;
            if numel(ua) ~= n || numel(va) ~= n
                error('nuga:ValueError', 'Vector dimension mismatch.');
            end
        end

        function s = createSubspace(obj, basis, weight, assumeOrthonormal)
            %CREATESUBSPACE CanonicalSubspace(space, basis, weight, assumeOrthonormal) (Python _create_subspace).
            s = feval(obj.subspaceType(), obj, basis, weight, assumeOrthonormal);
        end

        function result = logOfRadicalFixingIsometry(obj, rotor)
            %LOGOFRADICALFIXINGISOMETRY Generator of an isometry of a degenerate metric that fixes the radical.
            dim = obj.Dimensions;
            eta = obj.Eta;
            nonRadical = find(eta ~= 0.0).';
            radical = find(eta == 0.0).';
            m = numel(nonRadical);
            z = numel(radical);
            tolerance = obj.MetricCheckTolerance * max(1.0, norm(rotor, 'fro'));
            identity = eye(dim);
            deviation = abs(rotor(:, radical) - identity(:, radical));
            if ~all(deviation(:) <= tolerance)
                error('nuga:RuntimeError', ['The isometry does not fix the radical (null) subspace ' ...
                    'pointwise; it has no bivector logarithm.']);
            end
            result = zeros(dim, dim);
            if m == 0
                return;
            end
            quotientRotor = rotor(nonRadical, nonRadical);
            quotientSpace = nuga.CanonicalQuadraticSpace.canonical(eta(nonRadical), obj.Tolerances);
            k = quotientSpace.bivectorIsometryGeneratorMatrixFromRotorMatrix(quotientRotor);
            result(nonRadical, nonRadical) = k;
            if z == 0
                return;
            end
            w = rotor(radical, nonRadical);
            if norm(w, 'fro') == 0.0
                return;
            end
            augmented = zeros(2 * m, 2 * m);
            augmented(1:m, 1:m) = k;
            augmented(1:m, m + 1:end) = eye(m);
            e = expm(augmented);
            phi = e(1:m, m + 1:end);
            ell = nuga.CanonicalQuadraticSpace.solve(phi.', w.').';
            result(radical, nonRadical) = ell;
        end
    end

    % ============================================ module-level helpers (static)
    methods (Static, Hidden)
        function name = subspaceType()
            %SUBSPACETYPE Name of the subspace class of this space (Python returns the class itself).
            name = 'nuga.CanonicalSubspace';
        end

        function t = tolerancesInternal(dimensions, tolerances)
            %TOLERANCESINTERNAL Python _tolerances: [] -> defaults, a set -> setDimensions, a number -> Zero value.
            if nargin < 2 || isempty(tolerances)
                t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(dimensions);
            elseif isa(tolerances, 'nuga.NumericalLinearAlgebraTolerances')
                t = tolerances.setDimensions(dimensions);
            else
                t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(dimensions, double(tolerances));
            end
        end

        function d = submatrixDeterminant(a, indices)
            %SUBMATRIXDETERMINANT det(a(indices, indices)), 1 for no indices (1-based indices).
            if isempty(indices)
                d = 1.0;
            else
                d = det(a(indices, indices));
            end
        end

        function lg = logOfMetricOrthogonal(rotor)
            %LOGOFMETRICORTHOGONAL Real principal logarithm of a metric isometry in the identity component.
            state = warning('off', 'MATLAB:logm:nonPosRealEig');
            cleanup = onCleanup(@() warning(state));
            lg = logm(rotor);
            clear cleanup;
            if ~isreal(lg)
                scale = max(1.0, norm(lg, 'fro'));
                if max(abs(imag(lg(:)))) > 1e-8 * scale
                    error('nuga:RuntimeError', ...
                        'The isometry has no real logarithm (not in the identity component''s exp image).');
                end
                lg = real(lg);
            end
            if ~all(isfinite(lg), 'all')
                error('nuga:RuntimeError', 'Logarithm of the isometry is not finite.');
            end
            lg = double(lg);
        end

        function normals = factorizeIsometryIntoReflections(a, eta, dim, varargin)
            %FACTORIZEISOMETRYINTOREFLECTIONS The shared kernel nuga.kernels.Reflections (re-exported).
            normals = nuga.kernels.Reflections.factorizeIsometryIntoReflections(a, eta, dim, varargin{:});
        end

        function normals = factorizeIsometryToNormals(isometry, eta, dim, nullTolerance)
            %FACTORIZEISOMETRYTONORMALS Normals as columns (A = H(col 1)*H(col 2)*...), or [] for the identity.
            %   Normals with |<n, n>| <= nullTolerance*norm(n)^2 are not used (default: 0).
            if nargin < 4
                nullTolerance = 0.0;
            end
            current = nuga.kernels.Utils.asMatrix(isometry);
            normals = nuga.kernels.Reflections.factorizeIsometryIntoReflections(current, eta(:), dim, nullTolerance);
            if size(normals, 2) == 0
                normals = [];
            end
        end

        function values = projectGeneratorInPlace(values, eta, dim)
            %PROJECTGENERATORINPLACE Nearest L with diag(eta)*L skew (radical columns cleared, radical rows free).
            %   Python mutates its argument; this returns the projected array.
            % MATLAB would grow the array where NumPy raises IndexError
            if size(values, 1) < dim
                error('nuga:IndexError', 'index %d is out of bounds for axis 0 with size %d', ...
                    size(values, 1) + 1, size(values, 1));
            elseif size(values, 2) < dim
                error('nuga:IndexError', 'index %d is out of bounds for axis 1 with size %d', ...
                    size(values, 2) + 1, size(values, 2));
            end
            eta = reshape(eta(1:dim), [], 1);
            block = values(1:dim, 1:dim);
            lowered = eta .* block;                             % diag(eta)*L
            projected = eta .* (0.5 * (lowered - lowered.'));   % diag(eta) times its skew part
            projected(eta == 0.0, :) = block(eta == 0.0, :);
            projected(:, eta == 0.0) = 0.0;
            values(1:dim, 1:dim) = projected;
            values(:, eta == 0.0) = 0.0;
        end

        function r = randomMetricOrthogonalMatrix(rng, eta, tolerance)
            %RANDOMMETRICORTHOGONALMATRIX Shared metric-orthogonal kernel (GAFL GetMathNetMetricOrthogonalMatrix).
            %   Draws a random skew coefficient matrix C on [-1, 1], forms the metric-skew
            %   generator C*diag(eta) and returns its exponential. Grassmann, Euclidean,
            %   canonical, Sylvester and Witt spaces all call this kernel, so the same stream
            %   gives the same isometry in every representation of the same metric.
            if nargin < 3 || isempty(tolerance)
                tolerance = 1e-12;
            end
            eta = double(eta(:));
            n = numel(eta);
            generator = nuga.kernels.Linalg.randomSkewMatrix(nuga.GrassmannSpace.resolveRng(rng), n, -1.0, 1.0) .* eta.';
            generator(:, eta == 0.0) = 0.0;
            generator = nuga.CanonicalQuadraticSpace.projectGeneratorInPlace(generator, eta, n);
            definite = all(eta > 0.0) || all(eta < 0.0);
            r = nuga.CanonicalQuadraticSpace.expOfProjectedGenerator(generator, definite, tolerance);
        end

        function r = expOfProjectedGenerator(projected, definite, tolerance)
            %EXPOFPROJECTEDGENERATOR Skew exponential for a definite metric, expm otherwise.
            if definite
                r = nuga.kernels.Linalg.expOfSkewSymmetric(nuga.kernels.Linalg.enforceSkewSymmetry(projected), tolerance);
            else
                r = expm(projected);
            end
        end
    end

    % ======================================================== MATLAB-only helpers
    methods (Static, Hidden)
        function x = ravel(values)
            %RAVEL np.array(values, dtype=float64).ravel() as a column (row-major order for matrices).
            x = double(values);
            if ~ismatrix(x)
                x = x(:);
                return;
            end
            x = reshape(x.', [], 1);
        end

        function tf = isSameHandle(a, b)
            %ISSAMEHANDLE Python "a is b" for handle objects (handle eq: the space classes do not overload ==).
            tf = isa(a, 'handle') && isa(b, 'handle') && isscalar(a) && isscalar(b) && ...
                strcmp(class(a), class(b)) && a == b;
        end

        function checkBroadcast(na, nb, shapeA, shapeB)
            %CHECKBROADCAST NumPy broadcasting check of two trailing dimensions (nuga:ValueError).
            if na == nb || na == 1 || nb == 1
                return;
            end
            if nargin < 3
                shapeA = na;
                shapeB = nb;
            end
            error('nuga:ValueError', 'operands could not be broadcast together with shapes %s %s ', ...
                nuga.CanonicalQuadraticSpace.shapeText(shapeA), nuga.CanonicalQuadraticSpace.shapeText(shapeB));
        end

        function t = shapeText(shape)
            %SHAPETEXT NumPy shape text, e.g. (3,) or (3,4).
            if isscalar(shape)
                t = sprintf('(%d,)', shape);
            else
                t = ['(', strjoin(arrayfun(@(k) sprintf('%d', k), shape, 'UniformOutput', false), ','), ')'];
            end
        end

        function x = solve(a, b)
            %SOLVE np.linalg.solve: a \ b, nuga:LinAlgError for an exactly singular a (zero LU pivot).
            [l, u, p] = lu(a, 'vector');
            if any(diag(u) == 0.0)
                error('nuga:LinAlgError', 'Singular matrix');
            end
            state = warning('off', 'MATLAB:nearlySingularMatrix');
            cleanup = onCleanup(@() warning(state));
            x = u \ (l \ b(p, :));
        end
    end
end
