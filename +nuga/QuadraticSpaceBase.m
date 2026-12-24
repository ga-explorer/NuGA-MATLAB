classdef (Abstract) QuadraticSpaceBase < handle
    %QUADRATICSPACEBASE The representation-independent part of a quadratic space.
    %   Port of nuga.spaces.quadratic_base.QuadraticSpaceBase (C# Spaces/QuadraticSpaceBase.cs).
    %   A quadratic space is R^n with a symmetric metric matrix M. Every concrete
    %   representation (Euclidean, Canonical, Sylvester, Witt) derives from this class and
    %   supplies the metric data and products; this class supplies the shared metric tests,
    %   frame maps and the optimal-frame Newton iteration. Like the C# class it holds a
    %   nuga.GrassmannSpace of the same dimension and tolerances (BaseGrassmannSpace).
    %
    %   Porting notes (read before writing a subclass)
    %   - Abstract Python properties are (Abstract, Dependent, SetAccess = protected)
    %     (PORTING_CONVENTIONS section 10). A subclass defines each of them in a
    %     "properties (Dependent, SetAccess = protected)" block with a get. method, or as a
    %     stored property in a "properties (SetAccess = protected)" block (constants become
    %     default values there, e.g. IsEuclidean = true in EuclideanQuadraticSpace).
    %     MATLAB does not accept Constant properties for them.
    %       MetricMatrixKind, MetricMatrix, MetricMatrixInverse, MetricMatrixDeterminant,
    %       IsPositiveDefinite, IsNegativeDefinite, IsDefinite, IsEuclidean, IsGalilean,
    %       IsMinkowski, IsPseudoEuclidean, IsCanonical, IsDiagonal
    %   - MetricMatrixDeterminant (Python tuple (sign, log_abs, value)) is the 1 x 3 row
    %     vector [sign, logAbs, value].
    %   - IsDegenerate is a concrete, cached Python property that EuclideanQuadraticSpace
    %     overrides: it is Dependent here and reads the Hidden hook isDegenerateImpl.
    %     Subclasses override the hook, never the property. Signature works the same way with
    %     the hook signatureImpl: it depends only on the metric, so all representations of one
    %     metric agree on it, whereas IsMinkowski and IsGalilean describe the standard
    %     coordinate layout.
    %   - MetricEntryScale, MetricRank (cached) and IsNonEuclidean, IsNonEuclideanDiagonal,
    %     IsNonDiagonal are Dependent and not meant to be overridden.
    %   - Abstract Python methods are Abstract methods (lowerCamelCase); private helpers
    %     are Hidden (isIsometryInExpImageCore, gramMatchesMetric, ...); the module helpers
    %     _nearest_orthogonal_matrix and _l1_norm are Static, Hidden (nearestOrthogonalMatrix,
    %     l1Norm).
    %   - Python None returns are [] (getMetricCoordinateTransform of an indefinite space,
    %     nearestMetricIsometryByNewton when it fails, metricOrthonormalComplement, ...).
    %   - Indices are 1-based (basisVector, basisColumnVectors, metricMatrixItem).

    properties (SetAccess = protected)
        BaseGrassmannSpace      % nuga.GrassmannSpace of the same dimension and tolerances
        Dimensions              % space dimension n (from BaseGrassmannSpace)
        Tolerances              % nuga.NumericalLinearAlgebraTolerances (from BaseGrassmannSpace)
        MetricCheckTolerance    % relative tolerance of the Gram-based tests (from BaseGrassmannSpace)
    end

    properties (Abstract, Dependent, SetAccess = protected)
        MetricMatrixKind        % nuga.QuadraticSpaceMetricMatrixKind
        MetricMatrix            % M (n x n)
        MetricMatrixInverse     % inverse of M, or its pseudo-inverse for a degenerate metric
        MetricMatrixDeterminant % [sign, logAbs, value] of det M (C# DeterminantData)
        IsPositiveDefinite
        IsNegativeDefinite
        IsDefinite
        IsEuclidean
        IsGalilean
        IsMinkowski
        IsPseudoEuclidean
        IsCanonical
        IsDiagonal
    end

    properties (Dependent)
        MetricEntryScale        % max |M(i, j)| (cached)
        MetricRank              % rank of M as round(sum M .* M^+) (cached)
        IsDegenerate            % smallest singular value of M negligible (hook isDegenerateImpl)
        IsNonEuclidean
        IsNonEuclideanDiagonal
        IsNonDiagonal
        Signature               % [p, q, r]: numbers of positive, negative and zero directions
        HasMinkowskiSignature   % Signature is [n-1, 1, 0] with n >= 2, in any coordinate layout
        HasGalileanSignature    % Signature is [n-1, 0, 1] with n >= 2, in any coordinate layout
    end

    properties (Hidden, Transient, SetAccess = protected)
        MetricEntryScaleCache = []  % Python _metric_entry_scale
        MetricRankCache = []        % Python _metric_rank
        IsDegenerateCache = []      % Python _is_degenerate
    end

    % ============================================================ abstract members
    methods (Abstract)
        t = getMetricCoordinateTransform(obj)
        %   T with a T'JT-style congruence to the canonical form, or [] (Python None).
        r = expOfIsometryGeneratorCore(obj, generator)
        tf = isIsometryInExpImage(obj, isometry)
        tf = isValid(obj)
        x = metricMatrixItem(obj, i, j)
        x = metricMatrixDiagonalItem(obj, i)
        d = getMetricMatrixDiagonal(obj)
        w = getMetricWeightedVector(obj, vector)
        w = getMetricWeightedColumnVectors(obj, columnVectorMatrix)
        s = innerProduct(obj, u, v)
        s = distanceSquared(obj, u, v)
        s = normSquared(obj, v)
        l = bivectorIsometryGeneratorFromCoefficientsMatrix(obj, bivector)
        c = bivectorCoefficientsFromIsometryGeneratorMatrix(obj, bivector)
        l = bivectorIsometryGeneratorMatrixFromRotorMatrix(obj, rotor)
        l = randomBivectorIsometryGeneratorMatrix(obj, rng, minValue, maxValue)
        q = randomOrthonormalMatrix(obj, rng, minValue, maxValue)
    end

    % ================================================================ construction
    methods
        function obj = QuadraticSpaceBase(dimensions, tolerances)
            %QUADRATICSPACEBASE Base part of a space of a dimension (>= 1) with a valid tolerance set.
            if dimensions < 1
                error('nuga:ValueError', 'dimensions');
            end
            if ~tolerances.isValid()
                error('nuga:ValueError', 'tolerances');
            end
            g = nuga.GrassmannSpace.grassmann(dimensions, tolerances);
            obj.BaseGrassmannSpace = g;
            obj.Dimensions = g.Dimensions;
            obj.Tolerances = g.Tolerances;
            obj.MetricCheckTolerance = g.MetricCheckTolerance;
        end

        % ---------------------------------------------------------- basic data

        function s = get.MetricEntryScale(obj)
            if isempty(obj.MetricEntryScaleCache)
                obj.MetricEntryScaleCache = nuga.kernels.Utils.maxAbs(obj.MetricMatrix);
            end
            s = obj.MetricEntryScaleCache;
        end

        function r = get.MetricRank(obj)
            if isempty(obj.MetricRankCache)
                m = obj.MetricMatrix;
                inv = obj.MetricMatrixInverse;
                mask = m ~= 0.0;
                trace = sum(m(mask) .* inv(mask));
                obj.MetricRankCache = nuga.QuadraticSpaceBase.roundHalfEven(trace);
            end
            r = obj.MetricRankCache;
        end

        function tf = get.IsDegenerate(obj)
            tf = obj.isDegenerateImpl();
        end

        function tf = get.IsNonEuclidean(obj)
            tf = ~obj.IsEuclidean;
        end

        function tf = get.IsNonEuclideanDiagonal(obj)
            tf = obj.IsDiagonal && ~obj.IsEuclidean;
        end

        function tf = get.IsNonDiagonal(obj)
            tf = ~obj.IsDiagonal;
        end

        % ----------------------------------------------------------- metric data

        function s = get.Signature(obj)
            s = obj.signatureImpl();
        end

        function tf = get.HasMinkowskiSignature(obj)
            s = obj.Signature;
            tf = s(1) >= 1 && s(2) == 1 && s(3) == 0;
        end

        function tf = get.HasGalileanSignature(obj)
            s = obj.Signature;
            tf = s(1) >= 1 && s(2) == 0 && s(3) == 1;
        end

        function m = getMetricMatrix(obj)
            %GETMETRICMATRIX Copy of M.
            m = obj.MetricMatrix;
        end

        function m = getMetricMatrixInverse(obj)
            %GETMETRICMATRIXINVERSE Copy of the inverse (pseudo-inverse) of M.
            m = obj.MetricMatrixInverse;
        end

        function s = distance(obj, u, v)
            %DISTANCE sqrt(|distanceSquared(u, v)|).
            s = sqrt(abs(obj.distanceSquared(u, v)));
        end

        function s = norm(obj, v)
            %NORM sqrt(|normSquared(v)|).
            s = sqrt(abs(obj.normSquared(v)));
        end

        function w = inversePseudoscalarWeight(obj)
            %INVERSEPSEUDOSCALARWEIGHT Weight of the inverse unit pseudoscalar: +-1/det M (Inf when det M = 0).
            d = obj.MetricMatrixDeterminant;
            value = d(3);
            if value ~= 0.0
                detInverse = 1.0 / value;
            else
                detInverse = Inf;
            end
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(obj.Dimensions)
                w = -detInverse;
            else
                w = detInverse;
            end
        end

        function tf = isNullVector(obj, v)
            %ISNULLVECTOR True for a (numerically) zero vector or, in a non-Euclidean metric, an isotropic one.
            x = nuga.kernels.Utils.asVector(v, obj.Dimensions);
            euclideanNormSq = nuga.kernels.Utils.dot(x, x);
            zero = obj.Tolerances.Zero;
            if obj.IsEuclidean
                tf = euclideanNormSq <= zero * zero;
                return;
            end
            if euclideanNormSq <= zero * zero
                tf = true;
                return;
            end
            tf = abs(obj.innerProduct(x, x)) <= obj.Tolerances.Equivalence * obj.MetricEntryScale * euclideanNormSq;
        end

        % ------------------------------------------------------------ basis data

        function e = basisVector(obj, i)
            %BASISVECTOR Basis vector e_i (1-based).
            if ~(1 <= i && i <= obj.Dimensions)
                error('nuga:IndexError', 'Basis vector index %g is outside 1..%d.', i, obj.Dimensions);
            end
            e = zeros(obj.Dimensions, 1);
            e(i) = 1.0;
        end

        function m = basisColumnVectors(obj, varargin)
            %BASISCOLUMNVECTORS Matrix whose columns are e_i for the given 1-based indices.
            %   basisColumnVectors(i1, i2, ...) or basisColumnVectors([i1 i2 ...]).
            indices = zeros(1, 0);
            for t = 1:numel(varargin)
                indices = [indices, double(varargin{t}(:).')]; %#ok<AGROW>
            end
            if any(indices < 1 | indices > obj.Dimensions)
                error('nuga:IndexError', 'Basis vector indices must lie in 1..%d.', obj.Dimensions);
            end
            identity = eye(obj.Dimensions);
            m = identity(:, indices);
        end

        function m = concatenateBases(obj, varargin)
            %CONCATENATEBASES Side-by-side basis matrices of subspaces (arguments or one cell array).
            subspaces = varargin;
            if numel(subspaces) == 1 && iscell(subspaces{1})
                subspaces = subspaces{1};
            end
            if isempty(subspaces)
                error('nuga:ValueError', 'At least one subspace is required.');
            end
            n = obj.Dimensions;
            for t = 1:numel(subspaces)
                if subspaces{t}.SpaceDimensions ~= n
                    error('nuga:ValueError', 'All subspaces must belong to the same ambient space.');
                end
            end
            blocks = cell(1, 0);
            for t = 1:numel(subspaces)
                if subspaces{t}.SubspaceDimensions > 0
                    blocks{end + 1} = subspaces{t}.BasisMatrix; %#ok<AGROW>
                end
            end
            if isempty(blocks)
                m = zeros(n, 0);
            else
                m = [blocks{:}];
            end
        end

        function r = getReciprocalFrame(obj, frame)
            %GETRECIPROCALFRAME Frame R in span(F) with R' * M * F = I.
            %   A frame that is dependent, or whose span is degenerate, gives
            %   F * pinv(F'*M*F) with the Rank tolerance.
            f = nuga.kernels.Utils.asMatrix(frame);
            if obj.IsEuclidean
                r = nuga.kernels.Linalg.reciprocalFrame(f, obj.Tolerances.Rank);
            else
                r = nuga.kernels.Linalg.reciprocalFrame(f, obj.Tolerances.Rank, @(q) obj.inverseGramProduct(q));
            end
            if isempty(r) && ~isempty(f)
                r = f * nuga.kernels.Linalg.symmetricPseudoInverse(obj.getMetricGramMatrix(f), obj.Tolerances.Rank);
            end
        end

        % ------------------------------------------------------------ Gram tests

        function g = getMetricGramMatrix(obj, basisMatrix)
            %GETMETRICGRAMMATRIX B' M B in the fixed lane order (exactly symmetric).
            b = nuga.kernels.Utils.asMatrix(basisMatrix);
            if size(b, 1) ~= obj.Dimensions
                error('nuga:ValueError', 'Basis row count must match the space dimensions.');
            end
            if size(b, 2) == 0
                g = zeros(0, 0);
                return;
            end
            if obj.IsEuclidean
                g = nuga.kernels.Utils.symmetricGram(b, b);
                return;
            end
            g = nuga.kernels.Utils.symmetricGram(b, obj.getMetricWeightedColumnVectors(b));
        end

        % ------------------------------------------------------------ frame maps

        function r = getOptimalSubspaceRotationMatrix(obj, frameA, frameB, weights)
            %GETOPTIMALSUBSPACEROTATIONMATRIX Rotation taking span(frameA) to span(frameB).
            %   Euclidean: direct rotation through the principal planes; otherwise the
            %   Newton rotation between the principal-vector frames.
            if nargin < 4
                weights = [];
            end
            a = nuga.kernels.Utils.asMatrix(frameA);
            b = nuga.kernels.Utils.asMatrix(frameB);
            if obj.IsEuclidean
                r = nuga.kernels.Linalg.optimalEuclideanSubspaceRotationOfFrames(a, b, weights);
                return;
            end
            qa = nuga.kernels.Linalg.orthonormalizeColumns(a);
            qb = nuga.kernels.Linalg.orthonormalizeColumns(b);
            [x, ~, y] = svd(qa.' * qb);
            r = obj.getOptimalFrameRotationMatrixViaNewton(qa * x, qb * y);
        end

        function r = getOptimalFrameRotationMatrix(obj, frameA, frameB, weights)
            %GETOPTIMALFRAMEROTATIONMATRIX Metric rotation R minimising |R*A - B| (optional column weights).
            if nargin < 4
                weights = [];
            end
            a = nuga.kernels.Utils.asMatrix(frameA);
            b = nuga.kernels.Utils.asMatrix(frameB);
            if obj.IsEuclidean
                r = nuga.kernels.Linalg.optimalEuclideanFrameRotationWeighted(a, b, weights);
                return;
            end
            if obj.IsPositiveDefinite
                lt = obj.getMetricCoordinateTransform();
                if isempty(lt)
                    r = nuga.kernels.Linalg.optimalEuclideanFrameRotationWeighted(a, b, weights);
                    return;
                end
                rEuc = nuga.kernels.Linalg.optimalEuclideanFrameRotationWeighted(lt * a, lt * b, weights);
                r = lt \ (rEuc * lt);
                return;
            end
            r = obj.getOptimalFrameRotationMatrixViaNewton(a, b);
        end

        function r = getOptimalFrameIsometryMatrix(obj, frameA, frameB, weights)
            %GETOPTIMALFRAMEISOMETRYMATRIX Metric isometry R minimising |R*A - B| (optional column weights).
            if nargin < 4
                weights = [];
            end
            a = nuga.kernels.Utils.asMatrix(frameA);
            b = nuga.kernels.Utils.asMatrix(frameB);
            if obj.IsEuclidean
                r = nuga.kernels.Linalg.optimalEuclideanFrameIsometryWeighted(a, b, weights);
                return;
            end
            if obj.IsPositiveDefinite
                lt = obj.getMetricCoordinateTransform();
                if isempty(lt)
                    r = nuga.kernels.Linalg.optimalEuclideanFrameIsometryWeighted(a, b, weights);
                    return;
                end
                rEuc = nuga.kernels.Linalg.optimalEuclideanFrameIsometryWeighted(lt * a, lt * b, weights);
                r = lt \ (rEuc * lt);
                return;
            end
            r = obj.getOptimalFrameIsometryMatrixViaNewton(a, b);
        end

        function validateFramePair(obj, frameA, frameB)
            %VALIDATEFRAMEPAIR Error unless both frames have n rows and the same column count.
            a = nuga.kernels.Utils.asMatrix(frameA);
            b = nuga.kernels.Utils.asMatrix(frameB);
            n = obj.Dimensions;
            if size(a, 1) ~= n || size(b, 1) ~= n
                error('nuga:ValueError', 'Frame row count must match the space dimensions.');
            end
            if size(a, 2) ~= size(b, 2)
                error('nuga:ValueError', 'Frames must have the same column count.');
            end
        end

        function r = getOptimalFrameRotationMatrixViaNewton(obj, frameA, frameB)
            %GETOPTIMALFRAMEROTATIONMATRIXVIANEWTON Proper metric rotation mapping frameA near frameB (Newton polar).
            a = nuga.kernels.Utils.asMatrix(frameA);
            b = nuga.kernels.Utils.asMatrix(frameB);
            if obj.IsEuclidean
                obj.validateFramePair(a, b);
                if obj.framesAgree(a, b)
                    r = eye(obj.Dimensions);
                    return;
                end
                r = nuga.kernels.Linalg.optimalEuclideanFrameRotation(a, b);
                return;
            end
            r = obj.getOptimalFrameIsometryViaNewtonCore(a, b, @nuga.kernels.Linalg.optimalEuclideanFrameRotation, true);
        end

        function r = getOptimalFrameIsometryMatrixViaNewton(obj, frameA, frameB)
            %GETOPTIMALFRAMEISOMETRYMATRIXVIANEWTON Metric isometry mapping frameA near frameB (Newton polar).
            a = nuga.kernels.Utils.asMatrix(frameA);
            b = nuga.kernels.Utils.asMatrix(frameB);
            if obj.IsEuclidean
                obj.validateFramePair(a, b);
                if obj.framesAgree(a, b)
                    r = eye(obj.Dimensions);
                    return;
                end
                r = nuga.kernels.Linalg.optimalEuclideanFrameIsometry(a, b);
                return;
            end
            r = obj.getOptimalFrameIsometryViaNewtonCore(a, b, @nuga.kernels.Linalg.optimalEuclideanFrameIsometry, false);
        end

        % ------------------------------------------------------- Gram predicates

        function tf = checkColumnEuclideanGram(obj, basisMatrix, pseudo)
            %CHECKCOLUMNEUCLIDEANGRAM Columns Euclidean-orthogonal and of unit norm (or null, when pseudo).
            b = nuga.kernels.Utils.asMatrix(basisMatrix);
            k = size(b, 2);
            norms = nuga.kernels.Utils.columnNorms(b);
            tol = obj.MetricCheckTolerance;
            if k
                g = nuga.kernels.Utils.crossProduct(b, b);
            else
                g = zeros(0, 0);
            end
            tf = false;
            for i = 1:k
                scale = norms(i) * norms(i);
                gi = g(i, i);
                if pseudo
                    absG = abs(gi);
                    if ~(absG <= tol * scale) && ~(abs(absG - 1.0) <= tol * max(1.0, scale))
                        return;
                    end
                elseif ~(abs(gi - 1.0) <= tol * max(1.0, scale))
                    return;
                end
                for j = 1:i - 1
                    if ~(abs(g(i, j)) <= tol * norms(i) * norms(j))
                        return;
                    end
                end
            end
            tf = true;
        end

        function tf = isMetricOrthonormal(obj, basisMatrix)
            %ISMETRICORTHONORMAL True for n-row matrices whose columns are metric-orthonormal.
            b = nuga.kernels.Utils.asMatrix(basisMatrix);
            if size(b, 1) ~= obj.Dimensions
                tf = false;
                return;
            end
            if obj.IsEuclidean
                tf = obj.checkColumnEuclideanGram(b, false);
            else
                tf = obj.checkColumnGram(b, false);
            end
        end

        function tf = isMetricPseudoOrthonormal(obj, basisMatrix)
            %ISMETRICPSEUDOORTHONORMAL True for n-row matrices whose columns are metric-orthogonal, each unit or null.
            b = nuga.kernels.Utils.asMatrix(basisMatrix);
            if size(b, 1) ~= obj.Dimensions
                tf = false;
                return;
            end
            if obj.IsEuclidean
                tf = obj.checkColumnEuclideanGram(b, true);
            else
                tf = obj.checkColumnGram(b, true);
            end
        end

        function tf = gramMatchesEuclidean(obj, matrix, sign)
            %GRAMMATCHESEUCLIDEAN A'*A equals sign*I on the lower triangle within the metric check tolerance.
            a = nuga.kernels.Utils.asMatrix(matrix);
            n = obj.Dimensions;
            norms = nuga.kernels.Utils.columnNorms(a);
            tol = obj.MetricCheckTolerance;
            g = nuga.kernels.Utils.crossProduct(a, a);
            expected = sign * eye(n);
            bound = tol * max(abs(expected), norms(:) * norms(:).', 'includenan');   % np.maximum propagates NaN
            ok = abs(g - expected) <= bound;
            tf = all(ok(tril(true(n))));
        end

        function tf = isMetricIsometry(obj, matrix)
            %ISMETRICISOMETRY True for an n x n matrix with A' M A = M.
            a = nuga.kernels.Utils.asMatrix(matrix);
            n = obj.Dimensions;
            if ~isequal(size(a), [n, n])
                tf = false;
                return;
            end
            if obj.IsEuclidean
                tf = obj.gramMatchesEuclidean(a, 1.0);
            else
                tf = obj.gramMatchesMetric(a, 1.0);
            end
        end

        function tf = isIsometryMap(obj, matrix)
            %ISISOMETRYMAP Same as isMetricIsometry.
            tf = obj.isMetricIsometry(matrix);
        end

        function tf = isAntiIsometryMap(obj, matrix)
            %ISANTIISOMETRYMAP True for an n x n matrix with A' M A = -M.
            a = nuga.kernels.Utils.asMatrix(matrix);
            n = obj.Dimensions;
            if ~isequal(size(a), [n, n])
                tf = false;
                return;
            end
            if obj.IsEuclidean
                tf = obj.gramMatchesEuclidean(a, -1.0);
            else
                tf = obj.gramMatchesMetric(a, -1.0);
            end
        end

        % ------------------------------------------------------------ similarity

        function [residual, sigma] = getSimilarityMapRatio(obj, matrix)
            %GETSIMILARITYMAPRATIO [residual, sigma]: least-squares sigma with A'MA ~ sigma*M and |A'MA - sigma*M|_F.
            if obj.IsEuclidean
                [residual, sigma] = obj.getEuclideanSimilarityMapRatio(matrix);
                return;
            end
            a = obj.squareMatrix(matrix);
            n = obj.Dimensions;
            ma = obj.getMetricWeightedColumnVectors(a);
            gram = nuga.kernels.Utils.crossProduct(a, ma);
            gram = tril(gram) + tril(gram, -1).';
            m = obj.MetricMatrix;
            count = n * (n + 1) / 2;
            numTerms = zeros(count, 1);
            denTerms = zeros(count, 1);
            t = 0;
            for i = 1:n
                for j = 1:i
                    if i == j
                        mult = 1.0;
                    else
                        mult = 2.0;
                    end
                    t = t + 1;
                    numTerms(t) = mult * gram(i, j) * m(i, j);
                    denTerms(t) = mult * m(i, j) * m(i, j);
                end
            end
            numerator = nuga.kernels.Utils.neumaierSum(numTerms);
            denominator = nuga.kernels.Utils.neumaierSum(denTerms);
            if ~(denominator > 0.0)
                residual = sqrt(nuga.kernels.Utils.dot(gram(:), gram(:)));
                sigma = 1.0;
                return;
            end
            sigma = numerator / denominator;
            r = gram - sigma * m;
            residual = sqrt(sum(r .* r, 'all'));
        end

        function [residual, sigma] = getEuclideanSimilarityMapRatio(obj, matrix)
            %GETEUCLIDEANSIMILARITYMAPRATIO [residual, sigma]: least-squares sigma with A'A ~ sigma*I.
            a = obj.squareMatrix(matrix);
            n = obj.Dimensions;
            gram = nuga.kernels.Utils.crossProduct(a, a);
            gram = tril(gram) + tril(gram, -1).';
            numerator = nuga.kernels.Utils.neumaierSum(diag(gram));
            denominator = nuga.kernels.Utils.neumaierSum(ones(n, 1));
            if ~(denominator > 0.0)
                residual = sqrt(nuga.kernels.Utils.dot(gram(:), gram(:)));
                sigma = 1.0;
                return;
            end
            sigma = numerator / denominator;
            r = gram - sigma * eye(n);
            residual = sqrt(sum(r .* r, 'all'));
        end

        function [tf, sigma] = isSimilarityMap(obj, matrix)
            %ISSIMILARITYMAP [tf, sigma]: A'MA = sigma*M within the metric check tolerance.
            a = nuga.kernels.Utils.asMatrix(matrix);
            if obj.IsEuclidean
                [err, sigma] = obj.getEuclideanSimilarityMapRatio(a);
                froSq = sum(a .* a, 'all');
                scale = max(abs(sigma) * sqrt(obj.Dimensions), froSq);
                tf = err <= obj.MetricCheckTolerance * max(scale, 5e-324);
                return;
            end
            [err, sigma] = obj.getSimilarityMapRatio(a);
            froSq = sum(a .* a, 'all');
            metricFrobenius = norm(obj.MetricMatrix, 'fro');
            scale = max(abs(sigma) * metricFrobenius, obj.MetricEntryScale * froSq);
            tf = err <= obj.MetricCheckTolerance * max(scale, 5e-324);
        end

        function s2 = estimateSimilarityScaleSquared(obj, matrix)
            %ESTIMATESIMILARITYSCALESQUARED s^2 of a similarity s*Q: trace(M^+ A' M A) / rank(M) (NaN for rank 0).
            a = obj.squareMatrix(matrix);
            n = obj.Dimensions;
            if obj.IsEuclidean
                terms = zeros(n, 1);
                for i = 1:n
                    terms(i) = nuga.kernels.Utils.dot(a(:, i), a(:, i));
                end
                s2 = nuga.kernels.Utils.neumaierSum(terms) / n;
                return;
            end
            rank = obj.MetricRank;
            if rank == 0
                s2 = NaN;
                return;
            end
            ma = obj.getMetricWeightedColumnVectors(a);
            inverse = obj.MetricMatrixInverse;
            terms = zeros(0, 1);
            for i = 1:n
                mii = inverse(i, i);
                if mii ~= 0.0
                    terms(end + 1, 1) = mii * nuga.kernels.Utils.dot(a(:, i), ma(:, i)); %#ok<AGROW>
                end
                for j = 1:i - 1
                    mij = inverse(i, j);
                    if mij == 0.0
                        continue;
                    end
                    terms(end + 1, 1) = 2.0 * mij * nuga.kernels.Utils.dot(a(:, i), ma(:, j)); %#ok<AGROW>
                end
            end
            s2 = nuga.kernels.Utils.neumaierSum(terms) / rank;
        end

        function s = estimateSimilarityScale(obj, matrix)
            %ESTIMATESIMILARITYSCALE sqrt of estimateSimilarityScaleSquared (NaN when not finite and positive).
            s2 = obj.estimateSimilarityScaleSquared(matrix);
            if isfinite(s2) && s2 > 0.0
                s = sqrt(s2);
            else
                s = NaN;
            end
        end

        function tf = isBivectorExp(obj, matrix)
            %ISBIVECTOREXP True for a metric isometry in the image of exp (exp of a bivector generator).
            tf = obj.isMetricIsometry(matrix) && obj.isIsometryInExpImage(matrix);
        end

        function tf = isMetricSkewSymmetric(obj, matrix)
            %ISMETRICSKEWSYMMETRIC True for an n x n matrix L with M*L skew-symmetric (relative Zero tolerance).
            a = nuga.kernels.Utils.asMatrix(matrix);
            n = obj.Dimensions;
            if ~isequal(size(a), [n, n])
                tf = false;
                return;
            end
            if obj.IsEuclidean
                tf = nuga.kernels.Utils.isNearSkewSymmetric(a, obj.Tolerances.Zero);
                return;
            end
            tf = nuga.kernels.Utils.isNearSkewSymmetric(obj.getMetricWeightedColumnVectors(a), obj.Tolerances.Zero);
        end

        % --------------------------------------------------- bivector conversions

        function c = bivectorCoefficientsMatrixFromRotorMatrix(obj, rotor)
            %BIVECTORCOEFFICIENTSMATRIXFROMROTORMATRIX Bivector coefficients of the logarithm of a rotor matrix.
            c = obj.bivectorCoefficientsFromIsometryGeneratorMatrix(obj.bivectorIsometryGeneratorMatrixFromRotorMatrix(rotor));
        end

        function [aligned, m] = alignBases(obj, sourceBasis, targetBasis)
            %ALIGNBASES [M*source, M] with M the optimal (metric) isometry from source to target.
            s = nuga.kernels.Utils.asMatrix(sourceBasis);
            t = nuga.kernels.Utils.asMatrix(targetBasis);
            if obj.IsEuclidean
                [aligned, m] = nuga.kernels.Linalg.alignOrthonormalFrame(s, t, obj.Tolerances.Zero);
                return;
            end
            m = obj.getOptimalFrameIsometryMatrix(s, t);
            aligned = m * s;
        end
    end

    % ============================================================ private members
    methods (Hidden)
        function l = inverseGramProduct(obj, q)
            %INVERSEGRAMPRODUCT q * inv(q'*M*q) for orthonormal q, or [] if the Gram matrix is singular.
            [w, v] = nuga.kernels.Utils.eigh(nuga.kernels.Utils.symmetrize(obj.getMetricGramMatrix(q)));
            largest = max(obj.MetricEntryScale, max(abs(w)));
            if ~(min(abs(w)) > obj.Tolerances.Rank * largest)
                l = [];
                return;
            end
            l = ((q * v) ./ w.') * v.';
        end

        function tf = isDegenerateImpl(obj)
            %ISDEGENERATEIMPL Hook behind IsDegenerate: s_min <= Rank * s_max (or s_max = 0), cached.
            if isempty(obj.IsDegenerateCache)
                s = svd(obj.MetricMatrix);
                obj.IsDegenerateCache = ~isempty(s) && ...
                    (s(end) <= obj.Tolerances.Rank * max(s(1), 0.0) || s(1) == 0.0);
            end
            tf = obj.IsDegenerateCache;
        end

        function s = signatureImpl(obj)
            %SIGNATUREIMPL [p, q, r] from the spectrum of M (exact counts in the subclasses).
            m = obj.MetricMatrix;
            lam = eig(0.5 * (m + m.'));
            cutoff = obj.Tolerances.Rank * max(1.0, max(abs(lam)));
            p = sum(lam > cutoff);
            q = sum(lam < -cutoff);
            s = [p, q, obj.Dimensions - p - q];
        end

        % ------------------------------------------- optimal frame isometry (Newton)

        function r = getOptimalFrameIsometryViaNewtonCore(obj, frameA, frameB, euclideanFallback, properRotation)
            %GETOPTIMALFRAMEISOMETRYVIANEWTONCORE Metric polar factor of a map taking frameA to frameB.
            %   euclideanFallback is a function handle (A, B) -> R (Euclidean Procrustes). It
            %   guides the map between the metric complements, and it is the result (with the
            %   warning nuga:NumericalAccuracyWarning) when the Newton iteration fails.
            a = nuga.kernels.Utils.asMatrix(frameA);
            b = nuga.kernels.Utils.asMatrix(frameB);
            n = obj.Dimensions;
            obj.validateFramePair(a, b);
            if norm(b - a, 'fro') <= obj.Tolerances.Geometric * max(1.0, norm(a, 'fro'))
                r = eye(n);
                return;
            end

            metric = obj.MetricMatrix;
            if obj.IsDegenerate
                r = obj.optimalFrameIsometryDegenerate(a, b, properRotation);
                return;
            end

            try
                reciprocalA = obj.getReciprocalFrame(a);
                xa = b * (reciprocalA.' * metric);
                if size(a, 2) < n
                    euclideanMap = euclideanFallback(a, b);
                    [completion, flipNormal] = obj.tryMetricComplementCompletion(a, b, euclideanMap);
                    if ~isempty(completion)
                        x = xa + completion;
                        if properRotation && ~isempty(flipNormal) && ~(det(x) > 0.0)
                            x = x * obj.metricReflectionMatrix(flipNormal);
                        end
                    else
                        reciprocalB = obj.getReciprocalFrame(b);
                        projectorA = a * (reciprocalA.' * metric);
                        projectorB = b * (reciprocalB.' * metric);
                        identity = eye(n);
                        x = xa + (identity - projectorB) * euclideanMap * (identity - projectorA);
                    end
                else
                    x = xa;
                end
            catch ME
                % Python catches ValueError, LinAlgError and ArithmeticError
                if ~any(strcmp(ME.identifier, {'nuga:ValueError', 'nuga:LinAlgError', ...
                        'nuga:ZeroDivisionError', 'nuga:OverflowError'}))
                    rethrow(ME);
                end
                x = b * nuga.kernels.Utils.pinv(a);
            end

            polar = obj.nearestMetricIsometryByNewton(x);
            if isempty(polar)
                r = euclideanFallback(a, b);
                if ~obj.isMetricIsometry(r)
                    warning('nuga:NumericalAccuracyWarning', ['The metric-polar Newton iteration did not ' ...
                        'converge; returning the Euclidean optimal map, which is not a metric isometry ' ...
                        'of this space.']);
                end
                return;
            end
            if properRotation && obj.IsDefinite && ~(det(polar) > 0.0)
                r = obj.nearestDefiniteRotation(x);
                return;
            end
            r = polar;
        end

        function r = optimalFrameIsometryDegenerate(obj, a, b, properRotation)
            %OPTIMALFRAMEISOMETRYDEGENERATE Optimal frame isometry for a degenerate metric.
            %   In coordinates y = T*x that diagonalise the metric as diag(eta_N, 0), every
            %   metric isometry has the block form [A, 0; X, Y]: A is an isometry of the
            %   non-degenerate part and Y is any invertible map of the radical. A comes from the
            %   canonical space of the non-degenerate part, and [X, Y] is the minimum-norm
            %   correction of [0, I] that matches the radical coordinates, so the map is exact
            %   whenever an exact isometry exists.
            n = obj.Dimensions;
            metric = obj.MetricMatrix;
            rankTol = obj.Tolerances.Rank;
            [lam, vec] = nuga.kernels.Utils.eigh(0.5 * (metric + metric.'));
            keep = abs(lam) > rankTol * max(1.0, max(abs(lam)));
            root = sqrt(abs(lam(keep)));
            T = [root .* vec(:, keep).'; vec(:, ~keep).'];
            Tinv = [vec(:, keep) ./ root.', vec(:, ~keep)];
            m = sum(keep);                          % dimension of the non-degenerate part
            top = 1:m;
            low = m + 1:n;
            ya = T * a;
            yb = T * b;
            block = zeros(m, m);
            if m > 0
                sub = nuga.CanonicalQuadraticSpace.canonical(sign(lam(keep)), obj.Tolerances.setDimensions(m));
                if properRotation
                    block = sub.getOptimalFrameRotationMatrix(ya(top, :), yb(top, :));
                else
                    block = sub.getOptimalFrameIsometryMatrix(ya(top, :), yb(top, :));
                end
            end
            shift = yb(low, :) - ya(low, :);
            candidate = [zeros(n - m, m), eye(n - m)] + shift * nuga.QuadraticSpaceBase.relativePinv(ya, rankTol);
            Y = candidate(:, low);
            if ~(m == n || (cond(Y) < 1.0 / rankTol && (~properRotation || det(Y) > 0.0)))
                % Keep Y = I and fit X alone: always invertible and proper.
                candidate = [shift * nuga.QuadraticSpaceBase.relativePinv(ya(top, :), rankTol), eye(n - m)];
            end
            r = Tinv * [block, zeros(m, n - m); candidate] * T;
        end

        function [completion, flipNormal] = tryMetricComplementCompletion(obj, frameA, frameB, euclideanMap)
            %TRYMETRICCOMPLEMENTCOMPLETION Map between the metric complements of two frames ([] and [] when impossible).
            %   Returns the completion matrix and the normal (last positive, else last negative
            %   complement vector of frameA) used to flip the orientation.
            completion = [];
            flipNormal = [];
            complementA = obj.metricOrthonormalComplement(frameA);
            complementB = obj.metricOrthonormalComplement(frameB);
            if isempty(complementA) || isempty(complementB)
                return;
            end
            positiveA = complementA{1};
            negativeA = complementA{2};
            positiveB = complementB{1};
            negativeB = complementB{2};
            if size(positiveA, 2) ~= size(positiveB, 2) || size(negativeA, 2) ~= size(negativeB, 2)
                return;
            end
            n = obj.Dimensions;
            completion = zeros(n, n);
            if size(positiveA, 2) > 0
                u = nuga.QuadraticSpaceBase.nearestOrthogonalMatrix(positiveB.' * (euclideanMap * positiveA));
                completion = completion + positiveB * u * obj.getMetricWeightedColumnVectors(positiveA).';
                flipNormal = positiveA(:, end);
            end
            if size(negativeA, 2) > 0
                v = nuga.QuadraticSpaceBase.nearestOrthogonalMatrix(negativeB.' * (euclideanMap * negativeA));
                completion = completion - negativeB * v * obj.getMetricWeightedColumnVectors(negativeA).';
                if isempty(flipNormal)
                    flipNormal = negativeA(:, end);
                end
            end
        end

        function parts = metricOrthonormalComplement(obj, frame)
            %METRICORTHONORMALCOMPLEMENT {positive, negative} metric-orthonormal bases of the M-complement of a frame.
            %   Returns [] (Python None) when the frame is empty, spans the space, is rank
            %   deficient, or its complement contains a (numerically) null direction.
            parts = [];
            n = obj.Dimensions;
            k = size(frame, 2);
            if k == 0 || k >= n
                return;
            end
            [~, S, V] = svd(obj.getMetricWeightedColumnVectors(frame).');
            r = min(size(S));
            s = S(sub2ind(size(S), 1:r, 1:r));
            if ~(s(1) > 0.0) || ~(s(k) > obj.Tolerances.Rank * s(1))
                return;
            end
            m = n - k;
            complement = V(:, k + 1:end);
            [evals, evecs] = nuga.kernels.Utils.eigh(obj.getMetricGramMatrix(complement));
            vectors = complement * evecs;
            if m
                maxAbs = max(abs(evals));
            else
                maxAbs = 0.0;
            end
            if ~all(abs(evals) > obj.Tolerances.Rank * max(1.0, maxAbs))
                return;
            end
            vectors = vectors ./ sqrt(abs(evals)).';
            parts = {vectors(:, evals > 0.0), vectors(:, evals < 0.0)};
        end

        function h = metricReflectionMatrix(obj, w)
            %METRICREFLECTIONMATRIX I - (2 / <w, w>) w (M w)' (nuga:ZeroDivisionError for a null w, like Python).
            mw = obj.getMetricWeightedVector(w);
            ww = obj.innerProduct(w, w);
            if ww == 0.0
                error('nuga:ZeroDivisionError', 'float division by zero');
            end
            h = eye(obj.Dimensions) - (2.0 / ww) * (w(:) * mw(:).');
        end

        function r = nearestDefiniteRotation(obj, x)
            %NEARESTDEFINITEROTATION Nearest proper metric rotation in a definite metric (Cholesky + SVD).
            n = obj.Dimensions;
            if obj.IsPositiveDefinite
                sgn = 1.0;
            else
                sgn = -1.0;
            end
            [lower, failed] = chol(sgn * obj.MetricMatrix, 'lower');
            if failed
                error('nuga:LinAlgError', 'Matrix is not positive definite');   % numpy.linalg.cholesky
            end
            xTilde = (lower \ (x.' * lower)).';
            [u, ~, v] = svd(xTilde);
            correction = eye(n);
            if det(u * v.') < 0.0
                correction(n, n) = -1.0;
            end
            rotationTilde = u * correction * v.';
            r = lower.' \ (rotationTilde * lower.');
        end

        function q = nearestMetricIsometryByNewton(obj, x)
            %NEARESTMETRICISOMETRYBYNEWTON Scaled Newton iteration for the metric polar factor ([] when it fails).
            %   Q <- (mu*Q + M^-1 Q^-T M / mu) / 2 with determinant scaling until the scaling
            %   settles. An ill-conditioned isometry stalls at a rounding floor above the
            %   convergence tolerance: a stalled iterate, or the last of 30, is accepted when it
            %   passes isMetricIsometry. Fails on a singular or ill-conditioned iterate.
            maxIterations = 30;
            n = obj.Dimensions;
            metric = obj.MetricMatrix;
            metricInverse = obj.MetricMatrixInverse;
            q = double(x);
            previousDifference = Inf;
            scalingActive = true;
            identity = eye(n);
            for iteration = 0:maxIterations - 1
                if ~all(isfinite(q), 'all')   % scipy lu_factor(check_finite=True) raises ValueError
                    q = [];
                    return;
                end
                [L, U, P] = lu(q);
                pivots = abs(diag(U));
                if ~all(pivots > 0.0) || ~all(isfinite(pivots))
                    q = [];
                    return;
                end
                logAbsDet = sum(log(pivots));
                % lu_solve: requesting the second output keeps linsolve from warning
                [y, ~] = linsolve(L, P * identity, struct('LT', true));
                [qInverse, ~] = linsolve(U, y, struct('UT', true));
                qNorm = nuga.QuadraticSpaceBase.l1Norm(q);
                qInverseNorm = nuga.QuadraticSpaceBase.l1Norm(qInverse);
                if ~isfinite(qInverseNorm) || qNorm * qInverseNorm > 1.0 / nuga.kernels.Utils.MACHINE_EPSILON
                    q = [];
                    return;
                end
                adjointInverse = metricInverse * (qInverse.' * metric);
                mu = 1.0;
                if scalingActive
                    mu = nuga.kernels.Utils.csExp(-logAbsDet / n);
                    if ~isfinite(mu) || abs(mu - 1.0) <= obj.Tolerances.Equivalence
                        mu = 1.0;
                        scalingActive = false;
                    end
                end
                nxt = 0.5 * (mu * q + (1.0 / mu) * adjointInverse);
                difference = norm(nxt - q, 'fro');
                if ~isfinite(difference)
                    q = [];
                    return;
                end
                if difference <= obj.Tolerances.Convergence * max(1.0, norm(nxt, 'fro'))
                    q = nxt;
                    return;
                end
                stalled = difference >= previousDifference && iteration > 5;
                previousDifference = difference;
                q = nxt;
                if stalled
                    break;
                end
            end
            if ~obj.isMetricIsometry(q)
                q = [];
            end
        end

        % --------------------------------------------------------- Gram helpers

        function tf = gramMatchesMetric(obj, matrix, sign)
            %GRAMMATCHESMETRIC A' M A equals sign*M on the lower triangle within the metric check tolerance.
            n = obj.Dimensions;
            a = nuga.kernels.Utils.asMatrix(matrix);
            ma = obj.getMetricWeightedColumnVectors(a);
            norms = nuga.kernels.Utils.columnNorms(a);
            tol = obj.MetricCheckTolerance;
            mu = obj.MetricEntryScale;
            g = nuga.kernels.Utils.crossProduct(a, ma);
            expected = sign * obj.getMetricMatrix();
            bound = tol * max(abs(expected), mu * (norms(:) * norms(:).'), 'includenan');
            ok = abs(g - expected) <= bound;
            tf = all(ok(tril(true(n))));
        end

        function tf = checkColumnGram(obj, basisMatrix, pseudo)
            %CHECKCOLUMNGRAM Columns metric-orthogonal and of unit squared norm +-1 (or null, when pseudo).
            b = nuga.kernels.Utils.asMatrix(basisMatrix);
            k = size(b, 2);
            mb = obj.getMetricWeightedColumnVectors(b);
            norms = nuga.kernels.Utils.columnNorms(b);
            tol = obj.MetricCheckTolerance;
            mu = obj.MetricEntryScale;
            if k
                g = nuga.kernels.Utils.crossProduct(b, mb);
            else
                g = zeros(0, 0);
            end
            tf = false;
            for i = 1:k
                scale = mu * norms(i) * norms(i);
                gi = g(i, i);
                if pseudo
                    absG = abs(gi);
                    isNull = absG <= tol * scale;
                    isUnit = abs(absG - 1.0) <= tol * max(1.0, scale);
                    if ~isNull && ~isUnit
                        return;
                    end
                elseif ~(abs(gi - 1.0) <= tol * max(1.0, scale))
                    return;
                end
                for j = 1:i - 1
                    if ~(abs(g(i, j)) <= tol * mu * norms(i) * norms(j))
                        return;
                    end
                end
            end
            tf = true;
        end

        function tf = isIsometryInExpImageCore(obj, isometry, definite)
            %ISISOMETRYINEXPIMAGECORE Real-logarithm test of an isometry from its real Schur form.
            %   definite: det > 0. Otherwise: finite, positive determinant sign, no zero
            %   eigenvalue, and the negative real eigenvalues pair up (clusters of even size).
            n = obj.Dimensions;
            a = nuga.kernels.Utils.asMatrix(isometry);
            if ~isequal(size(a), [n, n])
                tf = false;
                return;
            end
            if definite
                tf = det(a) > 0.0;
                return;
            end
            tf = false;
            if ~all(isfinite(a), 'all')
                return;
            end
            aNorm = norm(a, 'fro');
            [t, ~] = nuga.kernels.Linalg.realSchur(a);
            sizes = nuga.kernels.Linalg.elementaryBlockSizes(t);
            determinantSign = 1;
            negatives = zeros(0, 1);
            offBlockSq = 0.0;
            k = 1;
            for b = 1:numel(sizes)
                last = k + sizes(b) - 1;
                offBlockSq = offBlockSq + sum(t(k:last, last + 1:end).^2, 'all');
                if sizes(b) == 1
                    lam = t(k, k);
                    if lam == 0.0
                        return;
                    end
                    if lam < 0.0
                        determinantSign = -determinantSign;
                        negatives(end + 1, 1) = lam; %#ok<AGROW>
                    end
                    k = last + 1;
                    continue;
                end
                ta = t(k, k);
                tb = t(k, k + 1);
                tc = t(k + 1, k);
                td = t(k + 1, k + 1);
                mid = 0.5 * (ta + td);
                half = 0.5 * (ta - td);
                disc = half * half + tb * tc;
                if disc < 0.0
                    k = last + 1;
                    continue;
                end
                root = sqrt(disc);
                for lam = [mid + root, mid - root]
                    if lam == 0.0
                        return;
                    end
                    if lam < 0.0
                        determinantSign = -determinantSign;
                        negatives(end + 1, 1) = lam; %#ok<AGROW>
                    end
                end
                k = last + 1;
            end
            if determinantSign < 0
                return;
            end
            if isempty(negatives)
                tf = true;
                return;
            end
            negatives = sort(negatives);
            defectTolerance = 4.0 * nthroot(nuga.kernels.Utils.MACHINE_EPSILON * aNorm * offBlockSq, 3);
            count = numel(negatives);
            start = 1;
            while start <= count
                e = start + 1;
                while e <= count && abs(negatives(e) - negatives(e - 1)) <= max( ...
                        obj.Tolerances.Geometric * max(1.0, abs(negatives(e))), defectTolerance)
                    e = e + 1;
                end
                if mod(e - start, 2) ~= 0
                    return;
                end
                start = e;
            end
            tf = true;
        end

        % ------------------------------------------------------- small helpers

        function a = squareMatrix(obj, matrix)
            %SQUAREMATRIX The matrix as doubles, or nuga:ValueError unless it is n x n.
            a = nuga.kernels.Utils.asMatrix(matrix);
            n = obj.Dimensions;
            if ~isequal(size(a), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the space dimensions.');
            end
        end

        function tf = framesAgree(obj, a, b)
            %FRAMESAGREE |B - A|_F <= Geometric * max(1, |A|_F).
            tf = norm(b - a, 'fro') <= obj.Tolerances.Geometric * max(1.0, norm(a, 'fro'));
        end
    end

    % =============================================== module-level helpers (static)
    methods (Static, Hidden)
        function r = nearestOrthogonalMatrix(matrix)
            %NEARESTORTHOGONALMATRIX U*V' of the SVD (polar factor).
            [u, ~, v] = svd(matrix);
            r = u * v.';
        end

        function x = relativePinv(a, rcond)
            %RELATIVEPINV Pseudo-inverse that drops singular values up to rcond*sigma_1.
            if isempty(a)
                x = zeros(size(a, 2), size(a, 1));
                return;
            end
            [u, s, v] = svd(a, 'econ');
            s = nuga.GrassmannSubspace.diagOf(s);
            keep = s > rcond * s(1);
            x = (v(:, keep) ./ s(keep).') * u(:, keep).';
        end

        function s = l1Norm(a)
            %L1NORM Largest absolute column sum (0 for an empty matrix; NaN propagates like NumPy).
            if isempty(a)
                s = 0.0;
                return;
            end
            s = max(sum(abs(a), 1), [], 'includenan');
        end

        function r = roundHalfEven(x)
            %ROUNDHALFEVEN Python round(): nearest integer, ties to even.
            r = round(x);
            if abs(x - fix(x)) == 0.5
                r = 2.0 * round(x / 2.0);
            end
        end
    end
end
