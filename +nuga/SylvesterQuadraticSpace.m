classdef SylvesterQuadraticSpace < nuga.QuadraticSpace
    %SYLVESTERQUADRATICSPACE A general symmetric metric M = Q*diag(s.*eta)*Q'.
    %   Port of SylvesterQuadraticSpace (spaces/sylvester.py, C# SylvesterQuadraticSpace):
    %   Q orthogonal, s > 0 the squared scalings and eta in {-1, 0, +1}^n the signature of
    %   the base nuga.CanonicalQuadraticSpace. The maps T = diag(sqrt(s))*Q' (to the base
    %   space) and T^-1 = Q*diag(1./sqrt(s)) (from it) carry every metric algorithm (exp,
    %   log, reflections, factorization, blade decomposition) to the diagonal base and back.
    %
    %   s = nuga.SylvesterQuadraticSpace.sylvester(M)                 from a symmetric matrix
    %   s = nuga.SylvesterQuadraticSpace.sylvester(M, tol)
    %   s = nuga.SylvesterQuadraticSpace.sylvester(base, Q)           base: CanonicalQuadraticSpace
    %   s = nuga.SylvesterQuadraticSpace.sylvester(base, s, Q[, tol])
    %   ... with an optional trailing 'Tolerances', t pair (Python keyword tolerances=).
    %   s = nuga.SylvesterQuadraticSpace.euclidean(n), .semiEuclidean(p, q), .minkowski(n),
    %       .lorentzian(n), .galilean(n), .antiEuclidean(n), .fromSignature(p, q, r), .diagonal(d)
    %
    %   MathNet Evd(Symmetric) is replaced by an ascending symmetric eigen-decomposition
    %   (nuga.kernels.Utils.eigh). SymmetricMultiply / SymmetricCongruence keep the C# lane
    %   order bit for bit. The eigenvector signs of Q (and its basis inside repeated
    %   eigenvalues) come from LAPACK and may differ from NumPy's; M does not.
    %
    %   Module helpers of spaces/sylvester.py are Static, Hidden methods: tol, isSquareOrthogonal,
    %   isPrefixAllPositive. MetricMatrixDeterminant is the row [sign, logAbs, value].
    %
    %   Example
    %     s = nuga.SylvesterQuadraticSpace.sylvester([2 1 0; 1 0 0; 0 0 3]);
    %     s.Signature                                        % the numbers of +, - and 0 directions
    %     s.innerProduct([1; 0; 0], [0; 1; 0])               % 1, the entry M(1, 2)
    %
    %   See also nuga.CanonicalQuadraticSpace, nuga.converters.SymmetricToInertiaConverter.

    properties (SetAccess = protected)
        BaseMetricSpace             % nuga.CanonicalQuadraticSpace with the signature eta
        OrthogonalFrame             % Q
        SquaredScalingVector        % s (column)
    end

    properties (Dependent)
        CanonicalSpace              % the canonical space of the signature (same as BaseMetricSpace)
        IsUnitScaling               % all |s_i - 1| <= Zero
    end

    % Python abstract properties of QuadraticSpaceBase (Abstract in nuga.QuadraticSpaceBase).
    properties (Dependent, SetAccess = protected)
        MetricMatrixKind            % QuadraticSpaceMetricMatrixKind.SYMMETRIC
        MetricMatrix                % M
        MetricMatrixInverse         % M^-1, or the pseudo-inverse for a degenerate metric
        MetricMatrixDeterminant     % [sign, logAbs, value]: base determinant times prod(s)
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

    properties (Hidden, Dependent)
        CanonicalPattern            % Python _canonical_pattern: row of +-1/0, or [] (None)
    end

    % Python private fields
    properties (Hidden, SetAccess = protected)
        ToBase                      % _to_base = diag(sqrt(s))*Q'
        FromBase                    % _from_base = Q*diag(1./sqrt(s))
        ToBaseT                     % _to_base_t
        FromBaseT                   % _from_base_t
        Metric                      % _metric
        Inverse                     % _inverse
    end

    properties (Hidden, Transient, SetAccess = protected)
        IsDiagonalInternal = []     % _is_diagonal cache ([] = None)
        IsUnitScalingInternal = []  % _is_unit_scaling cache
        PatternComputed = false     % _pattern_computed
        Pattern = []                % _pattern
        MctComputed = false         % _mct_computed
        Mct = []                    % _mct
    end

    % ============================================================== factories
    methods (Static)
        function space = euclidean(dimensions, tolerances)
            %EUCLIDEAN Euclidean base, Q = I, s = 1.
            if nargin < 2, tolerances = []; end
            space = nuga.SylvesterQuadraticSpace.wrap(nuga.CanonicalQuadraticSpace.euclidean(dimensions), tolerances);
        end

        function space = semiEuclidean(p, q, tolerances)
            %SEMIEUCLIDEAN Base semiEuclidean(p, q), Q = I, s = 1.
            if nargin < 3, tolerances = []; end
            if p < 1 || q < 1
                error('nuga:ValueError', ['p and q must be at least 1 (use euclidean/antiEuclidean ' ...
                    'for a definite metric).']);
            end
            space = nuga.SylvesterQuadraticSpace.wrap(nuga.CanonicalQuadraticSpace.semiEuclidean(p, q), tolerances);
        end

        function space = minkowski(dimensions, tolerances)
            %MINKOWSKI Base minkowski(n), Q = I, s = 1.
            if nargin < 2, tolerances = []; end
            space = nuga.SylvesterQuadraticSpace.wrap(nuga.CanonicalQuadraticSpace.minkowski(dimensions), tolerances);
        end

        function space = lorentzian(dimensions, tolerances)
            %LORENTZIAN Base lorentzian(n), Q = I, s = 1.
            if nargin < 2, tolerances = []; end
            space = nuga.SylvesterQuadraticSpace.wrap(nuga.CanonicalQuadraticSpace.lorentzian(dimensions), tolerances);
        end

        function space = galilean(dimensions, tolerances)
            %GALILEAN Base galilean(n), Q = I, s = 1.
            if nargin < 2, tolerances = []; end
            space = nuga.SylvesterQuadraticSpace.wrap(nuga.CanonicalQuadraticSpace.galilean(dimensions), tolerances);
        end

        function space = antiEuclidean(dimensions, tolerances)
            %ANTIEUCLIDEAN Base antiEuclidean(n), Q = I, s = 1.
            if nargin < 2, tolerances = []; end
            space = nuga.SylvesterQuadraticSpace.wrap(nuga.CanonicalQuadraticSpace.antiEuclidean(dimensions), tolerances);
        end

        function space = fromSignature(p, q, r, tolerances)
            %FROMSIGNATURE Base fromSignature(p, q, r), Q = I, s = 1 (r default 0).
            if nargin < 3, r = 0; end
            if nargin < 4, tolerances = []; end
            space = nuga.SylvesterQuadraticSpace.wrap(nuga.CanonicalQuadraticSpace.fromSignature(p, q, r), tolerances);
        end

        function space = diagonal(metricMatrixDiagonal, tolerances)
            %DIAGONAL Diagonal space with M = diag(d).
            %   Deviation from C# (as NuGApy): the signs go to the canonical base and |d| (1 on
            %   zero entries) to the scaling vector, so M = diag(s.*eta) = diag(d) exactly; for
            %   d in {-1, 0, +1} the result is identical to C#.
            if nargin < 2, tolerances = []; end
            d = nuga.CanonicalQuadraticSpace.ravel(metricMatrixDiagonal);
            if ~all(isfinite(d))
                error('nuga:ValueError', 'Metric diagonal entries must be finite.');
            end
            n = numel(d);
            eta = sign(d);
            scaling = abs(d);
            scaling(d == 0.0) = 1.0;
            base = nuga.CanonicalQuadraticSpace.canonical(eta);
            if isempty(tolerances)
                tol = base.Tolerances;
            else
                tol = nuga.SylvesterQuadraticSpace.tol(n, tolerances);
            end
            if all(scaling == 1.0)
                space = nuga.SylvesterQuadraticSpace.wrap(base, tolerances);
                return;
            end
            space = nuga.SylvesterQuadraticSpace(nuga.CanonicalQuadraticSpace.canonical(eta, tol), scaling, eye(n), tol);
        end

        function space = sylvester(varargin)
            %SYLVESTER sylvester(M[, tol]), sylvester(base, Q) or sylvester(base, s, Q[, tol]).
            %   An optional trailing 'Tolerances', t pair is Python's keyword tolerances=.
            [args, tolerances] = nuga.SylvesterQuadraticSpace.splitTolerances(varargin);
            if ~isempty(args) && isa(args{1}, 'nuga.CanonicalQuadraticSpace')
                base = args{1};
                if numel(args) == 2
                    n = base.Dimensions;
                    if isempty(tolerances)
                        tol = base.Tolerances;
                    else
                        tol = nuga.SylvesterQuadraticSpace.tol(n, tolerances);
                    end
                    space = nuga.SylvesterQuadraticSpace(base, ones(n, 1), nuga.kernels.Utils.asMatrix(args{2}), tol);
                    return;
                end
                if numel(args) < 3
                    error('nuga:IndexError', 'tuple index out of range');
                end
                s = args{2};
                q = args{3};
                if numel(args) > 3
                    tol = args{4};
                else
                    tol = tolerances;
                end
                space = nuga.SylvesterQuadraticSpace(base, double(s), nuga.kernels.Utils.asMatrix(q), ...
                    nuga.SylvesterQuadraticSpace.tol(base.Dimensions, tol));
                return;
            end
            if isempty(args)
                error('nuga:IndexError', 'tuple index out of range');
            end
            m = nuga.kernels.Utils.asMatrix(args{1});
            if numel(args) > 1
                tol = args{2};
            else
                tol = tolerances;
            end
            space = nuga.SylvesterQuadraticSpace.fromMetricMatrix(m, nuga.SylvesterQuadraticSpace.tol(size(m, 1), tol));
        end
    end

    methods (Static, Hidden)
        function space = wrap(base, tolerances)
            %WRAP Sylvester space of a canonical base with s = 1 and Q = I (Python _wrap).
            if nargin < 2, tolerances = []; end
            n = base.Dimensions;
            if isempty(tolerances)
                tol = base.Tolerances;
            else
                tol = nuga.SylvesterQuadraticSpace.tol(n, tolerances);
            end
            space = nuga.SylvesterQuadraticSpace(base, ones(n, 1), eye(n), tol);
        end

        function space = fromMetricMatrix(metricMatrix, tolerances)
            %FROMMETRICMATRIX Sylvester decomposition of a finite symmetric matrix (Python _from_metric_matrix).
            m = double(metricMatrix);
            n = size(m, 1);
            if ~isequal(size(m), [n, n]) || ~all(isfinite(m), 'all')
                error('nuga:ValueError', 'Metric matrix must be a finite square matrix.');
            end
            sym = nuga.kernels.Utils.symmetrize(m);
            [eigenvalues, frame] = nuga.kernels.Utils.eigh(sym);
            if n
                maxAbs = max(abs(eigenvalues));
            else
                maxAbs = 0.0;
            end
            if ~isfinite(maxAbs)
                error('nuga:RuntimeError', 'Spectral decomposition produced non-finite eigenvalues.');
            end
            threshold = tolerances.Zero * maxAbs;
            eigenvalues(abs(eigenvalues) <= threshold) = 0.0;
            if ~nuga.SylvesterQuadraticSpace.isSquareOrthogonal(frame, tolerances.Zero)
                newQ = zeros(n, n);
                i = 1;
                while i <= n
                    j = i + 1;
                    while j <= n && abs(eigenvalues(j) - eigenvalues(i)) <= threshold
                        j = j + 1;
                    end
                    if j - i == 1
                        newQ(:, i) = frame(:, i) / norm(frame(:, i));
                    else
                        [qq, ~] = qr(frame(:, i:j - 1), 'econ');
                        newQ(:, i:j - 1) = qq(:, 1:j - i);
                    end
                    i = j;
                end
                frame = newQ;
            end
            % Fix the free sign of every eigenvector: its largest entry is positive.
            [~, r] = max(abs(frame), [], 1);
            flip = sign(frame(sub2ind([n, n], r, 1:n)));
            frame = frame .* flip;
            signature = sign(eigenvalues);
            signature(eigenvalues == 0.0) = 0.0;
            scaling = abs(eigenvalues);
            scaling(eigenvalues == 0.0) = 1.0;
            base = nuga.CanonicalQuadraticSpace.canonical(signature, tolerances);
            space = nuga.SylvesterQuadraticSpace(base, scaling, frame, tolerances);
        end
    end

    % =========================================================== construction
    methods
        function obj = SylvesterQuadraticSpace(baseMetricSpace, squaredScalingVector, orthogonalFrame, tolerances)
            %SYLVESTERQUADRATICSPACE Space of a canonical base, squared scalings s > 0, an orthogonal Q and tolerances.
            if isempty(baseMetricSpace) || nuga.SylvesterQuadraticSpace.isNone(squaredScalingVector) || ...
                    nuga.SylvesterQuadraticSpace.isNone(orthogonalFrame)
                error('nuga:ValueError', 'Arguments must not be None.');
            end
            n = baseMetricSpace.Dimensions;
            obj@nuga.QuadraticSpace(n, tolerances);
            q = nuga.kernels.Utils.asMatrix(orthogonalFrame);
            s = nuga.CanonicalQuadraticSpace.ravel(squaredScalingVector);
            if ~isequal(size(q), [n, n])
                error('nuga:ValueError', 'orthogonalFrame must be the same dimension as base metric space');
            end
            if ~nuga.SylvesterQuadraticSpace.isSquareOrthogonal(q, obj.Tolerances.Zero)
                error('nuga:ValueError', 'orthogonalFrame must be an orthogonal matrix');
            end
            if numel(s) ~= n
                error('nuga:ValueError', 'squaredScalingVector must be the same dimension as base metric space');
            end
            if any(~(s > 0.0)) || any(~isfinite(s))
                error('nuga:ValueError', 'elements of squaredScalingVector must be finite and strictly positive');
            end
            obj.BaseMetricSpace = baseMetricSpace;
            obj.OrthogonalFrame = q;
            obj.SquaredScalingVector = s;
            sv = sqrt(s);
            obj.ToBase = sv .* q.';
            obj.FromBase = q .* (1.0 ./ sv).';
            obj.ToBaseT = obj.ToBase.';
            obj.FromBaseT = obj.FromBase.';
            eta = baseMetricSpace.Eta;
            metricDiag = s .* eta;
            inverseDiag = eta ./ s;
            inverseDiag(eta == 0.0) = 0.0;
            obj.Metric = nuga.kernels.Utils.symmetricCongruenceLane(q, metricDiag);
            obj.Inverse = nuga.kernels.Utils.symmetricCongruenceLane(q, inverseDiag);
            obj.IsDiagonalInternal = [];
            obj.IsUnitScalingInternal = [];
            obj.PatternComputed = false;
            obj.Pattern = [];
            obj.MctComputed = false;
            obj.Mct = [];
        end

        function s = toString(obj)
            %TOSTRING Text form (Python repr), e.g. 'SylvesterQuadraticSpace(n=4, eta=[1.0, 1.0, 1.0, -1.0])' with a Greek eta.
            parts = arrayfun(@nuga.PlaneExponential.pyFloatRepr, obj.BaseMetricSpace.Eta, 'UniformOutput', false);
            s = sprintf('SylvesterQuadraticSpace(n=%d, %s=[%s])', obj.Dimensions, char(951), strjoin(parts(:).', ', '));
        end

        function disp(obj)
            %DISP One line of text, as NuGApy prints the object.
            fprintf('  %s\n', obj.toString());
        end

        % ------------------------------------------------------------ properties

        function k = get.MetricMatrixKind(obj) %#ok<MANU>
            k = nuga.QuadraticSpaceMetricMatrixKind.SYMMETRIC;
        end

        function m = get.MetricMatrix(obj)
            m = obj.Metric;
        end

        function m = get.MetricMatrixInverse(obj)
            m = obj.Inverse;
        end

        function d = get.MetricMatrixDeterminant(obj)
            % Base determinant times prod(s), as [sign, logAbs, value].
            base = obj.BaseMetricSpace.MetricMatrixDeterminant;
            det = nuga.kernels.DeterminantData.fromProduct([base(3); obj.SquaredScalingVector(:)]);
            d = det.toRow();
        end

        function c = get.CanonicalSpace(obj)
            c = obj.BaseMetricSpace;
        end

        function tf = get.IsUnitScaling(obj)
            if isempty(obj.IsUnitScalingInternal)
                obj.IsUnitScalingInternal = all(abs(obj.SquaredScalingVector - 1.0) <= obj.Tolerances.Zero);
            end
            tf = obj.IsUnitScalingInternal;
        end

        function pattern = get.CanonicalPattern(obj)
            if obj.PatternComputed
                pattern = obj.Pattern;
                return;
            end
            pattern = [];
            if obj.IsDiagonal
                d = diag(obj.Metric).';
                rounded = min(max(round(d), -1.0), 1.0);
                if all(abs(d - rounded) <= obj.Tolerances.Zero * max(1.0, obj.Dimensions))
                    pattern = rounded;
                end
            end
            obj.Pattern = pattern;
            obj.PatternComputed = true;
        end

        function tf = get.IsPositiveDefinite(obj)
            tf = obj.BaseMetricSpace.IsPositiveDefinite;
        end

        function tf = get.IsNegativeDefinite(obj)
            tf = obj.BaseMetricSpace.IsNegativeDefinite;
        end

        function tf = get.IsDefinite(obj)
            tf = obj.BaseMetricSpace.IsDefinite;
        end

        function tf = get.IsPseudoEuclidean(obj)
            tf = obj.BaseMetricSpace.IsPseudoEuclidean;
        end

        function tf = get.IsEuclidean(obj)
            tf = obj.BaseMetricSpace.IsEuclidean && obj.IsUnitScaling;
        end

        function tf = get.IsGalilean(obj)
            p = obj.CanonicalPattern;
            tf = ~isempty(p) && p(end) == 0 && nuga.SylvesterQuadraticSpace.isPrefixAllPositive(p);
        end

        function tf = get.IsMinkowski(obj)
            p = obj.CanonicalPattern;
            tf = ~isempty(p) && p(end) == -1 && nuga.SylvesterQuadraticSpace.isPrefixAllPositive(p);
        end

        function tf = get.IsCanonical(obj)
            tf = ~isempty(obj.CanonicalPattern);
        end

        function tf = get.IsDiagonal(obj)
            if isempty(obj.IsDiagonalInternal)
                obj.IsDiagonalInternal = obj.computeIsDiagonal();
            end
            tf = obj.IsDiagonalInternal;
        end

        % ------------------------------------------------------------------ maps

        function c = toCanonicalSpace(obj)
            %TOCANONICALSPACE The canonical (signature) space of this metric: BaseMetricSpace.
            c = obj.BaseMetricSpace;
        end

        function y = mapVectorToCanonical(obj, v)
            %MAPVECTORTOCANONICAL mapVectorToBaseSpace, under the name used by the Witt space.
            y = obj.mapVectorToBaseSpace(v);
        end

        function y = mapVectorFromCanonical(obj, v)
            %MAPVECTORFROMCANONICAL mapVectorFromBaseSpace, under the name used by the Witt space.
            y = obj.mapVectorFromBaseSpace(v);
        end

        function y = mapColumnVectorsToCanonical(obj, columns)
            %MAPCOLUMNVECTORSTOCANONICAL mapColumnVectorsToBaseSpace, under the Witt space's name.
            y = obj.mapColumnVectorsToBaseSpace(columns);
        end

        function y = mapColumnVectorsFromCanonical(obj, columns)
            %MAPCOLUMNVECTORSFROMCANONICAL mapColumnVectorsFromBaseSpace, under the Witt space's name.
            y = obj.mapColumnVectorsFromBaseSpace(columns);
        end

        function y = mapVectorToBaseSpace(obj, v)
            %MAPVECTORTOBASESPACE T*v with T = diag(sqrt(s))*Q'.
            y = nuga.SylvesterQuadraticSpace.matmul(obj.ToBase, nuga.kernels.Utils.asVector(v));
        end

        function y = mapVectorFromBaseSpace(obj, v)
            %MAPVECTORFROMBASESPACE T^-1*v with T^-1 = Q*diag(1./sqrt(s)).
            y = nuga.SylvesterQuadraticSpace.matmul(obj.FromBase, nuga.kernels.Utils.asVector(v));
        end

        function y = mapColumnVectorsToBaseSpace(obj, v)
            %MAPCOLUMNVECTORSTOBASESPACE T*X.
            y = nuga.SylvesterQuadraticSpace.matmul(obj.ToBase, nuga.kernels.Utils.asMatrix(v));
        end

        function y = mapColumnVectorsFromBaseSpace(obj, v)
            %MAPCOLUMNVECTORSFROMBASESPACE T^-1*X.
            y = nuga.SylvesterQuadraticSpace.matmul(obj.FromBase, nuga.kernels.Utils.asMatrix(v));
        end

        function y = mapOperatorToBaseSpace(obj, m)
            %MAPOPERATORTOBASESPACE T*A*T^-1.
            y = nuga.SylvesterQuadraticSpace.matmul(nuga.SylvesterQuadraticSpace.matmul(obj.ToBase, ...
                nuga.kernels.Utils.asMatrix(m)), obj.FromBase);
        end

        function y = mapOperatorFromBaseSpace(obj, m)
            %MAPOPERATORFROMBASESPACE T^-1*A*T.
            y = nuga.SylvesterQuadraticSpace.matmul(nuga.SylvesterQuadraticSpace.matmul(obj.FromBase, ...
                nuga.kernels.Utils.asMatrix(m)), obj.ToBase);
        end

        function y = mapBilinearFormToBaseSpace(obj, m)
            %MAPBILINEARFORMTOBASESPACE T^-T*B*T^-1.
            y = nuga.SylvesterQuadraticSpace.matmul(nuga.SylvesterQuadraticSpace.matmul(obj.FromBaseT, ...
                nuga.kernels.Utils.asMatrix(m)), obj.FromBase);
        end

        function y = mapBilinearFormFromBaseSpace(obj, m)
            %MAPBILINEARFORMFROMBASESPACE T'*B*T.
            y = nuga.SylvesterQuadraticSpace.matmul(nuga.SylvesterQuadraticSpace.matmul(obj.ToBaseT, ...
                nuga.kernels.Utils.asMatrix(m)), obj.ToBase);
        end

        function y = mapBivectorToBaseSpace(obj, b)
            %MAPBIVECTORTOBASESPACE T*C*T'.
            y = nuga.SylvesterQuadraticSpace.matmul(nuga.SylvesterQuadraticSpace.matmul(obj.ToBase, ...
                nuga.kernels.Utils.asMatrix(b)), obj.ToBaseT);
        end

        function y = mapBivectorFromBaseSpace(obj, b)
            %MAPBIVECTORFROMBASESPACE T^-1*C*T^-T.
            y = nuga.SylvesterQuadraticSpace.matmul(nuga.SylvesterQuadraticSpace.matmul(obj.FromBase, ...
                nuga.kernels.Utils.asMatrix(b)), obj.FromBaseT);
        end

        function y = mapToDiagonal(obj, x)
            %MAPTODIAGONAL mapVectorToBaseSpace for a vector, mapColumnVectorsToBaseSpace for a matrix.
            if isvector(x) && ~isscalar(x)
                y = obj.mapVectorToBaseSpace(x);
            else
                y = obj.mapColumnVectorsToBaseSpace(x);
            end
        end

        function y = mapFromDiagonal(obj, x)
            %MAPFROMDIAGONAL mapVectorFromBaseSpace for a vector, mapColumnVectorsFromBaseSpace for a matrix.
            if isvector(x) && ~isscalar(x)
                y = obj.mapVectorFromBaseSpace(x);
            else
                y = obj.mapColumnVectorsFromBaseSpace(x);
            end
        end

        % ---------------------------------------------------------------- metric

        function t = getMetricCoordinateTransform(obj)
            %GETMETRICCOORDINATETRANSFORM The base transform times T for a positive-definite metric, otherwise [] (None).
            if ~obj.MctComputed
                diagTransform = obj.BaseMetricSpace.getMetricCoordinateTransform();
                if ~isempty(diagTransform)
                    obj.Mct = diagTransform * obj.ToBase;
                end
                obj.MctComputed = true;
            end
            t = obj.Mct;
        end

        function tf = isIsometryInExpImage(obj, isometry)
            %ISISOMETRYINEXPIMAGE Exp-image test of the base space on T*A*T^-1.
            tf = obj.BaseMetricSpace.isIsometryInExpImage(obj.mapOperatorToBaseSpace(isometry));
        end

        function r = expOfIsometryGeneratorCore(obj, generator)
            %EXPOFISOMETRYGENERATORCORE T^-1*exp(T*L*T^-1)*T through the base space.
            if nuga.SylvesterQuadraticSpace.isNone(generator)
                error('nuga:ValueError', 'generator');
            end
            r = obj.mapOperatorFromBaseSpace(obj.BaseMetricSpace.expOfGeneratorCore(obj.mapOperatorToBaseSpace(generator)));
        end

        function tf = isValid(obj)
            %ISVALID Valid base, finite M and M symmetric to Zero relative accuracy.
            m = obj.Metric;
            tf = obj.BaseMetricSpace.isValid() && all(isfinite(m), 'all') && ...
                nuga.kernels.Utils.maxAbs(m - m.') <= obj.Tolerances.Zero * max(1.0, nuga.kernels.Utils.maxAbs(m));
        end

        function tf = isSameMetric(obj, metric)
            %ISSAMEMETRIC True for a quadratic space whose metric matrix agrees to Equivalence relative accuracy.
            if nuga.CanonicalQuadraticSpace.isSameHandle(metric, obj)
                tf = true;
                return;
            end
            if ~isa(metric, 'nuga.QuadraticSpace') || metric.Dimensions ~= obj.Dimensions
                tf = false;
                return;
            end
            a = obj.Metric;
            b = double(metric.MetricMatrix);
            maxDiff = nuga.kernels.Utils.maxAbs(a - b);
            maxAbs = max(nuga.kernels.Utils.maxAbs(a), nuga.kernels.Utils.maxAbs(b));
            tf = maxDiff <= obj.Tolerances.Equivalence * max(1.0, maxAbs);
        end

        function x = metricMatrixItem(obj, i, j)
            %METRICMATRIXITEM Entry (i, j) of M (1-based).
            n = obj.Dimensions;
            if ~(1 <= i && i <= n)
                error('nuga:IndexError', 'index %d is out of bounds for axis 0 with size %d', i, n);
            end
            if ~(1 <= j && j <= n)
                error('nuga:IndexError', 'index %d is out of bounds for axis 1 with size %d', j, n);
            end
            x = obj.Metric(i, j);
        end

        function x = metricMatrixDiagonalItem(obj, i)
            %METRICMATRIXDIAGONALITEM M(i, i) (1-based).
            n = obj.Dimensions;
            if ~(1 <= i && i <= n)
                error('nuga:IndexError', 'index %d is out of bounds for axis 0 with size %d', i, n);
            end
            x = obj.Metric(i, i);
        end

        function d = getMetricMatrixDiagonal(obj)
            %GETMETRICMATRIXDIAGONAL Diagonal of M (column).
            d = diag(obj.Metric);
        end

        function w = getMetricWeightedVector(obj, vector)
            %GETMETRICWEIGHTEDVECTOR M*v in the fixed lane order (SymmetricMultiply).
            if nuga.SylvesterQuadraticSpace.isNone(vector)
                error('nuga:ValueError', 'vector');
            end
            v = nuga.kernels.Utils.asVector(vector);
            if numel(v) ~= obj.Dimensions
                error('nuga:ValueError', 'Vector dimension mismatch.');
            end
            w = nuga.kernels.Utils.symmetricMultiply(obj.Metric, v);
        end

        function w = getMetricWeightedColumnVectors(obj, columnVectorMatrix)
            %GETMETRICWEIGHTEDCOLUMNVECTORS M*X in the fixed lane order (SymmetricMultiply).
            if nuga.SylvesterQuadraticSpace.isNone(columnVectorMatrix)
                error('nuga:ValueError', 'columnVectorMatrix');
            end
            x = nuga.kernels.Utils.asMatrix(columnVectorMatrix);
            n = obj.Dimensions;
            if size(x, 1) ~= n
                error('nuga:ValueError', 'Matrix row count (%d) must match metric dimensions (%d).', size(x, 1), n);
            end
            if size(x, 2) == 0
                w = zeros(n, 0);
                return;
            end
            w = nuga.kernels.Utils.symmetricMultiply(obj.Metric, x);
        end

        function s = normSquared(obj, v)
            %NORMSQUARED innerProduct(v, v).
            s = obj.innerProduct(v, v);
        end

        function s = innerProduct(obj, u, v)
            %INNERPRODUCT Dot(u, M*v) in the fixed lane order.
            [ua, va] = obj.checkPair(u, v);
            s = nuga.kernels.Utils.dot(ua, nuga.kernels.Utils.symmetricMultiply(obj.Metric, va));
        end

        function s = distanceSquared(obj, u, v)
            %DISTANCESQUARED Dot(w, M*w) with w = u - v, in the fixed lane order.
            [ua, va] = obj.checkPair(u, v);
            w = ua - va;
            s = nuga.kernels.Utils.dot(w, nuga.kernels.Utils.symmetricMultiply(obj.Metric, w));
        end

        % -------------------------------------------------------------- elements

        function s = scalar(obj, weight)
            %SCALAR Grade-0 SylvesterSubspace of a weight (default 1).
            if nargin < 2 || isempty(weight)
                weight = 1.0;
            end
            s = feval(obj.subspaceType(), obj, zeros(obj.Dimensions, 0), weight, true);
        end

        function s = pseudoscalar(obj, weight)
            %PSEUDOSCALAR Grade-n SylvesterSubspace of a weight (default 1).
            if nargin < 2 || isempty(weight)
                weight = 1.0;
            end
            s = feval(obj.subspaceType(), obj, eye(obj.Dimensions), weight, true);
        end

        function b = bivectorFromCoefficientsMatrix(obj, coefficientMatrix)
            %BIVECTORFROMCOEFFICIENTSMATRIX SylvesterBivector of a coefficient matrix.
            b = nuga.SylvesterBivector(obj, coefficientMatrix);
        end

        function s = similitude(obj, normalVectors, scalingFactor)
            %SIMILITUDE SylvesterSimilitude from reflection normals (columns) and a scaling factor (default 1).
            if nargin < 3 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            s = nuga.SylvesterSimilitude(obj, normalVectors, scalingFactor);
        end

        % ------------------------------------------------------------ generators

        function c = bivectorCoefficientsFromIsometryGeneratorMatrix(obj, bivector)
            %BIVECTORCOEFFICIENTSFROMISOMETRYGENERATORMATRIX Through the base space.
            c = obj.mapBivectorFromBaseSpace(obj.BaseMetricSpace.bivectorCoefficientsFromIsometryGeneratorMatrix( ...
                obj.mapOperatorToBaseSpace(bivector)));
        end

        function l = bivectorIsometryGeneratorMatrixFromRotorMatrix(obj, rotor)
            %BIVECTORISOMETRYGENERATORMATRIXFROMROTORMATRIX Through the base space.
            l = obj.mapOperatorFromBaseSpace(obj.BaseMetricSpace.bivectorIsometryGeneratorMatrixFromRotorMatrix( ...
                obj.mapOperatorToBaseSpace(rotor)));
        end

        function l = bivectorIsometryGeneratorFromCoefficientsMatrix(obj, bivector)
            %BIVECTORISOMETRYGENERATORFROMCOEFFICIENTSMATRIX L = C*M.
            l = nuga.SylvesterQuadraticSpace.matmul(nuga.kernels.Utils.asMatrix(bivector), obj.Metric);
        end

        % ----------------------------------------------------------- similitudes

        function s = similitudeFromBivectorIsometryGeneratorMatrix(obj, bivector)
            %SIMILITUDEFROMBIVECTORISOMETRYGENERATORMATRIX exp of a metric-skew generator L (through the base space).
            if nuga.SylvesterQuadraticSpace.isNone(bivector)
                error('nuga:ValueError', 'bivector');
            end
            l = nuga.kernels.Utils.asMatrix(bivector);
            n = obj.Dimensions;
            if ~isequal(size(l), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the metric space dimensions.');
            end
            if ~obj.isMetricSkewSymmetric(l)
                error('nuga:ValueError', 'Matrix is not a bivector isometry generator (metric skew-symmetric) of this space.');
            end
            canonRotor = obj.BaseMetricSpace.expOfGeneratorCore(obj.mapOperatorToBaseSpace(l));
            s = obj.fromBaseSimilitude(obj.BaseMetricSpace.similitudeFromIsometryCore(canonRotor, 1.0));
        end

        function s = similitudeFromBivectorCoefficientsMatrix(obj, bivector)
            %SIMILITUDEFROMBIVECTORCOEFFICIENTSMATRIX exp of the generator C*M (through the base space).
            if nuga.SylvesterQuadraticSpace.isNone(bivector)
                error('nuga:ValueError', 'bivector');
            end
            c = nuga.kernels.Utils.asMatrix(bivector);
            n = obj.Dimensions;
            if ~isequal(size(c), [n, n])
                error('nuga:ValueError', 'Bivector matrix must match the space dimensions.');
            end
            if ~nuga.kernels.Utils.isNearSkewSymmetric(c, obj.Tolerances.Zero)
                error('nuga:ValueError', 'Input matrix is not skew-symmetric');
            end
            c = nuga.kernels.Linalg.enforceSkewSymmetry(c);
            generator = obj.bivectorIsometryGeneratorFromCoefficientsMatrix(c);
            canonRotor = obj.BaseMetricSpace.expOfGeneratorCore(obj.mapOperatorToBaseSpace(generator));
            s = obj.fromBaseSimilitude(obj.BaseMetricSpace.similitudeFromIsometryCore(canonRotor, 1.0));
        end

        function s = similitudeFromIsometryMatrix(obj, matrix, scalingFactor)
            %SIMILITUDEFROMISOMETRYMATRIX Similitude of a metric isometry and a finite scaling factor.
            if nuga.SylvesterQuadraticSpace.isNone(matrix)
                error('nuga:ValueError', 'matrix');
            end
            a = nuga.kernels.Utils.asMatrix(matrix);
            n = obj.Dimensions;
            if ~isequal(size(a), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the metric space dimensions.');
            end
            if ~isfinite(scalingFactor)
                error('nuga:ValueError', 'Scaling factor must be finite.');
            end
            if ~obj.isMetricIsometry(a)
                error('nuga:ValueError', 'Matrix is not a metric isometry of this space.');
            end
            s = obj.fromBaseSimilitude(obj.BaseMetricSpace.similitudeFromIsometryCore( ...
                obj.mapOperatorToBaseSpace(a), scalingFactor));
        end

        function result = getInvariantEigenspaces(obj, linearMap)
            %GETINVARIANTEIGENSPACES Same as getGeneralizedEigenspaces.
            result = obj.getGeneralizedEigenspaces(linearMap);
        end

        % ----------------------------------------------------- orthogonal bases

        function b = getMetricOrthogonalBasis(obj, basisVectors)
            %GETMETRICORTHOGONALBASIS Same span with a diagonal metric Gram matrix (eigenvectors of the Gram matrix).
            bm = nuga.kernels.Utils.asMatrix(basisVectors);
            canon = obj.mapColumnVectorsToBaseSpace(bm);
            gram = canon.' * obj.BaseMetricSpace.getMetricWeightedColumnVectors(canon);
            [~, w] = nuga.kernels.Utils.eigh(nuga.kernels.Utils.symmetrize(gram));
            b = bm * w;
        end

        function b = getMetricOrthogonalBasisViaMgs(obj, basisVectors)
            %GETMETRICORTHOGONALBASISVIAMGS Metric modified Gram-Schmidt (two passes) in the base space.
            u = obj.mapColumnVectorsToBaseSpace(basisVectors);
            d = double(obj.BaseMetricSpace.MetricMatrixDiagonal);
            k = size(u, 2);
            rows = size(u, 1);
            zero = obj.Tolerances.Zero;
            for p = 0:1
                for i = 1:k
                    ui = u(:, i);
                    uMu = 0.0;
                    for r = 1:rows
                        uMu = uMu + ui(r) * d(r) * ui(r);
                    end
                    if p == 0 && abs(uMu) < zero
                        error('nuga:RuntimeError', ['Encountered a null (isotropic) vector. Metric Gram-Schmidt ' ...
                            'cannot proceed in this indefinite metric.']);
                    end
                    if abs(uMu) < zero
                        continue;
                    end
                    for j = i + 1:k
                        uMv = 0.0;
                        for r = 1:rows
                            uMv = uMv + ui(r) * d(r) * u(r, j);
                        end
                        u(:, j) = u(:, j) - ui * (uMv / uMu);
                    end
                end
            end
            b = obj.mapColumnVectorsFromBaseSpace(u);
        end

        % ---------------------------------------------------------------- random

        function m = randomBivectorIsometryGeneratorMatrix(obj, rng, minValue, maxValue)
            %RANDOMBIVECTORISOMETRYGENERATORMATRIX Random generator of the base space mapped back.
            if nargin < 2, rng = []; end
            if nargin < 3, minValue = []; end
            if nargin < 4, maxValue = []; end
            m = obj.mapOperatorFromBaseSpace(obj.BaseMetricSpace.randomBivectorIsometryGeneratorMatrix(rng, minValue, maxValue));
        end

        function m = randomBivectorMatrix(obj, rng, minValue, maxValue)
            %RANDOMBIVECTORMATRIX Same as randomBivectorIsometryGeneratorMatrix.
            if nargin < 2, rng = []; end
            if nargin < 3, minValue = []; end
            if nargin < 4, maxValue = []; end
            m = obj.randomBivectorIsometryGeneratorMatrix(rng, minValue, maxValue);
        end

        function m = randomOrthonormalMatrix(obj, rng, minValue, maxValue)
            %RANDOMORTHONORMALMATRIX Random isometry of the base space mapped back.
            if nargin < 2, rng = []; end
            if nargin < 3, minValue = []; end
            if nargin < 4, maxValue = []; end
            m = obj.mapOperatorFromBaseSpace(obj.BaseMetricSpace.randomOrthonormalMatrix(rng, minValue, maxValue));
        end

        % ----------------------------------------------------------- conversions

        function s = toSylvesterSpace(obj, orthogonalMatrix)
            %TOSYLVESTERSPACE The space itself, or the same base and scalings with the frame Q2*Q.
            if nargin < 2 || nuga.SylvesterQuadraticSpace.isNone(orthogonalMatrix)
                s = obj;
                return;
            end
            s = nuga.SylvesterQuadraticSpace(obj.BaseMetricSpace, obj.SquaredScalingVector, ...
                nuga.SylvesterQuadraticSpace.matmul(nuga.kernels.Utils.asMatrix(orthogonalMatrix), obj.OrthogonalFrame), ...
                obj.Tolerances);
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
            s = obj.BaseMetricSpace.Signature;
        end

        function tf = computeIsDiagonal(obj)
            %COMPUTEISDIAGONAL Q = I to Zero accuracy, or M off-diagonal entries <= Zero*max|M|.
            if nuga.kernels.Utils.maxAbs(obj.OrthogonalFrame - eye(obj.Dimensions)) <= obj.Tolerances.Zero
                tf = true;
                return;
            end
            m = obj.Metric;
            tol = obj.Tolerances.Zero * nuga.kernels.Utils.maxAbs(m);
            off = m - diag(diag(m));
            tf = all(abs(off) <= tol, 'all');
        end

        function s = fromBaseSimilitude(obj, canonSimilitude)
            %FROMBASESIMILITUDE Similitude of this space with the base similitude's normals mapped by T^-1.
            normals = canonSimilitude.ReflectionVectorsMatrix;
            if size(normals, 2) == 0
                s = obj.identitySimilitude(canonSimilitude.ScalingFactor);
                return;
            end
            s = obj.similitude(obj.FromBase * normals, canonSimilitude.ScalingFactor);
        end

        function [ua, va] = checkPair(obj, u, v)
            %CHECKPAIR Both arguments as vectors of the space dimension (Python _check_pair).
            if nuga.SylvesterQuadraticSpace.isNone(u) || nuga.SylvesterQuadraticSpace.isNone(v)
                error('nuga:ValueError', 'Vectors must not be None.');
            end
            ua = nuga.kernels.Utils.asVector(u);
            va = nuga.kernels.Utils.asVector(v);
            n = obj.Dimensions;
            if numel(ua) ~= n || numel(va) ~= n
                error('nuga:ValueError', 'Vector dimension mismatch.');
            end
        end

        function s = createSubspace(obj, basis, weight, assumeOrthonormal)
            %CREATESUBSPACE SylvesterSubspace(space, basis, weight, assumeOrthonormal) (Python _create_subspace).
            s = feval(obj.subspaceType(), obj, basis, weight, assumeOrthonormal);
        end
    end

    % ============================================ module-level helpers (static)
    methods (Static, Hidden)
        function name = subspaceType()
            %SUBSPACETYPE Name of the subspace class of this space (Python returns the class itself).
            name = 'nuga.SylvesterSubspace';
        end

        function t = tol(dimensions, tolerances)
            %TOL Python _tol: [] -> defaults, a number -> Zero value, a set -> setDimensions.
            if nargin < 2 || isempty(tolerances)
                t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(dimensions);
            elseif isnumeric(tolerances)
                t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(dimensions, double(tolerances));
            else
                t = tolerances.setDimensions(dimensions);
            end
        end

        function tf = isSquareOrthogonal(q, tol)
            %ISSQUAREORTHOGONAL Square, finite and max|Q'*Q - I| <= tol.
            n = size(q, 1);
            if ~isequal(size(q), [n, n]) || ~all(isfinite(q), 'all')
                tf = false;
                return;
            end
            tf = nuga.kernels.Utils.maxAbs(q.' * q - eye(n)) <= tol;
        end

        function tf = isPrefixAllPositive(pattern)
            %ISPREFIXALLPOSITIVE All entries but the last equal 1.
            tf = all(pattern(1:end - 1) == 1);
        end
    end

    % ======================================================== MATLAB-only helpers
    methods (Static, Hidden)
        function [args, tolerances] = splitTolerances(args)
            %SPLITTOLERANCES Remove a trailing 'Tolerances', t pair (Python keyword tolerances=).
            tolerances = [];
            if numel(args) >= 2 && (ischar(args{end - 1}) || isstring(args{end - 1})) && ...
                    strcmpi(char(args{end - 1}), 'tolerances')
                tolerances = args{end};
                args = args(1:end - 2);
            end
        end

        function tf = isNone(x)
            %ISNONE Python "x is None": the empty 0x0 array [].
            tf = isnumeric(x) && isequal(size(x), [0, 0]);
        end

        function c = matmul(a, b)
            %MATMUL a*b with NumPy's matmul error (nuga:ValueError) on mismatched inner dimensions.
            if size(a, 2) ~= size(b, 1)
                error('nuga:ValueError', ['matmul: Input operand 1 has a mismatch in its core dimension 0, ' ...
                    'with gufunc signature (n?,k),(k,m?)->(n?,m?) (size %d is different from %d)'], ...
                    size(b, 1), size(a, 2));
            end
            c = a * b;
        end
    end
end
