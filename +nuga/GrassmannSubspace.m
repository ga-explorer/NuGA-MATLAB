classdef GrassmannSubspace < handle
    %GRASSMANNSUBSPACE A weighted k-dimensional subspace (blade) of a GrassmannSpace (M = I).
    %   Port of nuga.subspaces.grassmann.GrassmannSubspace. A blade is stored as an
    %   orthonormal n x k basis matrix Q and a scalar weight w, representing
    %   w * q_1 ^ q_2 ^ ... ^ q_k. Instances are immutable.
    %
    %   s = nuga.GrassmannSubspace(space, basisVectors)
    %   s = nuga.GrassmannSubspace(space, basisVectors, weight, assumeOrthonormal)
    %
    %   Porting notes
    %   - Python's private field _space is the Hidden property Space; _basis and _weight
    %     are BasisMatrix and Weight.
    %   - Properties that QuadraticSubspace overrides are Dependent and read the Hidden
    %     hooks baseSpaceImpl, baseGrassmannSpaceImpl, metricEntryScaleImpl,
    %     metricGramMatrixImpl and weightedMetricGramMatrixImpl.
    %   - The module-level helpers of subspaces/grassmann.py are Static, Hidden methods
    %     (identityOfOrder, determinantSign, fromSvd, positiveQr, orthonormalizeByQr,
    %     orthonormalizeImage, orthonormalizeBySvd, initializeBasis, weightedDeterminant,
    %     determinantData, robustInvert). They are always called fully qualified, so a subclass static
    %     method of the same name does not change this class.

    properties (SetAccess = protected)
        BasisMatrix = zeros(0, 0)   % read-only orthonormal basis Q (n x k)
        Weight = 0.0                % blade weight w
    end

    properties (SetAccess = protected, Hidden)
        Space                       % the owning space (Python _space)
    end

    properties (Dependent)
        BaseGrassmannSpace          % the Grassmann space of the blade
        BaseSpace                   % the space of the blade
        AbsWeight                   % |w|
        Tolerances                  % tolerances of the space
        SpaceDimensions             % n
        SubspaceDimensions          % k
        DualSubspaceDimensions      % n - k
        Grade                       % k
        MetricGramMatrix            % Q' M Q (identity of order k for M = I)
        WeightedMetricGramMatrix    % metric Gram matrix scaled by |w|^(2/k)
    end

    properties (Dependent, Hidden)
        MetricEntryScale            % scale of the metric entries (Python _metric_entry_scale)
    end

    % =====================================================================
    methods
        function obj = GrassmannSubspace(space, basisVectors, weight, assumeOrthonormal)
            %GRASSMANNSUBSPACE Blade spanned by the columns of basisVectors, times weight.
            %   The columns are orthonormalised (QR, SVD if rank deficient) unless
            %   assumeOrthonormal is true; their volume goes into the weight.
            if nargin == 0
                return;
            end
            if nargin < 2
                basisVectors = [];
            end
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            n = space.Dimensions;
            if isempty(basisVectors)
                b = zeros(n, 0);
            else
                b = double(basisVectors);
                if ~ismatrix(b)
                    error('nuga:ValueError', 'expected a matrix, got shape %s', mat2str(size(b)));
                end
                if isvector(b) && size(b, 1) ~= n
                    b = b(:);   % a single vector given as a row
                end
            end
            if size(b, 1) ~= n
                error('nuga:ValueError', 'Basis row count (%d) must match the space dimensions (%d).', size(b, 1), n);
            end
            obj.Space = space;
            [w, basis] = nuga.GrassmannSubspace.initializeBasis(b, double(weight), logical(assumeOrthonormal), space.Tolerances);
            obj.Weight = w;
            obj.BasisMatrix = basis;
        end

        % ------------------------------------------------------- properties

        function s = get.BaseGrassmannSpace(obj)
            s = obj.baseGrassmannSpaceImpl();
        end

        function s = get.BaseSpace(obj)
            s = obj.baseSpaceImpl();
        end

        function w = get.AbsWeight(obj)
            w = abs(obj.Weight);
        end

        function t = get.Tolerances(obj)
            t = obj.Space.Tolerances;
        end

        function n = get.SpaceDimensions(obj)
            n = size(obj.BasisMatrix, 1);
        end

        function k = get.SubspaceDimensions(obj)
            k = size(obj.BasisMatrix, 2);
        end

        function d = get.DualSubspaceDimensions(obj)
            d = size(obj.BasisMatrix, 1) - size(obj.BasisMatrix, 2);
        end

        function g = get.Grade(obj)
            g = size(obj.BasisMatrix, 2);
        end

        function s = get.MetricEntryScale(obj)
            s = obj.metricEntryScaleImpl();
        end

        function g = get.MetricGramMatrix(obj)
            g = obj.metricGramMatrixImpl();
        end

        function g = get.WeightedMetricGramMatrix(obj)
            g = obj.weightedMetricGramMatrixImpl();
        end

        % ------------------------------------------------------- predicates

        function tf = isValid(obj, tolerance)
            %ISVALID True when the weight is finite and the basis is orthonormal within tolerance.
            if nargin < 2 || isempty(tolerance)
                tol = obj.Tolerances.Equivalence;
            else
                tol = tolerance;
            end
            if ~isfinite(obj.Weight)
                tf = false;
                return;
            end
            if obj.SubspaceDimensions == 0
                tf = true;
                return;
            end
            g = obj.BasisMatrix.' * obj.BasisMatrix;
            tf = max(abs(g - eye(size(g, 1))), [], 'all', 'includenan') <= tol;
        end

        function tf = isZero(obj)
            %ISZERO True when the weight is exactly zero.
            tf = obj.Weight == 0.0;
        end

        function tf = isNearUnitWeight(obj)
            %ISNEARUNITWEIGHT True when |w| is 1 within the equivalence tolerance.
            tf = abs(abs(obj.Weight) - 1.0) <= obj.Tolerances.Equivalence;
        end

        function tf = isNearZero(obj, tolerance)
            %ISNEARZERO True when |w| <= tolerance (default: the zero tolerance).
            if nargin < 2 || isempty(tolerance)
                tol = obj.Tolerances.Zero;
            else
                tol = tolerance;
            end
            tf = abs(obj.Weight) <= tol;
        end

        function tf = isScalar(obj)
            %ISSCALAR True for grade 0.
            tf = obj.Grade == 0;
        end

        function tf = isVector(obj)
            %ISVECTOR True for grade 1.
            tf = obj.Grade == 1;
        end

        function tf = isBivector(obj)
            %ISBIVECTOR True for grade 2.
            tf = obj.Grade == 2;
        end

        function tf = isTrivector(obj)
            %ISTRIVECTOR True for grade 3.
            tf = obj.Grade == 3;
        end

        function tf = isOfGrade(obj, grade)
            %ISOFGRADE True when the blade has the given grade.
            tf = obj.Grade == grade;
        end

        function tf = isSameSpan(obj, other)
            %ISSAMESPAN True when both blades span the same subspace (any weight/orientation).
            if obj == other
                tf = true;
                return;
            end
            k = obj.SubspaceDimensions;
            n = obj.SpaceDimensions;
            if k ~= other.SubspaceDimensions || n ~= other.SpaceDimensions
                tf = false;
                return;
            end
            if k == 0 || k == n
                tf = true;
                return;
            end
            tf = obj.sumSquaredPrincipalSines(other) <= obj.Tolerances.Geometric * k;
        end

        function tf = isSameOrientedSpan(obj, other)
            %ISSAMEORIENTEDSPAN True when both blades span the same subspace with the same orientation.
            if obj == other
                tf = true;
                return;
            end
            k = obj.SubspaceDimensions;
            n = obj.SpaceDimensions;
            if k ~= other.SubspaceDimensions || n ~= other.SpaceDimensions
                tf = false;
                return;
            end
            sa = sign(obj.Weight);
            sb = sign(other.Weight);
            if k == 0
                tf = sa == sb;
                return;
            end
            if sa == 0 || sb == 0
                tf = false;
                return;
            end
            if k ~= n && ~obj.isSameSpan(other)
                tf = false;
                return;
            end
            tf = sa * sb * obj.relativeOrientationSign(other) > 0;
        end

        function tf = isSameSubspace(obj, other)
            %ISSAMESUBSPACE True when both blades are equal (span, orientation and weight).
            if obj == other
                tf = true;
                return;
            end
            k = obj.SubspaceDimensions;
            n = obj.SpaceDimensions;
            if k ~= other.SubspaceDimensions || n ~= other.SpaceDimensions
                tf = false;
                return;
            end
            z = obj.Tolerances.Zero;
            w1 = obj.AbsWeight;
            w2 = other.AbsWeight;
            if w1 <= z && w2 <= z
                tf = true;
                return;
            end
            if w1 <= z || w2 <= z
                tf = false;
                return;
            end
            if ~obj.isSameOrientedSpan(other)
                tf = false;
                return;
            end
            tf = abs(w1 - w2) <= obj.Tolerances.Geometric * max([1.0, w1, w2]);
        end

        function tf = isNegativeSubspace(obj, other)
            %ISNEGATIVESUBSPACE True when other is the negative of this blade.
            if obj == other
                tf = false;
                return;
            end
            k = obj.SubspaceDimensions;
            n = obj.SpaceDimensions;
            if k ~= other.SubspaceDimensions || n ~= other.SpaceDimensions
                tf = false;
                return;
            end
            z = obj.Tolerances.Zero;
            if abs(obj.Weight) <= z || abs(other.Weight) <= z
                tf = false;
                return;
            end
            if ~obj.isSameSpan(other)
                tf = false;
                return;
            end
            tf = abs(obj.getRelativeScale(other) + 1.0) <= obj.Tolerances.Geometric;
        end

        function tf = isSameUnorientedSubspace(obj, other)
            %ISSAMEUNORIENTEDSUBSPACE True when both blades are equal up to sign.
            if obj == other
                tf = true;
                return;
            end
            k = obj.SubspaceDimensions;
            n = obj.SpaceDimensions;
            if k ~= other.SubspaceDimensions || n ~= other.SpaceDimensions
                tf = false;
                return;
            end
            z = obj.Tolerances.Zero;
            a = abs(obj.Weight) <= z;
            b = abs(other.Weight) <= z;
            if a && b
                tf = true;
                return;
            end
            if a || b
                tf = false;
                return;
            end
            if ~obj.isSameSpan(other)
                tf = false;
                return;
            end
            tf = abs(abs(obj.getRelativeScale(other)) - 1.0) <= obj.Tolerances.Geometric;
        end

        function r = getRelativeScale(obj, other)
            %GETRELATIVESCALE Ratio this = r * other for blades of the same span.
            k = obj.SubspaceDimensions;
            n = obj.SpaceDimensions;
            if k ~= other.SubspaceDimensions || n ~= other.SpaceDimensions
                error('nuga:ValueError', 'Subspaces must share the same ambient and subspace dimensions.');
            end
            if abs(other.Weight) < obj.Tolerances.Zero
                error('nuga:ValueError', 'Cannot compute relative scale against a zero-weight subspace.');
            end
            if k == 0
                r = obj.Weight / other.Weight;
                return;
            end
            r = (obj.Weight / other.Weight) * obj.relativeOrientationSign(other);
        end

        function tf = isOrthogonalTo(obj, other)
            %ISORTHOGONALTO True when the cross-Gram matrix vanishes.
            tf = norm(obj.getCrossGramMatrix(other), 'fro') < obj.Tolerances.Geometric;
        end

        function tf = isIsoclinicTo(obj, other)
            %ISISOCLINICTO True when all principal angles with other are equal.
            if obj.SubspaceDimensions ~= other.SubspaceDimensions
                tf = false;
                return;
            end
            if obj == other
                tf = true;
                return;
            end
            s = svd(obj.BasisMatrix.' * other.BasisMatrix);
            if isempty(s)
                tf = true;
                return;
            end
            tf = s(1) - s(end) < obj.Tolerances.Geometric;
        end

        function tf = contains(obj, other)
            %CONTAINS True when the span of other lies in this span.
            c = obj.BasisMatrix.' * other.BasisMatrix;
            tf = norm(other.BasisMatrix - obj.BasisMatrix * c, 'fro') < obj.Tolerances.Geometric;
        end

        function tf = containsVector(obj, vector)
            %CONTAINSVECTOR True when the vector lies in this span.
            v = nuga.kernels.Utils.asVector(vector);
            if numel(v) ~= obj.SpaceDimensions
                error('nuga:ValueError', 'Vector dimension must match ambient space dimension.');
            end
            nrm = nuga.kernels.Utils.safeNorm(v);
            if nrm == 0.0
                tf = true;
                return;
            end
            if obj.SubspaceDimensions == 0
                tf = false;
                return;
            end
            r = v - obj.BasisMatrix * (obj.BasisMatrix.' * v);
            tf = norm(r) <= obj.Tolerances.Geometric * nrm;
        end

        % ------------------------------------------------------------ norms

        function v = hermitianNormSquared(obj)
            %HERMITIANNORMSQUARED w^2.
            v = obj.Weight * obj.Weight;
        end

        function v = hermitianNorm(obj)
            %HERMITIANNORM |w|.
            v = abs(obj.Weight);
        end

        function v = magnitudeSquared(obj)
            %MAGNITUDESQUARED w^2.
            v = obj.Weight * obj.Weight;
        end

        function v = magnitude(obj)
            %MAGNITUDE |w|.
            v = abs(obj.Weight);
        end

        function v = squared(obj)
            %SQUARED Scalar square A*A = (-1)^(k(k-1)/2) |A|^2.
            m2 = obj.magnitudeSquared();
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(obj.SubspaceDimensions)
                v = -m2;
            else
                v = m2;
            end
        end

        function v = metricVolume(~)
            %METRICVOLUME sqrt|det G| of the basis (1 for M = I).
            v = 1.0;
        end

        function o = pseudoscalarOrientation(obj)
            %PSEUDOSCALARORIENTATION Orientation (+1, -1, 0) of a full-grade blade relative to e1^...^en.
            n = obj.SpaceDimensions;
            if obj.SubspaceDimensions ~= n
                error('nuga:RuntimeError', 'Subspace must span the full quadratic space (k = n) to evaluate relative orientation.');
            end
            if n == 0 || abs(obj.Weight) <= obj.Tolerances.Zero
                o = 0;
                return;
            end
            sgn = nuga.kernels.Utils.determinantSignInPlace(obj.BasisMatrix, obj.Tolerances.Zero);
            o = sign(sgn);
        end

        function v = pseudoscalarScalingFactor(obj)
            %PSEUDOSCALARSCALINGFACTOR Coefficient of e1^...^en of a full-grade blade.
            o = obj.pseudoscalarOrientation();
            if o == 0
                v = 0.0;
                return;
            end
            if o > 0
                v = obj.Weight;
            else
                v = -obj.Weight;
            end
        end

        function v = getVolumeContractionFactor(obj, newSubspace)
            %GETVOLUMECONTRACTIONFACTOR Metric volume ratio (0 or 1 for M = I).
            if obj.isZero() || newSubspace.isZero()
                v = 0.0;
            else
                v = 1.0;
            end
        end

        function v = getEffectiveVolumeContractionFactor(obj, newSubspace)
            %GETEFFECTIVEVOLUMECONTRACTIONFACTOR |w_new / w| times the volume contraction factor.
            v = obj.getVolumeContractionFactor(newSubspace);
            if v ~= 0.0
                v = abs(newSubspace.Weight / obj.Weight);
            else
                v = 0.0;
            end
        end

        % --------------------------------------------------- weight changes

        function r = withWeight(obj, weight)
            %WITHWEIGHT Same oriented frame with another weight.
            if ~isfinite(weight)
                error('nuga:ValueError', 'weight');
            end
            r = obj.new(obj.BasisMatrix, weight);
        end

        function r = withScaledWeight(obj, factor)
            %WITHSCALEDWEIGHT Same frame, weight times factor.
            r = obj.withWeight(obj.Weight * factor);
        end

        function r = clone(obj)
            %CLONE A copy of the blade.
            r = obj.new(obj.BasisMatrix, obj.Weight);
        end

        function r = negative(obj)
            %NEGATIVE The blade with negated weight.
            r = obj.withWeight(-obj.Weight);
        end

        function r = times(a, b)
            %TIMES Blade times a scalar: s.times(x), s .* x or x .* s (Python times / __mul__ / __rmul__).
            [obj, scalar] = nuga.GrassmannSubspace.splitScalarOperand(a, b, '*', true);
            r = obj.withWeight(obj.Weight * scalar);
        end

        function r = mtimes(a, b)
            %MTIMES Blade times a scalar: s * x or x * s.
            r = times(a, b);
        end

        function r = divide(obj, scalar)
            %DIVIDE Blade divided by a scalar (nuga:ZeroDivisionError for 0, as Python float division).
            if scalar == 0
                error('nuga:ZeroDivisionError', 'float division by zero');
            end
            r = obj.withWeight(obj.Weight / scalar);
        end

        function r = mrdivide(a, b)
            %MRDIVIDE Blade divided by a scalar: s / x.
            [obj, scalar] = nuga.GrassmannSubspace.splitScalarOperand(a, b, '/', false);
            r = obj.divide(scalar);
        end

        function r = rdivide(a, b)
            %RDIVIDE Blade divided by a scalar: s ./ x.
            [obj, scalar] = nuga.GrassmannSubspace.splitScalarOperand(a, b, '/', false);
            r = obj.divide(scalar);
        end

        function r = divideByMagnitude(obj)
            %DIVIDEBYMAGNITUDE Blade divided by its magnitude.
            r = obj.divide(obj.magnitude());
        end

        function r = divideByMagnitudeSquared(obj)
            %DIVIDEBYMAGNITUDESQUARED Blade divided by its squared magnitude.
            r = obj.divide(obj.magnitudeSquared());
        end

        % --------------------------------------------------------- addition

        function r = addScalarSubspace(obj, scalar)
            %ADDSCALARSUBSPACE Sum with a scalar (only for scalar or zero blades).
            if ~isfinite(scalar)
                error('nuga:RuntimeError', 'NAN not allowed');
            end
            if obj.isZero()
                r = obj.Space.scalar(scalar);
                return;
            end
            if scalar == 0.0
                r = obj;
                return;
            end
            if obj.SubspaceDimensions == 0
                r = obj.Space.scalar(obj.Weight + scalar);
                return;
            end
            error('nuga:RuntimeError', 'Cannot add a scalar to a non-scalar subspace. Mixed-grade multivectors are not supported.');
        end

        function r = addVectorSubspace(obj, vector)
            %ADDVECTORSUBSPACE Sum with a vector (only for vector or zero blades).
            v = nuga.kernels.Utils.asVector(vector);
            if obj.isZero()
                r = obj.Space.vector(v);
                return;
            end
            if ~any(v ~= 0)
                r = obj;
                return;
            end
            if obj.SubspaceDimensions == 1
                r = obj.Space.vector(obj.toVector() + v);
                return;
            end
            error('nuga:RuntimeError', 'Cannot add a vector to a non-vector subspace. Dimension mismatch.');
        end

        function r = addSubspace(obj, other)
            %ADDSUBSPACE Sum of two blades of the same grade and span (or a zero blade).
            if obj.isZero()
                r = other;
                return;
            end
            if other.isZero()
                r = obj;
                return;
            end
            r = obj.combineSameGrade(other, false);
        end

        function r = subtractScalarSubspace(obj, scalar)
            %SUBTRACTSCALARSUBSPACE Difference with a scalar (only for scalar or zero blades).
            if ~isfinite(scalar)
                error('nuga:RuntimeError', 'NAN not allowed');
            end
            if obj.isZero()
                r = obj.Space.scalar(-scalar);
                return;
            end
            if scalar == 0.0
                r = obj;
                return;
            end
            if obj.SubspaceDimensions == 0
                r = obj.Space.scalar(obj.Weight - scalar);
                return;
            end
            error('nuga:RuntimeError', 'Cannot subtract a scalar from a non-scalar subspace. Mixed-grade multivectors are not supported.');
        end

        function r = subtractVectorSubspace(obj, vector)
            %SUBTRACTVECTORSUBSPACE Difference with a vector (only for vector or zero blades).
            v = nuga.kernels.Utils.asVector(vector);
            if obj.isZero()
                r = obj.Space.vector(-v);
                return;
            end
            if ~any(v ~= 0)
                r = obj;
                return;
            end
            if obj.SubspaceDimensions == 1
                r = obj.Space.vector(obj.toVector() - v);
                return;
            end
            error('nuga:RuntimeError', 'Cannot subtract a vector from a non-vector subspace. Dimension mismatch.');
        end

        function r = subtractSubspace(obj, other)
            %SUBTRACTSUBSPACE Difference of two blades of the same grade and span (or a zero blade).
            if obj.isZero()
                r = other.negative();
                return;
            end
            if other.isZero()
                r = obj;
                return;
            end
            r = obj.combineSameGrade(other, true);
        end

        % -------------------------------------------------------- operators

        function r = uplus(obj)
            %UPLUS +s is s.
            r = obj;
        end

        function r = uminus(obj)
            %UMINUS -s is s.negative().
            r = obj.negative();
        end

        function r = plus(a, b)
            %PLUS s + t (blade), s + x (scalar), s + v (vector), and x + s, v + s.
            if isa(a, 'nuga.GrassmannSubspace')
                obj = a;
                other = b;
            else
                obj = b;       % __radd__ = __add__
                other = a;
            end
            if isa(other, 'nuga.GrassmannSubspace')
                r = obj.addSubspace(other);
            elseif nuga.GrassmannSubspace.isScalarNumber(other)
                r = obj.addScalarSubspace(double(other));
            else
                r = obj.addVectorSubspace(other);
            end
        end

        function r = minus(a, b)
            %MINUS s - t (blade), s - x (scalar), s - v (vector), and x - s, v - s.
            if isa(a, 'nuga.GrassmannSubspace')
                if isa(b, 'nuga.GrassmannSubspace')
                    r = a.subtractSubspace(b);
                elseif nuga.GrassmannSubspace.isScalarNumber(b)
                    r = a.subtractScalarSubspace(double(b));
                else
                    r = a.subtractVectorSubspace(b);
                end
            else
                % __rsub__
                if nuga.GrassmannSubspace.isScalarNumber(a)
                    r = b.negative().addScalarSubspace(double(a));
                else
                    r = b.negative().addVectorSubspace(a);
                end
            end
        end

        % ----------------------------------------------------- basis access

        function b = getBasisMatrix(obj)
            %GETBASISMATRIX Copy of the orthonormal basis (n x k).
            b = obj.BasisMatrix;
        end

        function b = getWeightedBasisMatrix(obj)
            %GETWEIGHTEDBASISMATRIX w * Q.
            b = obj.Weight * obj.BasisMatrix;
        end

        function v = basisVector(obj, index)
            %BASISVECTOR Column index (1-based) of the orthonormal basis.
            k = obj.SubspaceDimensions;
            if index < 1 || index > k || index ~= fix(index)
                error('nuga:IndexError', 'index %d is out of bounds for axis 1 with size %d', index, k);
            end
            v = obj.BasisMatrix(:, index);
        end

        function V = basisVectors(obj)
            %BASISVECTORS The orthonormal basis vectors as the columns of an n x k matrix.
            V = obj.BasisMatrix;
        end

        function V = getBasisVectors(obj)
            %GETBASISVECTORS Alias of basisVectors.
            V = obj.basisVectors();
        end

        function V = spanningVectors(obj)
            %SPANNINGVECTORS Columns whose outer product is the blade (|w|^(1/k) each, sign on the last).
            g = obj.Grade;
            n = obj.SpaceDimensions;
            if g == 0
                V = zeros(n, 0);
                return;
            end
            w = obj.AbsWeight ^ (1.0 / g);
            if abs(w) <= obj.Tolerances.Zero
                V = zeros(n, 0);
                return;
            end
            V = zeros(n, g);
            for i = 1:g
                if i == g && obj.Weight < 0
                    wi = -w;
                else
                    wi = w;
                end
                V(:, i) = obj.BasisMatrix(:, i) * wi;
            end
        end

        function c = basisVectorsAsSubspaces(obj)
            %BASISVECTORSASSUBSPACES The basis vectors as grade-1 blades (1 x k cell).
            V = obj.basisVectors();
            c = cell(1, size(V, 2));
            for j = 1:size(V, 2)
                c{j} = obj.Space.vector(V(:, j));
            end
        end

        function c = spanningVectorsAsSubspaces(obj)
            %SPANNINGVECTORSASSUBSPACES The spanning vectors as grade-1 blades (cell row).
            V = obj.spanningVectors();
            c = cell(1, size(V, 2));
            for j = 1:size(V, 2)
                c{j} = obj.Space.vector(V(:, j));
            end
        end

        function v = toVector(obj)
            %TOVECTOR w * q1 of a grade-1 blade.
            if ~obj.isVector()
                error('nuga:RuntimeError', 'Subspace must be of grade 1 to be converted to a vector.');
            end
            v = obj.BasisMatrix(:, 1) * obj.Weight;
        end

        function v = toVectorAsArray1d(obj)
            %TOVECTORASARRAY1D Alias of toVector.
            v = obj.toVector();
        end

        function m = getBivectorMatrix(obj)
            %GETBIVECTORMATRIX Skew matrix w (u v' - v u') of a 2-blade.
            if obj.SubspaceDimensions ~= 2
                error('nuga:RuntimeError', 'Bivector matrix extraction is strictly defined for 2-dimensional subspaces (planes).');
            end
            u = obj.BasisMatrix(:, 1);
            v = obj.BasisMatrix(:, 2);
            m = u * v.' - v * u.';
            if abs(obj.Weight - 1.0) > obj.Tolerances.Zero
                m = m * obj.Weight;
            end
        end

        % ------------------------------------------------------ involutions

        function r = gaReverse(obj, scalar)
            %GAREVERSE Reverse of the blade, times scalar (default 1).
            if nargin < 2
                scalar = 1.0;
            end
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(obj.SubspaceDimensions)
                r = obj.times(-scalar);
            else
                r = obj.times(scalar);
            end
        end

        function r = gaGradeInvolution(obj, scalar)
            %GAGRADEINVOLUTION Grade involution of the blade, times scalar (default 1).
            if nargin < 2
                scalar = 1.0;
            end
            if mod(obj.SubspaceDimensions, 2) ~= 0
                r = obj.times(-scalar);
            else
                r = obj.times(scalar);
            end
        end

        function r = gaCliffordConjugate(obj, scalar)
            %GACLIFFORDCONJUGATE Clifford conjugate of the blade, times scalar (default 1).
            if nargin < 2
                scalar = 1.0;
            end
            if any(mod(obj.SubspaceDimensions, 4) == [1, 2])
                r = obj.times(-scalar);
            else
                r = obj.times(scalar);
            end
        end

        function r = gaHermitianConjugate(obj, scalar)
            %GAHERMITIANCONJUGATE Hermitian conjugate (the reverse for M = I), times scalar.
            if nargin < 2
                scalar = 1.0;
            end
            r = obj.gaReverse(scalar);
        end

        function r = gaInverse(obj, scalar)
            %GAINVERSE Inverse ~A / |A|^2 of the blade, times scalar (default 1).
            if nargin < 2
                scalar = 1.0;
            end
            d = obj.magnitudeSquared();
            if ~(isfinite(scalar) && isfinite(d) && d ~= 0.0)
                error('nuga:RuntimeError', 'blade is not invertible');
            end
            r = obj.gaReverse(scalar / d);
        end

        function r = gaHermitianInverse(obj, scalar)
            %GAHERMITIANINVERSE Alias of gaInverse.
            if nargin < 2
                scalar = 1.0;
            end
            r = obj.gaInverse(scalar);
        end

        function r = gaUndual(obj, scalingFactor)
            %GAUNDUAL Undual (contraction onto the pseudoscalar), times scalingFactor.
            if nargin < 2
                scalingFactor = 1.0;
            end
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(obj.SubspaceDimensions)
                scale = -scalingFactor;
            else
                scale = scalingFactor;
            end
            r = obj.hodgeDual(scale);
        end

        function r = gaDual(obj, scalingFactor)
            %GADUAL Dual (contraction onto the inverse pseudoscalar), times scalingFactor.
            if nargin < 2
                scalingFactor = 1.0;
            end
            r = obj.gaUndual(obj.Space.inversePseudoscalarWeight() * scalingFactor);
        end

        function [c, s] = gaExp(obj)
            %GAEXP Exponential cos(a) + sinc(a) B of a 2-blade B (a = |w|): [scalar part, bivector part].
            if obj.SubspaceDimensions ~= 2
                error('nuga:RuntimeError', 'Not a 2-blade');
            end
            alpha = abs(obj.Weight);
            c = cos(alpha);
            s = obj.times(nuga.kernels.Utils.sinc(alpha));
        end

        % --------------------------------------------------------- products

        function r = gaOp(obj, other)
            %GAOP Outer product.
            if obj.SubspaceDimensions == 0
                r = other.times(obj.Weight);
                return;
            end
            if other.SubspaceDimensions == 0
                r = obj.times(other.Weight);
                return;
            end
            r = obj.directSum(other);
        end

        function r = outerProduct(obj, other)
            %OUTERPRODUCT Alias of gaOp.
            r = obj.gaOp(other);
        end

        function r = gaSp(obj, other)
            %GASP Scalar product as a grade-0 blade.
            r = obj.Space.scalar(obj.innerProduct(other));
        end

        function r = gaLcp(obj, other)
            %GALCP Left contraction.
            r = obj.leftContraction(other);
        end

        function r = gaRcp(obj, other)
            %GARCP Right contraction.
            r = obj.rightContraction(other);
        end

        function r = gaFdp(obj, other)
            %GAFDP Fat-dot product (symmetric inner product).
            r = obj.symmetricInnerProduct(other);
        end

        function value = innerProduct(obj, other)
            %INNERPRODUCT Scalar product (-1)^(k(k-1)/2) w_A w_B det(Q_A' Q_B) (zero for unequal grades).
            k = obj.SubspaceDimensions;
            if k ~= other.SubspaceDimensions
                value = 0.0;
                return;
            end
            if k == 0
                value = obj.Weight * other.Weight;
                return;
            end
            if obj == other
                value = obj.Weight * obj.Weight;
            else
                det = nuga.GrassmannSubspace.determinantData(obj.getCrossGramMatrix(other), obj.Tolerances.Zero);
                value = nuga.GrassmannSubspace.weightedDeterminant(obj.Weight, other.Weight, det);
            end
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(k)
                value = -value;
            end
        end

        function r = symmetricInnerProduct(obj, other)
            %SYMMETRICINNERPRODUCT Left contraction if grade(A) <= grade(B), else right contraction.
            if obj.SubspaceDimensions <= other.SubspaceDimensions
                r = obj.leftContraction(other);
            else
                r = obj.rightContraction(other);
            end
        end

        function r = leftContraction(obj, subspace)
            %LEFTCONTRACTION Left contraction of this blade onto subspace.
            ga = obj.SubspaceDimensions;
            gb = subspace.SubspaceDimensions;
            if ga > gb
                r = obj.Space.scalarZero();
                return;
            end
            if ga == gb
                r = obj.Space.scalar(obj.innerProduct(subspace));
                return;
            end
            if ga == 0
                r = subspace.times(obj.Weight);
                return;
            end
            [u, s, v] = nuga.GrassmannSubspace.svdFull(obj.getCrossGramMatrix(subspace));
            vt = v.';
            threshold = obj.Tolerances.Rank * max(s(1), obj.MetricEntryScale);
            significant = s(s > threshold);
            if numel(significant) < ga
                r = obj.Space.scalarZero();
                return;
            end
            mag = nuga.kernels.DeterminantData.scaledProduct(significant);
            local = vt(ga + 1:gb, :).';
            vectors = subspace.BasisMatrix * local;
            z = obj.Tolerances.Zero;
            parity = nuga.GrassmannSubspace.determinantSign(u, z) * nuga.GrassmannSubspace.determinantSign(vt, z);
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(ga)
                rev = -1.0;
            else
                rev = 1.0;
            end
            r = obj.new(vectors, obj.Weight * subspace.Weight * mag * parity * rev);
        end

        function r = rightContraction(obj, subspace)
            %RIGHTCONTRACTION Right contraction of this blade by subspace.
            ga = obj.SubspaceDimensions;
            gb = subspace.SubspaceDimensions;
            if ga < gb
                r = obj.Space.scalarZero();
                return;
            end
            if ga == gb
                r = obj.Space.scalar(obj.innerProduct(subspace));
                return;
            end
            if gb == 0
                r = obj.times(subspace.Weight);
                return;
            end
            [u, s, v] = nuga.GrassmannSubspace.svdFull(obj.getCrossGramMatrix(subspace));
            vt = v.';
            threshold = obj.Tolerances.Rank * max(s(1), obj.MetricEntryScale);
            significant = s(s > threshold);
            if numel(significant) < gb
                r = obj.Space.scalarZero();
                return;
            end
            mag = nuga.kernels.DeterminantData.scaledProduct(significant);
            local = u(:, gb + 1:ga);
            vectors = obj.BasisMatrix * local;
            z = obj.Tolerances.Zero;
            parity = nuga.GrassmannSubspace.determinantSign(u, z) * nuga.GrassmannSubspace.determinantSign(vt, z);
            if mod(gb * (ga - gb), 2) ~= 0
                swap = -1.0;
            else
                swap = 1.0;
            end
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(gb)
                rev = -1.0;
            else
                rev = 1.0;
            end
            r = obj.new(vectors, obj.Weight * subspace.Weight * mag * parity * swap * rev);
        end

        function r = vectorLeftContraction(obj, v)
            %VECTORLEFTCONTRACTION Left contraction v _| A of a vector onto the blade.
            r = obj.vectorContraction(v, false);
        end

        function r = vectorRightContraction(obj, v)
            %VECTORRIGHTCONTRACTION Right contraction A |_ v of the blade by a vector.
            r = obj.vectorContraction(v, true);
        end

        % ------------------------------------------------------------- maps

        function r = mapUsing(obj, mapMatrix)
            %MAPUSING Image of the blade under the n x n linear map (the outermorphism).
            m = nuga.kernels.Utils.asMatrix(mapMatrix);
            n = obj.SpaceDimensions;
            if ~isequal(size(m), [n, n])
                error('nuga:ValueError', 'Map matrix must be square and match the space dimensions.');
            end
            r = obj.fromLinearImage(m * obj.BasisMatrix, obj.Weight, norm(m, 'fro'));
        end

        function r = mapUsingCgaMusicalIsomorphism(obj)
            %MAPUSINGCGAMUSICALISOMORPHISM Identity for M = I.
            r = obj;
        end

        function r = rotateUsing(obj, rotationPlanes)
            %ROTATEUSING Rotate the basis by a sequence of plane rotations (u, v, angle), u, v orthonormal.
            %   rotationPlanes is a struct array with fields U, V, Angle (or a cell array of
            %   {u, v, angle} cells); [] means no rotation.
            b = obj.BasisMatrix;
            [us, vs, angles] = nuga.GrassmannSubspace.unpackRotationPlanes(rotationPlanes);
            for i = 1:numel(angles)
                u = nuga.kernels.Utils.asVector(us{i});
                v = nuga.kernels.Utils.asVector(vs{i});
                c = cos(angles(i));
                s = sin(angles(i));
                pu = u.' * b;
                pv = v.' * b;
                b = b + u * ((c - 1.0) * pu - s * pv) + v * (s * pu + (c - 1.0) * pv);
            end
            r = obj.new(b, obj.Weight);
        end

        function r = zeroOutFirstRows(obj, k)
            %ZEROOUTFIRSTROWS Blade with the first k coordinates of every basis vector set to zero.
            n = obj.SpaceDimensions;
            m = obj.SubspaceDimensions;
            if k <= 0 || m == 0
                r = obj;
                return;
            end
            if k >= n
                r = obj.Space.scalarZero();
                return;
            end
            b = obj.BasisMatrix;
            b(1:k, :) = 0.0;
            r = obj.fromLinearImage(b, obj.Weight, 1.0);
        end

        function r = zeroOutLastRows(obj, k)
            %ZEROOUTLASTROWS Blade with the last k coordinates of every basis vector set to zero.
            n = obj.SpaceDimensions;
            m = obj.SubspaceDimensions;
            if k <= 0 || m == 0
                r = obj;
                return;
            end
            if k >= n
                r = obj.Space.scalarZero();
                return;
            end
            b = obj.BasisMatrix;
            b(n - k + 1:end, :) = 0.0;
            r = obj.fromLinearImage(b, obj.Weight, 1.0);
        end

        % ------------------------------------------------------ projections

        function c = getMetricCrossMatrix(obj, columns)
            %GETMETRICCROSSMATRIX Q' M C for the n-row matrix C.
            c = nuga.GrassmannSubspace.asColumnMatrix(columns, obj.SpaceDimensions);
            if size(c, 1) ~= obj.SpaceDimensions
                error('nuga:ValueError', 'Row count must match the space dimensions.');
            end
            c = obj.BasisMatrix.' * c;
        end

        function x = getMetricCrossVector(obj, vector)
            %GETMETRICCROSSVECTOR Q' M v.
            v = nuga.kernels.Utils.asVector(vector);
            if numel(v) ~= obj.SpaceDimensions
                error('nuga:ValueError', 'Vector dimension must match the space dimensions.');
            end
            x = obj.BasisMatrix.' * v;
        end

        function c = getCrossGramMatrix(obj, other)
            %GETCROSSGRAMMATRIX Q' M Q_other (identity for the blade itself).
            if obj == other
                c = nuga.GrassmannSubspace.identityOfOrder(obj.SubspaceDimensions);
                return;
            end
            c = obj.getMetricCrossMatrix(other.BasisMatrix);
        end

        function p = projectColumnVectors(obj, columnVectors)
            %PROJECTCOLUMNVECTORS Orthogonal projection of every column onto the span.
            c = nuga.GrassmannSubspace.asColumnMatrix(columnVectors, obj.SpaceDimensions);
            n = obj.SpaceDimensions;
            k = obj.SubspaceDimensions;
            if size(c, 1) ~= n
                error('nuga:ValueError', 'Row count must match the space dimensions.');
            end
            if k == 0
                p = zeros(size(c));
                return;
            end
            if k == n
                p = c;
                return;
            end
            p = obj.BasisMatrix * obj.getMetricCrossMatrix(c);
        end

        function p = projectVector(obj, vector)
            %PROJECTVECTOR Orthogonal projection of the vector onto the span.
            v = nuga.kernels.Utils.asVector(vector);
            n = obj.SpaceDimensions;
            k = obj.SubspaceDimensions;
            if numel(v) ~= n
                error('nuga:ValueError', 'Vector dimension must match the space dimensions.');
            end
            if k == 0
                p = zeros(n, 1);
                return;
            end
            if k == n
                p = v;
                return;
            end
            p = obj.BasisMatrix * obj.getMetricCrossVector(v);
        end

        function r = projectSubspace(obj, projected)
            %PROJECTSUBSPACE Projection of the blade projected onto this span.
            p = obj.projectColumnVectors(projected.BasisMatrix);
            r = obj.fromLinearImage(p, projected.Weight, max(1.0, norm(p, 'fro')));
        end

        function r = rejectSubspace(obj, rejected)
            %REJECTSUBSPACE Rejection of the blade rejected from this span.
            res = rejected.BasisMatrix - obj.projectColumnVectors(rejected.BasisMatrix);
            r = obj.fromLinearImage(res, rejected.Weight, max(1.0, norm(res, 'fro')));
        end

        function r = rejectVector(obj, vector)
            %REJECTVECTOR Component of the vector orthogonal to the span (exact zero when negligible).
            v = nuga.kernels.Utils.asVector(vector);
            r = v - obj.projectVector(v);
            if norm(r) < obj.Tolerances.Geometric * norm(v)
                r = zeros(size(v));
            end
        end

        function x = toLocalCoordinates(obj, worldVector)
            %TOLOCALCOORDINATES Coordinates Q' v in the orthonormal basis.
            v = nuga.kernels.Utils.asVector(worldVector);
            if numel(v) ~= obj.SpaceDimensions
                error('nuga:ValueError', 'World vector dimension must match space dimension.');
            end
            x = obj.BasisMatrix.' * v;
        end

        function v = toWorldCoordinates(obj, localVector)
            %TOWORLDCOORDINATES Vector Q x from local coordinates x.
            x = nuga.kernels.Utils.asVector(localVector);
            if numel(x) ~= obj.SubspaceDimensions
                error('nuga:ValueError', 'Local vector dimension must match subspace dimension.');
            end
            v = obj.BasisMatrix * x;
        end

        function P = getProjectionMatrix(obj)
            %GETPROJECTIONMATRIX Orthogonal projector Q Q' onto the span.
            n = obj.SpaceDimensions;
            k = obj.SubspaceDimensions;
            if k == 0
                P = zeros(n, n);
                return;
            end
            if k == n
                P = eye(n);
                return;
            end
            P = nuga.kernels.Utils.symmetricOuterGram(obj.BasisMatrix);
        end

        function r = reflectVector(obj, vector)
            %REFLECTVECTOR Reflection 2 P v - v of the vector in the span.
            v = nuga.kernels.Utils.asVector(vector);
            r = 2.0 * obj.projectVector(v) - v;
        end

        function r = reflectColumnVectors(obj, columnVectors)
            %REFLECTCOLUMNVECTORS Reflection 2 P C - C of every column in the span.
            c = nuga.GrassmannSubspace.asColumnMatrix(columnVectors, obj.SpaceDimensions);
            r = 2.0 * obj.projectColumnVectors(c) - c;
        end

        function r = reflectSubspace(obj, reflected)
            %REFLECTSUBSPACE Reflection of the blade reflected in this span.
            r = obj.fromLinearImage(obj.reflectColumnVectors(reflected.BasisMatrix), reflected.Weight, 0.0);
        end

        function r = reflectInSubspace(obj, mirror)
            %REFLECTINSUBSPACE Reflection of this blade in the span of mirror.
            r = mirror.reflectSubspace(obj);
        end

        function r = reflectInHyperPlane(obj, normal)
            %REFLECTINHYPERPLANE Reflection of the blade in the hyperplane with the given normal.
            r = obj.subtractNormalComponent(normal, 2.0);
        end

        function r = projectOnHyperPlane(obj, normal)
            %PROJECTONHYPERPLANE Projection of the blade onto the hyperplane with the given normal.
            r = obj.subtractNormalComponent(normal, 1.0);
        end

        function r = subtractNormalComponent(obj, normalVector, factor)
            %SUBTRACTNORMALCOMPONENT Image of the blade under I - factor * u u' (u the unit normal).
            nv = nuga.kernels.Utils.asVector(normalVector);
            if numel(nv) ~= obj.SpaceDimensions
                error('nuga:ValueError', 'Vector dimension must match ambient space dimension.');
            end
            nrm = nuga.kernels.Utils.safeNorm(nv);
            if ~(nrm > 0.0) || ~isfinite(nrm)
                error('nuga:ValueError', 'Normal vector must be non-zero and finite.');
            end
            unit = nv / nrm;
            b = obj.BasisMatrix - factor * (unit * (unit.' * obj.BasisMatrix));
            r = obj.fromLinearImage(b, obj.Weight, nuga.GrassmannSubspace.hyperplaneImageSize(b, factor));
        end

        function R = getReflectionMatrix(obj)
            %GETREFLECTIONMATRIX 2 P - I.
            R = 2.0 * obj.getProjectionMatrix() - eye(obj.SpaceDimensions);
        end

        function r = opnsReflectInOpnsSubspace(obj, mirror)
            %OPNSREFLECTINOPNSSUBSPACE Reflection of an OPNS blade in an OPNS mirror.
            r = mirror.reflectSubspace(obj);
        end

        function r = opnsReflectInIpnsSubspace(obj, mirror)
            %OPNSREFLECTINIPNSSUBSPACE Reflection of an OPNS blade in an IPNS mirror.
            r = mirror.reflectSubspace(obj);
            if mod(obj.SubspaceDimensions, 2) ~= 0
                r = r.negative();
            end
        end

        function r = ipnsReflectInOpnsSubspace(obj, mirror)
            %IPNSREFLECTINOPNSSUBSPACE Reflection of an IPNS blade in an OPNS mirror.
            r = mirror.reflectSubspace(obj);
            if mod(mirror.SubspaceDimensions + obj.SpaceDimensions, 2) ~= 0
                r = r.negative();
            end
        end

        function r = ipnsReflectInIpnsSubspace(obj, mirror)
            %IPNSREFLECTINIPNSSUBSPACE Reflection of an IPNS blade in an IPNS mirror.
            r = mirror.reflectSubspace(obj);
            if mod(mirror.SubspaceDimensions + obj.SubspaceDimensions, 2) ~= 0
                r = r.negative();
            end
        end

        % ------------------------------------------------ duals/complements

        function [w, basis] = getHodgeDualData(obj)
            %GETHODGEDUALDATA [weight, basis] of the Hodge dual, from a Householder QR of the basis.
            n = obj.SpaceDimensions;
            k = obj.SubspaceDimensions;
            z = obj.Tolerances.Zero;
            if k == 0
                w = obj.Weight;
                basis = eye(n);
                return;
            end
            if k == n
                w = obj.Weight * nuga.GrassmannSubspace.determinantSign(obj.BasisMatrix, z);
                basis = zeros(n, 0);
                return;
            end
            r = obj.BasisMatrix;
            v = zeros(n, k);
            applied = false(1, k);
            parity = 1.0;
            for i = 1:k
                x = r(i:end, i);
                normX = sqrt(x.' * x);
                if normX <= z
                    continue;
                end
                u1 = r(i, i);
                if u1 >= 0.0
                    tau = normX;
                else
                    tau = -normX;
                end
                vi = r(i:end, i);
                vi(1) = u1 + tau;
                vi = vi / sqrt(vi.' * vi);
                v(i:end, i) = vi;
                dots = vi.' * r(i:end, i:end);
                r(i:end, i:end) = r(i:end, i:end) - 2.0 * (vi * dots);
                r(i + 1:end, i) = 0.0;
                applied(i) = true;
                parity = -parity;
            end
            dualDim = n - k;
            basis = zeros(n, dualDim);
            basis(k + 1:end, :) = eye(dualDim);
            for i = k:-1:1
                if ~applied(i)
                    continue;
                end
                vi = v(i:end, i);
                basis(i:end, :) = basis(i:end, :) - 2.0 * (vi * (vi.' * basis(i:end, :)));
            end
            d = nuga.GrassmannSubspace.diagOf(r);
            rSign = prod(sign(d(1:k)));
            w = obj.Weight * sign(parity * rSign);
        end

        function r = complement(obj, newScale)
            %COMPLEMENT Orthogonal complement with weight newScale (default 1), oriented so [Q, C] is positive.
            if nargin < 2
                newScale = 1.0;
            end
            n = obj.SpaceDimensions;
            k = obj.SubspaceDimensions;
            if k == 0
                r = obj.Space.pseudoscalar(newScale);
                return;
            end
            if k == n
                % The rule det[Q, C] > 0 of k < n: the scalar carries the sign of det(Q).
                if nuga.GrassmannSubspace.determinantSign(obj.BasisMatrix, obj.Tolerances.Zero) < 0
                    newScale = -newScale;
                end
                r = obj.Space.scalar(newScale);
                return;
            end
            [~, comp] = obj.getHodgeDualData();
            if nuga.GrassmannSubspace.determinantSign([obj.BasisMatrix, comp], obj.Tolerances.Zero) < 0
                comp(:, 1) = -comp(:, 1);
            end
            r = obj.new(comp, newScale);
        end

        function r = hodgeDual(obj, scalingFactor)
            %HODGEDUAL Hodge dual of the blade, times scalingFactor (default 1).
            if nargin < 2
                scalingFactor = 1.0;
            end
            n = obj.SpaceDimensions;
            k = obj.SubspaceDimensions;
            if k == 0
                r = obj.Space.pseudoscalar(obj.Weight * scalingFactor);
                return;
            end
            if k == n
                r = obj.Space.scalar(obj.Weight * scalingFactor * ...
                    nuga.GrassmannSubspace.determinantSign(obj.BasisMatrix, obj.Tolerances.Zero));
                return;
            end
            [w, b] = obj.getHodgeDualData();
            r = obj.new(b, w * scalingFactor);
        end

        function r = hodgeUndual(obj, scalingFactor)
            %HODGEUNDUAL Inverse of hodgeDual, times scalingFactor (default 1).
            if nargin < 2
                scalingFactor = 1.0;
            end
            n = obj.SpaceDimensions;
            k = obj.SubspaceDimensions;
            if mod(k, 2) == 1 && mod(n, 2) == 0
                sgn = -1;
            else
                sgn = 1;
            end
            r = obj.hodgeDual(scalingFactor * sgn);
        end

        % --------------------------------------------------- set operations

        function r = join(obj, other)
            %JOIN Smallest subspace containing both spans (unit weight).
            da = obj.SubspaceDimensions;
            db = other.SubspaceDimensions;
            if da == 0 && db == 0
                r = obj.Space.scalar(1.0);
                return;
            end
            if da == 0
                r = other.withWeight(1.0);
                return;
            end
            if db == 0
                r = obj.withWeight(1.0);
                return;
            end
            span = obj.Space.subspace([obj.BasisMatrix, other.BasisMatrix], 1.0, false);
            if span.SubspaceDimensions == 0
                r = obj.Space.scalar(1.0);
            else
                r = span.withWeight(1.0);
            end
        end

        function r = union(obj, other)
            %UNION Alias of join.
            r = obj.join(other);
        end

        function r = meet(obj, other)
            %MEET Intersection of the spans (unit weight; the zero scalar when trivial).
            if obj.SubspaceDimensions == 0 || other.SubspaceDimensions == 0
                r = obj.Space.scalarZero();
                return;
            end
            [u, s] = nuga.GrassmannSubspace.svdFull(obj.BasisMatrix.' * other.BasisMatrix);
            common = find(s >= 1.0 - obj.Tolerances.Rank);
            if isempty(common)
                r = obj.Space.scalarZero();
                return;
            end
            r = obj.new(obj.BasisMatrix * u(:, common), 1.0);
        end

        function r = intersection(obj, other)
            %INTERSECTION Alias of meet.
            r = obj.meet(other);
        end

        function r = symmetricDifference(obj, other)
            %SYMMETRICDIFFERENCE Complement of the meet inside the join (unit weight).
            j = obj.join(other);
            m = obj.meet(other);
            if m.SubspaceDimensions == 0
                r = j;
                return;
            end
            if j.SubspaceDimensions == m.SubspaceDimensions
                r = obj.Space.scalarZero();
                return;
            end
            qj = j.BasisMatrix;
            qm = m.BasisMatrix;
            span = obj.Space.subspace(qj - qm * (qm.' * qj), 1.0, false);
            if span.SubspaceDimensions == 0
                r = obj.Space.scalarZero();
            else
                r = span.withWeight(1.0);
            end
        end

        function r = directSum(obj, varargin)
            %DIRECTSUM Outer product with one or more blades: s.directSum(a, b, ...) or s.directSum({a, b}).
            others = varargin;
            if isscalar(others) && iscell(others{1})
                others = others{1};
            end
            if isempty(others)
                r = obj;
                return;
            end
            n = obj.SpaceDimensions;
            totalDim = obj.SubspaceDimensions;
            totalW = obj.Weight;
            for i = 1:numel(others)
                o = others{i};
                if o.SpaceDimensions ~= n
                    error('nuga:ValueError', 'All subspaces must belong to spaces of the same dimension.');
                end
                totalDim = totalDim + o.SubspaceDimensions;
                totalW = totalW * o.Weight;
            end
            if totalDim > n
                r = obj.Space.scalarZero();
                return;
            end
            bases = cellfun(@(o) o.BasisMatrix, others(:).', 'UniformOutput', false);
            r = obj.fromLinearImage([obj.BasisMatrix, bases{:}], totalW, 1.0);
        end

        function r = getReciprocalSubspace(obj)
            %GETRECIPROCALSUBSPACE Blade B with A * B = 1 (same frame, weight rev / w).
            if obj.Weight == 0.0
                error('nuga:RuntimeError', 'Cannot compute the reciprocal of a zero subspace.');
            end
            k = obj.SubspaceDimensions;
            if k == 0
                r = obj.Space.scalar(1.0 / obj.Weight);
                return;
            end
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(k)
                rev = -1.0;
            else
                rev = 1.0;
            end
            r = obj.new(obj.BasisMatrix, rev / obj.Weight);
        end

        function b = getReciprocalBasis(obj)
            %GETRECIPROCALBASIS Reciprocal frame of the basis (the basis itself for M = I).
            b = obj.BasisMatrix;
        end

        function nv = getGrassmannOrientedHyperplaneNormal(obj)
            %GETGRASSMANNORIENTEDHYPERPLANENORMAL Weighted normal of a hyperplane blade (its Hodge dual vector).
            if obj.SubspaceDimensions ~= obj.SpaceDimensions - 1
                error('nuga:RuntimeError', 'Subspace must be a hyperplane (dimension n-1).');
            end
            [w, b] = obj.getHodgeDualData();
            nv = b(:, 1) * w;
        end

        % -------------------------------------------------------- factoring

        function r = factorOut(obj, subspace)
            %FACTOROUT Blade B with A = B ^ subspace (subspace contained in this span).
            k = obj.SubspaceDimensions;
            m = subspace.SubspaceDimensions;
            tol = obj.Tolerances;
            if m == 0
                if abs(subspace.Weight) <= tol.Zero
                    error('nuga:RuntimeError', 'Cannot factor out a zero-weight scalar.');
                end
                r = obj.new(obj.BasisMatrix, obj.Weight / subspace.Weight);
                return;
            end
            if m > k
                error('nuga:RuntimeError', 'Cannot factor out a subspace of higher dimension.');
            end
            if abs(subspace.Weight) <= tol.Zero
                error('nuga:RuntimeError', 'Cannot factor out a zero-weight subspace.');
            end
            x = obj.BasisMatrix.' * subspace.BasisMatrix;
            if any(abs(x.' * x - eye(m)) > tol.Geometric, 'all')
                error('nuga:RuntimeError', 'The provided subspace is not completely contained within this subspace.');
            end
            if m == k
                r = obj.Space.scalar(obj.Weight / subspace.Weight * nuga.GrassmannSubspace.determinantSign(x, tol.Zero));
                return;
            end
            [q, ~] = qr(x);
            dimA = k - m;
            ua = q(:, m + 1:m + dimA);
            if nuga.GrassmannSubspace.determinantSign([ua, x], tol.Zero) < 0
                ua(:, 1) = -ua(:, 1);
            end
            r = obj.new(obj.BasisMatrix * ua, obj.Weight / subspace.Weight);
        end

        function r = factorOutVector(obj, v)
            %FACTOROUTVECTOR Blade B with A = B ^ v (v in this span).
            v = nuga.kernels.Utils.asVector(v);
            if numel(v) ~= obj.SpaceDimensions
                error('nuga:ValueError', 'Vector dimension must match the space dimensions.');
            end
            if obj.SubspaceDimensions == 0
                error('nuga:RuntimeError', 'Cannot factor a vector out of a scalar subspace.');
            end
            vn = nuga.kernels.Utils.safeNorm(v);
            if ~(vn > obj.Tolerances.Zero)
                error('nuga:RuntimeError', 'Cannot factor out a zero vector.');
            end
            x = obj.BasisMatrix.' * v;
            sine = norm(v - obj.BasisMatrix * x) / vn;
            if sine * sine > obj.Tolerances.Geometric
                error('nuga:RuntimeError', '%s', ['Vector v is not contained in this subspace. The decomposition A = B ' ...
                    char(8743) ' v has no exact solution.']);
            end
            r = obj.factorOutLocalVector(x);
        end

        function r = factorOutProjectionOfVector(obj, v)
            %FACTOROUTPROJECTIONOFVECTOR Blade B with A = B ^ P(v), P the projection onto this span.
            if obj.SubspaceDimensions == 0
                error('nuga:RuntimeError', 'Cannot factor a vector out of a scalar subspace.');
            end
            r = obj.factorOutLocalVector(obj.getMetricCrossVector(v));
        end

        function r = inverseProjectionOfVector(obj, vector)
            %INVERSEPROJECTIONOFVECTOR Inverse P(v) / |P(v)|^2 of the projection of v, as a grade-1 blade.
            if obj.SubspaceDimensions == 0
                error('nuga:RuntimeError', 'Left contraction with a scalar subspace yields zero, which has no inverse.');
            end
            x = obj.getMetricCrossVector(vector);
            xn = nuga.kernels.Utils.safeNorm(x);
            if ~(xn > 0.0) || ~isfinite(xn)
                error('nuga:RuntimeError', 'The projection of the vector onto the subspace is null or zero. Its inverse is undefined.');
            end
            % Deviation from C# (kept from NuGApy): the length goes to the weight, so a short
            % result is not cut to the zero vector.
            r = obj.Space.vector(obj.BasisMatrix * (x / xn), 'Weight', 1.0 / xn);
        end

        function [a, b] = decompose(obj, vector, subspace2)
            %DECOMPOSE Split v = a + b with a in this span and b in the span of subspace2 (direct sum).
            %   The parts are oblique, not projections. They come from one QR factorization
            %   [Q1, Q2] = Z*R of the frames. The Gram matrix of the combined frame would
            %   square its condition number when the two subspaces are close to each other.
            v = nuga.kernels.Utils.asVector(vector);
            n = obj.SpaceDimensions;
            if numel(v) ~= n || subspace2.SpaceDimensions ~= n
                error('nuga:ValueError', 'Dimension mismatch.');
            end
            da = obj.SubspaceDimensions;
            db = subspace2.SubspaceDimensions;
            if da == 0 && db == 0
                a = zeros(n, 1);
                b = zeros(n, 1);
                return;
            end
            if db == 0
                a = obj.projectVector(v);
                b = zeros(n, 1);
                return;
            end
            if da == 0
                a = zeros(n, 1);
                b = subspace2.projectVector(v);
                return;
            end
            m = da + db;
            if m > n
                error('nuga:RuntimeError', 'Cannot decompose vector: Subspaces intersect (not a Direct Sum).');
            end
            frame = [obj.BasisMatrix, subspace2.BasisMatrix];
            s = svd(frame);
            if ~(s(m) > obj.Tolerances.Rank * max(1.0, s(1)))
                error('nuga:RuntimeError', 'Cannot decompose vector: Subspaces intersect (not a Direct Sum).');
            end
            [z, r] = qr(frame, 'econ');
            x = r \ obj.coordinatesInOrthonormalFrame(z, v);
            a = obj.BasisMatrix * x(1:da);
            b = subspace2.BasisMatrix * x(da + 1:end);
        end

        function r = randomizeBasis(obj, rng, ignoreOrientation)
            %RANDOMIZEBASIS Same blade with a random orthonormal basis of its span (RandStream rng).
            %   With ignoreOrientation true the orientation is random too.
            if nargin < 2 || isempty(rng)
                rng = RandStream.getGlobalStream();
            end
            if nargin < 3 || isempty(ignoreOrientation)
                ignoreOrientation = false;
            end
            k = obj.SubspaceDimensions;
            if k == 0
                r = obj;
                return;
            end
            if k == 1
                if rand(rng) > 0.5
                    flip = 1.0;
                else
                    flip = -1.0;
                end
                r = obj.new(obj.BasisMatrix * flip, obj.Weight * flip);
                return;
            end
            [q, rr] = qr(randn(rng, k, k));
            signs = ones(1, k);
            signs(nuga.GrassmannSubspace.diagOf(rr) < 0) = -1.0;
            q = q .* signs;
            if ignoreOrientation
                w = obj.Weight;
            else
                w = obj.Weight * nuga.GrassmannSubspace.determinantSign(q, obj.Tolerances.Zero);
            end
            r = obj.new(obj.BasisMatrix * q, w);
        end

        function r = filterBasisVectors(obj, predicate)
            %FILTERBASISVECTORS Blade spanned by the basis vectors v with predicate(v) true (same weight).
            k = obj.SubspaceDimensions;
            keep = false(1, k);
            for j = 1:k
                keep(j) = logical(predicate(obj.BasisMatrix(:, j)));
            end
            if any(keep)
                b = obj.BasisMatrix(:, keep);
            else
                b = zeros(obj.SpaceDimensions, 0);
            end
            r = obj.new(b, obj.Weight);
        end

        % -------------------------------------------------------- distances

        function angles = getPrincipalAngles(obj, subspace2)
            %GETPRINCIPALANGLES Principal angles (ascending column) between the spans (pi/2 for a scalar).
            if obj.SubspaceDimensions == 0 || subspace2.SubspaceDimensions == 0
                angles = pi / 2.0;
                return;
            end
            angles = nuga.kernels.Linalg.euclideanPrincipalAngles(obj.BasisMatrix, subspace2.BasisMatrix);
        end

        function a = getMinPrincipalAngle(obj, subspace2)
            %GETMINPRINCIPALANGLE Smallest principal angle.
            angles = obj.getPrincipalAngles(subspace2);
            a = angles(1);
        end

        function a = getMaxPrincipalAngle(obj, subspace2)
            %GETMAXPRINCIPALANGLE Largest principal angle.
            angles = obj.getPrincipalAngles(subspace2);
            a = angles(end);
        end

        function d = getGapDistance(obj, subspace2)
            %GETGAPDISTANCE Sine of the largest principal angle (1 for different grades).
            k1 = obj.SubspaceDimensions;
            k2 = subspace2.SubspaceDimensions;
            if k1 == 0 && k2 == 0
                d = 0.0;
                return;
            end
            if k1 == 0 || k2 == 0 || k1 ~= k2
                d = 1.0;
                return;
            end
            if obj == subspace2
                d = 0.0;
                return;
            end
            d = nuga.kernels.Linalg.largestPrincipalSine(obj.BasisMatrix, subspace2.BasisMatrix);
        end

        function d = getGeodesicDistance(obj, subspace2)
            %GETGEODESICDISTANCE RMS of the principal angles (missing angles count as pi/2).
            k1 = obj.SubspaceDimensions;
            k2 = subspace2.SubspaceDimensions;
            if k1 == 0 && k2 == 0
                d = 0.0;
                return;
            end
            angles = obj.getPrincipalAngles(subspace2);
            angles = angles(:);
            while numel(angles) < max(k1, k2)
                angles(end + 1, 1) = pi / 2.0; %#ok<AGROW>
            end
            if isempty(angles)
                d = 0.0;
                return;
            end
            if ~all(isfinite(angles))
                error('nuga:RuntimeError', 'Principal-angle computation produced a non-finite value.');
            end
            d = sqrt(sum(angles(:) .^ 2) / numel(angles));
        end

        function d = getChordalDistance(obj, other)
            %GETCHORDALDISTANCE sqrt(sum sin^2) of the principal angles (same grade only).
            if obj.SubspaceDimensions ~= other.SubspaceDimensions
                error('nuga:ValueError', 'Chordal distance requires subspaces of the exact same dimension.');
            end
            if obj == other || obj.SubspaceDimensions == 0
                d = 0.0;
                return;
            end
            angles = nuga.kernels.Linalg.euclideanPrincipalAngles(obj.BasisMatrix, other.BasisMatrix);
            d = sqrt(sum(sin(angles(:)) .^ 2));
        end

        function d = getBladeDistance(obj, other)
            %GETBLADEDISTANCE Norm |A - B| of the difference of the blades as multivectors.
            k = obj.SubspaceDimensions;
            w1 = obj.Weight;
            w2 = other.Weight;
            if k ~= other.SubspaceDimensions
                d = hypot(w1, w2);
                return;
            end
            if k == 0
                d = abs(w1 - w2);
                return;
            end
            if w1 == 0.0 || w2 == 0.0
                d = hypot(w1, w2);
                return;
            end
            cross = nuga.GrassmannSubspace.determinantSign(obj.BasisMatrix.' * other.BasisMatrix, obj.Tolerances.Zero);
            if cross == 0
                d = hypot(w1, w2);
                return;
            end
            angles = nuga.kernels.Linalg.euclideanPrincipalAngles(obj.BasisMatrix, other.BasisMatrix);
            if cross > 0
                omd = 0.0;
                for i = 1:numel(angles)
                    hs = sin(0.5 * angles(i));
                    u = 2.0 * hs * hs;
                    omd = omd * (1.0 - u) + u;
                end
            else
                omd = 1.0 + prod(cos(angles(:)));
            end
            dw = w1 - w2;
            d = sqrt(max(0.0, dw * dw + 2.0 * w1 * w2 * omd));
        end

        function v = getVolumeOverlap(obj, other)
            %GETVOLUMEOVERLAP |det(Q' Q_other)| (0 for different grades).
            if obj.SubspaceDimensions ~= other.SubspaceDimensions
                v = 0.0;
                return;
            end
            det = nuga.GrassmannSubspace.determinantData(obj.BasisMatrix.' * other.BasisMatrix, obj.Tolerances.Zero);
            v = abs(det.Value);
        end

        function v = getFrechetVariance(obj, subspaces)
            %GETFRECHETVARIANCE Mean squared chordal distance to the blades of the cell array subspaces.
            if isempty(subspaces)
                v = 0.0;
                return;
            end
            subspaces = nuga.GrassmannSubspace.asCellRow(subspaces);
            t = 0;
            for i = 1:numel(subspaces)
                d = obj.getChordalDistance(subspaces{i});
                t = t + d * d;
            end
            v = t / numel(subspaces);
        end

        % ---------------------------------------------------- interpolation

        function r = slerp(obj, target, t)
            %SLERP Geodesic interpolation of span and log-linear interpolation of weight, t in [0, 1].
            k = obj.SubspaceDimensions;
            n = obj.SpaceDimensions;
            z = obj.Tolerances.Zero;
            if k ~= target.SubspaceDimensions
                error('nuga:ValueError', 'Subspaces must have the exact same dimension to interpolate.');
            end
            if t <= z
                r = obj;
                return;
            end
            if t >= 1.0 - z
                r = target;
                return;
            end
            ma = max(z, abs(obj.Weight));
            mb = max(z, abs(target.Weight));
            mag = ma ^ (1.0 - t) * mb ^ t;
            if k == 0
                sa = sign(obj.Weight);
                sb = sign(target.Weight);
                sgn = nuga.GrassmannSubspace.pickSign(sa, sb, t);
                r = obj.new(zeros(n, 0), mag * sgn);
                return;
            end
            [u, s, v] = nuga.GrassmannSubspace.svdFull(obj.BasisMatrix.' * target.BasisMatrix);
            ua = obj.BasisMatrix * u;
            wv = target.BasisMatrix * v - ua .* s.';
            % One principal plane per column: rotate ua(:, j) by the fraction t of its angle.
            sinTheta = nuga.kernels.Utils.columnNorms(wv);
            theta = atan2(sinTheta, s.');
            ratio = sin(t * theta) ./ sinTheta;
            cosine = cos(t * theta);
            fixed = ~(sinTheta > 0.0);
            ratio(fixed) = 0.0;
            cosine(fixed) = 1.0;
            basis = ua .* cosine + wv .* ratio;
            if det(u) < 0.0
                du = -1;
            else
                du = 1;
            end
            if det(v) < 0.0
                dv = -1;
            else
                dv = 1;
            end
            sa = sign(obj.Weight) * du;
            sb = sign(target.Weight) * dv;
            sgn = nuga.GrassmannSubspace.pickSign(sa, sb, t);
            r = obj.new(basis, mag * sgn);
        end

        function r = getKarcherMean(obj, subspaces, maxIterations)
            %GETKARCHERMEAN Karcher (Frechet) mean on the Grassmannian of the blades of the cell array subspaces.
            %   The weight is the mean |w| with the sign of the orientation vote.
            if nargin < 3 || isempty(maxIterations)
                maxIterations = 30;
            end
            if isempty(subspaces)
                error('nuga:ValueError', 'Subspace list cannot be empty.');
            end
            subspaces = nuga.GrassmannSubspace.asCellRow(subspaces);
            count = numel(subspaces);
            k = subspaces{1}.SubspaceDimensions;
            n = subspaces{1}.SpaceDimensions;
            for i = 1:count
                if subspaces{i}.SubspaceDimensions ~= k
                    error('nuga:ValueError', 'All subspaces must have the same dimension to compute a mean.');
                end
            end
            if count == 1 || k == 0
                r = subspaces{1};
                return;
            end
            meanBasis = subspaces{1}.BasisMatrix;
            tol = subspaces{1}.Tolerances;
            for iteration = 1:maxIterations
                delta = zeros(n, k);
                for i = 1:count
                    p = subspaces{i}.BasisMatrix;
                    x = p * nuga.GrassmannSubspace.robustInvert(meanBasis.' * p, tol) - meanBasis;
                    [uu, SS, vv] = svd(x, 'econ');
                    ss = nuga.GrassmannSubspace.diagOf(SS);
                    delta = delta + (uu .* atan(ss).') * vv.';
                end
                delta = delta / count;
                if norm(delta, 'fro') < tol.Convergence
                    break;
                end
                [eu, ES, ev] = svd(delta, 'econ');
                es = nuga.GrassmannSubspace.diagOf(ES);
                nxt = ((meanBasis * ev) .* cos(es).' + eu .* sin(es).') * ev.';
                [q, rr] = qr(nxt, 'econ');
                signs = ones(1, size(q, 2));
                signs(nuga.GrassmannSubspace.diagOf(rr) < 0) = -1.0;
                meanBasis = q .* signs;
            end
            mag = 0.0;
            vote = 0;
            for i = 1:count
                sub = subspaces{i};
                mag = mag + abs(sub.Weight);
                rel = nuga.GrassmannSubspace.determinantSign(meanBasis.' * sub.BasisMatrix, tol.Zero);
                vote = vote + sign(sub.Weight) * sign(rel);
            end
            if vote < 0
                w = mag / count * -1.0;
            else
                w = mag / count * 1.0;
            end
            r = obj.Space.subspace(meanBasis, w, true);
        end

        % ---------------------------------------------------- least squares

        function x = solveConstrainedLeastSquares(obj, a, b)
            %SOLVECONSTRAINEDLEASTSQUARES argmin |A x - b| over x in the span (minimum norm).
            a = nuga.GrassmannSubspace.asMatrixArgument(a);
            b = nuga.kernels.Utils.asVector(b);
            if size(a, 2) ~= obj.SpaceDimensions
                error('nuga:ValueError', 'Matrix column count must match the space dimension.');
            end
            if obj.SubspaceDimensions == 0
                x = zeros(obj.SpaceDimensions, 1);
                return;
            end
            z = nuga.kernels.Utils.lstsq(a * obj.BasisMatrix, b);
            x = obj.BasisMatrix * z;
        end

        function x = solveConstrainedTotalLeastSquares(obj, a, b)
            %SOLVECONSTRAINEDTOTALLEASTSQUARES Total least squares solution of A x = b over x in the span.
            a = nuga.GrassmannSubspace.asMatrixArgument(a);
            b = nuga.kernels.Utils.asVector(b);
            if size(a, 2) ~= obj.SpaceDimensions
                error('nuga:ValueError', 'Matrix column count must match the space dimension.');
            end
            if obj.SubspaceDimensions == 0
                x = zeros(obj.SpaceDimensions, 1);
                return;
            end
            aug = [a * obj.BasisMatrix, b];
            [~, ~, V] = svd(aug);
            last = nuga.kernels.Linalg.refineSmallestSingularVector(aug, V(:, end));
            vz = last(1:obj.SubspaceDimensions);
            vl = last(end);
            if abs(vl) < obj.Tolerances.Zero
                error('nuga:RuntimeError', '%s', ['Total least squares solution is degenerate: v_last ' char(8776) ' 0.']);
            end
            x = obj.BasisMatrix * (-vz(:) / vl);
        end

        % -------------------------------------------------------- alignment

        function [aligned, similitude] = alignWithBasis(obj, k)
            %ALIGNWITHBASIS Householder-align the first k basis vectors with e1..ek: [aligned blade, similitude].
            basis = obj.BasisMatrix;
            [n, m] = size(basis);
            z = obj.Tolerances.Zero;
            normals = zeros(n, 0);
            for j = 1:min(k, m)
                x = basis(:, j);
                x(1:j - 1) = 0.0;
                xsq = x.' * x;
                if abs(xsq) < z
                    continue;
                end
                alpha = sqrt(xsq);
                if x(j) >= 0
                    alpha = -alpha;
                end
                v = x;
                v(j) = v(j) - alpha;
                vsq = v.' * v;
                if abs(vsq) < z
                    continue;
                end
                basis = basis + v * ((-2.0 / vsq) * (v.' * basis));
                normals(:, end + 1) = v / sqrt(vsq); %#ok<AGROW>
            end
            normals = normals(:, end:-1:1);
            aligned = obj.Space.subspace(basis, obj.Weight, false);
            similitude = obj.Space.similitude(normals);
        end

        function [aligned, similitude] = alignWithSubspace(obj, target)
            %ALIGNWITHSUBSPACE Householder-align the basis with the basis of target: [aligned blade, similitude].
            basis = obj.BasisMatrix;
            [n, k] = size(basis);
            tv = target.BasisMatrix;
            alignTol = 8.0 * nuga.kernels.Utils.MACHINE_EPSILON * max(1, n);
            zsq = obj.Tolerances.Zero ^ 2;
            refl = zeros(n, 0);
            for j = 1:min(k, target.SubspaceDimensions)
                x = basis(:, j);
                y = tv(:, j);
                for i = 1:j - 1
                    t = tv(:, i);
                    tsq = t.' * t;
                    if tsq <= zsq
                        continue;
                    end
                    x = x - ((x.' * t) / tsq) * t;
                    y = y - ((y.' * t) / tsq) * t;
                end
                xsq = x.' * x;
                ysq = y.' * y;
                if xsq <= zsq || ysq <= zsq
                    continue;
                end
                alpha = sqrt(xsq / ysq);
                dif = x - alpha * y;
                summ = x + alpha * y;
                dsq = dif.' * dif;
                ssq = summ.' * summ;
                if sqrt(dsq) <= alignTol * sqrt(xsq)
                    continue;
                end
                if dsq >= ssq
                    basis = basis + dif * ((-2.0 / dsq) * (dif.' * basis));
                    refl(:, end + 1) = dif / sqrt(dsq); %#ok<AGROW>
                else
                    basis = basis + summ * ((-2.0 / ssq) * (summ.' * basis));
                    refl(:, end + 1) = summ / sqrt(ssq); %#ok<AGROW>
                    basis = basis + y * ((-2.0 / ysq) * (y.' * basis));
                    refl(:, end + 1) = y / sqrt(ysq); %#ok<AGROW>
                end
            end
            refl = refl(:, end:-1:1);
            aligned = obj.Space.subspace(basis, obj.Weight, false);
            similitude = obj.Space.similitude(refl);
        end

        function r = alignTo(obj, reflected, target)
            %ALIGNTO Blade reflected rotated by the direct rotation taking its span to the span of target.
            rot = nuga.kernels.Linalg.optimalEuclideanSubspaceRotation(reflected.BasisMatrix, target.BasisMatrix);
            r = nuga.GrassmannSubspace(obj.Space, rot * reflected.BasisMatrix, reflected.Weight, true);
        end

        function R = getOptimalSubspaceRotationMatrix(obj, subspace2, weights)
            %GETOPTIMALSUBSPACEROTATIONMATRIX Direct rotation taking this span to the span of subspace2.
            if nargin < 3
                weights = [];
            end
            R = nuga.kernels.Linalg.optimalEuclideanSubspaceRotation(obj.BasisMatrix, subspace2.BasisMatrix, weights);
        end

        function R = getOptimalBasisRotationMatrix(obj, subspace2, weights)
            %GETOPTIMALBASISROTATIONMATRIX Kabsch rotation taking this basis to the basis of subspace2 (optional column weights).
            if nargin < 3
                weights = [];
            end
            R = nuga.kernels.Linalg.optimalEuclideanFrameRotationWeighted(obj.BasisMatrix, subspace2.BasisMatrix, weights);
        end

        % ------------------------------------------------------------- text

        function terms = getGaBasisScalarDictionary(obj, scalingFactor)
            %GETGABASISSCALARDICTIONARY Outer-product coordinates of the blade (times scalingFactor).
            %   Struct array with fields Indices (sorted 1-based row) and Value, in the
            %   lexicographic order of the index sets; terms with |Value| <= Zero*|w*s| are omitted.
            if nargin < 2
                scalingFactor = 1.0;
            end
            n = obj.SpaceDimensions;
            k = obj.SubspaceDimensions;
            ws = obj.Weight * scalingFactor;
            scale = abs(ws);
            tol = obj.Tolerances.Zero * scale;
            terms = struct('Indices', {}, 'Value', {});
            if k == 0
                if scale > tol
                    terms(1).Indices = zeros(1, 0);
                    terms(1).Value = ws;
                end
                return;
            end
            if scale <= tol
                return;
            end
            combos = nuga.GrassmannSubspace.combinations(n, k);
            values = ws * nuga.kernels.Utils.columnMinors(obj.BasisMatrix, combos);
            keep = abs(values) > tol;
            terms = struct('Indices', num2cell(combos(keep, :), 2), 'Value', num2cell(values(keep))).';
            if isempty(terms)
                terms = struct('Indices', {}, 'Value', {});
            end
        end

        function s = toGaText(obj, basisSubscripts)
            %TOGATEXT Text form of the blade, e.g. '2 <1,3> - <2,3>' (optional basis subscripts).
            if nargin < 2
                basisSubscripts = [];
            end
            s = obj.formatTerms(basisSubscripts, false);
        end

        function s = toGaLatex(obj, basisSubscripts)
            %TOGALATEX LaTeX form of the blade (optional basis subscripts).
            if nargin < 2
                basisSubscripts = [];
            end
            s = obj.formatTerms(basisSubscripts, true);
        end

        function s = toString(obj)
            %TOSTRING Same as toGaText (Python __str__).
            s = obj.toGaText();
        end

        function disp(obj)
            %DISP Print toString.
            if isscalar(obj)
                fprintf('%s\n', obj.toString());
            else
                builtin('disp', obj);
            end
        end
    end

    % =====================================================================
    methods (Hidden)
        % ---------------------------------------------- overridable hooks

        function s = baseGrassmannSpaceImpl(obj)
            %BASEGRASSMANNSPACEIMPL Value of BaseGrassmannSpace (overridden by QuadraticSubspace).
            s = obj.Space;
        end

        function s = baseSpaceImpl(obj)
            %BASESPACEIMPL Value of BaseSpace (overridden by QuadraticSubspace).
            s = obj.Space;
        end

        function s = metricEntryScaleImpl(~)
            %METRICENTRYSCALEIMPL Scale of the metric entries (1 for M = I); used by relative rank thresholds.
            s = 1.0;
        end

        function g = metricGramMatrixImpl(obj)
            %METRICGRAMMATRIXIMPL Value of MetricGramMatrix (identity for M = I).
            g = nuga.GrassmannSubspace.identityOfOrder(obj.SubspaceDimensions);
        end

        function g = weightedMetricGramMatrixImpl(obj)
            %WEIGHTEDMETRICGRAMMATRIXIMPL Value of WeightedMetricGramMatrix.
            k = obj.SubspaceDimensions;
            g = nuga.GrassmannSubspace.identityOfOrder(k);
            if k == 0 || obj.Weight == 1.0
                return;
            end
            g = g * abs(obj.Weight) ^ (2.0 / k);
        end

        % ------------------------------------------------------- internals

        function s = new(obj, basis, weight, assumeOrthonormal)
            %NEW Blade of the same space (Python _new; assumeOrthonormal defaults to true).
            if nargin < 4
                assumeOrthonormal = true;
            end
            s = obj.Space.subspace(basis, weight, assumeOrthonormal);
        end

        function c = crossGram(obj, other)
            %CROSSGRAM Q' Q_other.
            c = obj.BasisMatrix.' * other.BasisMatrix;
        end

        function v = sumSquaredPrincipalSines(obj, other)
            %SUMSQUAREDPRINCIPALSINES |Q_other - Q Q' Q_other|_F^2.
            c = obj.crossGram(other);
            residual = other.BasisMatrix - obj.BasisMatrix * c;
            v = sum(residual .* residual, 'all');
        end

        function s = relativeOrientationSign(obj, other)
            %RELATIVEORIENTATIONSIGN Sign of det(Q' Q_other).
            k = obj.SubspaceDimensions;
            a = obj.BasisMatrix;
            b = other.BasisMatrix;
            if k == 1
                s = sign(nuga.kernels.Utils.dot(a(:, 1), b(:, 1)));
                return;
            end
            if k == 2
                g00 = nuga.kernels.Utils.dot(a(:, 1), b(:, 1));
                g01 = nuga.kernels.Utils.dot(a(:, 1), b(:, 2));
                g10 = nuga.kernels.Utils.dot(a(:, 2), b(:, 1));
                g11 = nuga.kernels.Utils.dot(a(:, 2), b(:, 2));
                s = sign(nuga.kernels.Utils.fma(g00, g11, -g01 * g10));
                return;
            end
            s = nuga.kernels.Utils.determinantSignInPlace(obj.crossGram(other), obj.Tolerances.Zero);
        end

        function r = combineSameGrade(obj, other, subtract)
            %COMBINESAMEGRADE Sum (or difference) of two blades of the same grade.
            k = obj.SubspaceDimensions;
            n = obj.SpaceDimensions;
            if other.SpaceDimensions ~= n
                error('nuga:ValueError', 'Subspaces must belong to spaces of the same dimension.');
            end
            if k ~= other.SubspaceDimensions
                if subtract
                    verb = 'subtract';
                    prep = 'from';
                else
                    verb = 'add';
                    prep = 'to';
                end
                error('nuga:RuntimeError', 'Dimension mismatch: Cannot %s a grade-%d subspace %s a grade-%d subspace.', ...
                    verb, other.SubspaceDimensions, prep, k);
            end
            if subtract
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            if k == 0
                r = obj.withWeight(obj.Weight + sgn * other.Weight);
                return;
            end
            if k == 1
                r = obj.Space.vector(obj.toVector() + sgn * other.toVector());
                return;
            end
            if k == n - 1
                n1 = obj.getGrassmannOrientedHyperplaneNormal();
                n2 = other.getGrassmannOrientedHyperplaneNormal();
                r = obj.Space.hyperplaneFromNormal(n1 + sgn * n2);
                return;
            end
            if k ~= n && ~(obj.sumSquaredPrincipalSines(other) <= obj.Tolerances.Equivalence * k)
                if subtract
                    op = 'Subtraction';
                else
                    op = 'Addition';
                end
                error('nuga:RuntimeError', ['Subspaces are not parallel. %s would result in a ' ...
                    'mathematically invalid or mixed-grade structure.'], op);
            end
            rel = obj.relativeOrientationSign(other);
            r = obj.withWeight(obj.Weight + sgn * other.Weight * rel);
        end

        function r = fromLinearImage(obj, mappedBasis, weight, mapNorm)
            %FROMLINEARIMAGE Blade of the image of an orthonormal basis under a linear map.
            %   mapNorm is the size of the map. The result is the zero blade if the map loses a
            %   dimension: a column that adds no more than Rank * mapNorm to the span of the
            %   columns before it is rounding noise. For an invertible map pass 0.
            k = size(mappedBasis, 2);
            if k > 0
                if ~all(isfinite(mappedBasis(:)))
                    error('nuga:ValueError', 'Basis vectors must be finite.');
                end
                [q, w] = nuga.GrassmannSubspace.orthonormalizeImage(mappedBasis, weight, obj.Tolerances.Rank * mapNorm);
                if isempty(q)
                    r = obj.Space.scalarZero();
                    return;
                end
                if isfinite(w)
                    r = obj.new(q, w);
                    return;
                end
            end
            r = obj.Space.subspace(mappedBasis, weight, false);
            if r.SubspaceDimensions ~= k
                r = obj.Space.scalarZero();
            end
        end

        function x = coordinatesInOrthonormalFrame(~, z, v)
            %COORDINATESINORTHONORMALFRAME Coordinates of the metric projection of v on the span of z.
            x = z.' * v;
        end

        function r = vectorContraction(obj, v, right)
            %VECTORCONTRACTION Left (right = false) or right contraction with a vector.
            k = obj.SubspaceDimensions;
            if k == 0
                r = obj.Space.scalarZero();
                return;
            end
            v = nuga.kernels.Utils.asVector(v, obj.SpaceDimensions);
            c = obj.getMetricCrossVector(v);
            if k == 1
                r = obj.Space.scalar(obj.Weight * c(1));
                return;
            end
            cNorm = nuga.kernels.Utils.safeNorm(c);
            vNorm = nuga.kernels.Utils.safeNorm(v);
            if ~(cNorm > obj.Tolerances.Zero * obj.MetricEntryScale * vNorm)
                r = obj.Space.scalarZero();
                return;
            end
            vh = c / cNorm;
            if vh(1) >= 0.0
                sgn = 1.0;
            else
                sgn = -1.0;
            end
            vh(1) = vh(1) + sgn;
            factor = 2.0 / nuga.kernels.Utils.dot(vh, vh);
            h = eye(k) - factor * (vh * vh.');
            nul = h(:, 2:end);
            nul(:, 1) = -nul(:, 1);
            weight = obj.Weight * (-sgn * cNorm);
            if right && mod(k - 1, 2) ~= 0
                weight = -weight;
            end
            r = obj.new(obj.BasisMatrix * nul, weight);
        end

        function r = factorOutLocalVector(obj, x)
            %FACTOROUTLOCALVECTOR Blade B with A = B ^ (Q x), x in local coordinates.
            k = obj.SubspaceDimensions;
            x = double(x(:));
            xNorm = nuga.kernels.Utils.safeNorm(x);
            if ~(xNorm > 0.0) || ~isfinite(xNorm)
                error('nuga:RuntimeError', 'The vector to factor out has a zero (or non-finite) component in this subspace.');
            end
            if k == 1
                r = obj.Space.scalar(obj.Weight / x(1));
                return;
            end
            vh = x / xNorm;
            if vh(k) >= 0.0
                sgn = 1.0;
            else
                sgn = -1.0;
            end
            vh(k) = vh(k) + sgn;
            factor = 2.0 / nuga.kernels.Utils.dot(vh, vh);
            q = obj.BasisMatrix;
            w = q * vh;
            basis = q(:, 1:k - 1) - w * (vh(1:k - 1) * factor).';
            if sgn < 0.0
                basis(:, 1) = -basis(:, 1);
            end
            r = obj.new(basis, obj.Weight / xNorm);
        end

        function s = formatTerms(obj, basisSubscripts, latex)
            %FORMATTERMS Text or LaTeX form of the outer-product coordinates.
            n = obj.SpaceDimensions;
            if isempty(basisSubscripts)
                bs = arrayfun(@(i) sprintf('%d', i), 1:n, 'UniformOutput', false);
            elseif ischar(basisSubscripts) || (isstring(basisSubscripts) && isscalar(basisSubscripts))
                bs = num2cell(char(basisSubscripts));   % a Python str is a sequence of characters
            else
                bs = cellstr(basisSubscripts);
                bs = cellfun(@char, bs, 'UniformOutput', false);
            end
            if numel(bs) ~= n
                error('nuga:RuntimeError', 'basis subscripts must match the space dimension');
            end
            eqTol = obj.Tolerances.Equivalence;
            terms = obj.getGaBasisScalarDictionary();
            if ~isempty(terms)
                terms = terms(abs([terms.Value]) > obj.Tolerances.Zero);
            end
            if isempty(terms)
                s = '0';
                return;
            end
            if ~isempty(terms(1).Indices)
                [~, order] = sortrows(vertcat(terms.Indices));
                terms = terms(order);
            end
            s = '';
            for idx = 1:numel(terms)
                c = terms(idx).Value;
                if idx == 1
                    if c < 0
                        prefix = '-';
                    else
                        prefix = '';
                    end
                elseif c < 0
                    prefix = ' - ';
                else
                    prefix = ' + ';
                end
                a = abs(c);
                key = terms(idx).Indices;
                if isempty(key)
                    s = [s, prefix, nuga.GrassmannSubspace.formatNumber(a, latex, eqTol)]; %#ok<AGROW>
                    continue;
                end
                if abs(a - 1.0) <= eqTol
                    coeff = '';
                else
                    coeff = [nuga.GrassmannSubspace.formatNumber(a, latex, eqTol), ' '];
                end
                label = strjoin(bs(key), ',');
                if latex
                    blade = ['\boldsymbol{e}_{', label, '}'];
                else
                    blade = ['<', label, '>'];
                end
                s = [s, prefix, coeff, blade]; %#ok<AGROW>
            end
        end

        function s = repr(obj)
            %REPR Python __repr__ text.
            s = sprintf('GrassmannSubspace(grade=%d, weight=%s, n=%d)', obj.Grade, ...
                nuga.GrassmannSubspace.formatG(obj.Weight), obj.SpaceDimensions);
        end
    end

    % =====================================================================
    methods (Static)
        function s = fromColumnVectors(space, basis, weight, assumeOrthonormal)
            %FROMCOLUMNVECTORS Blade spanned by the columns of basis.
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            s = nuga.GrassmannSubspace(space, basis, weight, assumeOrthonormal);
        end

        function s = fromVectors(space, vectors, weight, assumeOrthonormal)
            %FROMVECTORS Blade spanned by the vectors (columns of a matrix or a cell array of vectors).
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            m = nuga.GrassmannSubspace.stackVectors(vectors, space.Dimensions);
            s = nuga.GrassmannSubspace(space, m, weight, assumeOrthonormal);
        end

        function s = fromPoints(space, points, subspaceDimension, weight)
            %FROMPOINTS Best-fit subspace (through the origin) of dimension at most subspaceDimension.
            %   points: the points as columns of a matrix, or a cell array of vectors.
            if nargin < 4 || isempty(weight)
                weight = 1.0;
            end
            if subspaceDimension < 0
                error('nuga:ValueError', 'subspace_dimension must be non-negative');
            end
            data = nuga.GrassmannSubspace.stackVectors(points, space.Dimensions);
            if size(data, 1) ~= space.Dimensions
                error('nuga:ValueError', 'Point dimension must match the space dimensions.');
            end
            [u, S] = svd(data, 'econ');
            sv = nuga.GrassmannSubspace.diagOf(S);
            if isempty(sv)
                maxS = 0.0;
            else
                maxS = sv(1);
            end
            r = sum(sv > maxS * space.Tolerances.Rank);
            k = min(r, subspaceDimension);
            s = nuga.GrassmannSubspace(space, u(:, 1:k), weight, true);
        end

        function e = getInvariantEigenspaces(space, linearMap)
            %GETINVARIANTEIGENSPACES Generalized eigenspaces of the linear map (struct array Eigenvalue/Subspace).
            e = space.getGeneralizedEigenspaces(linearMap);
        end
    end

    % =====================================================================
    methods (Static, Hidden)
        % ------------------------------------ module helpers of grassmann.py

        function I = identityOfOrder(k)
            %IDENTITYOFORDER eye(k) (0 x 0 for k = 0).
            if k
                I = eye(k);
            else
                I = zeros(0, 0);
            end
        end

        function s = determinantSign(m, zeroTolerance)
            %DETERMINANTSIGN Sign of det(m) by pivoted elimination (1 for an empty matrix).
            if isempty(m)
                s = 1;
                return;
            end
            s = nuga.kernels.Utils.determinantSignInPlace(m, zeroTolerance);
        end

        function [basis, w] = fromSvd(u, s, vt, weight, tol, n)
            %FROMSVD Basis and weight from an SVD (u, s, vt = V') of a frame.
            if isempty(s)
                maxS = 0.0;
            else
                maxS = s(1);
            end
            threshold = max(maxS * tol.Rank, tol.Rank);
            significant = s(s > threshold);
            r = numel(significant);
            if r == 0
                basis = zeros(n, 0);
                w = 0.0;
                return;
            end
            basis = u(:, 1:r);
            orientation = nuga.GrassmannSubspace.determinantSign(vt(1:r, 1:r), tol.Zero);
            w = nuga.kernels.DeterminantData.scaledProduct([weight * orientation; significant(:)]);
        end

        function size_ = hyperplaneImageSize(b, factor)
            %HYPERPLANEIMAGESIZE Map size for fromLinearImage of the image b under I - factor * n * n'.
            %   A reflection (factor 2) keeps every dimension; a projection can lose one.
            if factor == 2.0
                size_ = 0.0;
            else
                size_ = max(1.0, norm(b, 'fro'));
            end
        end

        function [q, r] = positiveQr(a)
            %POSITIVEQR Thin QR factorization with a non-negative diagonal of R.
            [q, r] = qr(a, 'econ');
            signs = ones(1, size(r, 1));
            signs(nuga.GrassmannSubspace.diagOf(r) < 0.0) = -1.0;
            q = q .* signs;
            r = r .* signs.';
        end

        function [q, w] = orthonormalizeByQr(a, weight, tol)
            %ORTHONORMALIZEBYQR Orthonormal basis and weight of a frame with k <= n columns.
            %   The columns are scaled to lengths in [1/2, 1) by powers of two before the rank
            %   test, so columns of very different lengths do not look dependent. The scaling is
            %   exact, and the lengths go back into the weight. Only a frame that is still
            %   nearly dependent goes through the slower SVD.
            [n, k] = size(a);
            lengths = zeros(1, k);
            for j = 1:k
                lengths(j) = nuga.kernels.Utils.safeNorm(a(:, j));
            end
            if all(lengths > tol.Zero)
                [~, e] = log2(lengths);
                [q, r] = nuga.GrassmannSubspace.positiveQr(pow2(a, -repmat(e, n, 1)));
                d = nuga.GrassmannSubspace.diagOf(r);
                if all(d > tol.Rank)
                    volume = nuga.kernels.DeterminantData.fromProduct(d);
                    volume = volume.times(nuga.kernels.DeterminantData(weight, sum(e)));
                    w = volume.Value;
                    return;
                end
            end
            [q, r] = nuga.GrassmannSubspace.positiveQr(a);
            [ur, SR, vr] = svd(r);
            [q, w] = nuga.GrassmannSubspace.fromSvd(q * ur, nuga.GrassmannSubspace.diagOf(SR), vr.', weight, tol, n);
        end

        function [q, w] = orthonormalizeImage(mapped, weight, minimum)
            %ORTHONORMALIZEIMAGE Orthonormal basis and weight of a mapped orthonormal frame, or [].
            %   The lengths of the mapped columns are results of the map, not a choice of the
            %   caller, so they are compared with minimum (rank tolerance times the size of the
            %   map) and not with each other.
            q = [];
            w = 0.0;
            if size(mapped, 2) > size(mapped, 1)
                return;
            end
            [basis, r] = nuga.GrassmannSubspace.positiveQr(mapped);
            d = nuga.GrassmannSubspace.diagOf(r);
            if ~all(d > minimum)
                return;
            end
            q = basis;
            w = nuga.kernels.DeterminantData.scaledProduct([weight; d]);
        end

        function [basis, w] = orthonormalizeBySvd(a, weight, tol)
            %ORTHONORMALIZEBYSVD Orthonormal basis and weight of a frame through its thin SVD.
            [u, S, v] = svd(a, 'econ');
            [basis, w] = nuga.GrassmannSubspace.fromSvd(u, nuga.GrassmannSubspace.diagOf(S), v.', weight, tol, size(a, 1));
        end

        function [w, basis] = initializeBasis(basis, weight, assumeOrthonormal, tol)
            %INITIALIZEBASIS Validated [weight, orthonormal basis] of the constructor input.
            if ~isfinite(weight)
                error('nuga:ValueError', 'Subspace weight must be finite.');
            end
            src = double(basis);
            if ~all(isfinite(src), 'all')
                error('nuga:ValueError', 'Basis vectors must be finite.');
            end
            [n, cols] = size(src);
            if assumeOrthonormal || cols == 0
                w = weight;
                basis = src;
                return;
            end
            if cols == 1
                nrm = nuga.kernels.Utils.safeNorm(src);
                if nrm <= tol.Zero
                    w = 0.0;
                    basis = zeros(n, 0);
                    return;
                end
                w = weight * nrm;
                basis = src / nrm;
                return;
            end
            if cols <= n
                [b, w] = nuga.GrassmannSubspace.orthonormalizeByQr(src, weight, tol);
            else
                [b, w] = nuga.GrassmannSubspace.orthonormalizeBySvd(src, weight, tol);
            end
            basis = b;
        end

        function v = weightedDeterminant(w1, w2, det)
            %WEIGHTEDDETERMINANT w1 * w2 * det without overflow or underflow in between.
            %   det is a nuga.kernels.DeterminantData.
            d = det.times(w1);
            d = d.times(w2);
            v = d.Value;
        end

        function det = determinantData(m, zeroTolerance)
            %DETERMINANTDATA Determinant of a square matrix as a nuga.kernels.DeterminantData.
            %   An empty matrix has determinant 1. With a positive zeroTolerance, a numerically
            %   singular matrix gives exactly 0 instead of rounding noise.
            if isempty(m)
                det = nuga.kernels.DeterminantData(1.0);
                return;
            end
            if nargin >= 2 && zeroTolerance > 0.0
                scale = max(abs(nuga.GrassmannSubspace.diagOf(m)));
                if ~(scale > 0.0)
                    det = nuga.kernels.DeterminantData(1.0);
                    return;
                end
                s = svd(m);
                if s(1) > 0.0 && s(end) <= zeroTolerance * max(scale, 1.0) * s(1)
                    det = nuga.kernels.DeterminantData(0.0);
                    return;
                end
            end
            det = nuga.kernels.DeterminantData.fromSquareMatrix(m);
        end

        function X = robustInvert(m, tol)
            %ROBUSTINVERT Pseudo-inverse of a square matrix with a relative rank cut-off.
            [U, s, V] = nuga.GrassmannSubspace.svdFull(m);
            if isempty(s)
                maxS = 0.0;
            else
                maxS = s(1);
            end
            threshold = max(tol.Rank, size(m, 1) * tol.Rank * maxS);
            inv = zeros(size(s));
            big = s > threshold;
            inv(big) = 1.0 ./ s(big);
            X = (V .* inv.') * U.';
        end

        % ------------------------------------------------ MATLAB-side helpers

        function [U, s, V] = svdFull(A)
            %SVDFULL Full SVD with the singular values as a column (numpy.linalg.svd; V, not V').
            [U, S, V] = svd(A);
            s = nuga.GrassmannSubspace.diagOf(S);
        end

        function d = diagOf(A)
            %DIAGOF Main diagonal of any matrix as a column (numpy.diag of a 2-D array).
            m = min(size(A));
            d = reshape(A((0:m - 1) * (size(A, 1) + 1) + 1), [], 1);
        end

        function c = copySign(a, b)
            %COPYSIGN math.copysign(a, b) for non-NaN b.
            if b < 0 || (b == 0 && 1 / b < 0)
                c = -abs(a);
            else
                c = abs(a);
            end
        end

        function tf = isScalarNumber(x)
            %ISSCALARNUMBER True for a real numeric or logical scalar (Python int/float).
            tf = (isnumeric(x) || islogical(x)) && isscalar(x) && isreal(x);
        end

        function [obj, scalar] = splitScalarOperand(a, b, op, commutative)
            %SPLITSCALAROPERAND (blade, scalar) operands of a scalar operator; nuga:TypeError otherwise.
            if isa(a, 'nuga.GrassmannSubspace') && nuga.GrassmannSubspace.isScalarNumber(b)
                obj = a;
                scalar = double(b);
            elseif commutative && isa(b, 'nuga.GrassmannSubspace') && nuga.GrassmannSubspace.isScalarNumber(a)
                obj = b;
                scalar = double(a);
            else
                error('nuga:TypeError', 'unsupported operand type(s) for %s: ''%s'' and ''%s''', op, class(a), class(b));
            end
        end

        function m = asColumnMatrix(m, n)
            %ASCOLUMNMATRIX Matrix of n-row columns (a vector of length n given as a row becomes a column).
            m = double(m);
            if ~ismatrix(m)
                error('nuga:ValueError', 'expected a matrix, got shape %s', mat2str(size(m)));
            end
            if size(m, 1) ~= n && isvector(m) && ~isempty(m)
                m = m(:);
            end
        end

        function m = asMatrixArgument(m)
            %ASMATRIXARGUMENT A 2-D double matrix argument.
            m = double(m);
            if ~ismatrix(m)
                error('nuga:ValueError', 'expected a matrix, got shape %s', mat2str(size(m)));
            end
        end

        function m = stackVectors(vectors, n)
            %STACKVECTORS n x k matrix of the vectors (a cell array of vectors, or a matrix of columns).
            if iscell(vectors)
                if isempty(vectors)
                    m = zeros(n, 0);
                    return;
                end
                cols = cellfun(@(v) nuga.kernels.Utils.asVector(v), vectors(:).', 'UniformOutput', false);
                m = [cols{:}];
                return;
            end
            m = double(vectors);
            if isempty(m)
                m = zeros(n, 0);
            elseif isvector(m) && size(m, 1) ~= n
                m = m(:);
            end
        end

        function c = asCellRow(items)
            %ASCELLROW A list of blades as a 1 x k cell array.
            if iscell(items)
                c = items(:).';
            else
                c = num2cell(items(:).');
            end
        end

        function [us, vs, angles] = unpackRotationPlanes(planes)
            %UNPACKROTATIONPLANES Plane rotations from a struct array (U, V, Angle) or a cell of {u, v, angle}.
            if isempty(planes)
                us = {};
                vs = {};
                angles = zeros(0, 1);
            elseif isstruct(planes)
                us = {planes.U};
                vs = {planes.V};
                angles = [planes.Angle];
            elseif iscell(planes)
                count = numel(planes);
                us = cell(1, count);
                vs = cell(1, count);
                angles = zeros(1, count);
                for i = 1:count
                    p = planes{i};
                    us{i} = p{1};
                    vs{i} = p{2};
                    angles(i) = p{3};
                end
            else
                error('nuga:TypeError', 'rotation planes must be a struct array (U, V, Angle) or a cell array of {u, v, angle}.');
            end
        end

        function s = pickSign(sa, sb, t)
            %PICKSIGN sa if sa == sb, else sa for t < 0.5 and sb otherwise (slerp).
            if sa == sb
                s = sa;
            elseif t < 0.5
                s = sa;
            else
                s = sb;
            end
        end

        function C = combinations(n, k)
            %COMBINATIONS The k-subsets of 1:n as rows, in lexicographic order (itertools.combinations).
            if k == n
                C = 1:n;
            else
                C = nchoosek(1:n, k);
            end
        end

        function s = formatNumber(x, latex, eqTol)
            %FORMATNUMBER Coefficient text of formatTerms (integers, small fractions in LaTeX, else %.6g).
            if isnan(x)
                s = '\text{NaN}';
                return;
            end
            if isinf(x)
                s = '\infty';
                return;
            end
            if abs(x - round(x)) <= eqTol
                s = sprintf('%.0f', round(x) + 0);
                return;
            end
            if latex
                for den = 2:20
                    num = round(x * den);
                    if abs(x - num / den) <= eqTol && num ~= 0
                        s = sprintf('\\frac{%.0f}{%d}', num, den);
                        return;
                    end
                end
            end
            s = sprintf('%.6g', x);
        end

        function s = formatG(x)
            %FORMATG Python format(x, 'g').
            if isnan(x)
                s = 'nan';
            elseif isinf(x)
                if x > 0
                    s = 'inf';
                else
                    s = '-inf';
                end
            else
                s = sprintf('%g', x);
            end
        end
    end
end
