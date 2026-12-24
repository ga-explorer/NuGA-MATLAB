classdef QuadraticSubspace < nuga.GrassmannSubspace
    %QUADRATICSUBSPACE A weighted subspace (blade) of a quadratic space with a general symmetric metric M.
    %   Port of nuga.subspaces.quadratic.QuadraticSubspace. A blade of a quadratic space
    %   (V, M) is stored the same way as a Grassmann blade (an orthonormal n x k basis Q and
    %   a weight w), so this class extends nuga.GrassmannSubspace and overrides every member
    %   whose body reads the metric: Gram data, norms, contractions, projections, duals,
    %   angles and distances. Members that are pure Euclidean geometry of the stored frame
    %   (spans, orientation, join/meet, slerp, Karcher mean, Hodge data) are inherited.
    %
    %   s = nuga.QuadraticSubspace(space, basisVectors)
    %   s = nuga.QuadraticSubspace(space, basisVectors, weight, assumeOrthonormal)
    %
    %   Porting notes
    %   - The overridden properties BaseSpace, BaseGrassmannSpace, MetricEntryScale,
    %     MetricGramMatrix and WeightedMetricGramMatrix are served through the Hidden hooks
    %     of nuga.GrassmannSubspace (baseSpaceImpl, ...).
    %   - The Python caches (_mq, _gram, _gram_det, ...) are the Hidden, Transient
    %     properties Mq, Gram, GramDet, GramVectors, GramValues, GramThreshold, GramPinv,
    %     GramIsqrt ([] = not computed yet).
    %   - The tuple property metric_gram_matrix_determinant is the 1 x 2 row
    %     MetricGramMatrixDeterminant = [sign, log|det G|]. GramDeterminantData gives the
    %     same determinant as a nuga.kernels.DeterminantData, without the logarithm.
    %   - Python classmethod factories build cls(...); MATLAB static methods have no cls,
    %     so fromColumnVectors/fromVectors/fromPoints are redeclared in each subclass.
    %
    %   Example
    %     s = nuga.CanonicalQuadraticSpace.minkowski(3);     % metric diag(1, 1, -1)
    %     a = s.subspace([1 0; 0 1; 0 0]);                   % the plane of e1 and e2
    %     a.projectVector([3; 4; 5])                         % [3; 4; 0]
    %     b = a.gaOp(s.vector(0, 0, 2));                     % outer product, weight 2
    %
    %   See also nuga.GrassmannSubspace, nuga.QuadraticSpace, nuga.QuadraticBivector.

    properties (Dependent)
        BaseGrassmannSubspace           % the same frame and weight as a nuga.GrassmannSubspace
        IsEuclideanMetric               % true when the metric of the space is Euclidean
        MetricWeightedBasis             % M Q (n x k, cached)
        MetricGramMatrixDeterminant     % [sign, log|det G|] of G = Q' M Q
        GramDeterminantData             % det G as a nuga.kernels.DeterminantData (cached)
        MetricReciprocalBasis           % M Q pinv(G) for a degenerate diagonal metric, else [] (cached)
        MetricGramRank                  % numerical rank of G
        MetricGramPseudoInverse         % pseudo-inverse of G (cached)
        MetricInverseSquareRoot         % |G|^(-1/2) on the range of G (cached)
    end

    properties (Hidden, Transient, SetAccess = protected)
        Mq = []                 % cache of M Q (Python _mq)
        Gram = []               % cache of G (Python _gram)
        GramDet = []            % cache of det G (Python _gram_det)
        MetricReciprocalCache = {}  % cache of MetricReciprocalBasis, in a cell
        GramVectors = []        % eigenvectors of G (Python _gram_vectors)
        GramValues = []         % eigenvalues of G (Python _gram_values)
        GramThreshold = 0.0     % rank threshold of the eigenvalues (Python _gram_threshold)
        GramPinv = []           % cache of G^+ (Python _gram_pinv)
        GramIsqrt = []          % cache of |G|^(-1/2) (Python _gram_isqrt)
    end

    % =====================================================================
    methods
        function obj = QuadraticSubspace(space, basisVectors, weight, assumeOrthonormal)
            %QUADRATICSUBSPACE Blade spanned by the columns of basisVectors, times weight.
            if nargin == 0
                args = {};
            else
                if isempty(space)
                    error('nuga:ValueError', 'space');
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
                args = {space, basisVectors, weight, assumeOrthonormal};
            end
            obj@nuga.GrassmannSubspace(args{:});
        end

        % ------------------------------------------------------------ identities

        function g = get.BaseGrassmannSubspace(obj)
            g = nuga.GrassmannSubspace(obj.Space.BaseGrassmannSpace, obj.BasisMatrix, obj.Weight, true);
        end

        function tf = get.IsEuclideanMetric(obj)
            tf = obj.Space.IsEuclidean;
        end

        % ------------------------------------------------------------- Gram data

        function mq = get.MetricWeightedBasis(obj)
            if isempty(obj.Mq)
                obj.Mq = double(obj.Space.getMetricWeightedColumnVectors(obj.BasisMatrix));
            end
            mq = obj.Mq;
        end

        function d = get.MetricGramMatrixDeterminant(obj)
            det = obj.GramDeterminantData;
            d = [det.Sign, det.LogAbs];
        end

        function det = get.GramDeterminantData(obj)
            if isempty(obj.GramDet)
                if obj.SubspaceDimensions == 0 || obj.Space.IsEuclidean
                    obj.GramDet = nuga.kernels.DeterminantData(1.0);
                else
                    obj.GramDet = nuga.kernels.DeterminantData.fromSquareMatrix(obj.MetricGramMatrix, obj.Tolerances.Zero);
                end
            end
            det = obj.GramDet;
        end

        function r = get.MetricReciprocalBasis(obj)
            if isempty(obj.MetricReciprocalCache)
                obj.MetricReciprocalCache = {obj.computeMetricReciprocalBasis()};
            end
            r = obj.MetricReciprocalCache{1};
        end

        function r = get.MetricGramRank(obj)
            obj.ensureGramSpectrum();
            r = sum(abs(obj.GramValues) > obj.GramThreshold);
        end

        function p = get.MetricGramPseudoInverse(obj)
            if isempty(obj.GramPinv)
                k = obj.SubspaceDimensions;
                if k == 0
                    obj.GramPinv = zeros(0, 0);
                elseif obj.Space.IsEuclidean
                    obj.GramPinv = eye(k);
                else
                    obj.ensureGramSpectrum();
                    lam = obj.GramValues;
                    big = abs(lam) > obj.GramThreshold;
                    f = zeros(size(lam));
                    f(big) = 1.0 ./ lam(big);
                    obj.GramPinv = nuga.kernels.Utils.symmetricSpectralFunction(obj.GramVectors, f);
                end
            end
            p = obj.GramPinv;
        end

        function p = get.MetricInverseSquareRoot(obj)
            if isempty(obj.GramIsqrt)
                k = obj.SubspaceDimensions;
                if k == 0
                    obj.GramIsqrt = zeros(0, 0);
                elseif obj.Space.IsEuclidean
                    obj.GramIsqrt = eye(k);
                else
                    obj.ensureGramSpectrum();
                    lam = abs(obj.GramValues);
                    big = lam > obj.GramThreshold;
                    f = zeros(size(lam));
                    f(big) = 1.0 ./ sqrt(lam(big));
                    obj.GramIsqrt = nuga.kernels.Utils.symmetricSpectralFunction(obj.GramVectors, f);
                end
            end
            p = obj.GramIsqrt;
        end

        function tf = isNull(obj)
            %ISNULL True when the metric Gram matrix of a non-scalar blade is singular.
            tf = obj.SubspaceDimensions > 0 && obj.MetricGramRank < obj.SubspaceDimensions;
        end

        function r = getEuclideanRejectionBasis(obj, targetBasis, projectionBasis)
            %GETEUCLIDEANREJECTIONBASIS T - P (P' T): Euclidean rejection of the columns of T from the orthonormal P.
            n = obj.SpaceDimensions;
            t = nuga.GrassmannSubspace.asColumnMatrix(targetBasis, n);
            p = nuga.GrassmannSubspace.asColumnMatrix(projectionBasis, n);
            if size(p, 2) == 0
                r = t;
                return;
            end
            if size(t, 2) == 0
                r = zeros(size(t, 1), 0);
                return;
            end
            r = t - p * (p.' * t);
        end

        % ----------------------------------------------------------------- norms

        function v = hermitianNormSquared(obj)
            %HERMITIANNORMSQUARED |w^2 det G| (w^2 for a scalar).
            if obj.SubspaceDimensions == 0
                v = obj.Weight * obj.Weight;
                return;
            end
            v = abs(nuga.GrassmannSubspace.weightedDeterminant(obj.Weight, obj.Weight, obj.GramDeterminantData));
        end

        function v = hermitianNorm(obj)
            %HERMITIANNORM sqrt of hermitianNormSquared.
            v = sqrt(abs(obj.hermitianNormSquared()));
        end

        function v = magnitudeSquared(obj)
            %MAGNITUDESQUARED w^2 det G (signed; w^2 for a scalar).
            if obj.SubspaceDimensions == 0
                v = obj.Weight * obj.Weight;
                return;
            end
            v = nuga.GrassmannSubspace.weightedDeterminant(obj.Weight, obj.Weight, obj.GramDeterminantData);
        end

        function v = magnitude(obj)
            %MAGNITUDE sqrt|magnitudeSquared|.
            v = sqrt(abs(obj.magnitudeSquared()));
        end

        function v = metricVolume(obj)
            %METRICVOLUME sqrt|det G| of the basis (0 for a null blade; Inf/0 on overflow/underflow).
            v = obj.GramDeterminantData.sqrtOfAbs();
        end

        function v = pseudoscalarScalingFactor(obj)
            %PSEUDOSCALARSCALINGFACTOR Coefficient of e1^...^en of a full-grade blade (w times the metric volume).
            o = obj.pseudoscalarOrientation();
            if o == 0
                v = 0.0;
                return;
            end
            volume = obj.metricVolume();
            if isinf(volume) && abs(obj.Weight) <= obj.Tolerances.Zero
                v = 0.0;
                return;
            end
            s = obj.Weight * volume;
            if o > 0
                v = s;
            else
                v = -s;
            end
        end

        function tf = isOrthogonalTo(obj, other)
            %ISORTHOGONALTO True when the metric cross-Gram matrix vanishes.
            tf = norm(obj.getCrossGramMatrix(other), 'fro') < obj.Tolerances.Geometric * max(obj.MetricEntryScale, 5e-324);
        end

        function v = getVolumeContractionFactor(obj, newSubspace)
            %GETVOLUMECONTRACTIONFACTOR sqrt(|det G_new| / |det G|) (0 for zero or null blades).
            if obj.isZero() || newSubspace.isZero()
                v = 0.0;
                return;
            end
            old = obj.GramDeterminantData;
            new = newSubspace.GramDeterminantData;
            if old.Sign == 0 || new.Sign == 0
                v = 0.0;
                return;
            end
            ratio = new.divide(old);
            v = ratio.sqrtOfAbs();
        end

        function v = getEffectiveVolumeContractionFactor(obj, newSubspace)
            %GETEFFECTIVEVOLUMECONTRACTIONFACTOR |w_new / w| times the volume contraction factor.
            v = obj.getVolumeContractionFactor(newSubspace);
            if v == 0.0
                v = 0.0;
            else
                v = abs(newSubspace.Weight / obj.Weight) * v;
            end
        end

        function tf = contains(obj, other)
            %CONTAINS True when the span of other lies in this span.
            c = obj.BasisMatrix.' * other.BasisMatrix;
            tf = norm(other.BasisMatrix - obj.BasisMatrix * c, 'fro') < obj.Tolerances.Geometric;
        end

        % ----------------------------------------------------------- involutions

        function r = gaHermitianConjugate(obj, scalar)
            %GAHERMITIANCONJUGATE Reverse times the sign of det G (zero blade for a null blade), times scalar.
            if nargin < 2
                scalar = 1.0;
            end
            if obj.SubspaceDimensions == 0
                r = obj.times(scalar);
                return;
            end
            d = obj.MetricGramMatrixDeterminant;
            sgn = d(1);
            if sgn > 0
                r = obj.gaReverse(scalar);
            elseif sgn < 0
                r = obj.gaReverse(-scalar);
            else
                r = obj.withWeight(0.0);
            end
        end

        function r = gaHermitianInverse(obj, scalar)
            %GAHERMITIANINVERSE Hermitian conjugate divided by hermitianNormSquared, times scalar.
            if nargin < 2
                scalar = 1.0;
            end
            d = obj.hermitianNormSquared();
            if ~(isfinite(scalar) && isfinite(d) && d ~= 0.0)
                error('nuga:RuntimeError', 'blade is not invertible');
            end
            r = obj.gaHermitianConjugate(scalar / d);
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
            if obj.Space.IsEuclidean
                r = obj.hodgeDual(scale);
                return;
            end
            image = obj.Space.subspace(obj.MetricWeightedBasis, obj.Weight, false);
            if image.SubspaceDimensions ~= obj.SubspaceDimensions
                r = obj.Space.scalarZero();
                return;
            end
            r = image.hodgeDual(scale);
        end

        function r = gaDual(obj, scalingFactor)
            %GADUAL Dual (contraction onto the inverse pseudoscalar), times scalingFactor.
            if nargin < 2
                scalingFactor = 1.0;
            end
            invWeight = obj.Space.inversePseudoscalarWeight();
            if ~isfinite(invWeight)
                error('nuga:RuntimeError', '%s', ['The dual is undefined in a degenerate metric (the pseudoscalar has no inverse). ' ...
                    'Use GaUndual (contraction onto I).']);
            end
            r = obj.gaUndual(invWeight * scalingFactor);
        end

        function [c, s] = gaExp(obj)
            %GAEXP Exponential of a 2-blade B: [scalar part, bivector part] (trigonometric or hyperbolic by the sign of B^2).
            if obj.SubspaceDimensions ~= 2
                error('nuga:RuntimeError', 'Not a 2-blade');
            end
            signature = obj.squared();
            if abs(signature) <= obj.Tolerances.Zero
                c = 1.0;
                s = obj;
                return;
            end
            alpha = sqrt(abs(signature));
            if signature < 0
                c = cos(alpha);
                s = obj.times(sin(alpha) / alpha);
                return;
            end
            c = nuga.kernels.Utils.csCosh(alpha);
            s = obj.times(nuga.kernels.Utils.csSinh(alpha) / alpha);
        end

        % -------------------------------------------------------------- products

        function value = innerProduct(obj, other)
            %INNERPRODUCT Scalar product (-1)^(k(k-1)/2) w_A w_B det(Q_A' M Q_B) (zero for unequal grades).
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
                detData = obj.GramDeterminantData;
            else
                detData = nuga.kernels.DeterminantData.fromSquareMatrix(obj.getCrossGramMatrix(other), obj.Tolerances.Zero);
            end
            value = nuga.GrassmannSubspace.weightedDeterminant(obj.Weight, other.Weight, detData);
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(k)
                value = -value;
            end
        end

        % ------------------------------------------------------------------ maps

        function r = mapUsingCgaMusicalIsomorphism(obj)
            %MAPUSINGCGAMUSICALISOMORPHISM Map the last two rows (e+, e-) of a Minkowski blade to the conformal pair.
            if obj.Space.IsEuclidean
                r = obj;
                return;
            end
            if ~obj.Space.IsMinkowski
                error('nuga:RuntimeError', 'Can''t apply this map to a non-Minkowski quadratic subspace');
            end
            n = obj.SpaceDimensions;
            ne = n - 1;                 % 1-based row of e+ (Python n - 2)
            b = obj.BasisMatrix;
            ep = obj.BasisMatrix(ne, :);
            em = obj.BasisMatrix(ne + 1, :);
            b(ne, :) = 1.25 * ep - 0.75 * em;
            b(ne + 1, :) = 0.75 * ep - 1.25 * em;
            r = obj.fromLinearImage(b, obj.Weight, 0.0);
        end

        % ----------------------------------------------------------- projections

        function c = getMetricCrossMatrix(obj, columns)
            %GETMETRICCROSSMATRIX Q' M C for the n-row matrix C (fixed lane order).
            n = obj.SpaceDimensions;
            c = nuga.GrassmannSubspace.asColumnMatrix(columns, n);
            if size(c, 1) ~= n
                error('nuga:ValueError', 'Row count must match the space dimensions.');
            end
            c = nuga.kernels.Utils.crossProduct(obj.MetricWeightedBasis, c);
        end

        function x = getMetricCrossVector(obj, vector)
            %GETMETRICCROSSVECTOR Q' M v (fixed lane order).
            v = nuga.kernels.Utils.asVector(vector);
            if numel(v) ~= obj.SpaceDimensions
                error('nuga:ValueError', 'Vector dimension must match the space dimensions.');
            end
            k = obj.SubspaceDimensions;
            if k == 0
                x = zeros(0, 1);
                return;
            end
            x = nuga.kernels.Utils.laneReduce(obj.MetricWeightedBasis .* v).';
        end

        function c = getCrossGramMatrix(obj, other)
            %GETCROSSGRAMMATRIX Q' M Q_other (the metric Gram matrix for the blade itself).
            if obj == other
                c = obj.MetricGramMatrix;
                return;
            end
            c = obj.getMetricCrossMatrix(other.BasisMatrix);
        end

        function p = projectColumnVectors(obj, columnVectors)
            %PROJECTCOLUMNVECTORS Metric-orthogonal projection Q G^+ Q' M C of every column onto the span.
            n = obj.SpaceDimensions;
            k = obj.SubspaceDimensions;
            c = nuga.GrassmannSubspace.asColumnMatrix(columnVectors, n);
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
            p = obj.BasisMatrix * obj.projectionCoordinates(c);
        end

        function p = projectVector(obj, vector)
            %PROJECTVECTOR Metric-orthogonal projection of the vector onto the span.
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
            p = obj.BasisMatrix * obj.projectionCoordinates(v);
        end

        function P = getProjectionMatrix(obj)
            %GETPROJECTIONMATRIX Projector Q G^+ (M Q)' onto the span.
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
            if ~isempty(obj.MetricReciprocalBasis)
                P = obj.BasisMatrix * obj.MetricReciprocalBasis.';
                return;
            end
            if obj.Space.IsEuclidean
                left = obj.BasisMatrix;
            else
                left = obj.BasisMatrix * obj.MetricGramPseudoInverse;
            end
            P = left * obj.MetricWeightedBasis.';
        end

        function r = subtractNormalComponent(obj, normalVector, factor, nullNormalMessage)
            %SUBTRACTNORMALCOMPONENT Image of the blade under v -> v - factor <v, u>/<u, u> u (u the normal).
            %   nullNormalMessage (optional) is the message raised for a null normal.
            if nargin < 4
                nullNormalMessage = [];
            end
            nv = nuga.kernels.Utils.asVector(normalVector);
            n = obj.SpaceDimensions;
            if numel(nv) ~= n
                error('nuga:ValueError', 'Vector dimension must match ambient space dimension.');
            end
            en = nuga.kernels.Utils.safeNorm(nv);
            if ~(en > 0.0) || ~isfinite(en)
                error('nuga:ValueError', 'Normal vector must be non-zero and finite.');
            end
            mn2 = obj.Space.normSquared(nv);
            if ~(abs(mn2) > obj.Tolerances.Zero * obj.MetricEntryScale * en * en)
                if isempty(nullNormalMessage)
                    nullNormalMessage = 'Reflection undefined for a null vector normal.';
                end
                error('nuga:RuntimeError', '%s', nullNormalMessage);
            end
            overlaps = obj.getMetricCrossVector(nv);
            scale = factor / mn2;
            b = obj.BasisMatrix - nv * (scale * overlaps).';
            r = obj.fromLinearImage(b, obj.Weight, nuga.GrassmannSubspace.hyperplaneImageSize(b, factor));
        end

        function r = reflectInHyperPlane(obj, normal)
            %REFLECTINHYPERPLANE Reflection of the blade in the metric hyperplane orthogonal to normal.
            r = obj.subtractNormalComponent(normal, 2.0, 'Reflection undefined for a null vector normal.');
        end

        function r = projectOnHyperPlane(obj, normal)
            %PROJECTONHYPERPLANE Projection of the blade onto the metric hyperplane orthogonal to normal.
            r = obj.subtractNormalComponent(normal, 1.0, 'Cannot project onto a hyperplane defined by a null vector.');
        end

        % ---------------------------------------------------- duals/complements

        function r = complement(obj, newScale)
            %COMPLEMENT Metric-orthogonal complement with weight newScale (default 1), oriented so [Q, C] is positive.
            if nargin < 2
                newScale = 1.0;
            end
            n = obj.SpaceDimensions;
            k = obj.SubspaceDimensions;
            z = obj.Tolerances.Zero;
            if k == 0
                r = obj.Space.pseudoscalar(newScale);
                return;
            end
            if k == n
                r = obj.Space.scalar(newScale * nuga.GrassmannSubspace.determinantSign(obj.BasisMatrix, z));
                return;
            end
            if obj.Space.IsEuclidean
                [~, comp] = obj.getHodgeDualData();
                exact = true;
            else
                image = obj.Space.subspace(obj.MetricWeightedBasis, 1.0, false);
                [~, comp] = image.getHodgeDualData();
                exact = image.SubspaceDimensions == k;
            end
            if exact && size(comp, 2) > 0 && nuga.GrassmannSubspace.determinantSign([obj.BasisMatrix, comp], z) < 0
                comp(:, 1) = -comp(:, 1);
            end
            r = obj.new(comp, newScale);
        end

        function r = getReciprocalSubspace(obj)
            %GETRECIPROCALSUBSPACE Blade B with A * B = 1 (same frame, weight rev / (w det G)).
            if obj.Weight == 0.0
                error('nuga:RuntimeError', 'Cannot compute the reciprocal of a zero subspace.');
            end
            k = obj.SubspaceDimensions;
            if k == 0
                r = obj.Space.scalar(1.0 / obj.Weight);
                return;
            end
            if obj.isNull()
                error('nuga:RuntimeError', 'Cannot compute the reciprocal of a null (degenerate) subspace.');
            end
            denom = nuga.GrassmannSubspace.weightedDeterminant(obj.Weight, 1.0, obj.GramDeterminantData);
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(k)
                rev = -1.0;
            else
                rev = 1.0;
            end
            r = obj.new(obj.BasisMatrix, rev / denom);
        end

        function b = getReciprocalBasis(obj)
            %GETRECIPROCALBASIS Reciprocal frame Q G^+ of the basis.
            if obj.Space.IsEuclidean
                b = obj.BasisMatrix;
                return;
            end
            b = obj.BasisMatrix * obj.MetricGramPseudoInverse;
        end

        function nv = getEuclideanOrientedHyperplaneNormal(obj)
            %GETEUCLIDEANORIENTEDHYPERPLANENORMAL Weighted Euclidean normal of a hyperplane blade.
            nv = obj.getGrassmannOrientedHyperplaneNormal();
        end

        % ------------------------------------------------------------- factoring

        function r = factorOutProjectionOfVector(obj, v)
            %FACTOROUTPROJECTIONOFVECTOR Blade B with A = B ^ P(v), P the metric projection onto this span.
            if obj.SubspaceDimensions == 0
                error('nuga:RuntimeError', 'Cannot factor a vector out of a scalar subspace.');
            end
            r = obj.factorOutLocalVector(obj.projectionCoordinates(nuga.kernels.Utils.asVector(v, obj.SpaceDimensions)));
        end

        function r = inverseProjectionOfVector(obj, vector)
            %INVERSEPROJECTIONOFVECTOR Inverse P(v) / <P(v), P(v)> of the metric projection of v, as a grade-1 blade.
            if obj.SubspaceDimensions == 0
                error('nuga:RuntimeError', 'Left contraction with a scalar subspace yields zero, which has no inverse.');
            end
            y = obj.getMetricCrossVector(vector);
            x = obj.projectionCoordinates(nuga.kernels.Utils.asVector(vector));
            projSq = x.' * y;
            if ~(abs(projSq) > obj.Tolerances.Zero * obj.MetricEntryScale * (x.' * x))
                error('nuga:RuntimeError', 'The projection of the vector onto the subspace is null or zero. Its inverse is undefined.');
            end
            % Deviation from C# (kept from NuGApy): the direction is passed with unit length and
            % the length goes to the weight, so a short result is not cut to the zero vector.
            d = obj.BasisMatrix * x;
            dn = nuga.kernels.Utils.safeNorm(d);
            r = obj.Space.vector(d / dn, 'Weight', dn / projSq);
        end

        % ------------------------------------------------------------- distances

        function angles = getPrincipalAngles(obj, subspace2)
            %GETPRINCIPALANGLES Metric principal angles between the spans (column; pi/2 for a scalar).
            %   Definite blades of the same sign go through an isometric Euclidean
            %   representation of their join (ascending angles, as in a Euclidean space);
            %   otherwise the angles come from the singular values of the normalized cross-Gram
            %   matrix (acos, or acosh above 1), sorted in descending order.
            if obj.SubspaceDimensions == 0 || subspace2.SubspaceDimensions == 0
                angles = pi / 2.0;
                return;
            end
            if obj.Space.IsEuclidean
                angles = nuga.kernels.Linalg.euclideanPrincipalAngles(obj.BasisMatrix, subspace2.BasisMatrix);
                return;
            end
            ncg = obj.MetricInverseSquareRoot * obj.getCrossGramMatrix(subspace2) * subspace2.MetricInverseSquareRoot;
            sv = svd(ncg);
            signA = obj.definiteGramSign();
            if signA ~= 0 && signA == subspace2.definiteGramSign() && (isempty(sv) || sv(1) <= 1.0 + obj.Tolerances.Equivalence)
                if obj.isMetricOrthonormalBasis(signA) && subspace2.isMetricOrthonormalBasis(signA)
                    angles = nuga.kernels.Linalg.euclideanPrincipalAngles(obj.BasisMatrix, subspace2.BasisMatrix);
                    return;
                end
                onA = obj.BasisMatrix * obj.MetricInverseSquareRoot;
                onB = subspace2.BasisMatrix * subspace2.MetricInverseSquareRoot;
                [u, S] = svd([obj.BasisMatrix, subspace2.BasisMatrix], 'econ');
                s = nuga.GrassmannSubspace.diagOf(S);
                if isempty(s)
                    maxS = 0.0;
                else
                    maxS = s(1);
                end
                rnk = sum(s > maxS * 1e-13);
                w = u(:, 1:rnk);
                gramW = w.' * obj.Space.getMetricWeightedColumnVectors(w);
                [lam, vec] = nuga.kernels.Utils.eigh(nuga.kernels.Utils.symmetrize(gramW));
                sqrtGw = nuga.kernels.Utils.symmetricSpectralFunction(vec, sqrt(abs(lam)));
                isoA = sqrtGw * (w.' * onA);
                isoB = sqrtGw * (w.' * onB);
                angles = nuga.kernels.Linalg.euclideanPrincipalAngles(isoA, isoB);
                return;
            end
            angles = acos(min(1.0, sv));
            boost = sv > 1.0 + obj.Tolerances.Equivalence;
            angles(boost) = acosh(sv(boost));
            shared = obj.sharedDirectionCount(subspace2);
            if shared > 0
                [~, order] = sort(abs(sv - 1.0));
                angles(order(1:shared)) = 0.0;
            end
            angles = sort(angles, 'descend');
        end

        function d = getGapDistance(obj, subspace2)
            %GETGAPDISTANCE Metric gap (sine of the largest principal angle) between blades of equal grade.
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
            if obj.Space.IsEuclidean
                d = nuga.kernels.Linalg.largestPrincipalSine(obj.BasisMatrix, subspace2.BasisMatrix);
                return;
            end
            if obj.MetricGramRank == k1 && subspace2.MetricGramRank == k2
                projected = obj.projectColumnVectors(subspace2.BasisMatrix);
                residual = subspace2.BasisMatrix - projected;
                signA = obj.definiteGramSign();
                if signA ~= 0 && signA == subspace2.definiteGramSign()
                    if obj.isMetricOrthonormalBasis(signA) && subspace2.isMetricOrthonormalBasis(signA)
                        d = nuga.kernels.Linalg.largestPrincipalSine(obj.BasisMatrix, subspace2.BasisMatrix);
                        return;
                    end
                    nr = residual * subspace2.MetricInverseSquareRoot;
                    h = nr.' * obj.Space.getMetricWeightedColumnVectors(nr);
                    h = (h + h.') * (0.5 * signA);
                    largest = max(0.0, max(sort(eig((h + h.') / 2))));
                    d = sqrt(min(1.0, largest));
                    return;
                end
                pn = norm(projected, 'fro');
                if norm(residual, 'fro') <= 1024.0 * nuga.kernels.Utils.MACHINE_EPSILON * obj.SpaceDimensions * max(pn, 5e-324)
                    d = 0.0;
                    return;
                end
                if norm(residual, 'fro') <= 1e-8 * max(1.0, pn)
                    d = min(1.0, norm(residual, 'fro') / max(pn, 1.0));
                    return;
                end
            end
            ncg = obj.MetricInverseSquareRoot * obj.getCrossGramMatrix(subspace2) * subspace2.MetricInverseSquareRoot;
            sv = svd(ncg);
            if isempty(sv)
                d = 0.0;
                return;
            end
            mc = sv(end);
            if mc >= 1.0 - obj.Tolerances.Equivalence
                d = 0.0;
            else
                d = sqrt(1.0 - min(1.0, mc * mc));
            end
        end

        function a = getMinPrincipalAngle(obj, subspace2)
            %GETMINPRINCIPALANGLE Smallest principal angle.
            a = min(obj.getPrincipalAngles(subspace2));
        end

        function a = getMaxPrincipalAngle(obj, subspace2)
            %GETMAXPRINCIPALANGLE Largest principal angle.
            a = max(obj.getPrincipalAngles(subspace2));
        end

        % ------------------------------------------------------------- alignment

        function [aligned, similitude] = alignWithBasis(obj, k)
            %ALIGNWITHBASIS Householder alignment with e1..ek (Euclidean metric only): [aligned blade, similitude].
            if ~obj.Space.IsEuclidean
                error('nuga:NotImplementedError', 'AlignWithBasis uses Euclidean reflections and is only defined for a Euclidean metric.');
            end
            [aligned, similitude] = alignWithBasis@nuga.GrassmannSubspace(obj, k);
        end

        function [aligned, similitude] = alignWithSubspace(obj, target)
            %ALIGNWITHSUBSPACE Householder alignment with the basis of target (Euclidean metric only).
            if ~obj.Space.IsEuclidean
                error('nuga:NotImplementedError', ...
                    'AlignWithSubspace uses Euclidean reflections and is only defined for a Euclidean metric.');
            end
            [aligned, similitude] = alignWithSubspace@nuga.GrassmannSubspace(obj, target);
        end

        % ---------------------------------------------------------- re-targeting

        function r = setSpace(obj, space, weight)
            %SETSPACE Re-interpret the same oriented frame in another quadratic space of equal dimension.
            %   weight defaults to the weight of this blade.
            if nargin < 3
                weight = [];
            end
            if obj.SpaceDimensions ~= space.Dimensions
                error('nuga:RuntimeError', 'Space dimensions differ.');
            end
            if isempty(weight)
                weight = obj.Weight;
            end
            r = space.subspace(obj.BasisMatrix, weight, true);
        end
    end

    % =====================================================================
    methods (Hidden)
        % On a degenerate metric the Gram matrix Q'*M*Q has squared the condition number of the
        % non-null part of the basis. The reciprocal basis R = M*Q*pinv(G) is computed from
        % sqrt(|M|)*Q directly, so pinv(G)*Q'*M*v = R'*v keeps the accuracy that the
        % pseudo-inverse of G loses.

        function R = computeMetricReciprocalBasis(obj)
            %COMPUTEMETRICRECIPROCALBASIS M*Q*pinv(G) for a degenerate diagonal metric, else [].
            R = [];
            if obj.SubspaceDimensions == 0 || ~obj.Space.IsDegenerate
                return;
            end
            M = obj.Space.MetricMatrix;
            d = diag(M);
            if ~isequal(M, diag(d))
                return;
            end
            root = sqrt(abs(d));
            [u, S, v] = svd(root .* obj.BasisMatrix, 'econ');
            s = nuga.GrassmannSubspace.diagOf(S);
            rankTolerance = obj.Tolerances.Rank;
            r = sum(s .^ 2 > rankTolerance * max(obj.MetricEntryScale, s(1) ^ 2));
            if r == 0
                R = zeros(size(obj.BasisMatrix));
                return;
            end
            u = u(:, 1:r);
            % G = v*s*(u'*S*u)*s*v' with S = sign(M): the middle factor carries the signature.
            su = sign(d) .* u;
            [lam, w] = nuga.kernels.Utils.eigh(nuga.kernels.Utils.symmetrize(u.' * su));
            if min(abs(lam)) <= rankTolerance
                return;
            end
            R = root .* (su * ((w ./ lam.') * (w.' * (v(:, 1:r) ./ s(1:r).').')));
        end

        function x = projectionCoordinates(obj, columns)
            %PROJECTIONCOORDINATES pinv(G)*Q'*M*X for a vector or for the columns of a matrix X.
            R = obj.MetricReciprocalBasis;
            if ~isempty(R)
                x = R.' * columns;
                return;
            end
            x = obj.getMetricCrossMatrix(columns);
            if ~obj.Space.IsEuclidean
                x = obj.MetricGramPseudoInverse * x;
            end
        end

        function x = coordinatesInOrthonormalFrame(obj, z, v)
            %COORDINATESINORTHONORMALFRAME Coordinates of the metric projection of v on the span of z.
            %   A frame that fills the space needs no metric: the coordinates are exact.
            if obj.Space.IsEuclidean || size(z, 2) == size(z, 1)
                x = z.' * v;
                return;
            end
            mz = obj.Space.getMetricWeightedColumnVectors(z);
            x = obj.solveSymmetric(nuga.kernels.Utils.symmetrize(z.' * mz), mz.' * v);
        end

        % ------------------------------------------------- overridden hooks

        function s = baseSpaceImpl(obj)
            %BASESPACEIMPL The quadratic space of the blade.
            s = obj.Space;
        end

        function s = baseGrassmannSpaceImpl(obj)
            %BASEGRASSMANNSPACEIMPL The Grassmann space underlying the quadratic space.
            s = obj.Space.BaseGrassmannSpace;
        end

        function s = metricEntryScaleImpl(obj)
            %METRICENTRYSCALEIMPL Largest |M(i, j)| of the space.
            s = obj.Space.MetricEntryScale;
        end

        function g = metricGramMatrixImpl(obj)
            %METRICGRAMMATRIXIMPL G = Q' M Q in the fixed lane order (cached; identity for M = I).
            if isempty(obj.Gram)
                k = obj.SubspaceDimensions;
                if k == 0
                    g = zeros(0, 0);
                elseif obj.Space.IsEuclidean
                    g = eye(k);
                else
                    g = nuga.kernels.Utils.symmetricGram(obj.BasisMatrix, obj.MetricWeightedBasis);
                end
                obj.Gram = g;
            end
            g = obj.Gram;
        end

        function g = weightedMetricGramMatrixImpl(obj)
            %WEIGHTEDMETRICGRAMMATRIXIMPL G scaled by |w|^(2/k), the off-diagonal last row/column negated for w < 0.
            k = obj.SubspaceDimensions;
            g = obj.MetricGramMatrix;
            if k == 0 || obj.Weight == 1.0
                return;
            end
            g = g * abs(obj.Weight) ^ (2.0 / k);
            if obj.Weight < 0.0
                last = k;
                g(last, 1:last - 1) = -g(last, 1:last - 1);
                g(1:last - 1, last) = -g(1:last - 1, last);
            end
        end

        % -------------------------------------------------------- internals

        function ensureGramSpectrum(obj)
            %ENSUREGRAMSPECTRUM Fill the eigen-decomposition cache of G and its rank threshold.
            if ~isempty(obj.GramValues)
                return;
            end
            k = obj.SubspaceDimensions;
            if k == 0
                obj.GramVectors = zeros(0, 0);
                obj.GramValues = zeros(0, 1);
                obj.GramThreshold = 0.0;
                return;
            end
            if obj.Space.IsEuclidean
                obj.GramVectors = eye(k);
                obj.GramValues = ones(k, 1);
                obj.GramThreshold = obj.Tolerances.Rank;
                return;
            end
            [lam, vec] = nuga.kernels.Utils.eigh(obj.MetricGramMatrix);
            maxAbs = max(abs(lam));
            obj.GramVectors = vec;
            obj.GramValues = lam;
            obj.GramThreshold = obj.Tolerances.Rank * max(obj.MetricEntryScale, maxAbs);
        end

        function s = definiteGramSign(obj)
            %DEFINITEGRAMSIGN +1 / -1 when G is positive / negative definite, 0 otherwise (0 for a scalar).
            k = obj.SubspaceDimensions;
            if k == 0
                s = 0;
                return;
            end
            if obj.Space.IsEuclidean
                s = 1;
                return;
            end
            g = obj.MetricGramMatrix;
            lam = sort(eig((g + g.') / 2));
            threshold = obj.Tolerances.Rank * max(obj.MetricEntryScale, max(abs(lam)));
            pos = sum(lam > threshold);
            neg = sum(lam < -threshold);
            if pos == k
                s = 1;
            elseif neg == k
                s = -1;
            else
                s = 0;
            end
        end

        function tf = isMetricOrthonormalBasis(obj, gramSign)
            %ISMETRICORTHONORMALBASIS True when Q'*M*Q equals gramSign*I to rounding.
            %   Then the metric projector of the blade is its Euclidean projector, so metric
            %   angles and gaps are the Euclidean ones of the stored basis.
            k = obj.SubspaceDimensions;
            tolerance = 128.0 * nuga.kernels.Utils.MACHINE_EPSILON * max(1.0, obj.MetricEntryScale) * obj.SpaceDimensions;
            tf = k == 0 || max(abs(obj.MetricGramMatrix - gramSign * eye(k)), [], 'all') <= tolerance;
        end

        function x = solveSymmetric(obj, system, rhs)
            %SOLVESYMMETRIC Minimum-norm solution of the symmetric system by its eigen-decomposition.
            [lam, v] = nuga.kernels.Utils.eigh(system);
            if isempty(lam)
                maxAbs = 0.0;
            else
                maxAbs = max(abs(lam));
            end
            threshold = obj.Tolerances.Rank * max(obj.MetricEntryScale, maxAbs);
            c = v.' * rhs;
            big = abs(lam) > threshold;
            c(~big) = 0.0;
            c(big) = c(big) ./ lam(big);
            x = v * c;
        end

        function c = sharedDirectionCount(obj, other)
            %SHAREDDIRECTIONCOUNT Dimension of the intersection of the spans (from the rank of [Q_A, Q_B]).
            k1 = obj.SubspaceDimensions;
            k2 = other.SubspaceDimensions;
            if k1 == 0 || k2 == 0
                c = 0;
                return;
            end
            s = svd([obj.BasisMatrix, other.BasisMatrix]);
            if isempty(s)
                maxS = 0.0;
            else
                maxS = s(1);
            end
            rnk = sum(s > obj.Tolerances.Rank * max(1.0, maxS));
            c = min(max(k1 + k2 - rnk, 0), min(k1, k2));
        end

        function r = combineSameGrade(obj, other, subtract)
            %COMBINESAMEGRADE Sum (or difference) of two blades of the same grade.
            k = obj.SubspaceDimensions;
            n = obj.SpaceDimensions;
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
            z = obj.Tolerances.Zero;
            if k == n - 1
                n1 = obj.getEuclideanOrientedHyperplaneNormal();
                n2 = other.getEuclideanOrientedHyperplaneNormal();
                r = obj.Space.hyperplaneFromEuclideanNormal(n1 + sgn * n2);
                return;
            end
            if k == n
                rel = nuga.GrassmannSubspace.determinantSign(obj.BasisMatrix, z) * ...
                    nuga.GrassmannSubspace.determinantSign(other.BasisMatrix, z);
                r = obj.withWeight(obj.Weight + sgn * other.Weight * rel);
                return;
            end
            cross = obj.BasisMatrix.' * other.BasisMatrix;
            frobSq = sum(cross .* cross, 'all');
            if abs(frobSq - k) > obj.Tolerances.Equivalence * k
                if subtract
                    op = 'Subtraction';
                else
                    op = 'Addition';
                end
                error('nuga:RuntimeError', ['Subspaces are not parallel. %s would result in a ' ...
                    'mathematically invalid or mixed-grade structure.'], op);
            end
            rel = nuga.GrassmannSubspace.determinantSign(cross, 0.0);
            r = obj.withWeight(obj.Weight + sgn * other.Weight * rel);
        end

        function s = repr(obj)
            %REPR Python __repr__ text: <ClassName>(<GA text>).
            name = class(obj);
            sep = find(name == '.', 1, 'last');
            if ~isempty(sep)
                name = name(sep + 1:end);
            end
            s = sprintf('%s(%s)', name, obj.toGaText());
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
            s = nuga.QuadraticSubspace(space, basis, weight, assumeOrthonormal);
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
            s = nuga.QuadraticSubspace(space, m, weight, assumeOrthonormal);
        end

        function s = fromPoints(space, points, subspaceDimension, weight)
            %FROMPOINTS Best-fit subspace (through the origin) of dimension at most subspaceDimension.
            if nargin < 4 || isempty(weight)
                weight = 1.0;
            end
            g = nuga.GrassmannSubspace.fromPoints(space, points, subspaceDimension, weight);
            s = nuga.QuadraticSubspace(space, g.BasisMatrix, g.Weight, true);
        end
    end
end
