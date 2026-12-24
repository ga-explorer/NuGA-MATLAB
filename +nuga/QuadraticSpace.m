classdef (Abstract) QuadraticSpace < nuga.QuadraticSpaceBase & nuga.BladeFactoryMixin & nuga.EigenspaceMixin
    %QUADRATICSPACE The generic layer shared by the Euclidean, Canonical, Sylvester and Witt spaces.
    %   Port of nuga.spaces.quadratic.QuadraticSpace (C# QuadraticSpace<TSpace, TSubspace,
    %   TBivector, TSimilitude>). Concrete spaces supply the subspace/bivector/similitude
    %   constructors and the metric products; this class supplies the blade factories
    %   (nuga.BladeFactoryMixin), the bivector conversions, similitudes from blades
    %   (nuga.PlaneExponential), the eigenspaces (nuga.EigenspaceMixin) and the random
    %   generators.
    %
    %   A concrete subclass implements the Abstract members of nuga.QuadraticSpaceBase and
    %   the Abstract methods below, among them the Hidden createSubspace(basis, weight,
    %   assumeOrthonormal) (Python _create_subspace) used by the blade factories.
    %   Eigenspace dictionaries are struct arrays with fields Eigenvalue and Subspace.
    %   rng arguments are RandStream objects; [] means the global stream.

    properties (Constant, Hidden)
        RANDOM_NORMAL_CONDITIONING_RATIO = 1e-2
        RANDOM_NORMAL_MAX_DRAWS = 100
        RANDOM_SIMILITUDE_MAX_RESTARTS = 50
    end

    % ========================================================= representation hooks
    methods (Abstract)
        tf = isSameMetric(obj, metric)
        s = toSylvesterSpace(obj, orthogonalMatrix)
        s = scalar(obj, weight)
        s = pseudoscalar(obj, weight)
        b = bivectorFromCoefficientsMatrix(obj, coefficientMatrix)
        s = similitude(obj, normalVectors, scalingFactor)
        s = similitudeFromBivectorCoefficientsMatrix(obj, bivector)
        s = similitudeFromBivectorIsometryGeneratorMatrix(obj, bivector)
        s = similitudeFromIsometryMatrix(obj, matrix, scalingFactor)
        e = getInvariantEigenspaces(obj, linearMap)
    end

    methods (Abstract, Hidden)
        s = createSubspace(obj, basis, weight, assumeOrthonormal)
    end

    methods
        function obj = QuadraticSpace(dimensions, tolerances)
            %QUADRATICSPACE Base part of a space of a dimension (>= 1) with a valid tolerance set.
            obj@nuga.QuadraticSpaceBase(dimensions, tolerances);
        end

        function s = toEuclideanSpace(obj)
            %TOEUCLIDEANSPACE EuclideanQuadraticSpace of the same dimension (nuga:RuntimeError unless Euclidean).
            if ~obj.IsEuclidean
                error('nuga:RuntimeError', 'The metric is not Euclidean.');
            end
            s = nuga.EuclideanQuadraticSpace.euclidean(obj.Dimensions, obj.Tolerances);
        end

        % ------------------------------------------------------------- bivectors

        function b = bivector(obj, coefficientMatrix)
            %BIVECTOR Bivector of a skew-symmetric coefficient matrix.
            b = obj.bivectorFromCoefficientsMatrix(coefficientMatrix);
        end

        function b = bivectorFromIsometryGeneratorMatrix(obj, igMatrix)
            %BIVECTORFROMISOMETRYGENERATORMATRIX Bivector of a metric-skew isometry generator L.
            b = obj.bivectorFromCoefficientsMatrix(obj.bivectorCoefficientsFromIsometryGeneratorMatrix(igMatrix));
        end

        function b = bivectorFromRotorMatrix(obj, rotor)
            %BIVECTORFROMROTORMATRIX Bivector of the logarithm of a rotor (isometry) matrix.
            b = obj.bivectorFromCoefficientsMatrix(obj.bivectorCoefficientsMatrixFromRotorMatrix(rotor));
        end

        function b = bivectorFromRotorSimilitude(obj, similitude)
            %BIVECTORFROMROTORSIMILITUDE Bivector of the logarithm of a proper-rotation similitude.
            if ~similitude.IsProperRotation
                error('nuga:ValueError', 'Similitude must be a proper rotation to be mapped to a bivector.');
            end
            generator = similitude.getLogarithmMatrix();
            b = obj.bivectorFromCoefficientsMatrix(obj.bivectorCoefficientsFromIsometryGeneratorMatrix(generator));
        end

        function b = zeroBivector(obj)
            %ZEROBIVECTOR The zero bivector.
            b = obj.bivectorFromCoefficientsMatrix(zeros(obj.Dimensions, obj.Dimensions));
        end

        function c = bivectorFromOuterProduct(obj, a, b)
            %BIVECTORFROMOUTERPRODUCT Bivector a^b (coefficients a*b' - b*a').
            a = nuga.kernels.Utils.asVector(a);
            b = nuga.kernels.Utils.asVector(b);
            if numel(a) ~= obj.Dimensions || numel(b) ~= obj.Dimensions
                error('nuga:ValueError', 'Vector dimensions must match the space dimensions.');
            end
            c = obj.bivectorFromCoefficientsMatrix(a * b.' - b * a.');
        end

        function c = bivectorFromSubspace(obj, subspace)
            %BIVECTORFROMSUBSPACE Bivector of a 2-blade (weight * (u*v' - v*u')).
            if subspace.SubspaceDimensions ~= 2
                error('nuga:ValueError', 'Subspace must be exactly grade 2 (a 2-blade) to be converted to a bivector.');
            end
            u = subspace.BasisMatrix(:, 1);
            v = subspace.BasisMatrix(:, 2);
            c = obj.bivectorFromCoefficientsMatrix((u * v.' - v * u.') * subspace.Weight);
        end

        function result = bivectorFromSubspaceSum(obj, blades)
            %BIVECTORFROMSUBSPACESUM Sum of the bivectors of 2-blades (cell array), added one by one.
            if ~iscell(blades)
                blades = num2cell(blades);
            end
            result = obj.zeroBivector();
            for t = 1:numel(blades)
                result = result + obj.bivectorFromSubspace(blades{t});
            end
        end

        % ------------------------------------------------------------ similitudes

        function s = similitudeFromBivectorMatrix(obj, bivector)
            %SIMILITUDEFROMBIVECTORMATRIX Alias of similitudeFromBivectorIsometryGeneratorMatrix (Grassmann naming).
            s = obj.similitudeFromBivectorIsometryGeneratorMatrix(bivector);
        end

        function s = similitudeFromSimilarityMatrix(obj, matrix)
            %SIMILITUDEFROMSIMILARITYMATRIX Similarity s*Q split into its scale and a metric isometry.
            a = nuga.kernels.Utils.asMatrix(matrix);
            n = obj.Dimensions;
            if ~isequal(size(a), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the space dimensions.');
            end
            s2 = obj.estimateSimilarityScaleSquared(a);
            if ~isfinite(s2) || ~(s2 > 0.0)
                error('nuga:ValueError', 'Matrix is not a similarity of this metric (s² is not positive).');
            end
            sc = sqrt(s2);
            if sc == 1.0
                isometry = a;
            else
                isometry = a / sc;
            end
            s = obj.similitudeFromIsometryMatrix(isometry, sc);
        end

        function s = similitudeFromBivector(obj, bivector, scalingFactor)
            %SIMILITUDEFROMBIVECTOR s*exp(L) of a grade-2 blade, or exp of a bivector object (its coefficients).
            %   A bivector object must belong to a space with the same metric.
            if nargin < 3 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            if isobject(bivector) && isprop(bivector, 'CoefficientsMatrix') && ~isprop(bivector, 'SubspaceDimensions')
                if ~isfinite(scalingFactor)
                    error('nuga:ValueError', 'Scaling factor must be finite.');
                end
                if ~obj.isSameMetric(bivector.BaseSpace)
                    error('nuga:ValueError', 'Bivector must belong to the same metric space.');
                end
                s = obj.similitudeFromBivectorCoefficientsMatrix(bivector.CoefficientsMatrix);
                if scalingFactor ~= 1.0
                    s = s.withScalingFactor(scalingFactor);
                end
                return;
            end
            if bivector.SubspaceDimensions ~= 2
                error('nuga:RuntimeError', 'Bivector must have exactly grade 2.');
            end
            if ~isfinite(scalingFactor)
                error('nuga:ValueError', 'Scaling factor must be finite.');
            end
            weight = bivector.Weight;
            if ~isfinite(weight)
                error('nuga:ValueError', 'Bivector weight must be finite.');
            end
            if weight == 0.0
                s = obj.identitySimilitude(scalingFactor);
                return;
            end

            basis = bivector.BasisMatrix;
            u = double(basis(:, 1));
            v = double(basis(:, 2));
            g11 = obj.innerProduct(u, u);
            g12 = obj.innerProduct(u, v);
            g22 = obj.innerProduct(v, v);
            euclideanScale = nuga.kernels.Utils.dot(u, u) + nuga.kernels.Utils.dot(v, v);
            plane = nuga.PlaneExponential.analyze(g11, g12, g22, euclideanScale, obj.MetricEntryScale, weight);

            if plane.Kind == nuga.PlaneExponentialKind.IDENTITY
                s = obj.identitySimilitude(scalingFactor);
                return;
            end
            if plane.Kind == nuga.PlaneExponentialKind.REFLECTION_PAIR
                normals = [plane.N1u * u + plane.N1v * v, plane.N2u * u + plane.N2v * v];
                s = obj.similitude(normals, scalingFactor);
                return;
            end
            rotor = obj.planeExponentialMatrix(u, v, g11, g12, g22, weight, plane.F1, plane.F2);
            s = obj.similitudeFromIsometryMatrix(rotor, scalingFactor);
        end

        function s = identitySimilitude(obj, scalingFactor)
            %IDENTITYSIMILITUDE Similitude with no reflections (default scaling factor 1).
            if nargin < 2 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            s = obj.similitude(zeros(obj.Dimensions, 0), scalingFactor);
        end

        % ----------------------------------------------------------------- random

        function s = randomSimilitude(obj, rng, k, scale)
            %RANDOMSIMILITUDE Random similitude with k mutually metric-orthogonal non-null normals (1 <= k <= rank M).
            if nargin < 4 || isempty(scale)
                scale = 1.0;
            end
            dim = obj.Dimensions;
            if k < 1 || k > dim
                error('nuga:ValueError', 'k must be between 1 and the space dimensions.');
            end
            rank = obj.MetricRank;
            if k > rank
                error('nuga:ValueError', 'A metric of rank %d has at most %d mutually orthogonal non-null vectors (k = %d).', ...
                    rank, rank, k);
            end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            for restart = 1:nuga.QuadraticSpace.RANDOM_SIMILITUDE_MAX_RESTARTS
                normals = obj.tryRandomOrthogonalNormals(rng, k);
                if ~isempty(normals)
                    s = obj.similitude(normals, scale);
                    return;
                end
            end
            error('nuga:RuntimeError', 'Failed to generate well-conditioned, mutually metric-orthogonal non-null normals.');
        end

        function s = randomScalar(obj, rng, minValue, maxValue)
            %RANDOMSCALAR Scalar blade with a weight uniform in [minValue, maxValue] (default [-1, 1]).
            if nargin < 2, rng = []; end
            if nargin < 3 || isempty(minValue), minValue = -1.0; end
            if nargin < 4 || isempty(maxValue), maxValue = 1.0; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            s = obj.scalar(minValue + (maxValue - minValue) * rand(rng));
        end

        function s = randomVector(obj, rng, minValue, maxValue)
            %RANDOMVECTOR Random vector blade with a length uniform in [minValue, maxValue] (default [-1, 1]).
            if nargin < 2, rng = []; end
            if nargin < 3 || isempty(minValue), minValue = -1.0; end
            if nargin < 4 || isempty(maxValue), maxValue = 1.0; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            w = minValue + (maxValue - minValue) * rand(rng);
            s = obj.vector(nuga.kernels.Linalg.randomVector(rng, obj.Dimensions, w));
        end

        function s = randomBivectorSubspace(obj, rng, minValue, maxValue)
            %RANDOMBIVECTORSUBSPACE Random 2-blade with a weight uniform in [minValue, maxValue] (default [-1, 1]).
            if nargin < 2, rng = []; end
            if nargin < 3 || isempty(minValue), minValue = -1.0; end
            if nargin < 4 || isempty(maxValue), maxValue = 1.0; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            w = minValue + (maxValue - minValue) * rand(rng);
            s = obj.createSubspace(nuga.kernels.Linalg.randomOrthogonalMatrix(rng, obj.Dimensions, 2), w, true);
        end

        function s = randomHyperplane(obj, rng, minValue, maxValue)
            %RANDOMHYPERPLANE Random hyperplane with a weight uniform in [minValue, maxValue] (default [-1, 1]).
            if nargin < 2, rng = []; end
            if nargin < 3 || isempty(minValue), minValue = -1.0; end
            if nargin < 4 || isempty(maxValue), maxValue = 1.0; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            w = minValue + (maxValue - minValue) * rand(rng);
            s = obj.hyperplaneFromEuclideanNormal(nuga.kernels.Linalg.randomVector(rng, obj.Dimensions, 1.0), w);
        end

        function s = randomSubspace(obj, grade, rng, minValue, maxValue)
            %RANDOMSUBSPACE Random blade of a grade with a weight uniform in [minValue, maxValue] (default [-1, 1]).
            if nargin < 3, rng = []; end
            if nargin < 4 || isempty(minValue), minValue = -1.0; end
            if nargin < 5 || isempty(maxValue), maxValue = 1.0; end
            if grade < 0 || grade > obj.Dimensions
                error('nuga:ValueError', 'grade');
            end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            w = minValue + (maxValue - minValue) * rand(rng);
            if grade == 0
                s = obj.scalar(w);
                return;
            end
            if grade == 1
                s = obj.vector(nuga.kernels.Linalg.randomVector(rng, obj.Dimensions, w));
                return;
            end
            s = obj.createSubspace(nuga.kernels.Linalg.randomOrthogonalMatrix(rng, obj.Dimensions, grade), w, true);
        end

        function b = randomBivector(obj, rng, minValue, maxValue)
            %RANDOMBIVECTOR Bivector of a random skew coefficient matrix (upper entries uniform in [minValue, maxValue]).
            if nargin < 2, rng = []; end
            if nargin < 3 || isempty(minValue), minValue = -1.0; end
            if nargin < 4 || isempty(maxValue), maxValue = 1.0; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            b = obj.bivectorFromCoefficientsMatrix(nuga.kernels.Linalg.randomSkewMatrix(rng, obj.Dimensions, minValue, maxValue));
        end

        % ------------------------------------------------------------------- text

        function t = toGaText(obj, vector, basisSubscripts)
            %TOGATEXT GA text of a vector, e.g. '2*e1 + e3'.
            if nargin < 3
                t = obj.vector(vector).toGaText();
            else
                t = obj.vector(vector).toGaText(basisSubscripts);
            end
        end

        function t = toGaLatex(obj, vector, basisSubscripts)
            %TOGALATEX GA LaTeX of a vector.
            if nargin < 3
                t = obj.vector(vector).toGaLatex();
            else
                t = obj.vector(vector).toGaLatex(basisSubscripts);
            end
        end
    end

    % ============================================================ private members
    methods (Hidden)
        function r = planeExponentialMatrix(obj, u, v, g11, g12, g22, weight, f1, f2)
            %PLANEEXPONENTIALMATRIX I + F1*L + F2*L^2 for the plane generator L of weight*u^v (closed form).
            mu = obj.getMetricWeightedVector(u);
            mv = obj.getMetricWeightedVector(v);
            a1 = f1 * weight;
            a2 = f2 * weight * weight;
            p = a1 * mv + a2 * (g12 * mv - g22 * mu);
            q = -a1 * mu - a2 * (g11 * mv - g12 * mu);
            r = eye(obj.Dimensions) + u(:) * p(:).' + v(:) * q(:).';
        end

        function normals = tryRandomOrthogonalNormals(obj, rng, k)
            %TRYRANDOMORTHOGONALNORMALS k well-conditioned, mutually metric-orthogonal unit normals, or [].
            dim = obj.Dimensions;
            normals = zeros(dim, k);
            normSqs = zeros(k, 1);
            for i = 1:k
                valid = false;
                for draw = 1:nuga.QuadraticSpace.RANDOM_NORMAL_MAX_DRAWS
                    v = rand(rng, dim, 1) * 2.0 - 1.0;
                    for pass = 1:2
                        for j = 1:i - 1
                            vj = normals(:, j);
                            tau = obj.innerProduct(v, vj) / normSqs(j);
                            v = v - tau * vj;
                        end
                    end
                    sqNorm = obj.normSquared(v);
                    euclideanNorm = sqrt(nuga.kernels.Utils.dot(v, v));
                    weightedNorm = norm(obj.getMetricWeightedVector(v));
                    if ~(euclideanNorm > 0.0) || ~(abs(sqNorm) > ...
                            nuga.QuadraticSpace.RANDOM_NORMAL_CONDITIONING_RATIO * euclideanNorm * weightedNorm)
                        continue;
                    end
                    normals(:, i) = v * (1.0 / sqrt(abs(sqNorm)));
                    normSqs(i) = obj.normSquared(normals(:, i));
                    valid = true;
                    break;
                end
                if ~valid
                    normals = [];
                    return;
                end
            end
        end
    end
end
