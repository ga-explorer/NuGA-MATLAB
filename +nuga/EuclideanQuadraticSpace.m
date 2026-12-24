classdef EuclideanQuadraticSpace < nuga.QuadraticSpace
    %EUCLIDEANQUADRATICSPACE A Euclidean quadratic space (M = I).
    %   Port of nuga.spaces.euclidean.EuclideanQuadraticSpace (C# EuclideanQuadraticSpace.cs).
    %   Every algorithm that does not depend on the representation is delegated to the
    %   inner nuga.GrassmannSpace (BaseGrassmannSpace). Its blades, bivectors and
    %   similitudes are nuga.EuclideanSubspace, nuga.EuclideanBivector and
    %   nuga.EuclideanSimilitude.
    %
    %   s = nuga.EuclideanQuadraticSpace.euclidean(n)              default tolerances
    %   s = nuga.EuclideanQuadraticSpace.euclidean(n, tolerances)  a tolerance set or a Zero value
    %
    %   Lists of points are matrix columns or a cell array of vectors; composite rotations
    %   take the (plane, angle) forms of nuga.GrassmannSpace.compositeRotation.
    %
    %   Example
    %     e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     b = e3.bivectorFromCoefficientsMatrix([0 -pi/2 0; pi/2 0 0; 0 0 0]);
    %     b.expAsMatrix() * [1; 0; 0]                        % [0; 1; 0], a quarter turn
    %
    %   See also nuga.EuclideanSubspace, nuga.EuclideanBivector, nuga.EuclideanSimilitude.

    properties (SetAccess = protected)
        MetricMatrixKind = nuga.QuadraticSpaceMetricMatrixKind.EUCLIDEAN
        MetricMatrix                        % I (n x n)
        MetricMatrixInverse                 % I (the same matrix)
        MetricMatrixDeterminant = [1, 0.0, 1.0]   % [sign, logAbs, value]
        IsPositiveDefinite = true
        IsNegativeDefinite = false
        IsDefinite = true
        IsEuclidean = true
        IsGalilean = false
        IsMinkowski = false
        IsDiagonal = true
        IsPseudoEuclidean = true
        IsCanonical = true
    end

    methods (Static)
        function space = euclidean(dimensions, tolerances)
            %EUCLIDEAN Euclidean space of a dimension; tolerances: [] (defaults), a tolerance set, or a Zero value.
            if nargin < 2
                tolerances = [];
            end
            tol = nuga.NumericalLinearAlgebraTolerances.resolve(dimensions, tolerances);
            space = nuga.EuclideanQuadraticSpace(dimensions, tol);
        end
    end

    methods
        function obj = EuclideanQuadraticSpace(dimensions, tolerances)
            %EUCLIDEANQUADRATICSPACE Euclidean space of a dimension (>= 1) with a valid tolerance set.
            if dimensions < 0
                error('nuga:ValueError', 'dimensions');
            end
            obj@nuga.QuadraticSpace(dimensions, tolerances);
            m = eye(obj.Dimensions);
            obj.MetricMatrix = m;
            obj.MetricMatrixInverse = m;
        end

        function s = toString(obj)
            %TOSTRING Text form (Python repr).
            s = sprintf('EuclideanQuadraticSpace(%d)', obj.Dimensions);
        end

        function disp(obj)
            %DISP One line of text, as NuGApy prints the object.
            fprintf('  %s\n', obj.toString());
        end

        % ------------------------------------------------------------ metric data

        function tf = isValid(obj)
            %ISVALID Validity of the inner Grassmann space (always true).
            tf = obj.BaseGrassmannSpace.isValid();
        end

        function tf = isSameMetric(obj, metric)
            %ISSAMEMETRIC True for another EuclideanQuadraticSpace of the same dimension.
            tf = isa(metric, 'nuga.EuclideanQuadraticSpace') && ...
                obj.BaseGrassmannSpace.isSameMetric(metric.BaseGrassmannSpace);
        end

        function x = metricMatrixDiagonalItem(obj, i)
            %METRICMATRIXDIAGONALITEM M(i, i) = 1 (1-based; nuga:IndexError out of range).
            if ~(1 <= i && i <= obj.Dimensions)
                error('nuga:IndexError', '%d', i);
            end
            x = 1.0;
        end

        function d = getMetricMatrixDiagonal(obj)
            %GETMETRICMATRIXDIAGONAL Column of ones.
            d = ones(obj.Dimensions, 1);
        end

        function x = metricMatrixItem(obj, i, j)
            %METRICMATRIXITEM M(i, j) of M = I (1-based; nuga:IndexError out of range).
            n = obj.Dimensions;
            if ~(1 <= i && i <= n && 1 <= j && j <= n)
                error('nuga:IndexError', '(%d, %d)', i, j);
            end
            if i == j
                x = 1.0;
            else
                x = 0.0;
            end
        end

        function t = getMetricCoordinateTransform(obj)
            %GETMETRICCOORDINATETRANSFORM The identity.
            t = eye(obj.Dimensions);
        end

        function tf = isIsometryInExpImage(obj, isometry)
            %ISISOMETRYINEXPIMAGE True for an n x n matrix with positive determinant.
            tf = obj.BaseGrassmannSpace.isIsometryInExpImage(isometry);
        end

        function r = expOfIsometryGeneratorCore(obj, generator)
            %EXPOFISOMETRYGENERATORCORE exp of the skew part of a generator.
            r = nuga.GrassmannSpace.expOfProjectedGenerator( ...
                nuga.GrassmannSpace.projectGenerator(nuga.kernels.Utils.asMatrix(generator)), obj.Tolerances.Zero);
        end

        function result = getInvariantEigenspaces(obj, linearMap)
            %GETINVARIANTEIGENSPACES Generalized eigenspaces (struct array Eigenvalue, Subspace) as Euclidean blades.
            result = obj.BaseGrassmannSpace.getInvariantEigenspaces(linearMap);
            for t = 1:numel(result)
                result(t).Subspace = obj.subspace(result(t).Subspace);
            end
        end

        function w = getMetricWeightedVector(obj, vector)
            %GETMETRICWEIGHTEDVECTOR M*v = v, as a column of length n.
            w = nuga.kernels.Utils.asVector(vector, obj.Dimensions);
        end

        function w = getMetricWeightedColumnVectors(obj, columnVectorMatrix) %#ok<INUSL>
            %GETMETRICWEIGHTEDCOLUMNVECTORS M*X = X (the row count is not checked, as in Python).
            w = nuga.kernels.Utils.asMatrix(columnVectorMatrix);
        end

        % --------------------------------------------------------------- products

        function s = normSquared(obj, v)
            %NORMSQUARED v'*v.
            s = obj.BaseGrassmannSpace.normSquared(v);
        end

        function s = innerProduct(obj, u, v)
            %INNERPRODUCT u'*v in the fixed lane order.
            s = obj.BaseGrassmannSpace.innerProduct(u, v);
        end

        function s = distanceSquared(obj, u, v)
            %DISTANCESQUARED |u - v|^2.
            s = obj.BaseGrassmannSpace.distanceSquared(u, v);
        end

        function w = inversePseudoscalarWeight(obj)
            %INVERSEPSEUDOSCALARWEIGHT Weight of the inverse unit pseudoscalar (+-1).
            w = obj.BaseGrassmannSpace.inversePseudoscalarWeight();
        end

        % ----------------------------------------------------------- constructors

        function s = scalar(obj, weight)
            %SCALAR Grade-0 blade of a weight (default 1).
            if nargin < 2 || isempty(weight)
                weight = 1.0;
            end
            s = nuga.EuclideanSubspace(obj, zeros(obj.Dimensions, 0), weight, true);
        end

        function s = pseudoscalar(obj, weight)
            %PSEUDOSCALAR Grade-n blade of a weight (default 1).
            if nargin < 2 || isempty(weight)
                weight = 1.0;
            end
            s = nuga.EuclideanSubspace(obj, eye(obj.Dimensions), weight, true);
        end

        function b = bivectorFromCoefficientsMatrix(obj, coefficientMatrix)
            %BIVECTORFROMCOEFFICIENTSMATRIX EuclideanBivector of a skew-symmetric coefficient matrix.
            b = nuga.EuclideanBivector(obj, coefficientMatrix);
        end

        function s = similitude(obj, normalVectors, scalingFactor)
            %SIMILITUDE EuclideanSimilitude from reflection normals (columns) and a scaling factor (default 1).
            if nargin < 3 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            s = nuga.EuclideanSimilitude(obj, normalVectors, scalingFactor);
        end

        % ---------------------------------------------------------- point fitting

        function s = subspaceFromPoints(obj, points, subspaceDimension, weight)
            %SUBSPACEFROMPOINTS Span of the leading left singular vectors of the points (columns or cell array).
            if nargin < 4 || isempty(weight)
                weight = 1.0;
            end
            s = obj.subspace(obj.BaseGrassmannSpace.subspaceFromPoints(points, subspaceDimension, weight));
        end

        function [sub, center] = getAffineFlatAttitudeCenter(obj, points)
            %GETAFFINEFLATATTITUDECENTER Direction blade and centroid of the affine flat through points.
            [g, center] = obj.BaseGrassmannSpace.getAffineFlatAttitudeCenter(points);
            sub = obj.subspace(g);
        end

        function [sub, distance] = getAffineFlatNormalDistance(obj, points)
            %GETAFFINEFLATNORMALDISTANCE Normal blade of the flat and its signed distance from the origin.
            [g, distance] = obj.BaseGrassmannSpace.getAffineFlatNormalDistance(points);
            sub = obj.subspace(g);
        end

        function [sub, center, radius] = getSubspaceSphere(obj, points)
            %GETSUBSPACESPHERE Sphere through points: direction blade, center and radius.
            [g, center, radius] = obj.BaseGrassmannSpace.getSubspaceSphere(points);
            sub = obj.subspace(g);
        end

        % --------------------------------------------------- bivector conversions

        function l = bivectorIsometryGeneratorMatrixFromRotorMatrix(obj, rotor)
            %BIVECTORISOMETRYGENERATORMATRIXFROMROTORMATRIX Principal logarithm of a rotation matrix.
            l = obj.BaseGrassmannSpace.bivectorMatrixFromRotorMatrix(rotor);
        end

        function l = bivectorIsometryGeneratorFromCoefficientsMatrix(obj, bivector)
            %BIVECTORISOMETRYGENERATORFROMCOEFFICIENTSMATRIX Checked coefficient matrix made exactly skew (L = C).
            l = nuga.GrassmannBivector.toExactSkew(obj.BaseGrassmannSpace.validateBivectorMatrix(bivector));
        end

        function c = bivectorCoefficientsFromIsometryGeneratorMatrix(obj, bivector)
            %BIVECTORCOEFFICIENTSFROMISOMETRYGENERATORMATRIX C = (L - L')/2 (filled from the strict lower triangle).
            l = nuga.kernels.Utils.asMatrix(bivector);
            n = obj.Dimensions;
            if ~isequal(size(l), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the metric space dimensions.');
            end
            c = nuga.EuclideanQuadraticSpace.halfSkewPart(l);
        end

        % ------------------------------------------------------------ similitudes

        function s = similitudeFromBivectorCoefficientsMatrix(obj, bivector)
            %SIMILITUDEFROMBIVECTORCOEFFICIENTSMATRIX Rotor exp(C) of a skew coefficient matrix.
            s = obj.fromGrassmannSimilitude(obj.BaseGrassmannSpace.similitudeFromBivectorMatrix(bivector));
        end

        function s = similitudeFromBivectorIsometryGeneratorMatrix(obj, bivector)
            %SIMILITUDEFROMBIVECTORISOMETRYGENERATORMATRIX Rotor exp(L) of a skew generator (L = C for M = I).
            s = obj.fromGrassmannSimilitude(obj.BaseGrassmannSpace.similitudeFromBivectorMatrix(bivector));
        end

        function s = similitudeFromIsometryMatrix(obj, matrix, scalingFactor)
            %SIMILITUDEFROMISOMETRYMATRIX Orthogonal matrix factored into reflections, with a scaling factor.
            s = obj.fromGrassmannSimilitude(obj.BaseGrassmannSpace.similitudeFromIsometryMatrix(matrix, scalingFactor));
        end

        function s = rotation(obj, plane, angle)
            %ROTATION Rotation by angle in a plane (grade-2 blade).
            if plane.SubspaceDimensions ~= 2
                error('nuga:ValueError', 'Rotation requires a grade-2 subspace (a plane). Received grade-%d.', plane.SubspaceDimensions);
            end
            if plane.SpaceDimensions ~= obj.Dimensions
                error('nuga:ValueError', 'Plane space dimension must match ambient space dimension.');
            end
            s = obj.fromGrassmannSimilitude(obj.BaseGrassmannSpace.rotation(plane.BaseGrassmannSubspace, angle));
        end

        function s = compositeRotation(obj, varargin)
            %COMPOSITEROTATION Product of plane rotations, applied in the given order.
            %   Accepts the forms of nuga.GrassmannSpace.compositeRotation: a struct array
            %   with fields Plane and Angle, {plane, angle} cells, or alternating arguments.
            pairs = nuga.GrassmannSpace.planeAnglePairs(varargin);
            grassmannPairs = struct('Plane', {}, 'Angle', {});
            for t = 1:numel(pairs)
                grassmannPairs(t).Plane = pairs(t).Plane.BaseGrassmannSubspace;
                grassmannPairs(t).Angle = pairs(t).Angle;
            end
            s = obj.fromGrassmannSimilitude(obj.BaseGrassmannSpace.compositeRotation(grassmannPairs));
        end

        function s = reflection(obj, subspace)
            %REFLECTION Reflection in a blade.
            if subspace.SpaceDimensions ~= obj.Dimensions
                error('nuga:ValueError', 'Subspace dimension must match ambient space dimension.');
            end
            s = obj.fromGrassmannSimilitude(obj.BaseGrassmannSpace.reflection(subspace.BaseGrassmannSubspace));
        end

        function s = compositeReflection(obj, varargin)
            %COMPOSITEREFLECTION Product of reflections in blades (arguments or one cell array), applied in order.
            subs = varargin;
            if numel(subs) == 1 && iscell(subs{1})
                subs = subs{1};
            end
            grassmannSubs = cell(1, numel(subs));
            for t = 1:numel(subs)
                grassmannSubs{t} = subs{t}.BaseGrassmannSubspace;
            end
            s = obj.fromGrassmannSimilitude(obj.BaseGrassmannSpace.compositeReflection(grassmannSubs));
        end

        function s = randomSimilitudeWithLog(obj, rng, reflectionCount, scalingFactor)
            %RANDOMSIMILITUDEWITHLOG Random proper rotation (even reflection count) with a positive scale.
            s = obj.fromGrassmannSimilitude(obj.BaseGrassmannSpace.randomSimilitudeWithLog(rng, reflectionCount, scalingFactor));
        end

        % ----------------------------------------------------------------- random

        function m = randomBivectorIsometryGeneratorMatrix(obj, rng, minValue, maxValue)
            %RANDOMBIVECTORISOMETRYGENERATORMATRIX Random skew matrix (upper entries uniform in [minValue, maxValue]).
            if nargin < 2, rng = []; end
            if nargin < 3 || isempty(minValue), minValue = -1.0; end
            if nargin < 4 || isempty(maxValue), maxValue = 1.0; end
            m = obj.BaseGrassmannSpace.randomBivectorMatrix(rng, minValue, maxValue);
        end

        function m = randomBivectorMatrix(obj, rng, minValue, maxValue)
            %RANDOMBIVECTORMATRIX Same as randomBivectorIsometryGeneratorMatrix.
            if nargin < 2, rng = []; end
            if nargin < 3 || isempty(minValue), minValue = -1.0; end
            if nargin < 4 || isempty(maxValue), maxValue = 1.0; end
            m = obj.randomBivectorIsometryGeneratorMatrix(rng, minValue, maxValue);
        end

        function m = randomOrthonormalMatrix(obj, rng, minValue, maxValue)
            %RANDOMORTHONORMALMATRIX Random rotation from the shared metric-orthogonal kernel (minValue, maxValue unused).
            if nargin < 2, rng = []; end
            if nargin < 3 || isempty(minValue), minValue = -1.0; end
            if nargin < 4 || isempty(maxValue), maxValue = 1.0; end
            m = obj.BaseGrassmannSpace.randomOrthonormalMatrix(rng, minValue, maxValue);
        end

        % ------------------------------------------------------------ conversions

        function s = toCanonicalSpace(obj)
            %TOCANONICALSPACE Euclidean CanonicalQuadraticSpace of the same dimension.
            s = obj.BaseGrassmannSpace.toCanonicalSpace();
        end

        function s = toSylvesterSpace(obj, orthogonalMatrix)
            %TOSYLVESTERSPACE SylvesterQuadraticSpace of the Euclidean canonical space and an orthogonal matrix (default I).
            if nargin < 2
                orthogonalMatrix = [];
            end
            s = obj.BaseGrassmannSpace.toSylvesterSpace(orthogonalMatrix);
        end

        % --------------------------------- Grassmann-style aliases (space evaluators)

        function tf = isIsometry(obj, matrix)
            %ISISOMETRY Alias of isMetricIsometry.
            tf = obj.isMetricIsometry(matrix);
        end

        function tf = isAntiIsometry(obj, matrix)
            %ISANTIISOMETRY Alias of isAntiIsometryMap.
            tf = obj.isAntiIsometryMap(matrix);
        end

        function [tf, sigma] = isSimilarity(obj, matrix)
            %ISSIMILARITY Alias of isSimilarityMap ([tf, sigma]).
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

    % ============================================================ private members
    methods (Hidden)
        function s = signatureImpl(obj)
            %SIGNATUREIMPL [p, q, r] (hook of the property Signature).
            s = [obj.Dimensions, 0, 0];
        end

        function tf = isDegenerateImpl(obj) %#ok<MANU>
            %ISDEGENERATEIMPL Never degenerate (Python is_degenerate = False).
            tf = false;
        end

        function s = createSubspace(obj, basis, weight, assumeOrthonormal)
            %CREATESUBSPACE EuclideanSubspace(space, basis, weight, assumeOrthonormal) (Python _create_subspace).
            s = nuga.EuclideanSubspace(obj, basis, weight, assumeOrthonormal);
        end

        function s = fromGrassmannSimilitude(obj, similitude)
            %FROMGRASSMANNSIMILITUDE EuclideanSimilitude with the normals and scale of a GrassmannSimilitude.
            s = obj.similitude(similitude.ReflectionVectorsMatrix, similitude.ScalingFactor);
        end
    end

    % =============================================== module-level helpers (static)
    methods (Static, Hidden)
        function name = subspaceType()
            %SUBSPACETYPE Name of the blade class of this space (Python _subspace_type returns the class).
            name = 'nuga.EuclideanSubspace';
        end

        function c = halfSkewPart(l)
            %HALFSKEWPART C = (L - L')/2 filled from the strict lower triangle, C(j, i) = -C(i, j) exactly.
            n = size(l, 1);
            mask = tril(true(n), -1);
            lt = l.';
            vals = 0.5 * (l(mask) - lt(mask));
            c = zeros(n, n);
            c(mask) = vals;
            c = c - c.';
        end
    end
end
