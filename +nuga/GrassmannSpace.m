classdef GrassmannSpace < nuga.BladeFactoryMixin & nuga.EigenspaceMixin
    %GRASSMANNSPACE A Grassmann quadratic space of dimension n: metric M = I.
    %   Port of GrassmannSpace (spaces/grassmann.py): the identity-metric numerical
    %   engine. Every other space owns one GrassmannSpace of the same dimension and reads
    %   its dimension and tolerances from it. Because M = I, every metric construction
    %   collapses to its Euclidean form and M is never formed in the algorithms.
    %
    %   s = nuga.GrassmannSpace.grassmann(n)              default tolerances
    %   s = nuga.GrassmannSpace.grassmann(n, tolerances)  a tolerance set or a Zero value
    %
    %   The module-level helpers of spaces/grassmann.py are Static, Hidden methods here
    %   (generalizedEigenspaceBasis, analyzeSpectrum, ...). The dataclasses become structs:
    %     SpectralEntry    Start, Size, Re, Im, BlockIndex  (Start, BlockIndex 1-based;
    %                      Start = 0 marks an entry with no Schur position, Python -1)
    %     SpectralCluster  Multiplicity, Re, Im, Reorderable, Entries (1-based entry indices)
    %     SpectralAnalysis A, ANorm, T, Q, TScale, Entries (struct array), Cluster (1-based
    %                      cluster label per entry), ClusterCount, IsBlockDiagonal, BaseTolerance
    %
    %   Example
    %     space = nuga.GrassmannSpace.grassmann(4);
    %     plane = space.subspace([1 0; 0 1; 1 0; 0 1]);      % the span of two columns
    %     plane.projectVector([1; 2; 3; 4])                  % [2; 3; 2; 3]
    %
    %   See also nuga.GrassmannSubspace, nuga.EuclideanQuadraticSpace.

    properties (Constant, Hidden)
        RANDOM_NORMAL_MAX_DRAWS = 100
        RANDOM_NORMAL_RETAINED_FRACTION = 1e-2
    end

    properties (SetAccess = protected)
        Dimensions              % space dimension n
        Tolerances              % nuga.NumericalLinearAlgebraTolerances
        MetricCheckTolerance    % relative tolerance of the Gram-based tests
    end

    properties (Constant)
        % constant metric description, kept for API compatibility
        MetricEntryScale = 1.0
        IsDegenerate = false
        IsPositiveDefinite = true
        IsNegativeDefinite = false
        IsDefinite = true
        IsEuclidean = true
        IsNonEuclidean = false
        IsMinkowski = false
        IsGalilean = false
        IsPseudoEuclidean = true    % non-degenerate, as for the Euclidean quadratic space
        IsDiagonal = true
        IsCanonical = true
    end

    properties (Dependent)
        MetricRank              % rank of M = I (n)
    end

    % ================================================================== factories
    methods (Static)
        function space = grassmann(dimensions, tolerances)
            %GRASSMANN Grassmann space of a dimension; tolerances: [] (defaults), a tolerance set, or a Zero value.
            if nargin < 2
                tolerances = [];
            end
            tol = nuga.NumericalLinearAlgebraTolerances.resolve(dimensions, tolerances);
            space = nuga.GrassmannSpace(dimensions, tol);
        end
    end

    methods
        function obj = GrassmannSpace(dimensions, tolerances)
            %GRASSMANNSPACE Space of a dimension (>= 1) with a valid tolerance set.
            if dimensions < 1
                error('nuga:ValueError', 'dimensions must be at least 1');
            end
            if ~tolerances.isValid()
                error('nuga:ValueError', 'tolerances are not valid');
            end
            obj.Dimensions = double(fix(dimensions));
            obj.Tolerances = tolerances;
            obj.MetricCheckTolerance = tolerances.metricCheckTolerance(dimensions);
        end

        % -------------------------------------------------------------- properties

        function r = get.MetricRank(obj)
            r = obj.Dimensions;
        end

        function tf = isValid(obj) %#ok<MANU>
            %ISVALID Always true.
            tf = true;
        end

        function tf = isSameMetric(obj, other)
            %ISSAMEMETRIC True for another GrassmannSpace of the same dimension.
            tf = isa(other, 'nuga.GrassmannSpace') && obj.Dimensions == other.Dimensions;
        end

        function tf = eq(a, b)
            %EQ Two GrassmannSpaces of the same dimension are equal (Python __eq__).
            tf = isa(a, 'nuga.GrassmannSpace') && isa(b, 'nuga.GrassmannSpace') && ...
                isscalar(a) && isscalar(b) && a.Dimensions == b.Dimensions;
        end

        function tf = ne(a, b)
            %NE Negation of eq (Python derives __ne__ from __eq__).
            tf = ~eq(a, b);
        end

        function s = toString(obj)
            %TOSTRING Text form (Python repr).
            s = sprintf('GrassmannSpace.grassmann(%d)', obj.Dimensions);
        end

        function disp(obj)
            %DISP One line of text, as NuGApy prints the object.
            fprintf('  %s\n', obj.toString());
        end

        % ---------------------------------------------------------- metric queries

        function m = getMetricMatrix(obj)
            %GETMETRICMATRIX The identity matrix.
            m = eye(obj.Dimensions);
        end

        function m = getMetricMatrixInverse(obj)
            %GETMETRICMATRIXINVERSE The identity matrix.
            m = eye(obj.Dimensions);
        end

        function d = getMetricMatrixDiagonal(obj)
            %GETMETRICMATRIXDIAGONAL Column of ones.
            d = ones(obj.Dimensions, 1);
        end

        function w = getMetricWeightedVector(obj, v)
            %GETMETRICWEIGHTEDVECTOR M*v = v (checked length).
            w = nuga.kernels.Utils.asVector(v, obj.Dimensions);
        end

        function w = getMetricWeightedColumnVectors(obj, m)
            %GETMETRICWEIGHTEDCOLUMNVECTORS M*X = X (checked row count).
            w = nuga.kernels.Utils.asMatrix(m, obj.Dimensions);
        end

        function x = metricMatrixItem(obj, i, j) %#ok<INUSL>
            %METRICMATRIXITEM Entry (i, j) of M = I.
            if i == j
                x = 1.0;
            else
                x = 0.0;
            end
        end

        function w = inversePseudoscalarWeight(obj)
            %INVERSEPSEUDOSCALARWEIGHT Weight of the inverse unit pseudoscalar (+-1).
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(obj.Dimensions)
                w = -1.0;
            else
                w = 1.0;
            end
        end

        function s = innerProduct(obj, u, v)
            %INNERPRODUCT u'*v in the fixed lane order.
            s = nuga.kernels.Utils.dot(nuga.kernels.Utils.asVector(u, obj.Dimensions), ...
                nuga.kernels.Utils.asVector(v, obj.Dimensions));
        end

        function s = normSquared(obj, v)
            %NORMSQUARED v'*v.
            s = obj.innerProduct(v, v);
        end

        function s = distanceSquared(obj, u, v)
            %DISTANCESQUARED |u - v|^2.
            w = nuga.kernels.Utils.asVector(u, obj.Dimensions) - nuga.kernels.Utils.asVector(v, obj.Dimensions);
            s = nuga.kernels.Utils.dot(w, w);
        end

        function s = distance(obj, u, v)
            %DISTANCE |u - v|.
            s = sqrt(abs(obj.distanceSquared(u, v)));
        end

        function s = norm(obj, v)
            %NORM |v|.
            s = sqrt(abs(obj.normSquared(v)));
        end

        function tf = isNullVector(obj, v)
            %ISNULLVECTOR True when |v| <= Tolerances.Zero.
            tf = nuga.kernels.Utils.safeNorm(nuga.kernels.Utils.asVector(v, obj.Dimensions)) <= obj.Tolerances.Zero;
        end

        function e = basisVector(obj, i)
            %BASISVECTOR Basis vector e_i (1-based).
            if ~(1 <= i && i <= obj.Dimensions)
                error('nuga:IndexError', '%s', num2str(i));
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
                error('nuga:IndexError', '%s', nuga.BladeFactoryMixin.indexTupleText(indices));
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
            for t = 1:numel(subspaces)
                if subspaces{t}.SpaceDimensions ~= obj.Dimensions
                    error('nuga:ValueError', 'All subspaces must belong to the same ambient space.');
                end
            end
            blocks = cell(1, numel(subspaces));
            for t = 1:numel(subspaces)
                blocks{t} = subspaces{t}.BasisMatrix;
            end
            m = [blocks{:}];
        end

        % --------------------------------------------------------- subspace makers

        function s = scalar(obj, weight)
            %SCALAR Grade-0 blade of a weight (default 1).
            if nargin < 2 || isempty(weight)
                weight = 1.0;
            end
            s = nuga.GrassmannSubspace(obj, zeros(obj.Dimensions, 0), weight, true);
        end

        function s = pseudoscalar(obj, weight)
            %PSEUDOSCALAR Grade-n blade of a weight (default 1).
            if nargin < 2 || isempty(weight)
                weight = 1.0;
            end
            s = nuga.GrassmannSubspace(obj, eye(obj.Dimensions), weight, true);
        end

        % --------------------------------------------------- bivectors/similitudes

        function c = validateBivectorMatrix(obj, coefficientMatrix)
            %VALIDATEBIVECTORMATRIX Checked n x n skew-symmetric coefficient matrix.
            n = obj.Dimensions;
            c = nuga.kernels.Utils.asMatrix(coefficientMatrix);
            if ~isequal(size(c), [n, n])
                error('nuga:ValueError', 'Bivector coefficient matrix must be %dx%d.', n, n);
            end
            if ~nuga.kernels.Utils.isNearSkewSymmetric(c, obj.Tolerances.Equivalence)
                error('nuga:ValueError', 'Bivector coefficient matrix must be finite and skew-symmetric.');
            end
        end

        function b = bivector(obj, coefficientMatrix)
            %BIVECTOR GrassmannBivector of a skew-symmetric coefficient matrix.
            b = nuga.GrassmannBivector(obj, coefficientMatrix);
        end

        function s = similitude(obj, normalVectors, scalingFactor)
            %SIMILITUDE GrassmannSimilitude from reflection normals (columns) and a scaling factor (default 1).
            if nargin < 3 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            s = nuga.GrassmannSimilitude(obj, normalVectors, scalingFactor);
        end

        function s = identitySimilitude(obj, scalingFactor)
            %IDENTITYSIMILITUDE Similitude with no reflections.
            if nargin < 2 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            s = obj.similitude(zeros(obj.Dimensions, 0), scalingFactor);
        end

        % ------------------------------------------------------------ point fitting

        function s = subspaceFromPoints(obj, points, subspaceDimension, weight)
            %SUBSPACEFROMPOINTS Span of the leading left singular vectors of the points (columns or cell array).
            if nargin < 4 || isempty(weight)
                weight = 1.0;
            end
            data = nuga.GrassmannSpace.pointColumns(points);
            if size(data, 2) == 0
                error('nuga:ValueError', 'need at least one array to concatenate');
            end
            [u, ~, ~] = svd(data);
            if subspaceDimension > size(u, 2)
                error('nuga:ValueError', 'Requested dimension exceeds data rank/dimension.');
            end
            s = obj.subspace(u(:, 1:subspaceDimension), weight, true);
        end

        function [sub, center] = getAffineFlatAttitudeCenter(obj, points)
            %GETAFFINEFLATATTITUDECENTER Direction subspace and centroid of the affine flat through points.
            pts = nuga.GrassmannSpace.pointColumns(points);
            k = size(pts, 2);
            if k == 0
                error('nuga:ValueError', 'Point set cannot be empty.');
            end
            if k == 1
                sub = obj.scalar();
                center = pts(:, 1);
                return;
            end
            center = sum(pts, 2) / k;
            centered = pts - center;
            sub = nuga.GrassmannSubspace.fromVectors(obj, centered);
        end

        function [normal, dist] = getAffineFlatNormalDistance(obj, points)
            %GETAFFINEFLATNORMALDISTANCE Normal subspace of the flat and the signed distance of the flat from the origin.
            [sub, center] = obj.getAffineFlatAttitudeCenter(points);
            normal = sub.gaDual();
            dv = normal.projectVector(center);
            dv = dv(:);
            dist = norm(dv);
            if dist > obj.Tolerances.Zero && normal.SubspaceDimensions > 0
                b0 = normal.basisVector(1);
                if dv.' * b0(:) < 0
                    dist = -dist;
                end
            end
        end

        function [sub, center, radius] = getSubspaceSphere(obj, points)
            %GETSUBSPACESPHERE Sphere through points: direction subspace, center and radius.
            pts = nuga.GrassmannSpace.pointColumns(points);
            if size(pts, 2) == 0
                error('nuga:ValueError', 'Point set cannot be empty.');
            end
            m = size(pts, 2) - 1;
            if m == 0
                sub = obj.scalar();
                center = pts(:, 1);
                radius = 0.0;
                return;
            end
            p0 = pts(:, 1);
            xs = pts(:, 2:end) - p0;
            a = 2.0 * xs.';
            b = sum(xs .^ 2, 1).';
            cLocal = nuga.kernels.Utils.pinv(a) * b;
            sub = nuga.GrassmannSubspace.fromVectors(obj, xs);
            center = cLocal + p0;
            radius = norm(cLocal);
        end

        % --------------------------------------------------- rotations/reflections

        function s = rotation(obj, plane, angle)
            %ROTATION Rotation by angle in a plane (grade-2 subspace).
            if plane.SubspaceDimensions ~= 2
                error('nuga:ValueError', 'Rotation requires a grade-2 subspace (a plane). Received grade-%d.', plane.SubspaceDimensions);
            end
            if plane.SpaceDimensions ~= obj.Dimensions
                error('nuga:ValueError', 'Plane space dimension must match ambient space dimension.');
            end
            biv = obj.subspace(plane.BasisMatrix, -double(angle), true);
            s = obj.similitudeFromBivector(biv, 1.0);
        end

        function s = compositeRotation(obj, varargin)
            %COMPOSITEROTATION Product of plane rotations, applied in the given order.
            %   compositeRotation(pairs) with pairs a struct array with fields Plane and
            %   Angle (the Python list of (plane, angle) tuples), several such structs, or
            %   alternating arguments compositeRotation(plane1, angle1, plane2, angle2, ...).
            pairs = nuga.GrassmannSpace.planeAnglePairs(varargin);
            if isempty(pairs)
                error('nuga:ValueError', 'At least one (plane, angle) pair is required to construct a composite rotation.');
            end
            factors = cell(1, numel(pairs));
            for i = 1:numel(pairs)
                plane = pairs(i).Plane;
                if plane.SubspaceDimensions ~= 2
                    error('nuga:ValueError', 'Plane at index %d requires grade 2.', i);
                end
                if plane.SpaceDimensions ~= obj.Dimensions
                    error('nuga:ValueError', 'Plane at index %d dimension mismatch.', i);
                end
                factors{i} = obj.rotation(plane, pairs(i).Angle);
            end
            s = obj.composeAppliedInOrder(factors);
        end

        function s = reflection(obj, subspace)
            %REFLECTION Reflection in a subspace (product of reflections in the normals of its dual).
            if subspace.SpaceDimensions ~= obj.Dimensions
                error('nuga:ValueError', 'Subspace dimension must match ambient space dimension.');
            end
            k = subspace.SubspaceDimensions;
            if k == obj.Dimensions
                s = obj.similitude(zeros(obj.Dimensions, 0), 1.0);
                return;
            end
            if k == 0
                s = obj.similitude(eye(obj.Dimensions), 1.0);
                return;
            end
            s = obj.similitude(subspace.gaDual().BasisMatrix);
        end

        function s = compositeReflection(obj, varargin)
            %COMPOSITEREFLECTION Product of reflections in subspaces (arguments or one cell array), applied in order.
            subs = varargin;
            if numel(subs) == 1 && iscell(subs{1})
                subs = subs{1};
            end
            if isempty(subs)
                error('nuga:ValueError', 'At least one subspace is required to construct a composite reflection.');
            end
            for i = 1:numel(subs)
                if subs{i}.SpaceDimensions ~= obj.Dimensions
                    error('nuga:ValueError', 'Subspace at index %d dimension mismatch.', i);
                end
            end
            factors = cell(1, numel(subs));
            for i = 1:numel(subs)
                factors{i} = obj.reflection(subs{i});
            end
            s = obj.composeAppliedInOrder(factors);
        end

        function s = similitudeFromBivectorMatrix(obj, bivector)
            %SIMILITUDEFROMBIVECTORMATRIX Rotor exp(B) of a skew matrix, factored into reflections.
            n = obj.Dimensions;
            b = nuga.kernels.Utils.asMatrix(bivector);
            if ~isequal(size(b), [n, n])
                error('nuga:ValueError', 'Bivector matrix must match the space dimensions.');
            end
            if ~nuga.kernels.Utils.isNearSkewSymmetric(b, obj.Tolerances.Zero)
                error('nuga:ValueError', 'Not a valid skew-symmetric matrix.');
            end
            rotor = nuga.GrassmannSpace.expOfProjectedGenerator(nuga.GrassmannSpace.projectGenerator(b), obj.Tolerances.Zero);
            normals = nuga.GrassmannSpace.factorizeIsometryToNormals(rotor);
            if isempty(normals)
                s = obj.identitySimilitude(1.0);
            else
                s = obj.similitude(normals, 1.0);
            end
        end

        function s = similitudeFromIsometryMatrix(obj, matrix, scale)
            %SIMILITUDEFROMISOMETRYMATRIX Orthogonal matrix factored into reflections, with a scaling factor.
            %   The number of reflections is rank(A - I), the smallest possible number.
            n = obj.Dimensions;
            a = nuga.kernels.Utils.asMatrix(matrix);
            if ~isequal(size(a), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the space dimensions.');
            end
            if ~isfinite(scale)
                error('nuga:ValueError', 'Scaling factor must be finite.');
            end
            if ~obj.isIsometry(a)
                error('nuga:ValueError', 'Matrix must be orthogonal to decompose into Grassmann reflections.');
            end
            normals = nuga.GrassmannSpace.factorizeIsometryToNormals(a);
            if isempty(normals)
                s = obj.identitySimilitude(scale);
            else
                s = obj.similitude(normals, scale);
            end
        end

        function s = similitudeFromSimilarityMatrix(obj, matrix)
            %SIMILITUDEFROMSIMILARITYMATRIX Similarity s*Q split into its scale and reflections.
            a = nuga.kernels.Utils.asMatrix(matrix);
            s2 = obj.estimateSimilarityScaleSquared(a);
            if ~isfinite(s2) || ~(s2 > 0.0)
                error('nuga:ValueError', 'Matrix is not a similarity of this metric (s² is not positive).');
            end
            sc = sqrt(s2);
            if sc == 1.0
                iso = a;
            else
                iso = a / sc;
            end
            s = obj.similitudeFromIsometryMatrix(iso, sc);
        end

        function s = similitudeFromBivector(obj, bivector, scalingFactor)
            %SIMILITUDEFROMBIVECTOR exp of a grade-2 subspace (blade), or of a GrassmannBivector.
            if nargin < 3 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            if isa(bivector, 'nuga.GrassmannBivector')
                if ~obj.isSameMetric(bivector.BaseSpace)
                    error('nuga:ValueError', 'Bivector must belong to the same metric space.');
                end
                s = obj.similitudeFromSkewPlanes(bivector.CanonicalPlaneList, scalingFactor);
                return;
            end
            if bivector.SubspaceDimensions ~= 2
                error('nuga:RuntimeError', 'Bivector must have exactly grade 2.');
            end
            if ~isfinite(scalingFactor)
                error('nuga:ValueError', 'Scaling factor must be finite.');
            end
            w = bivector.Weight;
            if ~isfinite(w)
                error('nuga:ValueError', 'Bivector weight must be finite.');
            end
            if w == 0.0
                s = obj.identitySimilitude(scalingFactor);
                return;
            end
            basis = bivector.BasisMatrix;
            e1 = basis(:, 1);
            e2 = basis(:, 2);
            un = nuga.kernels.Utils.safeNorm(e1);
            if ~(un > 0.0)
                s = obj.identitySimilitude(scalingFactor);
                return;
            end
            e1 = e1 / un;
            for it = 1:2
                e2 = e2 - nuga.kernels.Utils.dot(e1, e2) * e1;
            end
            vn = nuga.kernels.Utils.safeNorm(e2);
            if ~(vn > 0.0)
                s = obj.identitySimilitude(scalingFactor);
                return;
            end
            e2 = e2 / vn;
            angle = w * un * vn;
            if ~isfinite(angle)
                error('nuga:OverflowError', 'exp of the bivector overflows double precision.');
            end
            sn = sin(0.25 * angle);
            cs = cos(0.25 * angle);
            normals = [cs * e1 - sn * e2, cs * e1 + sn * e2];
            s = obj.similitude(normals, scalingFactor);
        end

        function s = similitudeFromSkewPlanes(obj, planes, scale)
            %SIMILITUDEFROMSKEWPLANES Rotor of a list of planes (struct array with fields U1, U2, W).
            cols = cell(1, 2 * numel(planes));
            for p = 1:numel(planes)
                w = planes(p).W;
                if ~isfinite(w)
                    error('nuga:ValueError', 'Plane weight must be finite.');
                end
                u1 = planes(p).U1(:);
                u2 = planes(p).U2(:);
                sn = sin(0.25 * w);
                cs = cos(0.25 * w);
                cols{2 * p - 1} = cs * u1 - sn * u2;
                cols{2 * p} = cs * u1 + sn * u2;
            end
            if isempty(cols)
                normals = zeros(obj.Dimensions, 0);
            else
                normals = [cols{:}];
            end
            s = obj.similitude(normals, scale);
        end

        function tf = isIsometryInExpImage(obj, isometry)
            %ISISOMETRYINEXPIMAGE True for an n x n matrix with positive determinant.
            a = nuga.kernels.Utils.asMatrix(isometry);
            if ~isequal(size(a), [obj.Dimensions, obj.Dimensions])
                tf = false;
                return;
            end
            tf = det(a) > 0.0;
        end

        % --------------------------------------------------------- Gram-based tests

        function g = getMetricGramMatrix(obj, basis)
            %GETMETRICGRAMMATRIX B'*B in the fixed lane order (exactly symmetric).
            b = nuga.kernels.Utils.asMatrix(basis, obj.Dimensions);
            if size(b, 2) == 0
                g = zeros(0, 0);
                return;
            end
            g = nuga.kernels.Utils.symmetricGram(b, b);
        end

        function r = getReciprocalFrame(obj, frame)
            %GETRECIPROCALFRAME Frame R in span(F) with R' * F = I.
            %   A dependent frame gives F * pinv(F'*F) with the Rank tolerance.
            f = nuga.kernels.Utils.asMatrix(frame, obj.Dimensions);
            r = nuga.kernels.Linalg.reciprocalFrame(f, obj.Tolerances.Rank);
            if isempty(r) && ~isempty(f)
                r = f * nuga.kernels.Linalg.symmetricPseudoInverse(obj.getMetricGramMatrix(f), obj.Tolerances.Rank);
            end
        end

        function tf = checkColumnGrassmannGram(obj, basis, pseudo)
            %CHECKCOLUMNGRASSMANNGRAM Columns orthogonal and of unit norm (or null, when pseudo).
            b = nuga.kernels.Utils.asMatrix(basis);
            tol = obj.MetricCheckTolerance;
            norms = nuga.kernels.Utils.columnNorms(b);
            g = b.' * b;
            k = size(b, 2);
            tf = false;
            for i = 1:k
                scale = norms(i) * norms(i);
                gii = g(i, i);
                if pseudo
                    isNull = abs(gii) <= tol * scale;
                    isUnit = abs(abs(gii) - 1.0) <= tol * max(1.0, scale);
                    if ~isNull && ~isUnit
                        return;
                    end
                elseif ~(abs(gii - 1.0) <= tol * max(1.0, scale))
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

        function tf = isOrthonormal(obj, basis)
            %ISORTHONORMAL True for n-row matrices with orthonormal columns.
            b = nuga.kernels.Utils.asMatrix(basis);
            tf = size(b, 1) == obj.Dimensions && obj.checkColumnGrassmannGram(b, false);
        end

        function tf = isPseudoOrthonormal(obj, basis)
            %ISPSEUDOORTHONORMAL True for n-row matrices with orthogonal columns of norm 1 or 0.
            b = nuga.kernels.Utils.asMatrix(basis);
            tf = size(b, 1) == obj.Dimensions && obj.checkColumnGrassmannGram(b, true);
        end

        function tf = isMetricOrthonormal(obj, basis)
            %ISMETRICORTHONORMAL Alias of isOrthonormal.
            tf = obj.isOrthonormal(basis);
        end

        function tf = isMetricPseudoOrthonormal(obj, basis)
            %ISMETRICPSEUDOORTHONORMAL Alias of isPseudoOrthonormal.
            tf = obj.isPseudoOrthonormal(basis);
        end

        function tf = gramMatchesGrassmann(obj, matrix, sign)
            %GRAMMATCHESGRASSMANN A'*A equals sign*I entrywise within the metric check tolerance.
            a = nuga.kernels.Utils.asMatrix(matrix);
            n = obj.Dimensions;
            norms = nuga.kernels.Utils.columnNorms(a);
            g = a.' * a;
            tol = obj.MetricCheckTolerance;
            expected = sign * eye(n);
            bound = tol * max(abs(expected), norms(:) * norms(:).');
            tf = all(abs(g - expected) <= bound, 'all');
        end

        function tf = isIsometry(obj, matrix)
            %ISISOMETRY True for an orthogonal n x n matrix.
            a = nuga.kernels.Utils.asMatrix(matrix);
            tf = isequal(size(a), [obj.Dimensions, obj.Dimensions]) && obj.gramMatchesGrassmann(a, 1.0);
        end

        function tf = isAntiIsometry(obj, matrix)
            %ISANTIISOMETRY True for an n x n matrix with A'*A = -I (never, for M = I, except numerically).
            a = nuga.kernels.Utils.asMatrix(matrix);
            tf = isequal(size(a), [obj.Dimensions, obj.Dimensions]) && obj.gramMatchesGrassmann(a, -1.0);
        end

        function tf = isMetricIsometry(obj, matrix)
            %ISMETRICISOMETRY Alias of isIsometry.
            tf = obj.isIsometry(matrix);
        end

        function tf = isIsometryMap(obj, matrix)
            %ISISOMETRYMAP Alias of isIsometry.
            tf = obj.isIsometry(matrix);
        end

        function tf = isAntiIsometryMap(obj, matrix)
            %ISANTIISOMETRYMAP Alias of isAntiIsometry.
            tf = obj.isAntiIsometry(matrix);
        end

        function [residual, sigma] = getSimilarityMapRatio(obj, matrix)
            %GETSIMILARITYMAPRATIO [residual, sigma]: the least-squares sigma with A'*A ~ sigma*I.
            n = obj.Dimensions;
            a = nuga.kernels.Utils.asMatrix(matrix);
            if ~isequal(size(a), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the space dimensions.');
            end
            gram = nuga.kernels.Utils.symmetrize(a.' * a);
            numerator = nuga.kernels.Utils.neumaierSum(diag(gram));
            denominator = double(n);
            if ~(denominator > 0.0)
                residual = norm(gram, 'fro');
                sigma = 1.0;
                return;
            end
            sigma = numerator / denominator;
            residual = norm(gram - sigma * eye(n), 'fro');
        end

        function [tf, sigma] = isSimilarity(obj, matrix)
            %ISSIMILARITY [tf, sigma]: A'*A = sigma*I within the metric check tolerance.
            [err, sigma] = obj.getSimilarityMapRatio(matrix);
            a = nuga.kernels.Utils.asMatrix(matrix);
            froSq = sum(a .* a, 'all');
            scale = max(abs(sigma) * sqrt(obj.Dimensions), froSq);
            tf = err <= obj.MetricCheckTolerance * max(scale, 5e-324);
        end

        function [tf, sigma] = isSimilarityMap(obj, matrix)
            %ISSIMILARITYMAP Alias of isSimilarity.
            [tf, sigma] = obj.isSimilarity(matrix);
        end

        function s2 = estimateSimilarityScaleSquared(obj, matrix)
            %ESTIMATESIMILARITYSCALESQUARED Mean squared column norm (s^2 of s*Q).
            n = obj.Dimensions;
            a = nuga.kernels.Utils.asMatrix(matrix);
            if ~isequal(size(a), [n, n])
                error('nuga:ValueError', 'Matrix must be square and match the space dimensions.');
            end
            s2 = nuga.kernels.Utils.neumaierSum(sum(a .* a, 1)) / n;
        end

        function s = estimateSimilarityScale(obj, matrix)
            %ESTIMATESIMILARITYSCALE sqrt of estimateSimilarityScaleSquared (NaN when not positive).
            s2 = obj.estimateSimilarityScaleSquared(matrix);
            if isfinite(s2) && s2 > 0.0
                s = sqrt(s2);
            else
                s = NaN;
            end
        end

        function tf = isBivectorExp(obj, matrix)
            %ISBIVECTOREXP True for a rotation (orthogonal with positive determinant).
            tf = obj.isIsometry(matrix) && obj.isIsometryInExpImage(matrix);
        end

        function tf = isSkewSymmetric(obj, matrix)
            %ISSKEWSYMMETRIC True for an n x n matrix skew-symmetric within Tolerances.Zero (relative).
            a = nuga.kernels.Utils.asMatrix(matrix);
            if ~isequal(size(a), [obj.Dimensions, obj.Dimensions])
                tf = false;
                return;
            end
            tf = nuga.kernels.Utils.isNearSkewSymmetric(a, obj.Tolerances.Zero);
        end

        function tf = isMetricSkewSymmetric(obj, matrix)
            %ISMETRICSKEWSYMMETRIC Alias of isSkewSymmetric.
            tf = obj.isSkewSymmetric(matrix);
        end

        % ------------------------------------------------------------ optimal frames

        function [aligned, S] = alignBases(obj, source, target)
            %ALIGNBASES [S*source, S] with S orthogonal minimising |S*source - target|_F.
            [aligned, S] = nuga.kernels.Linalg.alignOrthonormalFrame(nuga.kernels.Utils.asMatrix(source), ...
                nuga.kernels.Utils.asMatrix(target), obj.Tolerances.Zero);
        end

        function validateFramePair(obj, a, b)
            %VALIDATEFRAMEPAIR Error unless both frames have n rows and the same column count.
            if size(a, 1) ~= obj.Dimensions || size(b, 1) ~= obj.Dimensions
                error('nuga:ValueError', 'Frame row count must match the space dimensions.');
            end
            if size(a, 2) ~= size(b, 2)
                error('nuga:ValueError', 'Frames must have the same column count.');
            end
        end

        function r = getOptimalFrameRotationMatrix(obj, frameA, frameB)
            %GETOPTIMALFRAMEROTATIONMATRIX Rotation R minimising |R*A - B|_F (identity when the frames agree).
            a = nuga.kernels.Utils.asMatrix(frameA);
            b = nuga.kernels.Utils.asMatrix(frameB);
            obj.validateFramePairInternal(a, b);
            if obj.framesAgree(a, b)
                r = eye(obj.Dimensions);
                return;
            end
            r = nuga.kernels.Linalg.optimalEuclideanFrameRotation(a, b);
        end

        function r = getOptimalFrameIsometryMatrix(obj, frameA, frameB)
            %GETOPTIMALFRAMEISOMETRYMATRIX Orthogonal R minimising |R*A - B|_F (identity when the frames agree).
            a = nuga.kernels.Utils.asMatrix(frameA);
            b = nuga.kernels.Utils.asMatrix(frameB);
            obj.validateFramePairInternal(a, b);
            if obj.framesAgree(a, b)
                r = eye(obj.Dimensions);
                return;
            end
            r = nuga.kernels.Linalg.optimalEuclideanFrameIsometry(a, b);
        end

        % -------------------------------------------------------- bivector conversions

        function b = bivectorMatrixFromRotorMatrix(obj, rotor)
            %BIVECTORMATRIXFROMROTORMATRIX Principal logarithm of a rotation matrix.
            b = nuga.kernels.Linalg.logOfOrthogonal(nuga.kernels.Utils.asMatrix(rotor), obj.Tolerances.Zero);
        end

        function b = bivectorFromRotorMatrix(obj, rotor)
            %BIVECTORFROMROTORMATRIX GrassmannBivector of the logarithm of a rotation matrix.
            b = obj.bivector(obj.bivectorMatrixFromRotorMatrix(rotor));
        end

        function b = bivectorFromRotorSimilitude(obj, similitude)
            %BIVECTORFROMROTORSIMILITUDE GrassmannBivector of the logarithm of a proper rotation.
            if ~similitude.IsProperRotation
                error('nuga:ValueError', 'Similitude must be a proper rotation to be mapped to a bivector.');
            end
            b = obj.bivector(similitude.getLogarithmMatrix());
        end

        function b = zeroBivector(obj)
            %ZEROBIVECTOR The zero bivector.
            b = obj.bivector(zeros(obj.Dimensions, obj.Dimensions));
        end

        function c = bivectorFromOuterProduct(obj, a, b)
            %BIVECTORFROMOUTERPRODUCT Bivector a^b (coefficients a*b' - b*a').
            a = nuga.kernels.Utils.asVector(a, obj.Dimensions);
            b = nuga.kernels.Utils.asVector(b, obj.Dimensions);
            c = obj.bivector(a * b.' - b * a.');
        end

        function c = bivectorFromSubspace(obj, subspace)
            %BIVECTORFROMSUBSPACE Bivector of a 2-blade (weight * (u*v' - v*u')).
            if subspace.SubspaceDimensions ~= 2
                error('nuga:ValueError', 'Subspace must be exactly grade 2 (a 2-blade) to be converted to a bivector.');
            end
            u = subspace.BasisMatrix(:, 1);
            v = subspace.BasisMatrix(:, 2);
            c = obj.bivector((u * v.' - v * u.') * subspace.Weight);
        end

        function c = bivectorFromSubspaceSum(obj, blades)
            %BIVECTORFROMSUBSPACESUM Sum of the bivectors of 2-blades (cell array).
            total = zeros(obj.Dimensions, obj.Dimensions);
            if ~iscell(blades)
                blades = num2cell(blades);
            end
            for t = 1:numel(blades)
                total = total + obj.bivectorFromSubspace(blades{t}).CoefficientsMatrix;
            end
            c = obj.bivector(total);
        end

        % ---------------------------------------------------------------- eigenspaces

        function result = getInvariantEigenspaces(obj, linearMap)
            %GETINVARIANTEIGENSPACES Same as getGeneralizedEigenspaces.
            result = obj.getGeneralizedEigenspaces(linearMap);
        end

        % --------------------------------------------------------------------- random

        function m = randomBivectorMatrix(obj, rng, lo, hi)
            %RANDOMBIVECTORMATRIX Random skew matrix with upper entries uniform in [lo, hi] (default [-1, 1]).
            if nargin < 3 || isempty(lo), lo = -1.0; end
            if nargin < 4 || isempty(hi), hi = 1.0; end
            m = nuga.kernels.Linalg.randomSkewMatrix(nuga.GrassmannSpace.resolveRng(rng), obj.Dimensions, lo, hi);
        end

        function m = randomOrthonormalMatrix(obj, rng, lo, hi) %#ok<INUSD>
            %RANDOMORTHONORMALMATRIX Random rotation from the shared metric-orthogonal kernel (identity metric).
            %   lo and hi are accepted for signature compatibility and not used.
            if nargin < 2
                rng = [];
            end
            m = nuga.CanonicalQuadraticSpace.randomMetricOrthogonalMatrix(nuga.GrassmannSpace.resolveRng(rng), ...
                ones(obj.Dimensions, 1), obj.Tolerances.Zero);
        end

        function s = randomSimilitudeWithLog(obj, rng, reflectionCount, scalingFactor)
            %RANDOMSIMILITUDEWITHLOG Random proper rotation (even reflection count) with a positive scale.
            if mod(reflectionCount, 2)
                error('nuga:ValueError', 'Reflection count must be even to guarantee a proper rotation.');
            end
            if scalingFactor <= 0
                error('nuga:ValueError', 'Scaling factor must be strictly positive to ensure a real logarithm.');
            end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            n = obj.Dimensions;
            normals = zeros(n, reflectionCount);
            for j = 1:reflectionCount
                while true
                    v = rand(rng, n, 1) * 2.0 - 1.0;
                    nsq = v.' * v;
                    if nsq > obj.Tolerances.Geometric
                        normals(:, j) = v / sqrt(nsq);
                        break;
                    end
                end
            end
            s = obj.similitude(normals, scalingFactor);
        end

        function s = randomSimilitude(obj, rng, k, scale)
            %RANDOMSIMILITUDE Random similitude with k mutually orthogonal unit normals (1 <= k <= n).
            if nargin < 4 || isempty(scale)
                scale = 1.0;
            end
            n = obj.Dimensions;
            if k < 1 || k > n
                error('nuga:ValueError', 'k must be between 1 and the space dimensions.');
            end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            normals = zeros(n, k);
            for i = 1:k
                accepted = false;
                for draw = 1:nuga.GrassmannSpace.RANDOM_NORMAL_MAX_DRAWS
                    v = rand(rng, n, 1) * 2.0 - 1.0;
                    n0 = nuga.kernels.Utils.safeNorm(v);
                    if ~(n0 > 0.0)
                        continue;
                    end
                    for pass = 1:2
                        for p = 1:i - 1
                            v = v - nuga.kernels.Utils.dot(v, normals(:, p)) * normals(:, p);
                        end
                    end
                    nv = nuga.kernels.Utils.safeNorm(v);
                    if ~(nv > nuga.GrassmannSpace.RANDOM_NORMAL_RETAINED_FRACTION * n0)
                        continue;
                    end
                    normals(:, i) = v / nv;
                    accepted = true;
                    break;
                end
                if ~accepted
                    error('nuga:RuntimeError', 'Failed to generate well-conditioned, mutually orthogonal normals.');
                end
            end
            s = obj.similitude(normals, scale);
        end

        function s = randomScalar(obj, rng, lo, hi)
            %RANDOMSCALAR Scalar blade with a weight uniform in [lo, hi] (default [-1, 1]).
            if nargin < 3 || isempty(lo), lo = -1.0; end
            if nargin < 4 || isempty(hi), hi = 1.0; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            s = obj.scalar(lo + (hi - lo) * rand(rng));
        end

        function s = randomVector(obj, rng, lo, hi)
            %RANDOMVECTOR Random vector blade with a length uniform in [lo, hi] (default [-1, 1]).
            if nargin < 3 || isempty(lo), lo = -1.0; end
            if nargin < 4 || isempty(hi), hi = 1.0; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            w = lo + (hi - lo) * rand(rng);
            s = obj.vector(nuga.kernels.Linalg.randomVector(rng, obj.Dimensions, w));
        end

        function s = randomBivectorSubspace(obj, rng, lo, hi)
            %RANDOMBIVECTORSUBSPACE Random 2-blade with a weight uniform in [lo, hi] (default [-1, 1]).
            if nargin < 3 || isempty(lo), lo = -1.0; end
            if nargin < 4 || isempty(hi), hi = 1.0; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            w = lo + (hi - lo) * rand(rng);
            s = obj.subspace(nuga.kernels.Linalg.randomOrthogonalMatrix(rng, obj.Dimensions, 2), w, true);
        end

        function s = randomHyperplane(obj, rng, lo, hi)
            %RANDOMHYPERPLANE Random hyperplane with a weight uniform in [lo, hi] (default [-1, 1]).
            if nargin < 3 || isempty(lo), lo = -1.0; end
            if nargin < 4 || isempty(hi), hi = 1.0; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            w = lo + (hi - lo) * rand(rng);
            s = obj.hyperplaneFromNormal(nuga.kernels.Linalg.randomVector(rng, obj.Dimensions, 1.0), w);
        end

        function s = randomSubspace(obj, grade, rng, lo, hi)
            %RANDOMSUBSPACE Random blade of a grade with a weight uniform in [lo, hi] (default [-1, 1]).
            if nargin < 3, rng = []; end
            if nargin < 4 || isempty(lo), lo = -1.0; end
            if nargin < 5 || isempty(hi), hi = 1.0; end
            if grade < 0 || grade > obj.Dimensions
                error('nuga:ValueError', 'grade out of range');
            end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            w = lo + (hi - lo) * rand(rng);
            if grade == 0
                s = obj.scalar(w);
                return;
            end
            if grade == 1
                s = obj.vector(nuga.kernels.Linalg.randomVector(rng, obj.Dimensions, w));
                return;
            end
            s = obj.subspace(nuga.kernels.Linalg.randomOrthogonalMatrix(rng, obj.Dimensions, grade), w, true);
        end

        function b = randomBivector(obj, rng, lo, hi)
            %RANDOMBIVECTOR GrassmannBivector of a random skew matrix (upper entries uniform in [lo, hi]).
            if nargin < 3 || isempty(lo), lo = -1.0; end
            if nargin < 4 || isempty(hi), hi = 1.0; end
            b = obj.bivector(nuga.kernels.Linalg.randomSkewMatrix(nuga.GrassmannSpace.resolveRng(rng), obj.Dimensions, lo, hi));
        end

        % ---------------------------------------------------------------- conversions

        function s = toEuclideanSpace(obj)
            %TOEUCLIDEANSPACE EuclideanQuadraticSpace of the same dimension.
            s = nuga.EuclideanQuadraticSpace.euclidean(obj.Dimensions);
        end

        function s = toCanonicalSpace(obj)
            %TOCANONICALSPACE Euclidean CanonicalQuadraticSpace of the same dimension.
            s = nuga.CanonicalQuadraticSpace.euclidean(obj.Dimensions);
        end

        function s = toSylvesterSpace(obj, orthogonalMatrix)
            %TOSYLVESTERSPACE SylvesterQuadraticSpace of the Euclidean canonical space and an orthogonal matrix (default I).
            if nargin < 2 || isempty(orthogonalMatrix)
                q = eye(obj.Dimensions);
            else
                q = nuga.kernels.Utils.asMatrix(orthogonalMatrix);
            end
            s = nuga.SylvesterQuadraticSpace.sylvester(obj.toCanonicalSpace(), q);
        end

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

    % =========================================================== private members
    methods (Hidden)
        function s = createSubspace(obj, basis, weight, assumeOrthonormal)
            %CREATESUBSPACE GrassmannSubspace(space, basis, weight, assumeOrthonormal) (Python _create_subspace).
            s = nuga.GrassmannSubspace(obj, basis, weight, assumeOrthonormal);
        end

        function s = composeAppliedInOrder(obj, factors)
            %COMPOSEAPPLIEDINORDER Similitude applying the factors (cell array) in order.
            %   The first factor's normals end up last.
            scale = 1.0;
            blocks = cell(1, 0);
            for t = 1:numel(factors)
                f = factors{t};
                scale = scale * f.ScalingFactor;
                if size(f.ReflectionVectorsMatrix, 2)
                    blocks{end + 1} = f.ReflectionVectorsMatrix; %#ok<AGROW>
                end
            end
            if isempty(blocks)
                s = obj.similitude(zeros(obj.Dimensions, 0), scale);
                return;
            end
            s = obj.similitude([blocks{end:-1:1}], scale);
        end

        function validateFramePairInternal(obj, a, b)
            %VALIDATEFRAMEPAIRINTERNAL Python _validate_frame_pair (validate_frame_pair is its public alias).
            obj.validateFramePair(a, b);
        end

        function tf = framesAgree(obj, a, b)
            %FRAMESAGREE |B - A|_F <= Geometric * max(1, |A|_F).
            tf = norm(b - a, 'fro') <= obj.Tolerances.Geometric * max(1.0, norm(a, 'fro'));
        end
    end

    % ============================================ module-level helpers (static)
    methods (Static, Hidden)
        function name = subspaceCls()
            %SUBSPACECLS Name of the subspace class of this space (Python returns the class itself).
            name = 'nuga.GrassmannSubspace';
        end

        function basis = generalizedEigenspaceBasis(a, re, im, multiplicity)
            %GENERALIZEDEIGENSPACEBASIS Orthonormal basis of the real generalized eigenspace of a for re + i*im.
            n = size(a, 1);
            if multiplicity >= n
                basis = eye(n);
                return;
            end
            shifted = a - re * eye(n);
            if im == 0.0
                p = shifted;
                maxPower = multiplicity;
            else
                p = shifted * shifted + (im * im) * eye(n);
                maxPower = max(1, floor(multiplicity / 2));
            end
            power = p;
            exponent = 1;
            while true
                [~, S, V] = svd(power);
                s = diag(S);
                largest = max(s(1), 5e-324);
                converged = s(n - multiplicity + 1) <= 1e-8 * largest;
                if converged || exponent >= maxPower
                    basis = V(:, n - multiplicity + 1:end);
                    return;
                end
                power = power * p;
                nrm = max(sum(abs(power), 2));
                if nrm > 0.0 && isfinite(nrm)
                    power = power / nrm;
                end
                exponent = exponent + 1;
            end
        end

        function r = invarianceResidual(a, basis)
            %INVARIANCERESIDUAL |A*Q - Q*(Q'*A*Q)|_F / max(1, |A|_F).
            ab = a * basis;
            coords = basis.' * ab;
            r = norm(ab - basis * coords, 'fro') / max(1.0, norm(a, 'fro'));
        end

        function basis = smallNullSpaceBasis(p, threshold)
            %SMALLNULLSPACEBASIS Right singular vectors of p whose singular values are <= threshold.
            m = size(p, 2);
            [~, S, V] = svd(p);
            k = min(size(S));
            s = diag(S(1:k, 1:k));
            % singular values are descending, so the count above the threshold is the leading run
            rank = 0;
            while rank < numel(s) && s(rank + 1) > threshold
                rank = rank + 1;
            end
            basis = V(:, rank + 1:m);
        end

        function normals = factorizeIsometryIntoReflections(a, metricDiagonal)
            %FACTORIZEISOMETRYINTOREFLECTIONS Factor an isometry into reflections A = H(n1)*H(n2)*...
            %   Returns the unit normals as the columns of an n x k matrix (n x 0 for the
            %   identity). metricDiagonal is the diagonal eta of a canonical metric ([] or
            %   omitted for the identity). k is the smallest possible number (see nuga.kernels.Reflections).
            a = double(a);
            dim = size(a, 1);
            if nargin < 2 || isempty(metricDiagonal)
                eta = ones(dim, 1);
            else
                eta = double(metricDiagonal(:));
            end
            normals = nuga.kernels.Reflections.factorizeIsometryIntoReflections(a, eta, dim);
        end

        function g = projectGenerator(values)
            %PROJECTGENERATOR Skew part of a generator (diagonal zeroed, pairs replaced by their skew part).
            g = nuga.kernels.Linalg.enforceSkewSymmetry(values);
        end

        function r = expOfProjectedGenerator(projected, tolerance)
            %EXPOFPROJECTEDGENERATOR Exponential of the skew part of a generator.
            r = nuga.kernels.Linalg.expOfSkewSymmetric(nuga.kernels.Linalg.enforceSkewSymmetry(projected), tolerance);
        end

        function normals = factorizeIsometryToNormals(isometry, metricDiagonal)
            %FACTORIZEISOMETRYTONORMALS Normals as columns (A = H(col 1)*H(col 2)*...), or [] for the identity.
            if nargin < 2
                metricDiagonal = [];
            end
            normals = nuga.GrassmannSpace.factorizeIsometryIntoReflections(isometry, metricDiagonal);
            if size(normals, 2) == 0
                normals = [];
            end
        end

        function spec = analyzeSpectrum(linearMap, tolerances)
            %ANALYZESPECTRUM Real Schur form, eigenvalue entries and their clusters (SpectralAnalysis struct).
            a = double(linearMap);
            n = size(a, 1);
            aNorm = norm(a, 'fro');
            if ~isfinite(aNorm)
                error('nuga:ValueError', 'Matrix contains NaN or infinity.');
            end
            noEntries = struct('Start', {}, 'Size', {}, 'Re', {}, 'Im', {}, 'BlockIndex', {});
            if aNorm == 0.0
                spec = nuga.GrassmannSpace.spectralAnalysis(a, 0.0, a, eye(n), 0.0, noEntries, zeros(1, 0), 0, true, 0.0);
                return;
            end
            [t, q] = nuga.kernels.Linalg.realSchur(a);
            tScale = max(abs(t(:)));
            sizes = nuga.kernels.Linalg.elementaryBlockSizes(t);
            starts = cumsum([1, sizes(1:end - 1)]);
            nb = numel(sizes);
            rowCoupling = zeros(1, nb);
            colCoupling = zeros(1, nb);
            offBlockSq = 0.0;
            for b = 1:nb
                s0 = starts(b);
                last = s0 + sizes(b) - 1;
                rowSq = sum(t(s0:last, last + 1:end).^2, 'all');
                colSq = sum(t(1:s0 - 1, s0:last).^2, 'all');
                rowCoupling(b) = sqrt(rowSq);
                colCoupling(b) = sqrt(colSq);
                offBlockSq = offBlockSq + rowSq;
            end

            epsilon = nuga.kernels.Utils.MACHINE_EPSILON;
            entries = noEntries;
            requiresGeneral = false;
            withinNonnormalSq = 0.0;
            for b = 1:nb
                k = starts(b);
                if sizes(b) == 1
                    entries(end + 1) = nuga.GrassmannSpace.spectralEntry(k, 1, t(k, k), 0.0, b); %#ok<AGROW>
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
                    skewDep = tb + tc;
                    withinNonnormalSq = withinNonnormalSq + (skewDep * skewDep + (ta - td) * (ta - td));
                    im = sqrt(-disc);
                    coupling = abs(tb) + abs(tc);
                    defect = 4.0 * nthroot(epsilon * aNorm * coupling * coupling, 3);
                    if 2.0 * im <= defect
                        im = 0.0;
                    end
                    entries(end + 1) = nuga.GrassmannSpace.spectralEntry(k, 2, mid, im, b); %#ok<AGROW>
                else
                    root = sqrt(disc);
                    entries(end + 1) = nuga.GrassmannSpace.spectralEntry(0, 1, mid + root, 0.0, b); %#ok<AGROW>
                    entries(end + 1) = nuga.GrassmannSpace.spectralEntry(0, 1, mid - root, 0.0, b); %#ok<AGROW>
                    requiresGeneral = true;
                end
            end

            rho = 0.0;
            for e = 1:numel(entries)
                rho = max(rho, hypot(entries(e).Re, entries(e).Im));
            end
            baseTol = tolerances.Equivalence * max(1.0, rho);

            m = numel(entries);
            cluster = zeros(1, m);    % 0 = not yet assigned (Python -1); labels are 1-based
            count = 0;
            for s = 1:m
                if cluster(s) > 0
                    continue;
                end
                count = count + 1;
                cluster(s) = count;
                stack = s;
                while ~isempty(stack)
                    cur = stack(end);
                    stack(end) = [];
                    for c = 1:m
                        if cluster(c) > 0 || ~linked(entries(cur), entries(c))
                            continue;
                        end
                        cluster(c) = count;
                        stack(end + 1) = c; %#ok<AGROW>
                    end
                end
            end

            isBlockDiag = false;
            if ~requiresGeneral
                normalTol = max(1e3 * epsilon * n, tolerances.Equivalence) * max(aNorm, 1.0);
                isBlockDiag = sqrt(offBlockSq + withinNonnormalSq) <= normalTol;
            end
            spec = nuga.GrassmannSpace.spectralAnalysis(a, aNorm, t, q, tScale, entries, cluster, count, isBlockDiag, baseTol);

            function tf = linked(e1, e2)
                %LINKED True when two eigenvalues are too close to be told apart, and so share a cluster.
                distance = max(abs(e1.Re - e2.Re), abs(e1.Im - e2.Im));
                if distance <= baseTol
                    tf = true;
                    return;
                end
                if e1.BlockIndex == e2.BlockIndex
                    kk = starts(e1.BlockIndex);
                    cpl = abs(t(kk, kk + 1)) + abs(t(kk + 1, kk));
                else
                    first = min(e1.BlockIndex, e2.BlockIndex);
                    second = max(e1.BlockIndex, e2.BlockIndex);
                    cpl = max(rowCoupling(first), colCoupling(second));
                end
                tf = distance <= 4.0 * nthroot(epsilon * aNorm * cpl * cpl, 3);
            end
        end

        function spread = clusterSpread(spectrum, cluster)
            %CLUSTERSPREAD Largest distance (max-norm of re, im) of a cluster member from the cluster value.
            spread = 0.0;
            for s = cluster.Entries
                e = spectrum.Entries(s);
                spread = max([spread, abs(e.Re - cluster.Re), abs(e.Im - cluster.Im)]);
            end
        end

        function cluster = summarizeCluster(spectrum, index)
            %SUMMARIZECLUSTER SpectralCluster struct of the cluster with a 1-based label.
            members = zeros(1, 0);
            mult = 0;
            wRe = 0.0;
            wIm = 0.0;
            complexDim = 0;
            hasReal = false;
            reorderable = true;
            for s = 1:numel(spectrum.Entries)
                if spectrum.Cluster(s) ~= index
                    continue;
                end
                e = spectrum.Entries(s);
                members(end + 1) = s; %#ok<AGROW>
                mult = mult + e.Size;
                wRe = wRe + e.Re * e.Size;
                if e.Im == 0.0
                    hasReal = true;
                else
                    wIm = wIm + e.Im * e.Size;
                    complexDim = complexDim + e.Size;
                end
                if e.Start < 1
                    reorderable = false;
                end
            end
            re = wRe / mult;
            if hasReal || complexDim == 0
                im = 0.0;
            else
                im = wIm / complexDim;
            end
            if im <= spectrum.BaseTolerance
                im = 0.0;
            end
            cluster = struct('Multiplicity', mult, 'Re', re, 'Im', im, 'Reorderable', reorderable, 'Entries', members);
        end

        function cols = schurColumns(spectrum, cluster)
            %SCHURCOLUMNS Schur vectors (columns of Q) of the blocks of a cluster.
            idx = zeros(1, 0);
            for s = cluster.Entries
                e = spectrum.Entries(s);
                idx = [idx, e.Start:e.Start + e.Size - 1]; %#ok<AGROW>
            end
            cols = spectrum.Q(:, idx);
        end

        function [basis, t11] = tryLeadingInvariantSubspace(spectrum, cluster)
            %TRYLEADINGINVARIANTSUBSPACE Reorder the Schur form so the cluster leads: [Q(:, 1:m), T(1:m, 1:m)].
            %   Returns [] and [] (Python None) when the reordering is rejected.
            n = size(spectrum.T, 1);
            m = cluster.Multiplicity;
            select = false(n, 1);
            for s = cluster.Entries
                select(spectrum.Entries(s).Start) = true;
            end
            try
                [qs, ts] = nuga.kernels.Linalg.orderRealSchur(spectrum.T, spectrum.Q, select);
            catch ME
                if strcmp(ME.identifier, 'nuga:RuntimeError')
                    basis = [];
                    t11 = [];
                    return;
                end
                rethrow(ME);
            end
            basis = qs(:, 1:m);
            t11 = ts(1:m, 1:m);
        end

        % --------------------------------------------- struct constructors / helpers

        function e = spectralEntry(start, blockSize, re, im, blockIndex)
            %SPECTRALENTRY SpectralEntry struct (Start 0 = no Schur position).
            e = struct('Start', start, 'Size', blockSize, 'Re', re, 'Im', im, 'BlockIndex', blockIndex);
        end

        function spec = spectralAnalysis(a, aNorm, t, q, tScale, entries, cluster, clusterCount, isBlockDiagonal, baseTolerance)
            %SPECTRALANALYSIS SpectralAnalysis struct.
            spec = struct('A', a, 'ANorm', aNorm, 'T', t, 'Q', q, 'TScale', tScale, ...
                'Entries', entries, 'Cluster', cluster, 'ClusterCount', clusterCount, ...
                'IsBlockDiagonal', isBlockDiagonal, 'BaseTolerance', baseTolerance);
        end

        function pts = pointColumns(points)
            %POINTCOLUMNS Points as the columns of a matrix (from a matrix or a cell array of vectors).
            if iscell(points)
                cols = cell(1, numel(points));
                for t = 1:numel(points)
                    cols{t} = nuga.kernels.Utils.asVector(points{t});
                end
                if isempty(cols)
                    pts = zeros(0, 0);
                else
                    pts = [cols{:}];
                end
            else
                pts = nuga.kernels.Utils.asMatrix(points);
            end
        end

        function pairs = planeAnglePairs(args)
            %PLANEANGLEPAIRS (plane, angle) pairs as a struct array with fields Plane and Angle.
            %   Accepts struct arrays with fields Plane and Angle, {plane, angle} cells (as
            %   arguments or in one cell array) or alternating plane, angle arguments.
            pairs = struct('Plane', {}, 'Angle', {});
            if isempty(args)
                return;
            end
            if numel(args) == 1 && iscell(args{1})
                args = args{1};   % one list of pairs
            end
            if all(cellfun(@iscell, args))
                for t = 1:numel(args)
                    pairs(end + 1) = struct('Plane', args{t}{1}, 'Angle', double(args{t}{2})); %#ok<AGROW>
                end
                return;
            end
            if all(cellfun(@isstruct, args))
                for t = 1:numel(args)
                    for u = 1:numel(args{t})
                        pairs(end + 1) = struct('Plane', args{t}(u).Plane, 'Angle', args{t}(u).Angle); %#ok<AGROW>
                    end
                end
                return;
            end
            if mod(numel(args), 2) ~= 0
                error('nuga:ValueError', 'Expected (plane, angle) pairs.');
            end
            for t = 1:2:numel(args)
                pairs(end + 1) = struct('Plane', args{t}, 'Angle', double(args{t + 1})); %#ok<AGROW>
            end
        end

        function rs = resolveRng(rng)
            %RESOLVERNG The given RandStream, or the global stream when empty.
            if isempty(rng)
                rs = RandStream.getGlobalStream();
            else
                rs = rng;
            end
        end
    end
end
