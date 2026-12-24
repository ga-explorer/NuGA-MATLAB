classdef QuadraticSimilitude < nuga.GrassmannSimilitude
    %QUADRATICSIMILITUDE A similitude (scaled product of metric reflections) of a quadratic space.
    %   Port of nuga.similitudes.quadratic.QuadraticSimilitude: the scaled versor
    %   s * H(n_1) H(n_2) ... H(n_k) with the metric reflections
    %   H(n) x = x - 2 <x, n>_M / <n, n>_M * n (the last normal acts first). The normals are
    %   rescaled by powers of two (Unit), their co-normals M*n (Conormals) and compensated
    %   squared norms (NormsSq) are cached, and every application uses the compensated
    %   kernels of nuga.kernels.Accuracy.
    %
    %   g = nuga.QuadraticSimilitude(space, normalVectors, scalingFactor)   (usually space.similitude(N, s))
    %
    %   normalVectors is n x k (one normal per column); [] means no reflections. Normals that
    %   are zero, non-finite or null (light-like) raise nuga:RuntimeError.
    %
    %   Example
    %     s = nuga.CanonicalQuadraticSpace.euclidean(2);
    %     g = s.similitude([1 1; 0 1], 2.0);                 % reflect along (1,1), then along e1, scale by 2
    %     g.mapVector([1; 0])                                % [0; -2]
    %     g.getInverse().mapVector([0; -2])                     % [1; 0]
    %
    %   See also nuga.QuadraticSpace, nuga.QuadraticBivector.

    methods
        function obj = QuadraticSimilitude(space, normalVectors, scalingFactor)
            %QUADRATICSIMILITUDE Similitude of space from reflection normals (columns) and a scaling factor.
            obj@nuga.GrassmannSimilitude();
            if nargin == 0
                return;
            end
            if isempty(space)
                error('nuga:ValueError', 'space');
            end
            if nargin < 3 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            if ~isfinite(scalingFactor)
                error('nuga:ValueError', 'Scaling factor must be finite.');
            end
            n = space.Dimensions;
            m = double(normalVectors);
            % only a shapeless empty input ([] = 0 x 0) means "no reflections"; an empty matrix
            % with rows keeps its row count, so an (n+1) x 0 matrix is rejected by the row check
            if isequal(size(m), [0 0])
                m = zeros(n, 0);
            end
            if isrow(m) && n ~= 1
                m = m(:);   % a single normal given as a vector
            end
            [unit, co, normsSq] = nuga.QuadraticSimilitude.validateAndWeightNormals(space, m);
            obj.BaseSpace = space;
            obj.ReflectionVectorsMatrix = m;
            obj.ScalingFactor = double(scalingFactor);
            obj.Unit = unit;
            obj.Conormals = co;
            obj.NormsSq = normsSq;
        end

        % --------------------------------------------------------- predicates

        function k = countNegativeNormReflections(obj)
            %COUNTNEGATIVENORMREFLECTIONS Number of normals with <n, n>_M < 0.
            k = sum(obj.NormsSq < 0.0);
        end

        function tf = isInIdentityComponent(obj)
            %ISINIDENTITYCOMPONENT Even number of reflections and of negative-norm reflections.
            tf = mod(obj.Count, 2) == 0 && mod(obj.countNegativeNormReflections(), 2) == 0;
        end

        function tf = isRotation(obj)
            %ISROTATION Scale 1 (within Zero) and in the identity component.
            tf = abs(obj.ScalingFactor - 1.0) <= obj.Tolerances.Zero && obj.isScaledRotation();
        end

        function tf = hasBivectorLogarithm(obj)
            %HASBIVECTORLOGARITHM True when a real bivector logarithm exists (checked by exp(log) for indefinite metrics).
            if ~obj.isScaledRotation()
                tf = false;
                return;
            end
            if obj.BaseSpace.IsPositiveDefinite || obj.BaseSpace.IsNegativeDefinite
                tf = obj.isInIdentityComponent() && det(obj.getIsometryMatrix()) > 0.0;
                return;
            end
            rotor = obj.getIsometryMatrix();
            try
                logm_ = obj.getLogarithmMatrix();
                back = obj.BaseSpace.expOfIsometryGeneratorCore(logm_);
                scale = max(1.0, norm(rotor, 'fro'));
                tf = norm(back - rotor, 'fro') <= obj.Tolerances.Geometric * scale;
            catch ME
                if ~any(strcmp(ME.identifier, {'nuga:RuntimeError', 'nuga:ValueError', 'nuga:LinAlgError'}))
                    rethrow(ME);
                end
                tf = false;
            end
        end

        % ---------------------------------------------------------- logarithm

        function b = getLogarithmMatrix(obj)
            %GETLOGARITHMMATRIX Isometry generator L with exp(L) = the isometry (nuga:RuntimeError if there is none).
            if ~obj.isScaledRotation()
                error('nuga:RuntimeError', ...
                    'A real bivector logarithm needs a positive scaling factor and a transformation in the identity component.');
            end
            b = obj.BaseSpace.bivectorIsometryGeneratorMatrixFromRotorMatrix(obj.getIsometryMatrix());
        end

        function b = getLogarithmBivector(obj)
            %GETLOGARITHMBIVECTOR The logarithm as a bivector of the space.
            b = obj.BaseSpace.bivectorFromIsometryGeneratorMatrix(obj.getLogarithmMatrix());
        end

        % -------------------------------------------------------- hyperplanes

        function r = normalizeReflections(obj)
            %NORMALIZEREFLECTIONS Same similitude with normals of unit metric norm |<n, n>_M| = 1.
            r = obj.BaseSpace.similitude(obj.Unit ./ sqrt(abs(obj.NormsSq(:))).', obj.ScalingFactor);
        end

        function r = reflectInHyperplane(obj, normal)
            %REFLECTINHYPERPLANE Conjugate by the metric reflection along normal (normals reflected).
            nv = nuga.QuadraticBivector.toFloatVector(normal);
            if numel(nv) ~= obj.SpaceDimensions
                error('nuga:ValueError', 'Normal vector dimension must match the space dimension.');
            end
            refl = obj.BaseSpace.similitude(nv, 1.0);
            r = obj.BaseSpace.similitude(refl.mapColumns(obj.ReflectionVectorsMatrix, 1.0), obj.ScalingFactor);
        end

        function r = reflectInSubspace(obj, subspace)
            %REFLECTINSUBSPACE Normals reflected in a (non-null) subspace.
            obj.checkSame(subspace, 'Subspace must belong to the same metric space.');
            k = subspace.SubspaceDimensions;
            if k == 0 || k == obj.SpaceDimensions
                r = obj.BaseSpace.similitude(obj.ReflectionVectorsMatrix, obj.ScalingFactor);
                return;
            end
            if subspace.isNull()
                error('nuga:RuntimeError', 'Reflection in a null (degenerate) subspace is not an isometry.');
            end
            r = obj.BaseSpace.similitude(subspace.reflectColumnVectors(obj.ReflectionVectorsMatrix), obj.ScalingFactor);
        end

        % -------------------------------------------------------- object maps

        function r = mapSubspace(obj, subspace)
            %MAPSUBSPACE Image of a subspace (scalar zero if the image loses dimension).
            obj.checkSame(subspace, 'Subspace must belong to the same metric space.');
            r = mapSubspace@nuga.GrassmannSimilitude(obj, subspace);
        end

        function r = mapBivector(obj, bivector)
            %MAPBIVECTOR s^2 * V*C*V' for the versor V (compensated rank-2 updates).
            obj.checkSame(bivector, 'Bivector must belong to the same metric space.');
            c = nuga.kernels.Accuracy.mapBivector(bivector.CoefficientsMatrix, obj.Unit, obj.Conormals, ...
                obj.NormsSq, obj.ScalingFactor);
            r = obj.BaseSpace.bivectorFromCoefficientsMatrix(c);
        end

        function tf = isInvariantSubspace(obj, subspace)
            %ISINVARIANTSUBSPACE True when the isometry maps the subspace into itself.
            obj.checkSame(subspace, 'Subspace must belong to the same metric space.');
            tf = isInvariantSubspace@nuga.GrassmannSimilitude(obj, subspace);
        end

        % --------------------------------------------------------------- text

        function s = toString(obj)
            %TOSTRING Text form (Python repr), e.g. 'EuclideanSimilitude(n=3, reflections=2, scale=1)'.
            s = sprintf('%s(n=%d, reflections=%d, scale=%s)', nuga.QuadraticBivector.shortName(obj), ...
                obj.SpaceDimensions, obj.Count, nuga.QuadraticBivector.formatG(obj.ScalingFactor));
        end
    end

    methods (Hidden)
        function checkSame(obj, x, message)
            %CHECKSAME Raise nuga:ValueError(message) unless x.BaseSpace has the same metric.
            if ~obj.BaseSpace.isSameMetric(x.BaseSpace)
                error('nuga:ValueError', '%s', message);
            end
        end
    end

    methods (Static, Hidden)
        function [unit, co, normsSq] = validateAndWeightNormals(space, normals)
            %VALIDATEANDWEIGHTNORMALS [unit normals, co-normals M*unit, compensated norms^2 (k x 1)].
            %   Raises nuga:ValueError for a row-count mismatch and nuga:RuntimeError for
            %   non-finite, zero or null (light-like) normals (1-based indices in the messages).
            dim = space.Dimensions;
            if size(normals, 1) ~= dim
                error('nuga:ValueError', 'Normal vectors matrix has %d rows but the space has %d dimensions.', ...
                    size(normals, 1), dim);
            end
            k = size(normals, 2);
            if ~all(isfinite(normals), 'all')
                bad = find(~all(isfinite(normals), 1), 1);
                error('nuga:RuntimeError', 'Normal vector at index %d contains NaN/Infinity.', bad);
            end
            unit = zeros(size(normals));
            for r = 1:k
                col = normals(:, r);
                if dim
                    m = max(abs(col));
                else
                    m = 0.0;
                end
                if ~(m > 0.0)
                    error('nuga:RuntimeError', 'Normal vector at index %d is zero. Reflections along zero vectors are undefined.', r);
                end
                [~, e] = log2(m);   % frexp
                e = e - 1;
                unit(:, r) = pow2(col, -e);
            end
            if k == 0 || space.IsEuclidean
                co = unit;
            else
                co = double(space.getMetricWeightedColumnVectors(unit));
            end
            normsSq = zeros(k, 1);
            mu = space.MetricEntryScale;
            zero = space.Tolerances.Zero;
            for r = 1:k
                u = unit(:, r);
                ns = nuga.kernels.Accuracy.compensatedDot(u, co(:, r));
                en = nuga.kernels.Utils.safeNorm(u);
                if ~isfinite(ns) || ~(abs(ns) / en / en > zero * mu)
                    error('nuga:RuntimeError', ['Normal vector at index %d is null/light-like or zero. ' ...
                        'Reflections along null vectors are undefined.'], r);
                end
                normsSq(r) = ns;
            end
        end
    end
end
