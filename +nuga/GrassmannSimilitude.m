classdef GrassmannSimilitude < handle
    %GRASSMANNSIMILITUDE A similitude of a Grassmann space: reflection normals plus a scaling factor.
    %   Port of nuga.similitudes.grassmann.GrassmannSimilitude: the scaled versor
    %   s * H(n_1) H(n_2) ... H(n_k) of a Grassmann space (M = I), with
    %   H(n) = I - 2 n n' / (n' n). The last normal acts first.
    %
    %   g = nuga.GrassmannSimilitude(space, normalVectors, scalingFactor)   (usually space.similitude(N, s))
    %
    %   normalVectors is n x k (one normal per column); [] means no reflections. The
    %   normals are rescaled by powers of two (Unit), their compensated squared norms
    %   (NormsSq) and co-normals (Conormals, = Unit here) are cached. Subclasses
    %   (nuga.QuadraticSimilitude) call the constructor without arguments and set
    %   BaseSpace, ReflectionVectorsMatrix, ScalingFactor, Unit, Conormals and NormsSq.

    properties (SetAccess = protected)
        BaseSpace                  % the nuga.GrassmannSpace
        ReflectionVectorsMatrix    % n x k reflection normals (as given)
        ScalingFactor = 1.0
    end

    properties (Hidden, SetAccess = protected)
        Unit        % normals scaled by powers of two (largest entry in [1, 2))
        NormsSq     % compensated squared norms of Unit (k x 1)
        Conormals   % metric-weighted Unit (= Unit for M = I)
    end

    properties (Dependent)
        Tolerances
        SpaceDimensions
        Count
        IsProperRotation
    end

    methods
        function obj = GrassmannSimilitude(space, normalVectors, scalingFactor)
            %GRASSMANNSIMILITUDE Similitude of space from reflection normals (columns) and a scaling factor.
            if nargin == 0
                return;
            end
            if nargin < 3 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            if ~isfinite(scalingFactor)
                error('nuga:ValueError', 'Scaling factor must be finite.');
            end
            n = space.Dimensions;
            m = double(normalVectors);
            % only a shapeless empty input ([] = 0 x 0) means "no reflections"; an empty
            % matrix with rows keeps its row count, so the row check below applies
            if isequal(size(m), [0 0])
                m = zeros(n, 0);
            end
            if isrow(m) && n ~= 1
                m = m(:);   % a single normal given as a vector
            end
            if size(m, 1) ~= n
                error('nuga:ValueError', 'Normal vectors matrix has %d rows but the space has %d dimensions.', size(m, 1), n);
            end
            if ~all(isfinite(m), 'all')
                error('nuga:RuntimeError', 'Normal vector contains NaN/Infinity.');
            end
            obj.BaseSpace = space;
            obj.ReflectionVectorsMatrix = m;
            obj.ScalingFactor = double(scalingFactor);
            [obj.Unit, obj.NormsSq] = nuga.GrassmannSimilitude.scaleNormals(m);
            obj.Conormals = obj.Unit;
        end

        % --------------------------------------------------------- properties

        function t = get.Tolerances(obj)
            t = obj.BaseSpace.Tolerances;
        end

        function n = get.SpaceDimensions(obj)
            n = size(obj.ReflectionVectorsMatrix, 1);
        end

        function k = get.Count(obj)
            k = size(obj.ReflectionVectorsMatrix, 2);
        end

        function tf = get.IsProperRotation(obj)
            tf = mod(obj.Count, 2) == 0;
        end

        % ---------------------------------------------------------- operators

        function r = mtimes(a, b)
            %MTIMES Composition a*b (b acts first).
            r = a.compose(b);
        end

        function r = mrdivide(a, b)
            %MRDIVIDE a * inverse(b).
            r = a.compose(b.getInverse());
        end

        % --------------------------------------------------------------- maps

        function m = getReflectionVectorsMatrix(obj)
            %GETREFLECTIONVECTORSMATRIX Copy of the n x k normals.
            m = obj.ReflectionVectorsMatrix;
        end

        function v = getReflectionVector(obj, i)
            %GETREFLECTIONVECTOR Normal number i (1-based).
            v = obj.ReflectionVectorsMatrix(:, i);
        end

        function y = mapVector(obj, vector)
            %MAPVECTOR s * H(n_1)...H(n_k) v (compensated).
            v = nuga.kernels.Utils.asVector(vector, obj.SpaceDimensions);
            y = nuga.kernels.Accuracy.applyVersorInPlace(v, obj.Unit, obj.Conormals, obj.NormsSq, obj.ScalingFactor);
        end

        function y = mapColumnVectors(obj, m)
            %MAPCOLUMNVECTORS The similitude applied to every column of m.
            x = nuga.kernels.Utils.asMatrix(m, obj.SpaceDimensions);
            y = obj.mapColumns(x, obj.ScalingFactor);
        end

        function r = getIsometryMatrix(obj)
            %GETISOMETRYMATRIX H(n_1)...H(n_k) as a matrix (scale ignored).
            r = obj.mapColumns(eye(obj.SpaceDimensions), 1.0);
        end

        function r = getSimilarityMatrix(obj)
            %GETSIMILARITYMATRIX s * H(n_1)...H(n_k) as a matrix.
            r = obj.getIsometryMatrix();
            if obj.ScalingFactor ~= 1.0
                r = r * obj.ScalingFactor;
            end
        end

        % --------------------------------------------------------- predicates

        function tf = isRotation(obj)
            %ISROTATION Scale 1 (within Zero) and in the identity component.
            tf = abs(obj.ScalingFactor - 1.0) <= obj.Tolerances.Zero && obj.isScaledRotation();
        end

        function tf = isScaledRotation(obj)
            %ISSCALEDROTATION Positive finite scale and in the identity component.
            tf = obj.ScalingFactor > 0.0 && isfinite(obj.ScalingFactor) && obj.isInIdentityComponent();
        end

        function tf = isInIdentityComponent(obj)
            %ISINIDENTITYCOMPONENT Even number of reflections.
            tf = mod(obj.Count, 2) == 0;
        end

        function tf = hasBivectorLogarithm(obj)
            %HASBIVECTORLOGARITHM True when a real bivector logarithm exists.
            tf = obj.isScaledRotation();
        end

        function a = getPrimaryRotationAngle(obj)
            %GETPRIMARYROTATIONANGLE Largest rotation angle (NaN for an odd number of reflections).
            if mod(obj.Count, 2)
                a = NaN;
                return;
            end
            n = obj.SpaceDimensions;
            if n <= 1
                a = 0.0;
                return;
            end
            if n <= 3
                r = obj.getIsometryMatrix();
                if n == 2
                    a = abs(atan2(0.5 * (r(2, 1) - r(1, 2)), 0.5 * (r(1, 1) + r(2, 2))));
                    return;
                end
                sx = r(3, 2) - r(2, 3);
                sy = r(1, 3) - r(3, 1);
                sz = r(2, 1) - r(1, 2);
                s = 0.5 * sqrt(sx * sx + sy * sy + sz * sz);
                c = 0.5 * (r(1, 1) + r(2, 2) + r(3, 3) - 1.0);
                a = atan2(s, c);
                return;
            end
            try
                b = obj.getLogarithmMatrix();
                s = svd(b);
                a = s(1);
            catch ME
                if ~any(strcmp(ME.identifier, {'nuga:RuntimeError', 'nuga:NotImplementedError', ...
                        'nuga:ValueError', 'nuga:LinAlgError'}))   % Python (RuntimeError, ValueError) + subclasses
                    rethrow(ME);
                end
                a = pi;
            end
        end

        % ---------------------------------------------------------- logarithm

        function b = getLogarithmMatrix(obj)
            %GETLOGARITHMMATRIX Skew logarithm of the isometry (nuga:RuntimeError if there is none).
            if ~obj.isScaledRotation()
                error('nuga:RuntimeError', ...
                    'A real bivector logarithm needs a positive scaling factor and a transformation in the identity component.');
            end
            b = obj.BaseSpace.bivectorMatrixFromRotorMatrix(obj.getIsometryMatrix());
        end

        function b = getLogarithmBivector(obj)
            %GETLOGARITHMBIVECTOR The logarithm as a bivector of the space.
            b = obj.BaseSpace.bivector(obj.getLogarithmMatrix());
        end

        % -------------------------------------------------------- hyperplanes

        function h = getReflectionHyperplane(obj, index)
            %GETREFLECTIONHYPERPLANE Mirror hyperplane of reflection number index (1-based).
            h = obj.BaseSpace.subspace(obj.ReflectionVectorsMatrix(:, index)).gaUndual();
        end

        function hs = getReflectionHyperplanes(obj)
            %GETREFLECTIONHYPERPLANES All mirror hyperplanes (cell array).
            hs = cell(1, obj.Count);
            for i = 1:obj.Count
                hs{i} = obj.getReflectionHyperplane(i);
            end
        end

        function r = normalizeReflections(obj)
            %NORMALIZEREFLECTIONS Same similitude with unit normals.
            r = obj.BaseSpace.similitude(obj.Unit ./ sqrt(obj.NormsSq(:)).', obj.ScalingFactor);
        end

        function r = reflectInHyperplane(obj, normal)
            %REFLECTINHYPERPLANE Conjugate by the reflection along normal (normals reflected).
            nv = nuga.kernels.Utils.asVector(normal, obj.SpaceDimensions);
            refl = obj.BaseSpace.similitude(nv, 1.0);
            r = obj.BaseSpace.similitude(refl.mapColumns(obj.ReflectionVectorsMatrix, 1.0), obj.ScalingFactor);
        end

        function r = reflectInSubspace(obj, subspace)
            %REFLECTINSUBSPACE Normals reflected in a subspace.
            if ~obj.BaseSpace.isSameMetric(subspace.BaseSpace)
                error('nuga:ValueError', 'Subspace must belong to the same metric space.');
            end
            k = subspace.SubspaceDimensions;
            if k == 0 || k == obj.SpaceDimensions
                r = obj.BaseSpace.similitude(obj.ReflectionVectorsMatrix, obj.ScalingFactor);
                return;
            end
            r = obj.BaseSpace.similitude(subspace.reflectColumnVectors(obj.ReflectionVectorsMatrix), obj.ScalingFactor);
        end

        function r = withScalingFactor(obj, s)
            %WITHSCALINGFACTOR Same normals, another scaling factor.
            r = obj.BaseSpace.similitude(obj.ReflectionVectorsMatrix, s);
        end

        % -------------------------------------------------------- object maps

        function r = mapSubspace(obj, subspace)
            %MAPSUBSPACE Image of a subspace (scalar zero if the image loses dimension).
            if ~obj.BaseSpace.isSameMetric(subspace.BaseSpace)
                error('nuga:ValueError', 'Subspace must belong to the same metric space.');
            end
            b = subspace.BasisMatrix;
            k = size(b, 2);
            if k > 0 && obj.ScalingFactor == 0.0
                r = obj.BaseSpace.scalarZero();
                return;
            end
            mapped = obj.mapColumnVectors(b);
            % The map is invertible, so no column length may count as zero.
            r = subspace.fromLinearImage(mapped, subspace.Weight, 0.0);
        end

        function r = mapBivector(obj, bivector)
            %MAPBIVECTOR s^2 * V*C*V' for the versor V (compensated rank-2 updates).
            if ~obj.BaseSpace.isSameMetric(bivector.BaseSpace)
                error('nuga:ValueError', 'Bivector must belong to the same metric space.');
            end
            c = nuga.kernels.Accuracy.mapBivector(bivector.CoefficientsMatrix, obj.Unit, obj.Conormals, ...
                obj.NormsSq, obj.ScalingFactor);
            r = obj.BaseSpace.bivector(c);
        end

        function r = mapSimilitude(obj, transformation)
            %MAPSIMILITUDE Conjugate similitude: the normals of transformation mapped by this isometry.
            if ~obj.BaseSpace.isSameMetric(transformation.BaseSpace)
                error('nuga:ValueError', 'Different metrics');
            end
            if obj.ScalingFactor == 0.0
                error('nuga:ZeroDivisionError', 'The similitude has a zero scaling factor and is not invertible.');
            end
            mapped = obj.mapColumns(transformation.ReflectionVectorsMatrix, 1.0);
            r = obj.BaseSpace.similitude(mapped, transformation.ScalingFactor);
        end

        function r = compose(obj, other)
            %COMPOSE obj * other (other acts first): normals concatenated, scales multiplied.
            if ~obj.BaseSpace.isSameMetric(other.BaseSpace)
                error('nuga:ValueError', 'Cannot compose maps from different metric spaces.');
            end
            r = obj.BaseSpace.similitude([obj.ReflectionVectorsMatrix, other.ReflectionVectorsMatrix], ...
                obj.ScalingFactor * other.ScalingFactor);
        end

        function r = getInverse(obj)
            %GETINVERSE Normals in reverse order, reciprocal scale.
            if obj.ScalingFactor == 0.0
                error('nuga:ZeroDivisionError', 'The similitude has a zero scaling factor and is not invertible.');
            end
            r = obj.BaseSpace.similitude(fliplr(obj.ReflectionVectorsMatrix), 1.0 / obj.ScalingFactor);
        end

        % ---------------------------------------------------- eigen-structure

        function es = getStandardEigenspaces(obj)
            %GETSTANDARDEIGENSPACES Eigenspaces of the isometry (struct array Eigenvalue, Subspace).
            es = obj.BaseSpace.getStandardEigenspaces(obj.getIsometryMatrix());
        end

        function es = getGeneralizedEigenspaces(obj)
            %GETGENERALIZEDEIGENSPACES Generalized eigenspaces of the isometry (struct array Eigenvalue, Subspace).
            es = obj.BaseSpace.getGeneralizedEigenspaces(obj.getIsometryMatrix());
        end

        function out = getInvariantVectorSubspaces(obj)
            %GETINVARIANTVECTORSUBSPACES Invariant lines (real eigenvectors) as vector subspaces (cell array).
            out = {};
            es = obj.getStandardEigenspaces();
            for e = 1:numel(es)
                lam = es(e).Eigenvalue;
                sub = es(e).Subspace;
                if ~obj.isRealEigenvalue(lam)
                    continue;
                end
                if sub.SubspaceDimensions > 1
                    out = [out, sub.basisVectorsAsSubspaces()]; %#ok<AGROW>
                else
                    out{end + 1} = sub; %#ok<AGROW>
                end
            end
        end

        function planes = getInvariantBivectorSubspaces(obj)
            %GETINVARIANTBIVECTORSUBSPACES Invariant rotation planes (complex eigenvalues) as 2-blades (cell array).
            planes = {};
            iso = obj.getIsometryMatrix();
            es = obj.BaseSpace.getStandardEigenspaces(iso);
            for e = 1:numel(es)
                lam = es(e).Eigenvalue;
                sub = es(e).Subspace;
                if obj.isRealEigenvalue(lam)
                    continue;
                end
                d = sub.SubspaceDimensions;
                if mod(d, 2)
                    error('nuga:RuntimeError', 'Complex eigenvalue subspace must be even-dimensional.');
                end
                if d == 2
                    planes{end + 1} = sub; %#ok<AGROW>
                    continue;
                end
                planes = obj.splitIntoInvariantPlanes(iso, sub.BasisMatrix, planes);
            end
        end

        function result = getEigenvectors(obj)
            %GETEIGENVECTORS Struct array (Eigenvalue, Eigenvector): real eigenvectors, and for every
            %   invariant plane the pair (a + bi, real part), (a - bi, imaginary part) of the
            %   complex eigenvector, in eigenspace order.
            result = struct('Eigenvalue', {}, 'Eigenvector', {});
            mat = obj.getIsometryMatrix();
            es = obj.BaseSpace.getStandardEigenspaces(mat);
            for e = 1:numel(es)
                lam = es(e).Eigenvalue;
                b = es(e).Subspace.BasisMatrix;
                if obj.isRealEigenvalue(lam)
                    for i = 1:size(b, 2)
                        result(end + 1) = struct('Eigenvalue', lam, 'Eigenvector', b(:, i)); %#ok<AGROW>
                    end
                    continue;
                end
                if mod(size(b, 2), 2)
                    error('nuga:RuntimeError', 'Expected an even-dimensional subspace for complex eigenvalues.');
                end
                if size(b, 2) == 2
                    planeBases = {b};
                else
                    planes = obj.splitIntoInvariantPlanes(mat, b, {});
                    planeBases = cellfun(@(p) p.BasisMatrix, planes, 'UniformOutput', false);
                end
                for p = 1:numel(planeBases)
                    lb = planeBases{p};
                    r = lb.' * mat * lb;
                    r11 = r(1, 1); r12 = r(1, 2); r21 = r(2, 1); r22 = r(2, 2);
                    a = 0.5 * (r11 + r22);
                    h = 0.5 * (r11 - r22);
                    bb = sqrt(max(0.0, -nuga.kernels.Utils.fma(h, h, r12 * r21)));
                    if abs(r12) >= abs(r21)
                        vr = [r12; -h];
                        vi = [0.0; bb];
                    else
                        vr = [h; r21];
                        vi = [bb; 0.0];
                    end
                    nrm = sqrt(vr.' * vr + vi.' * vi);
                    if nrm > 0
                        vr = vr / nrm;
                        vi = vi / nrm;
                    end
                    result(end + 1) = struct('Eigenvalue', complex(a, bb), 'Eigenvector', lb * vr); %#ok<AGROW>
                    result(end + 1) = struct('Eigenvalue', complex(a, -bb), 'Eigenvector', lb * vi); %#ok<AGROW>
                end
            end
        end

        function tf = isInvariantSubspace(obj, subspace)
            %ISINVARIANTSUBSPACE True when the isometry maps the subspace into itself.
            if ~obj.BaseSpace.isSameMetric(subspace.BaseSpace)
                error('nuga:ValueError', 'Subspace must belong to the same metric space.');
            end
            k = subspace.SubspaceDimensions;
            n = obj.SpaceDimensions;
            if k == 0 || k == n
                tf = true;
                return;
            end
            q = subspace.BasisMatrix;
            mq = obj.mapColumns(q, 1.0);
            rej = mq - q * (q.' * mq);
            tf = norm(rej, 'fro') <= obj.Tolerances.Geometric * norm(mq, 'fro');
        end

        % --------------------------------------------------------------- text

        function s = toString(obj)
            %TOSTRING Text form (Python repr).
            s = sprintf('GrassmannSimilitude(n=%d, reflections=%d, scale=%g)', obj.SpaceDimensions, obj.Count, obj.ScalingFactor);
        end

        function disp(obj)
            %DISP One line of text, as NuGApy prints the object.
            if isscalar(obj)
                fprintf('  %s\n', obj.toString());
            else
                builtin('disp', obj);
            end
        end
    end

    methods (Hidden)
        function x = mapColumns(obj, m, scale)
            %MAPCOLUMNS Versor (normals Unit/Conormals) applied to every column of m, times scale.
            x = nuga.kernels.Accuracy.mapColumns(m, obj.Unit, obj.Conormals, obj.NormsSq, scale);
        end

        function tf = isRealEigenvalue(obj, lam)
            %ISREALEIGENVALUE |Im(lam)| <= Zero * max(1, |lam|).
            tf = abs(imag(lam)) <= obj.Tolerances.Zero * max(1.0, abs(lam));
        end

        function planes = splitIntoInvariantPlanes(obj, mapm, basis, planes)
            %SPLITINTOINVARIANTPLANES Split an eigenspace basis into invariant planes, appended to planes (cell).
            %   (Python appends to its list argument; here the extended cell array is returned.)
            [n, m] = size(basis);
            tol = obj.Tolerances;
            seedTol = max(n * nuga.kernels.Utils.MACHINE_EPSILON, tol.Rank);
            seeds = basis;
            for it = 1:floor(m / 2)
                norms = sqrt(sum(seeds .^ 2, 1));
                [best, idx] = max(norms, [], 'includenan');
                if ~(best > seedTol)
                    error('nuga:RuntimeError', 'Could not split the eigenspace into invariant planes (dependent basis).');
                end
                u1 = seeds(:, idx) / best;
                y = mapm * u1;
                yn = norm(y);
                u2 = y;
                for pass = 1:2
                    u2 = u2 - u1 * (u1.' * u2);
                end
                u2n = norm(u2);
                if ~(u2n > seedTol * yn)
                    error('nuga:RuntimeError', 'Degenerate invariant plane (x and Ax are parallel).');
                end
                u2 = u2 / u2n;
                au2 = mapm * u2;
                res = au2 - u1 * (u1.' * au2) - u2 * (u2.' * au2);
                if ~(norm(res) <= tol.Geometric * max(norm(au2), yn))
                    error('nuga:RuntimeError', 'The eigenspace is not semisimple; it has no splitting into invariant planes.');
                end
                planes{end + 1} = obj.BaseSpace.subspace([u1, u2], 1.0, true); %#ok<AGROW>
                for pass = 1:2
                    seeds = seeds - u1 * (u1.' * seeds);
                    seeds = seeds - u2 * (u2.' * seeds);
                end
            end
        end
    end

    methods (Static, Hidden)
        function [unit, normsSq] = scaleNormals(normals)
            %SCALENORMALS Scale each normal by a power of two (exactly) so its largest entry is in [1, 2).
            %   Returns [scaled normals, compensated squared norms (k x 1)].
            k = size(normals, 2);
            unit = zeros(size(normals));
            normsSq = zeros(k, 1);
            for r = 1:k
                col = normals(:, r);
                if isempty(col)
                    m = 0.0;
                else
                    m = max(abs(col));
                end
                if ~(m > 0.0)
                    error('nuga:RuntimeError', 'Normal vector at index %d is zero. Reflections along zero vectors are undefined.', r);
                end
                [~, e] = log2(m);   % frexp
                e = e - 1;
                unit(:, r) = pow2(col, -e);
                normsSq(r) = nuga.kernels.Accuracy.compensatedDot(unit(:, r), unit(:, r));
            end
        end
    end
end
