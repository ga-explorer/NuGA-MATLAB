classdef GrassmannBivector < handle
    %GRASSMANNBIVECTOR A bivector of a Grassmann space (M = I).
    %   Port of nuga.bivectors.grassmann.GrassmannBivector. The bivector is stored as its
    %   exactly skew-symmetric coefficient matrix C with B = sum_{i<j} C(i,j) e_i ^ e_j.
    %   Because M = I the coefficient matrix is also the isometry generator L = C*M = C.
    %
    %   b = nuga.GrassmannBivector(space, coefficientMatrix)   (usually space.bivector(C))
    %
    %   Plane lists (CanonicalPlaneList) are struct arrays with fields U1, U2 (column
    %   vectors) and W (positive weight), as nuga.kernels.Linalg.skewPlanes returns them.
    %   Lists of subspaces are 1 x k cell arrays.

    properties (Constant)
        Grade = 2
    end

    properties (Constant, Hidden)
        EXP_TAYLOR_MAX_TERMS = 30
        % PCG64 state of numpy.random.default_rng(0x5EED) (isSimpleBlade probes)
        PROBE_STATE = '01bcaa9fbe501b156123c7f2f483d4c9'
        PROBE_INC = '7757850ea525b941797154742036cf4f'
        PCG64_MULTIPLIER = '2360ed051fc65da44385df649fccf645'
    end

    properties (SetAccess = protected)
        BaseSpace            % the nuga.GrassmannSpace
        CoefficientsMatrix   % exactly skew-symmetric n x n coefficient matrix C
    end

    properties (Dependent)
        Dimensions
        Tolerances
        GeneratorMatrix
        CanonicalPlaneList
    end

    properties (Dependent, Hidden)
        SupportPlanes
    end

    properties (Hidden, Transient, SetAccess = protected)
        CanonicalPlaneListCache = []   % [] until computed, then a (possibly empty) struct array
        SupportPlanesCache = []
    end

    methods
        function obj = GrassmannBivector(space, coefficientMatrix)
            %GRASSMANNBIVECTOR Bivector of space from a (nearly) skew coefficient matrix.
            if nargin == 0
                return;
            end
            obj.BaseSpace = space;
            obj.CoefficientsMatrix = nuga.GrassmannBivector.toExactSkew(space.validateBivectorMatrix(coefficientMatrix));
        end

        % ------------------------------------------------------------ basics

        function n = get.Dimensions(obj)
            n = obj.BaseSpace.Dimensions;
        end

        function t = get.Tolerances(obj)
            t = obj.BaseSpace.Tolerances;
        end

        function c = get.GeneratorMatrix(obj)
            c = obj.CoefficientsMatrix;
        end

        function planes = get.CanonicalPlaneList(obj)
            % cached_property: invariant planes of C (struct array U1, U2, W)
            if ~isstruct(obj.CanonicalPlaneListCache)
                obj.CanonicalPlaneListCache = nuga.kernels.Linalg.skewPlanes(obj.CoefficientsMatrix);
            end
            planes = obj.CanonicalPlaneListCache;
        end

        function planes = get.SupportPlanes(obj)
            % cached_property _support_planes: the planes whose weight is not negligible
            if ~isstruct(obj.SupportPlanesCache)
                planes = obj.CanonicalPlaneList;
                if isempty(planes)
                    maxw = 0.0;
                else
                    maxw = max([planes.W]);
                end
                thr = max(obj.Dimensions * nuga.kernels.Utils.MACHINE_EPSILON, obj.Tolerances.Rank) * maxw;
                if isempty(planes)
                    obj.SupportPlanesCache = planes;
                else
                    obj.SupportPlanesCache = planes([planes.W] > thr);
                end
            end
            planes = obj.SupportPlanesCache;
        end

        % ---------------------------------------------------------- operators

        function r = plus(a, b)
            %PLUS Sum of two bivectors of the same metric space.
            a.same(b);
            r = a.copyOf(a.CoefficientsMatrix + b.CoefficientsMatrix);
        end

        function r = minus(a, b)
            %MINUS Difference of two bivectors of the same metric space.
            a.same(b);
            r = a.copyOf(a.CoefficientsMatrix - b.CoefficientsMatrix);
        end

        function r = mtimes(a, b)
            %MTIMES Bivector times scalar (either order).
            [obj, s] = nuga.GrassmannBivector.bivectorAndScalar(a, b);
            r = obj.copyOf(obj.CoefficientsMatrix * s);
        end

        function r = times(a, b)
            %TIMES Bivector times scalar (either order), same as mtimes.
            r = mtimes(a, b);
        end

        function r = mrdivide(a, s)
            %MRDIVIDE Bivector divided by a scalar.
            [obj, s] = nuga.GrassmannBivector.bivectorAndScalar(a, s);
            r = obj.copyOf(obj.CoefficientsMatrix / s);
        end

        function r = rdivide(a, s)
            %RDIVIDE Bivector divided by a scalar, same as mrdivide.
            r = mrdivide(a, s);
        end

        function r = uminus(obj)
            %UMINUS Negated bivector.
            r = obj.copyOf(-obj.CoefficientsMatrix);
        end

        function r = add(obj, other)
            %ADD obj + other.
            r = obj + other;
        end

        function r = subtract(obj, other)
            %SUBTRACT obj - other.
            r = obj - other;
        end

        function r = scale(obj, s)
            %SCALE obj * s for a finite s.
            if ~isfinite(s)
                error('nuga:ValueError', 'Scale factor must be finite.');
            end
            r = obj * s;
        end

        function r = normalize(obj)
            %NORMALIZE Unit-magnitude copy (an unchanged copy for zero or non-finite magnitude).
            m = obj.magnitude();
            if m > 0.0 && isfinite(m)
                r = obj.copyOf(obj.CoefficientsMatrix / m);
            else
                r = obj.copyOf(obj.CoefficientsMatrix);
            end
        end

        % -------------------------------------------------------------- norms

        function s = normSquared(obj)
            %NORMSQUARED |B|^2 = (1/2) sum C_ij^2 (compensated).
            % dot2 runs over the entries in NumPy's row-major order (C.' column-major).
            c = obj.CoefficientsMatrix.';
            s = 0.5 * nuga.kernels.Utils.dot2(c, c);
        end

        function m = magnitude(obj)
            %MAGNITUDE |B| = |C|_F / sqrt(2).
            m = nuga.kernels.Utils.safeNorm(obj.CoefficientsMatrix) * nuga.kernels.Utils.INV_SQRT2;
        end

        function q = quadBladeNormSquared(obj)
            %QUADBLADENORMSQUARED |B ^ B|^2-type quantity 2|B|^4 - tr(C^4); zero exactly for simple bivectors.
            ns = obj.normSquared();
            sq = obj.CoefficientsMatrix * obj.CoefficientsMatrix;
            trC4 = sum(sq .* sq.', 'all');
            q = 2.0 * ns * ns - trC4;
        end

        function s = innerProduct(obj, other)
            %INNERPRODUCT <B1, B2> = (1/2) sum C1_ij C2_ij (compensated).
            obj.same(other);
            s = 0.5 * nuga.kernels.Utils.dot2(obj.CoefficientsMatrix.', other.CoefficientsMatrix.');
        end

        function d = grassmannDistanceTo(obj, other)
            %GRASSMANNDISTANCETO |C1 - C2|_F / sqrt(2).
            if other.Dimensions ~= obj.Dimensions
                error('nuga:ValueError', 'Bivectors must have the same dimensions.');
            end
            d = nuga.kernels.Utils.safeNorm(obj.CoefficientsMatrix - other.CoefficientsMatrix) * nuga.kernels.Utils.INV_SQRT2;
        end

        function d = metricDistanceTo(obj, other)
            %METRICDISTANCETO Distance to a bivector of the same metric space.
            obj.same(other);
            d = obj.grassmannDistanceTo(other);
        end

        function d = getDistanceTo(obj, other)
            %GETDISTANCETO Alias of grassmannDistanceTo.
            d = obj.grassmannDistanceTo(other);
        end

        function c = getIsometryGeneratorMatrix(obj)
            %GETISOMETRYGENERATORMATRIX Copy of the generator L = C.
            c = obj.CoefficientsMatrix;
        end

        function c = get2formMatrix(obj)
            %GET2FORMMATRIX Alias of getIsometryGeneratorMatrix.
            c = obj.getIsometryGeneratorMatrix();
        end

        function e = enumerateIndexed(obj)
            %ENUMERATEINDEXED Struct array (fields I, J, Value) of every C(i,j), i < j, rows first (1-based).
            n = obj.Dimensions;
            e = struct('I', {}, 'J', {}, 'Value', {});
            if n > 1
                [j, i] = find(tril(true(n), -1));               % i < j with i running slowest
                values = obj.CoefficientsMatrix(sub2ind([n, n], i, j));
                e = struct('I', num2cell(i.'), 'J', num2cell(j.'), 'Value', num2cell(values.'));
            end
        end

        % ------------------------------------------------- determinant/pfaffian

        function [sgn, logAbs] = determinant(obj)
            %DETERMINANT [sign, log|det C|].
            [sgn, logAbs] = nuga.kernels.Utils.determinantSignInPlace(obj.CoefficientsMatrix, obj.Tolerances.Zero);
        end

        function [sgn, logAbs] = pfaffian(obj)
            %PFAFFIAN [sign, log|Pf C|]; exact-zero pivot test as in the C# Grassmann class.
            [sgn, logAbs] = nuga.GrassmannBivector.pfaffianInternal(obj.CoefficientsMatrix, 0.0);
        end

        function v = pfaffianValue(obj)
            %PFAFFIANVALUE Pf C as a number.
            [s, la] = obj.pfaffian();
            if s == 0
                v = 0.0;
            else
                v = s * nuga.kernels.Utils.csExp(la);
            end
        end

        % --------------------------------------------------------- simplicity

        function tf = isSimpleBladeDeterministic(obj, tolerance)
            %ISSIMPLEBLADEDETERMINISTIC At most one plane weight above tolerance*max weight (default Zero).
            planes = obj.CanonicalPlaneList;
            if numel(planes) <= 1
                tf = true;
                return;
            end
            w = [planes.W];
            maxw = max(w);
            if nargin < 2 || isempty(tolerance)
                tolerance = obj.Tolerances.Zero;
            end
            thr = tolerance * maxw;
            tf = sum(w > thr) <= 1;
        end

        function tf = isSimpleBlade(obj)
            %ISSIMPLEBLADE Probabilistic test C^3 v = -(1/2)|C|_F^2 C v on fixed-seed +-1 probes.
            %   The probes are those of numpy.random.default_rng(0x5EED) (see seedProbeSigns).
            c = obj.CoefficientsMatrix;
            fro = norm(c, 'fro');
            if fro == 0.0
                tf = true;
                return;
            end
            if ~isfinite(fro)
                tf = false;
                return;
            end
            half = 0.5 * fro * fro;
            n = obj.Dimensions;
            iters = min(n, 4);
            probes = reshape(nuga.GrassmannBivector.seedProbeSigns(n * iters), n, iters);
            for it = 1:iters
                v = probes(:, it);
                u1 = c * v;
                u3 = c * (c * u1);
                diff = u3 + half * u1;
                if norm(diff) > obj.Tolerances.Equivalence * half * fro * norm(v)
                    tf = false;
                    return;
                end
            end
            tf = true;
        end

        % ----------------------------------------------------- decompositions

        function out = getCanonicalSubspaces(obj)
            %GETCANONICALSUBSPACES One coordinate plane e_i ^ e_j per non-negligible coefficient (cell array).
            n = obj.Dimensions;
            c = obj.CoefficientsMatrix;
            thr = obj.Tolerances.Zero * nuga.kernels.Utils.maxAbs(c);
            [j, i] = find(tril(abs(c.') > thr, -1));             % i < j with i running slowest
            identity = eye(n);
            out = cell(1, numel(i));
            for k = 1:numel(i)
                out{k} = obj.BaseSpace.subspace(identity(:, [i(k), j(k)]), c(i(k), j(k)), true);
            end
        end

        function out = getCommutingSubspaces(obj)
            %GETCOMMUTINGSUBSPACES The invariant planes as weighted 2-blades (cell array).
            out = obj.canonicalPlaneSubspaces();
        end

        function out = getInvariantSubspaces(obj)
            %GETINVARIANTSUBSPACES Alias of getCommutingSubspaces.
            out = obj.getCommutingSubspaces();
        end

        function out = decomposeToBlades(obj)
            %DECOMPOSETOBLADES Alias of getCommutingSubspaces.
            out = obj.getCommutingSubspaces();
        end

        % ------------------------------------------------------- exponentials

        function s = exp(obj)
            %EXP exp(B) as a nuga.GrassmannSimilitude (two reflections per invariant plane).
            s = obj.BaseSpace.similitudeFromSkewPlanes(obj.CanonicalPlaneList, 1.0);
        end

        function r = expAsMatrix(obj)
            %EXPASMATRIX exp(C) as a rotation matrix.
            r = nuga.kernels.Linalg.expMatrixFromSkewPlanes(obj.CanonicalPlaneList, obj.Dimensions);
        end

        function r = getCayleyTransformRotor(obj)
            %GETCAYLEYTRANSFORMROTOR (I + C) \ (I - C); nuga:RuntimeError when I + C is singular.
            n = obj.Dimensions;
            c = obj.CoefficientsMatrix;
            a = eye(n) + c;
            [L, Uf, P] = lu(a);
            if n
                minPivot = min(abs(diag(Uf)));
            else
                minPivot = Inf;
            end
            thr = 64.0 * nuga.kernels.Utils.MACHINE_EPSILON * n * max(1.0, max(sum(abs(a), 2)));
            if ~(minPivot > thr)
                error('nuga:RuntimeError', 'Cayley transform singularity: the isometry generator has an eigenvalue at −1.');
            end
            r = Uf \ (L \ (P * (eye(n) - c)));
        end

        function cur = applyExponential(obj, t, vector)
            %APPLYEXPONENTIAL exp(t*L)*v by scaled Taylor steps (small norms) or a Pade exponential.
            n = obj.Dimensions;
            v = nuga.kernels.Utils.asVector(vector, n);
            if ~isfinite(t)
                error('nuga:ValueError', 'The exponent t must be a finite number.');
            end
            if t == 0.0
                cur = v;
                return;
            end
            a = obj.CoefficientsMatrix * t;
            if n
                normInf = max(sum(abs(a), 2));
            else
                normInf = 0.0;
            end
            if ~isfinite(normInf)
                error('nuga:RuntimeError', 'The isometry generator matrix contains non-finite entries; the exponential is undefined.');
            end
            stepLimit = max(1, floor(n / 2));
            if normInf <= stepLimit
                steps = max(1, ceil(normInf));
                if steps > 1
                    a = a / steps;
                end
                cur = v;
                for s = 1:steps
                    term = cur;
                    total = cur;
                    for k = 1:nuga.GrassmannBivector.EXP_TAYLOR_MAX_TERMS
                        term = (a * term) / k;
                        total = total + term;
                        if max(abs(term)) <= nuga.kernels.Utils.MACHINE_EPSILON * max(abs(total))
                            break;
                        end
                    end
                    cur = total;
                    if ~all(isfinite(cur))
                        error('nuga:OverflowError', 'exp(t*L)·v is not representable in double precision.');
                    end
                end
                return;
            end
            e = expm(a);
            if ~all(isfinite(e), 'all')
                error('nuga:OverflowError', 'exp(t*L) is not representable in double precision.');
            end
            cur = e * v;
        end

        function r = applyExponentialViaTaylor(obj, vector)
            %APPLYEXPONENTIALVIATAYLOR exp(L)*v (applyExponential with t = 1).
            r = obj.applyExponential(1.0, vector);
        end

        function r = applyExponentialViaKrylov(obj, v, t, m)
            %APPLYEXPONENTIALVIAKRYLOV Arnoldi approximation beta*V_m*exp(t*H_m)*e_1 of exp(t*L)*v.
            n = obj.Dimensions;
            v = nuga.kernels.Utils.asVector(v, n);
            if ~isfinite(t)
                error('nuga:ValueError', 'The exponent t must be a finite number.');
            end
            if m < 1
                error('nuga:ValueError', 'The Krylov dimension must be at least 1.');
            end
            m = min(m, n);
            beta = nuga.kernels.Utils.safeNorm(v);
            if beta == 0.0
                r = zeros(n, 1);
                return;
            end
            if ~isfinite(beta)
                error('nuga:ValueError', 'Vector contains NaN or infinity.');
            end
            c = obj.CoefficientsMatrix;
            lNorm = norm(c, 'fro');
            if lNorm == 0.0 || t == 0.0
                r = v;
                return;
            end
            basis = zeros(n, m + 1);
            h = zeros(m + 1, m);
            breakdown = 64.0 * nuga.kernels.Utils.MACHINE_EPSILON * lNorm;
            basis(:, 1) = v / beta;
            k = 0;   % number of finished Arnoldi steps (Python's k)
            while k < m
                w = c * basis(:, k + 1);
                for pass = 1:2
                    for j = 1:k + 1
                        hjk = nuga.kernels.Utils.dot(basis(:, j), w);
                        h(j, k + 1) = h(j, k + 1) + hjk;
                        w = w - hjk * basis(:, j);
                    end
                end
                hn = nuga.kernels.Utils.safeNorm(w);
                h(k + 2, k + 1) = hn;
                if hn <= breakdown
                    k = k + 1;
                    break;
                end
                basis(:, k + 2) = w / hn;
                k = k + 1;
            end
            e = expm(t * h(1:k, 1:k));
            r = basis(:, 1:k) * (e(:, 1) * beta);
        end

        function r = applyExponentialClosedForm(obj, t, vector)
            %APPLYEXPONENTIALCLOSEDFORM exp(t*L)*v from the invariant planes.
            planes = obj.CanonicalPlaneList;
            for p = 1:numel(planes)
                planes(p).W = t * planes(p).W;
            end
            r = nuga.kernels.Linalg.expMatrixFromSkewPlanes(planes, obj.Dimensions) * ...
                nuga.kernels.Utils.asVector(vector, obj.Dimensions);
        end

        % -------------------------------------------------------- Lie algebra

        function r = commutator(obj, b2)
            %COMMUTATOR Lie bracket C1*C2 - C2*C1 as a bivector.
            obj.same(b2);
            r = obj.copyOf(nuga.GrassmannBivector.antisymmetricPartTimesTwo(obj.CoefficientsMatrix * b2.CoefficientsMatrix));
        end

        function r = adjointAction(obj, b2)
            %ADJOINTACTION Alias of commutator.
            r = obj.commutator(b2);
        end

        function k = killingForm(obj, other)
            %KILLINGFORM -2(n - 2) <B1, B2> (0 for n <= 2).
            obj.same(other);
            n = obj.Dimensions;
            if n <= 2
                k = 0.0;
                return;
            end
            k = -2.0 * (n - 2) * obj.innerProduct(other);
        end

        function r = bchCombinator(obj, y)
            %BCHCOMBINATOR Baker-Campbell-Hausdorff series to third order.
            obj.same(y);
            x = obj.CoefficientsMatrix;
            yc = y.CoefficientsMatrix;
            br = @(a, b) nuga.GrassmannBivector.antisymmetricPartTimesTwo(a * b);
            xy = br(x, yc);
            xXy = br(x, xy);
            yXy = br(yc, xy);
            yXXy = br(yc, xXy);
            z = x + yc + xy / 2.0 + xXy / 12.0 - yXy / 12.0 - yXXy / 24.0;
            r = obj.copyOf(z);
        end

        function r = slerp(obj, other, t)
            %SLERP Geodesic interpolation of the rotors exp(B1) -> exp(B2), BCH series as fallback.
            obj.same(other);
            if ~isfinite(t)
                error('nuga:ValueError', 'Interpolation parameter must be finite.');
            end
            if t <= 0.0
                r = obj.copyOf(obj.CoefficientsMatrix);
                return;
            end
            if t >= 1.0
                r = obj.copyOf(other.CoefficientsMatrix);
                return;
            end
            try
                r0 = obj.expAsMatrix();
                r1 = other.expAsMatrix();
                rel = obj.BaseSpace.bivectorMatrixFromRotorMatrix(r0.' * r1) * t;
                step = nuga.kernels.Linalg.expMatrixFromSkewPlanes(nuga.kernels.Linalg.skewPlanes(rel), obj.Dimensions);
                result = obj.BaseSpace.bivector(obj.BaseSpace.bivectorMatrixFromRotorMatrix(r0 * step));
                if isfinite(nuga.kernels.Utils.maxAbs(result.CoefficientsMatrix))
                    r = result;
                    return;
                end
            catch ME
                if ~any(strcmp(ME.identifier, {'nuga:ValueError', 'nuga:RuntimeError'}))
                    rethrow(ME);
                end
            end
            negated = -obj;
            z = negated.bchCombinator(other) * t;
            r = obj.bchCombinator(z);
        end

        % --------------------------------------------------------------- maps

        function r = mapUsing(obj, m)
            %MAPUSING M*C*M' for a matrix M or a similitude (its similarity matrix).
            if isobject(m) && ismethod(m, 'getSimilarityMatrix')
                m = m.getSimilarityMatrix();
            end
            m = nuga.kernels.Utils.asMatrix(m);
            r = obj.copyOf(nuga.kernels.Linalg.enforceSkewSymmetry(m * obj.CoefficientsMatrix * m.'));
        end

        function r = reflectInHyperplane(obj, normal)
            %REFLECTINHYPERPLANE Image under the reflection along normal.
            nv = nuga.kernels.Utils.asVector(normal, obj.Dimensions);
            r = obj.BaseSpace.similitude(nv, 1.0).mapBivector(obj);
        end

        function r = reflectInSubspace(obj, subspace)
            %REFLECTINSUBSPACE Image under the reflection in a subspace (x -> 2 P x - x).
            if ~obj.BaseSpace.isSameMetric(subspace.BaseGrassmannSpace)
                error('nuga:ValueError', 'Subspace must belong to the same metric space.');
            end
            n = obj.Dimensions;
            k = subspace.SubspaceDimensions;
            if k == 0 || k == n
                r = obj.copyOf(obj.CoefficientsMatrix);
                return;
            end
            q = subspace.BasisMatrix;
            v = obj.CoefficientsMatrix * q;
            v3 = q.' * v;
            y = 2.0 * v - 2.0 * (q * v3);
            x = q * y.';
            % C#: for j, i < j: delta = x(i,j) - x(j,i); values(i,j) += delta; values(j,i) -= delta
            upper = triu(x - x.', 1);
            result = obj.CoefficientsMatrix + upper - upper.';
            r = obj.copyOf(result);
        end

        % ------------------------------------------------- vector applications

        function y = applyMatrix(obj, vector)
            %APPLYMATRIX C*v.
            y = obj.CoefficientsMatrix * nuga.kernels.Utils.asVector(vector, obj.Dimensions);
        end

        function y = leftContractionWithVector(obj, vector)
            %LEFTCONTRACTIONWITHVECTOR -C*v.
            y = -obj.applyMatrix(vector);
        end

        function y = rightContractionWithVector(obj, vector)
            %RIGHTCONTRACTIONWITHVECTOR C*v.
            y = obj.applyMatrix(vector);
        end

        function r = projectVector(obj, vector)
            %PROJECTVECTOR Orthogonal projection onto the support (sum of the non-negligible planes).
            x = nuga.kernels.Utils.asVector(vector, obj.Dimensions);
            planes = obj.SupportPlanes;
            r = zeros(size(x));
            if ~isempty(planes)
                q = [planes.U1, planes.U2];
                r = q * (q.' * x);
            end
        end

        function r = rejectionOfVector(obj, vector)
            %REJECTIONOFVECTOR x minus its projection onto the support.
            x = nuga.kernels.Utils.asVector(vector, obj.Dimensions);
            r = x - obj.projectVector(x);
        end

        function sol = solveSupport(obj, y)
            %SOLVESUPPORT Minimum-norm x in the support with C*x = y (for y in the range).
            yv = nuga.kernels.Utils.asVector(y, obj.Dimensions);
            sol = zeros(size(yv));
            planes = obj.SupportPlanes;
            if ~isempty(planes)
                a = [planes.U1];
                b = [planes.U2];
                w = [planes.W].';
                sol = b * ((a.' * yv) ./ w) - a * ((b.' * yv) ./ w);
            end
        end

        function d = getGaBasisScalarDictionary(obj, scalingFactor)
            %GETGABASISSCALARDICTIONARY Struct array (Indices = [i j] 1-based, Value) of the non-zero C(i,j), i < j.
            if nargin < 2 || isempty(scalingFactor)
                scalingFactor = 1.0;
            end
            d = struct('Indices', {}, 'Value', {});
            [j, i] = find(tril(obj.CoefficientsMatrix.', -1));   % i < j with i running slowest
            if ~isempty(i)
                values = scalingFactor * obj.CoefficientsMatrix(sub2ind(size(obj.CoefficientsMatrix), i(:), j(:)));
                d = struct('Indices', reshape(num2cell([i(:), j(:)], 2), 1, []), 'Value', num2cell(values.'));
            end
        end

        % --------------------------------------------------------------- text

        function s = toString(obj)
            %TOSTRING Text form (Python repr).
            s = sprintf('GrassmannBivector(n=%d, |B|=%g)', obj.Dimensions, obj.magnitude());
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
        function same(obj, other)
            %SAME Raise nuga:ValueError unless other belongs to the same metric space.
            if ~obj.BaseSpace.isSameMetric(other.BaseSpace)
                error('nuga:ValueError', 'Bivectors must belong to the same metric space.');
            end
        end

        function r = copyOf(obj, c)
            %COPYOF New bivector of the same space from a coefficient matrix.
            r = obj.BaseSpace.bivector(c);
        end

        function out = canonicalPlaneSubspaces(obj)
            %CANONICALPLANESUBSPACES The invariant planes as subspaces weighted by their W (cell array).
            planes = obj.CanonicalPlaneList;
            out = cell(1, numel(planes));
            for p = 1:numel(planes)
                out{p} = obj.BaseSpace.subspace([planes(p).U1, planes(p).U2], planes(p).W, true);
            end
        end
    end

    methods (Static, Hidden)
        function r = antisymmetricPartTimesTwo(x)
            %ANTISYMMETRICPARTTIMESTWO X - X' with an exactly zero diagonal.
            r = x - x.';
            r(1:size(r, 1) + 1:end) = 0.0;
        end

        function r = toExactSkew(c)
            %TOEXACTSKEW Copy whose upper triangle is the negated lower triangle (bitwise skew), zero diagonal.
            a = double(c);
            lower = tril(a, -1);
            r = lower - lower.';
        end

        function [sgn, logAbs] = pfaffianInternal(c, zeroThreshold)
            %PFAFFIANINTERNAL Pfaffian of a skew matrix as [sign, log|Pf|] (module function pfaffian).
            %   Skew Gaussian elimination with pivoting. A pivot column whose largest entry is
            %   at or below zeroThreshold (default 0) makes the Pfaffian zero: [0, -Inf]. Odd
            %   dimensions give zero.
            if nargin < 2 || isempty(zeroThreshold)
                zeroThreshold = 0.0;
            end
            n = size(c, 1);
            if mod(n, 2) == 1
                sgn = 0;
                logAbs = -Inf;
                return;
            end
            v = nuga.kernels.Linalg.enforceSkewSymmetry(double(c));
            logAbs = 0.0;
            negative = false;
            for k = 1:2:n - 1
                col = abs(v(k + 1:end, k));
                [best, rel] = max(col, [], 'includenan');
                p = k + rel;
                if best <= zeroThreshold
                    sgn = 0;
                    logAbs = -Inf;
                    return;
                end
                if p ~= k + 1
                    v([k + 1, p], :) = v([p, k + 1], :);
                    v(:, [k + 1, p]) = v(:, [p, k + 1]);
                    negative = ~negative;
                end
                pivot = v(k, k + 1);
                logAbs = logAbs + log(abs(pivot));
                if pivot < 0.0
                    negative = ~negative;
                end
                if k + 2 > n
                    continue;
                end
                tau = v(k, k + 2:end).' / pivot;
                ak1 = v(k + 2:end, k + 1);
                v(k + 2:end, k + 2:end) = v(k + 2:end, k + 2:end) + (tau * ak1.' - ak1 * tau.');
            end
            if negative
                sgn = -1;
            else
                sgn = 1;
            end
        end

        function signs = seedProbeSigns(count)
            %SEEDPROBESIGNS The first count values of np.where(default_rng(0x5EED).random(.) < 0.5, -1, 1).
            %   Reproduces NumPy's PCG64 stream exactly (128-bit LCG step, XSL-RR output) from
            %   the generator state after seeding, so isSimpleBlade uses the same +-1 probes as
            %   NuGApy. random() < 0.5 exactly when the top bit of the 64-bit output is 0.
            %   Column vector; cached across calls.
            persistent cache
            if isempty(cache)
                cache = zeros(0, 1);
            end
            if numel(cache) < count
                mul = nuga.GrassmannBivector.hexToLimbs(nuga.GrassmannBivector.PCG64_MULTIPLIER);
                inc = nuga.GrassmannBivector.hexToLimbs(nuga.GrassmannBivector.PROBE_INC);
                state = nuga.GrassmannBivector.hexToLimbs(nuga.GrassmannBivector.PROBE_STATE);
                newCache = zeros(count, 1);
                for i = 1:count
                    % state = state * mul + inc (mod 2^128), 16-bit limbs, little endian
                    acc = zeros(1, 9);
                    for a = 1:8
                        for b = 1:9 - a
                            acc(a + b - 1) = acc(a + b - 1) + state(a) * mul(b);
                        end
                    end
                    acc(1:8) = acc(1:8) + inc;
                    for a = 1:8
                        carry = floor(acc(a) / 65536);
                        acc(a) = acc(a) - carry * 65536;
                        acc(a + 1) = acc(a + 1) + carry;
                    end
                    state = acc(1:8);
                    lo = nuga.GrassmannBivector.limbsToUint64(state(1:4));
                    hi = nuga.GrassmannBivector.limbsToUint64(state(5:8));
                    x = bitxor(hi, lo);
                    rot = double(bitshift(hi, -58));
                    if rot == 0
                        out = x;
                    else
                        out = bitor(bitshift(x, -rot), bitshift(x, 64 - rot));
                    end
                    if bitshift(out, -63) == 0
                        newCache(i) = -1.0;
                    else
                        newCache(i) = 1.0;
                    end
                end
                cache = newCache;
            end
            signs = cache(1:count);
        end

        function limbs = hexToLimbs(h)
            %HEXTOLIMBS 128-bit hex string -> 8 little-endian 16-bit limbs (doubles).
            limbs = zeros(1, 8);
            for k = 1:8
                limbs(k) = hex2dec(h(end - 4 * k + 1:end - 4 * k + 4));
            end
        end

        function u = limbsToUint64(limbs)
            %LIMBSTOUINT64 4 little-endian 16-bit limbs -> uint64.
            u = uint64(0);
            for k = 4:-1:1
                u = bitor(bitshift(u, 16), uint64(limbs(k)));
            end
        end
    end

    methods (Static, Access = private)
        function [obj, s] = bivectorAndScalar(a, b)
            % operands of a bivector-scalar operator, either order; s = float(s)
            if isa(a, 'nuga.GrassmannBivector')
                obj = a;
                s = b;
            else
                obj = b;
                s = a;
            end
            if isa(s, 'nuga.GrassmannBivector') || ~(isnumeric(s) || islogical(s)) || ~isscalar(s)
                error('nuga:TypeError', 'A bivector can only be multiplied or divided by a scalar.');
            end
            s = double(s);
        end
    end
end
