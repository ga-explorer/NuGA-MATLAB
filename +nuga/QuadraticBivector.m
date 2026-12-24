classdef QuadraticBivector < handle
    %QUADRATICBIVECTOR A bivector of a quadratic space.
    %   Port of nuga.bivectors.quadratic.QuadraticBivector. A bivector of a quadratic space
    %   (V, M) is stored as its exactly skew-symmetric coefficient matrix C
    %   (B = sum_{i<j} C(i,j) e_i ^ e_j). Its action on vectors is the isometry generator
    %   L = C*M, which the space computes (bivectorIsometryGeneratorFromCoefficientsMatrix)
    %   so that diagonal and Witt metrics can use their structured kernels.
    %
    %   b = nuga.QuadraticBivector(space, coefficientMatrix)   (usually space.bivector(C))
    %
    %   The *InPlace methods (addInPlace, subtractInPlace, scaleInPlace, normalizeInPlace)
    %   mutate this handle object, as the Python methods mutate self. Lists of subspaces
    %   are 1 x k cell arrays. getInvariantSubspaces, getCommutingSubspaces and
    %   decomposeToBlades are implemented by the family subclasses
    %   (nuga.EuclideanBivector, nuga.CanonicalBivector, nuga.SylvesterBivector, nuga.WittBivector).
    %
    %   Example
    %     s = nuga.CanonicalQuadraticSpace.minkowski(3);
    %     b = s.bivectorFromCoefficientsMatrix([0 0 0.5; 0 0 0; -0.5 0 0]);
    %     r = b.expAsMatrix();                               % a boost in the plane of e1 and e3
    %     c = s.bivectorFromRotorMatrix(r);                  % its logarithm: b again
    %
    %   See also nuga.QuadraticSimilitude, nuga.QuadraticSubspace, nuga.PlaneExponential.

    properties (Constant)
        Grade = 2
    end

    properties (Constant, Hidden)
        EXP_TAYLOR_MAX_TERMS = 30
        SPLIT = 134217729.0   % 2^27 + 1 (Dekker split)
    end

    properties (SetAccess = protected)
        BaseSpace            % the nuga.QuadraticSpace
        CoefficientsMatrix   % exactly skew-symmetric n x n coefficient matrix C
    end

    properties (Dependent)
        Dimensions
        Tolerances
        GeneratorMatrix      % isometry generator L = C*M (cached)
    end

    properties (Dependent, Hidden)
        IsSimpleCached       % cached isSimpleBlade()
    end

    properties (Hidden, Transient, SetAccess = protected)
        GeneratorCache = []
        IsSimpleCache = []
        SupportSolverCache = []
        SupportProjectorCache = []
        RangeSolverCache = []
    end

    methods
        function obj = QuadraticBivector(space, coefficientMatrix)
            %QUADRATICBIVECTOR Bivector of space from a (nearly) skew n x n coefficient matrix.
            if nargin == 0
                return;
            end
            if isempty(space)
                error('nuga:ValueError', 'space');
            end
            c = double(coefficientMatrix);
            n = space.Dimensions;
            if ~isequal(size(c), [n, n])
                error('nuga:ValueError', 'Bivector coefficient matrix must be %d×%d.', n, n);
            end
            if ~nuga.kernels.Utils.isNearSkewSymmetric(c, space.Tolerances.Equivalence)
                error('nuga:ValueError', 'Bivector coefficient matrix must be finite and skew-symmetric.');
            end
            obj.BaseSpace = space;
            obj.setCoefficients(nuga.QuadraticBivector.toExactSkewDense(c));
        end

        % ------------------------------------------------------------ basics

        function n = get.Dimensions(obj)
            n = obj.BaseSpace.Dimensions;
        end

        function t = get.Tolerances(obj)
            t = obj.BaseSpace.Tolerances;
        end

        function g = get.GeneratorMatrix(obj)
            if isempty(obj.GeneratorCache)
                obj.GeneratorCache = double(obj.BaseSpace.bivectorIsometryGeneratorFromCoefficientsMatrix(obj.CoefficientsMatrix));
            end
            g = obj.GeneratorCache;
        end

        function tf = get.IsSimpleCached(obj)
            if isempty(obj.IsSimpleCache)
                obj.IsSimpleCache = obj.isSimpleBlade();
            end
            tf = obj.IsSimpleCache;
        end

        % ---------------------------------------------------------- operators

        function r = plus(a, b)
            %PLUS Sum of two bivectors of the same metric space.
            nuga.QuadraticBivector.requireBivectors(a, b, '+');
            if ~a.BaseSpace.isSameMetric(b.BaseSpace)
                error('nuga:ValueError', 'Cannot add bivectors from different metric spaces.');
            end
            r = a.copyOf(a.CoefficientsMatrix + b.CoefficientsMatrix);
        end

        function r = minus(a, b)
            %MINUS Difference of two bivectors of the same metric space.
            nuga.QuadraticBivector.requireBivectors(a, b, '-');
            if ~a.BaseSpace.isSameMetric(b.BaseSpace)
                error('nuga:ValueError', 'Cannot subtract bivectors from different metric spaces.');
            end
            r = a.copyOf(a.CoefficientsMatrix - b.CoefficientsMatrix);
        end

        function r = mtimes(a, b)
            %MTIMES Bivector times scalar (either order).
            if isa(a, 'nuga.QuadraticBivector')
                obj = a;
                s = nuga.QuadraticBivector.toFloat(b);
            else
                obj = b;
                s = nuga.QuadraticBivector.toFloat(a);
            end
            r = obj.copyOf(obj.CoefficientsMatrix * s);
        end

        function r = times(a, b)
            %TIMES Bivector times scalar (either order), same as mtimes.
            r = mtimes(a, b);
        end

        function r = mrdivide(a, s)
            %MRDIVIDE Bivector divided by a scalar.
            if ~isa(a, 'nuga.QuadraticBivector')
                error('nuga:TypeError', 'unsupported operand type(s) for /: ''%s'' and ''%s''', ...
                    nuga.QuadraticBivector.shortName(a), nuga.QuadraticBivector.shortName(s));
            end
            r = a.copyOf(a.CoefficientsMatrix / nuga.QuadraticBivector.toFloat(s));
        end

        function r = rdivide(a, s)
            %RDIVIDE Bivector divided by a scalar, same as mrdivide.
            r = mrdivide(a, s);
        end

        function r = uminus(obj)
            %UMINUS Negated bivector.
            r = obj.copyOf(obj.CoefficientsMatrix * -1.0);
        end

        function addInPlace(obj, other)
            %ADDINPLACE obj := obj + other (mutates obj).
            obj.same(other);
            obj.setCoefficients(obj.CoefficientsMatrix + other.CoefficientsMatrix);
        end

        function subtractInPlace(obj, other)
            %SUBTRACTINPLACE obj := obj - other (mutates obj).
            obj.same(other);
            obj.setCoefficients(obj.CoefficientsMatrix - other.CoefficientsMatrix);
        end

        function scaleInPlace(obj, scalar)
            %SCALEINPLACE obj := scalar * obj for a finite scalar (mutates obj).
            if ~isfinite(scalar)
                error('nuga:ValueError', 'Scale factor must be finite.');
            end
            obj.setCoefficients(obj.CoefficientsMatrix * scalar);
        end

        function normalizeInPlace(obj)
            %NORMALIZEINPLACE Divide by sqrt|normSquared| unless the norm is null (mutates obj).
            ns = obj.normSquared();
            if obj.isNonNullNorm(ns)
                obj.scaleInPlace(1.0 / sqrt(abs(ns)));
            end
        end

        function r = normalize(obj)
            %NORMALIZE Copy divided by sqrt|normSquared| (an unchanged copy when the norm is null).
            ns = obj.normSquared();
            if obj.isNonNullNorm(ns)
                r = obj.copyOf(obj.CoefficientsMatrix / sqrt(abs(ns)));
            else
                r = obj.copyOf(obj.CoefficientsMatrix);
            end
        end

        % -------------------------------------------------------------- norms

        function s = normSquared(obj)
            %NORMSQUARED |B|^2 = -(1/2) tr(L*L) (compensated).
            g = obj.GeneratorMatrix;
            s = nuga.QuadraticBivector.negativeHalfTraceOfProduct(g, g);
        end

        function m = magnitude(obj)
            %MAGNITUDE sqrt(|normSquared|).
            m = sqrt(abs(obj.normSquared()));
        end

        function q = quadBladeNormSquared(obj)
            %QUADBLADENORMSQUARED 2|B|^4 - tr(L^4); zero for simple bivectors.
            ns = obj.normSquared();
            l2 = obj.GeneratorMatrix * obj.GeneratorMatrix;
            trL4 = sum(l2 .* l2.', 'all');
            q = 2.0 * ns * ns - trL4;
        end

        function s = innerProduct(obj, other)
            %INNERPRODUCT <B1, B2> = -(1/2) tr(L1*L2) (compensated).
            obj.same(other);
            s = nuga.QuadraticBivector.negativeHalfTraceOfProduct(obj.GeneratorMatrix, other.GeneratorMatrix);
        end

        function d = metricDistanceTo(obj, other)
            %METRICDISTANCETO sqrt|<B1 - B2, B1 - B2>|.
            obj.same(other);
            dm = obj.GeneratorMatrix - other.GeneratorMatrix;
            d = sqrt(abs(nuga.QuadraticBivector.negativeHalfTraceOfProduct(dm, dm)));
        end

        function d = euclideanDistanceTo(obj, other)
            %EUCLIDEANDISTANCETO Euclidean norm of the upper-triangle coefficient difference.
            obj.same(other);
            dm = triu(obj.CoefficientsMatrix - other.CoefficientsMatrix, 1);
            d = sqrt(sum(dm .* dm, 'all'));
        end

        function d = getDistanceTo(obj, other)
            %GETDISTANCETO Alias of euclideanDistanceTo.
            d = obj.euclideanDistanceTo(other);
        end

        function g = getIsometryGeneratorMatrix(obj)
            %GETISOMETRYGENERATORMATRIX Copy of the isometry generator L = C*M.
            g = obj.GeneratorMatrix;
        end

        function f = get2formMatrix(obj)
            %GET2FORMMATRIX The 2-form M*L, made exactly skew.
            f = nuga.QuadraticBivector.toExactSkewDense(obj.BaseSpace.getMetricWeightedColumnVectors(obj.GeneratorMatrix));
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

        % ------------------------------------------------- determinant/pfaffian

        function [sgn, logAbs] = determinant(obj)
            %DETERMINANT [sign, log|det C|] (pivot tolerance Zero).
            [sgn, logAbs] = nuga.kernels.Utils.determinantSignInPlace(obj.CoefficientsMatrix, obj.Tolerances.Zero);
        end

        function [sgn, logAbs] = pfaffian(obj)
            %PFAFFIAN [sign, log|Pf C|]; a pivot at or below Zero * max|C| makes it zero.
            n = obj.Dimensions;
            if mod(n, 2) == 1
                sgn = 0;
                logAbs = -Inf;
                return;
            end
            maxAbs = nuga.kernels.Utils.maxAbs(obj.CoefficientsMatrix);
            if maxAbs == 0.0
                sgn = 0;
                logAbs = -Inf;
                return;
            end
            [sgn, logAbs] = nuga.GrassmannBivector.pfaffianInternal(obj.CoefficientsMatrix, obj.Tolerances.Zero * maxAbs);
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

        function tf = isSimpleBlade(obj)
            %ISSIMPLEBLADE Probabilistic test C^3 v = -(1/2)|C|_F^2 C v on fixed-seed +-1 probes.
            %   The probes are those of numpy.random.default_rng(0x5EED)
            %   (nuga.GrassmannBivector.seedProbeSigns).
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
                if norm(u3 + half * u1) > obj.Tolerances.Equivalence * half * fro * norm(v)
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

        function out = getInvariantSubspaces(obj) %#ok<STOUT,MANU>
            %GETINVARIANTSUBSPACES Invariant planes as weighted 2-blades (family subclasses).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function out = getCommutingSubspaces(obj) %#ok<STOUT,MANU>
            %GETCOMMUTINGSUBSPACES Commuting planes as weighted 2-blades (family subclasses).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function out = decomposeToBlades(obj) %#ok<STOUT,MANU>
            %DECOMPOSETOBLADES Decomposition into weighted 2-blades (family subclasses).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        % ------------------------------------------------------- exponentials

        function s = exp(obj)
            %EXP exp(B) as a similitude of the space.
            s = obj.BaseSpace.similitudeFromBivectorCoefficientsMatrix(obj.CoefficientsMatrix);
        end

        function r = expAsMatrix(obj)
            %EXPASMATRIX exp(L) as a matrix.
            r = obj.BaseSpace.expOfIsometryGeneratorCore(obj.GeneratorMatrix);
            if ~all(isfinite(r), 'all')
                error('nuga:OverflowError', ['The bivector exponential overflows double precision ' ...
                    '(a hyperbolic angle is too large).']);
            end
        end

        function r = getCayleyTransformRotor(obj)
            %GETCAYLEYTRANSFORMROTOR (I + L) \ (I - L); nuga:RuntimeError when I + L is (nearly) singular.
            l = obj.GeneratorMatrix;
            n = size(l, 1);
            a = eye(n) + l;
            [lf, uf, p] = lu(a);
            if n
                minPivot = min(abs(diag(uf)));
                rowSum = max(1.0, max(sum(abs(a), 2)));
            else
                minPivot = Inf;
                rowSum = max(1.0, 0.0);
            end
            thr = 64.0 * nuga.kernels.Utils.MACHINE_EPSILON * n * rowSum;
            if ~(minPivot > thr)
                error('nuga:RuntimeError', 'Cayley transform singularity: the isometry generator has an eigenvalue at −1.');
            end
            r = uf \ (lf \ (p * (eye(n) - l)));
        end

        function cur = applyExponential(obj, t, vector)
            %APPLYEXPONENTIAL exp(t*L)*v by scaled Taylor steps (small norms) or a Pade exponential.
            n = obj.Dimensions;
            v = nuga.QuadraticBivector.toFloatVector(vector);
            if numel(v) ~= n
                error('nuga:ValueError', 'Vector dimensions must match the space dimensions.');
            end
            if ~isfinite(t)
                error('nuga:ValueError', 'The exponent t must be a finite number.');
            end
            if t == 0.0
                cur = v;
                return;
            end
            a = obj.GeneratorMatrix;
            if t ~= 1.0
                a = a * t;
            end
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
                    a = a * (1.0 / steps);
                end
                cur = v;
                for s = 1:steps
                    term = cur;
                    total = cur;
                    for k = 1:nuga.QuadraticBivector.EXP_TAYLOR_MAX_TERMS
                        term = (a * term) / k;
                        total = total + term;
                        if max(abs(term)) <= nuga.kernels.Utils.MACHINE_EPSILON * max(abs(total))
                            break;
                        end
                    end
                    cur = total;
                    if ~all(isfinite(cur))
                        error('nuga:OverflowError', 'exp(t*L)·v is not representable in double precision (||t*L||_inf = %s).', ...
                            nuga.QuadraticBivector.formatG(normInf));
                    end
                end
                return;
            end
            e = expm(a);
            if ~all(isfinite(e), 'all')
                error('nuga:OverflowError', 'exp(t*L) is not representable in double precision (||t*L||_inf = %s).', ...
                    nuga.QuadraticBivector.formatG(normInf));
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
            v = nuga.QuadraticBivector.toFloatVector(v);
            if numel(v) ~= n
                error('nuga:ValueError', 'Vector dimensions must match the space dimensions.');
            end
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
            l = obj.GeneratorMatrix;
            lNorm = norm(l, 'fro');
            if lNorm == 0.0 || t == 0.0
                r = v;
                return;
            end
            basis = zeros(n, m + 1);
            h = zeros(m + 1, m);
            breakdown = 64.0 * nuga.kernels.Utils.MACHINE_EPSILON * lNorm;
            basis(:, 1) = v * (1.0 / beta);
            k = 0;   % number of finished Arnoldi steps (Python's k)
            while k < m
                w = l * basis(:, k + 1);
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
                basis(:, k + 2) = w * (1.0 / hn);
                k = k + 1;
            end
            e = expm(t * h(1:k, 1:k));
            r = basis(:, 1:k) * (e(:, 1) * beta);
        end

        % -------------------------------------------------------- Lie algebra

        function r = commutator(obj, b2)
            %COMMUTATOR Lie bracket as a bivector: skew part of L1*C2 - L2*C1.
            obj.same(b2);
            rm = obj.GeneratorMatrix * b2.CoefficientsMatrix - b2.GeneratorMatrix * obj.CoefficientsMatrix;
            r = obj.copyOf(nuga.QuadraticBivector.toExactSkewDense(rm));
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
            %BCHCOMBINATOR Baker-Campbell-Hausdorff series to third order (brackets built from the generators).
            obj.same(y);
            xC = obj.CoefficientsMatrix;
            xL = obj.GeneratorMatrix;
            yC = y.CoefficientsMatrix;
            yL = y.GeneratorMatrix;
            [xyC, xyL] = obj.bracket(xC, xL, yC, yL);
            [xXyC, xXyL] = obj.bracket(xC, xL, xyC, xyL);
            yXyC = obj.bracket(yC, yL, xyC, xyL);
            yXXyC = obj.bracket(yC, yL, xXyC, xXyL);
            z = xC + yC;
            z = z + xyC * (1.0 / 2.0);
            z = z + xXyC * (1.0 / 12.0);
            z = z - yXyC * (1.0 / 12.0);
            z = z - yXXyC * (1.0 / 24.0);
            r = obj.copyOf(z);
        end

        function r = slerp(obj, other, t)
            %SLERP Interpolation exp(B1) -> exp(B2): rotor geodesic for pseudo-Euclidean spaces, BCH series otherwise.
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
            sp = obj.BaseSpace;
            if sp.IsPseudoEuclidean
                try
                    r0 = obj.expAsMatrix();
                    r1 = other.expAsMatrix();
                    rel = sp.bivectorIsometryGeneratorMatrixFromRotorMatrix(obj.isometryInverse(r0) * r1) * t;
                    step = sp.expOfIsometryGeneratorCore(rel);
                    resultL = sp.bivectorIsometryGeneratorMatrixFromRotorMatrix(r0 * step);
                    result = sp.bivectorFromIsometryGeneratorMatrix(resultL);
                    if isfinite(nuga.kernels.Utils.maxAbs(result.CoefficientsMatrix))
                        r = result;
                        return;
                    end
                catch ME
                    if ~any(strcmp(ME.identifier, {'nuga:ValueError', 'nuga:RuntimeError', 'nuga:LinAlgError'}))
                        rethrow(ME);
                    end
                end
            end
            negated = obj.copyOf(obj.CoefficientsMatrix * -1.0);
            z = negated.bchCombinator(other);
            z.scaleInPlace(t);
            r = obj.bchCombinator(z);
        end

        % --------------------------------------------------------------- maps

        function r = mapUsing(obj, m)
            %MAPUSING M*C*M' for a matrix M or a similitude (its similarity matrix).
            if isobject(m) && ismethod(m, 'getSimilarityMatrix')
                m = m.getSimilarityMatrix();
            end
            m = nuga.kernels.Utils.asMatrix(m);
            r = obj.copyOf(nuga.QuadraticBivector.toExactSkewDense((m * obj.CoefficientsMatrix) * m.'));
        end

        function r = reflectInHyperplane(obj, normal)
            %REFLECTINHYPERPLANE Image under the metric reflection along normal.
            nv = nuga.QuadraticBivector.toFloatVector(normal);
            if numel(nv) ~= obj.Dimensions
                error('nuga:ValueError', 'Normal vector dimension must match the space dimension.');
            end
            r = obj.BaseSpace.similitude(nv, 1.0).mapBivector(obj);
        end

        function r = reflectInSubspace(obj, subspace)
            %REFLECTINSUBSPACE Image under the metric reflection in a subspace.
            if ~obj.BaseSpace.isSameMetric(subspace.BaseSpace)
                error('nuga:ValueError', 'Subspace must belong to the same metric space.');
            end
            n = obj.Dimensions;
            k = subspace.SubspaceDimensions;
            if k == 0 || k == n
                r = obj.copyOf(obj.CoefficientsMatrix);
                return;
            end
            u = subspace.getReciprocalBasis();
            w = subspace.MetricWeightedBasis;
            v = obj.CoefficientsMatrix * w;
            v3 = w.' * v;
            y = v * 2.0 - (u * v3) * 2.0;
            x = u * y.';
            upper = triu(x - x.', 1);
            r = obj.copyOf(obj.CoefficientsMatrix + upper - upper.');
        end

        % ------------------------------------------------- vector applications

        function y = applyMatrix(obj, vector)
            %APPLYMATRIX L*v.
            v = nuga.QuadraticBivector.toFloatVector(vector);
            if numel(v) ~= obj.Dimensions
                error('nuga:ValueError', 'Vector dimensions must match the space dimensions.');
            end
            y = obj.GeneratorMatrix * v;
        end

        function y = leftContractionWithVector(obj, vector)
            %LEFTCONTRACTIONWITHVECTOR -L*v.
            y = -obj.applyMatrix(vector);
        end

        function y = rightContractionWithVector(obj, vector)
            %RIGHTCONTRACTIONWITHVECTOR L*v.
            y = obj.applyMatrix(vector);
        end

        function r = projectVector(obj, vector)
            %PROJECTVECTOR Projection onto the support of the bivector (metric-orthogonal where possible).
            v = nuga.QuadraticBivector.toFloatVector(vector);
            if numel(v) ~= obj.Dimensions
                error('nuga:ValueError', 'Vector dimensions must match the space dimensions.');
            end
            ns = obj.normSquared();
            if obj.IsSimpleCached && obj.isNonNullNorm(ns)
                r = obj.applyMatrix(obj.applyMatrix(v)) * (-1.0 / ns);
                return;
            end
            if isempty(obj.SupportProjectorCache)
                obj.SupportProjectorCache = obj.computeSupportProjector();
            end
            r = obj.SupportProjectorCache * v;
        end

        function r = rejectionOfVector(obj, vector)
            %REJECTIONOFVECTOR v minus its projection onto the support.
            v = nuga.QuadraticBivector.toFloatVector(vector);
            r = v - obj.projectVector(v);
        end

        function x = solveSupport(obj, y)
            %SOLVESUPPORT x in the support with L*x = y (least squares on the range of L).
            yv = nuga.QuadraticBivector.toFloatVector(y);
            if numel(yv) ~= obj.Dimensions
                error('nuga:ValueError', 'Vector dimensions must match the space dimensions.');
            end
            ns = obj.normSquared();
            if obj.IsSimpleCached && obj.isNonNullNorm(ns)
                x = obj.applyMatrix(yv) * (-1.0 / ns);
                return;
            end
            if isempty(obj.RangeSolverCache)
                obj.RangeSolverCache = obj.computeRangeSolver();
            end
            x = obj.RangeSolverCache * yv;
        end

        % --------------------------------------------------------------- text

        function s = toString(obj)
            %TOSTRING Text form (Python repr), e.g. 'EuclideanBivector(n=3, |B|²=1.25)'.
            s = sprintf('%s(n=%d, |B|²=%s)', nuga.QuadraticBivector.shortName(obj), obj.Dimensions, ...
                nuga.QuadraticBivector.formatG(obj.normSquared()));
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
        function setCoefficients(obj, c)
            %SETCOEFFICIENTS Store C (adding +0 maps -0 to +0) and drop the caches.
            %   In-place updates then store bit-identical coefficients to a fresh bivector.
            c = c + 0.0;
            obj.CoefficientsMatrix = c;
            obj.invalidateCaches();
        end

        function invalidateCaches(obj)
            %INVALIDATECACHES Drop the cached generator, simplicity flag and solvers (subclasses extend it).
            obj.GeneratorCache = [];
            obj.IsSimpleCache = [];
            obj.SupportSolverCache = [];
            obj.SupportProjectorCache = [];
            obj.RangeSolverCache = [];
        end

        function same(obj, other)
            %SAME Raise nuga:ValueError unless other (a bivector/subspace or a space) has the same metric.
            if isobject(other) && isprop(other, 'BaseSpace')
                otherSpace = other.BaseSpace;
            else
                otherSpace = other;
            end
            if ~obj.BaseSpace.isSameMetric(otherSpace)
                error('nuga:ValueError', 'Bivectors must belong to the same metric space.');
            end
        end

        function r = copyOf(obj, c)
            %COPYOF New bivector of the same space from a coefficient matrix.
            r = obj.BaseSpace.bivectorFromCoefficientsMatrix(c);
        end

        function tf = isNonNullNorm(obj, normSquared)
            %ISNONNULLNORM |normSquared| above Zero * mu^2 * (1/2)|C|_F^2 (mu = metric entry scale).
            ct = obj.CoefficientsMatrix.';   % NumPy's row-major order for the lane kernel
            coeffNormSq = 0.5 * nuga.kernels.Utils.dot(ct, ct);
            mu = obj.BaseSpace.MetricEntryScale;
            tf = abs(normSquared) > obj.Tolerances.Zero * mu * mu * coeffNormSq;
        end

        function [outC, outL] = bracket(obj, aC, aL, bC, bL)
            %BRACKET Coefficients and generator of the Lie bracket [A, B] = skew(L_A*C_B - L_B*C_A).
            outC = nuga.QuadraticBivector.toExactSkewDense(aL * bC - bL * aC);
            outL = obj.BaseSpace.bivectorIsometryGeneratorFromCoefficientsMatrix(outC);
        end

        function r = isometryInverse(obj, rm)
            %ISOMETRYINVERSE Inverse of an isometry matrix: R' (Euclidean) or M^-1 * (M*R)'.
            sp = obj.BaseSpace;
            if sp.IsEuclidean
                r = rm.';
                return;
            end
            r = sp.MetricMatrixInverse * sp.getMetricWeightedColumnVectors(rm).';
        end

        function [u, s, v, rank, rel] = rankAndSvd(obj, a)
            %RANKANDSVD Full SVD a = u*diag(s)*v' (v, not v'), numerical rank and relative threshold.
            n = obj.Dimensions;
            [u, sm, v] = svd(a);
            s = sm(sub2ind(size(sm), 1:min(size(sm)), 1:min(size(sm)))).';
            rel = max(n * nuga.kernels.Utils.MACHINE_EPSILON, obj.Tolerances.Rank);
            if isempty(s)
                thr = 0.0;
            else
                thr = rel * s(1);
            end
            rank = sum(s > thr);
        end

        function r = computeSupportSolver(obj)
            %COMPUTESUPPORTSOLVER Pseudo-inverse of M*L^2, weighted back with M.
            n = obj.Dimensions;
            l = obj.GeneratorMatrix;
            ml2 = obj.BaseSpace.getMetricWeightedColumnVectors(l * l);
            [u, sm, v] = svd(ml2);
            s = sm(sub2ind(size(sm), 1:min(size(sm)), 1:min(size(sm)))).';
            if isempty(s)
                sMax = 0.0;
            else
                sMax = s(1);
            end
            thr = max(n * nuga.kernels.Utils.MACHINE_EPSILON, obj.Tolerances.Rank) * sMax;
            big = s > thr;
            f = zeros(size(s));
            f(big) = 1.0 ./ s(big);
            pinvm = v * (u.' .* f);
            r = obj.BaseSpace.getMetricWeightedColumnVectors(pinvm.').';
        end

        function r = computeSupportProjector(obj)
            %COMPUTESUPPORTPROJECTOR Projector onto the range of L along its kernel (M-orthogonal when possible).
            n = obj.Dimensions;
            l = obj.GeneratorMatrix;
            [~, ~, v, rank] = obj.rankAndSvd(l);
            if rank == 0
                r = zeros(n, n);
                return;
            end
            if rank == n
                r = eye(n);
                return;
            end
            kernel = v(:, rank + 1:end);
            mk = obj.BaseSpace.getMetricWeightedColumnVectors(kernel);
            gram = kernel.' * mk;
            gs = svd(gram);
            if gs(end) > sqrt(nuga.kernels.Utils.MACHINE_EPSILON) * obj.BaseSpace.MetricEntryScale
                r = eye(n) - kernel * (gram \ mk.');
                return;
            end
            if isempty(obj.SupportSolverCache)
                obj.SupportSolverCache = obj.computeSupportSolver();
            end
            r = l * obj.SupportSolverCache * l;
        end

        function r = computeRangeSolver(obj)
            %COMPUTERANGESOLVER Minimum-norm solver of L*x = y restricted to the range of L.
            n = obj.Dimensions;
            l = obj.GeneratorMatrix;
            [u, ~, ~, rank, rel] = obj.rankAndSvd(l);
            if rank == 0
                r = zeros(n, n);
                return;
            end
            ur = u(:, 1:rank);
            lu = l * ur;
            [u2, s2m, v2] = svd(lu, 'econ');
            s2 = s2m(sub2ind(size(s2m), 1:min(size(s2m)), 1:min(size(s2m)))).';
            thr = rel * s2(1);
            kept = s2 > thr;                                    % the singular values are in descending order
            pinvm = v2(:, kept) * (u2(:, kept).' ./ s2(kept));
            r = ur * pinvm;
        end
    end

    methods (Static, Hidden)
        function r = toExactSkewDense(m)
            %TOEXACTSKEWDENSE s = (1/2)(C_ij - C_ji) on the upper triangle, mirrored with a sign; zero diagonal.
            a = double(m);
            if ~ismatrix(a) || size(a, 1) ~= size(a, 2)
                error('nuga:ValueError', 'Bivector coefficient matrix must be square.');
            end
            s = triu(0.5 * (a - a.'), 1);
            r = s - s.';
        end

        function r = enforceSkewInPlace(a)
            %ENFORCESKEWINPLACE EnforceSkewSymmetryInPlace: returns toExactSkewDense(a) (MATLAB arrays are values).
            r = nuga.QuadraticBivector.toExactSkewDense(a);
        end

        function s = negativeHalfTraceOfProduct(a, b)
            %NEGATIVEHALFTRACEOFPRODUCT -(1/2) tr(A*B) with TwoProduct + Neumaier compensation.
            %   Terms a(i,j)*b(j,i) are taken column by column (C# order), each followed by its
            %   exact product error; bit-identical to NuGApy.
            x = a(:);              % a(i,j) in column-major order (j outer, i inner)
            bt = b.';
            y = bt(:);             % b(j,i) in the same order
            p = x .* y;
            sp = nuga.QuadraticBivector.SPLIT;
            xs = sp * x;
            xh = xs - (xs - x);
            xl = x - xh;
            ys = sp * y;
            yh = ys - (ys - y);
            yl = y - yh;
            e = ((xh .* yh - p) + xh .* yl + xl .* yh) + xl .* yl;
            e(~isfinite(e)) = 0.0;
            terms = zeros(2 * numel(p), 1);
            terms(1:2:end) = p;
            terms(2:2:end) = e;
            s = -0.5 * nuga.kernels.Utils.neumaierSum(terms);
        end

        function txt = formatG(x)
            %FORMATG Python's format(x, 'g') (inf, -inf, nan spelled as in Python).
            if isnan(x)
                txt = 'nan';
            elseif isinf(x)
                if x > 0
                    txt = 'inf';
                else
                    txt = '-inf';
                end
            else
                txt = sprintf('%g', x);
            end
        end

        function name = shortName(x)
            %SHORTNAME Class name without the package prefix (Python type(x).__name__).
            name = class(x);
            k = find(name == '.', 1, 'last');
            if ~isempty(k)
                name = name(k + 1:end);
            end
        end

        function v = toFloatVector(x)
            %TOFLOATVECTOR Column vector of doubles; nuga:TypeError for non-numeric input (Python float()).
            if ~(isnumeric(x) || islogical(x))
                error('nuga:TypeError', 'float() argument must be a string or a real number, not ''%s''', ...
                    nuga.QuadraticBivector.shortName(x));
            end
            v = nuga.kernels.Utils.asVector(x);
        end

        function s = toFloat(x)
            %TOFLOAT Python float(x): a real scalar, otherwise nuga:TypeError.
            if ~(isnumeric(x) || islogical(x)) || ~isscalar(x)
                error('nuga:TypeError', 'float() argument must be a string or a real number, not ''%s''', ...
                    nuga.QuadraticBivector.shortName(x));
            end
            s = double(x);
        end

        function requireBivectors(a, b, op)
            %REQUIREBIVECTORS nuga:TypeError unless both operands are bivectors.
            if ~isa(a, 'nuga.QuadraticBivector') || ~isa(b, 'nuga.QuadraticBivector')
                error('nuga:TypeError', 'unsupported operand type(s) for %s: ''%s'' and ''%s''', op, ...
                    nuga.QuadraticBivector.shortName(a), nuga.QuadraticBivector.shortName(b));
            end
        end
    end
end
