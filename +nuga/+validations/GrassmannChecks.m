classdef GrassmannChecks
    %GRASSMANNCHECKS Representation-independent reference data and contract checks (port of validations/grassmann_checks.py).
    %   Port of GrassmannSpaceAccuracyChecks.cs. Every expected value is computed from a
    %   nuga.validations.ReferenceMetricContext (the intended metric and a frame with F'MF = J),
    %   never from the code under test. The module functions are Static methods, the private
    %   ones (_decision, _bit_differs, _minor) Static Hidden, the constants Constant properties.
    %
    %   C# exception types map to Python ValueError (ArgumentException and its subclasses) and
    %   RuntimeError (InvalidOperationException); here to the identifiers nuga:ValueError and
    %   nuga:RuntimeError. ARGUMENT_EXCEPTION and INVALID_OPERATION_EXCEPTION are cells of
    %   identifiers that expectThrows compares with ME.identifier.
    %
    %   Porting notes
    %   - random is a nuga.validations.CsRandom; space methods get random.Generator.
    %   - Python tuples are multiple outputs: [c, l] = randomGenerator(...),
    %     [err, improper] = optimalFrameMapsError(...).
    %   - Eigenspace dictionaries are struct arrays (Eigenvalue, Subspace); blade-term
    %     dictionaries struct arrays (Indices 1-based, Value); plane cases a 1 x k cell of
    %     nuga.validations.PlaneCase; axis lists 1-based rows.
    %   - Python's "except MemoryError: raise" rethrows MATLAB:nomem here; every other error
    %     is an unmet expectation, as in Python.
    %   - nuga.validations.QuadraticChecks derives from this class and overrides the
    %     members whose quadratic-space text differs; an instance of either class can be
    %     stored and its Static methods called through it (evaluator property Chk).

    properties (Constant)
        MACHINE_EPSILON = 2.220446049250313e-16
        FACTORIZATION_CASE_COUNT = 5
        ARGUMENT_EXCEPTION = {'nuga:ValueError', 'nuga:LinAlgError', 'nuga:StatisticsError'} % Python (ValueError,) and its subclasses
        INVALID_OPERATION_EXCEPTION = {'nuga:RuntimeError', 'nuga:NotImplementedError'}  % Python (RuntimeError,) and its subclass
    end

    % =============================================================================================
    %  Reference implementations
    % =============================================================================================
    methods (Static)
        function result = referenceExp(a)
            %REFERENCEEXP exp(A) by scaling and squaring a Taylor series (||A*2^-s||_1 <= 1/2).
            a = double(a);
            n = size(a, 1);
            if n
                nrm = max(sum(abs(a), 1), [], 'includenan');
            else
                nrm = 0.0;
            end
            if nrm > 0.5
                if isinf(nrm)
                    error('nuga:OverflowError', 'cannot convert float infinity to integer');
                end
                squarings = ceil(log2(nrm / 0.5));
            else
                squarings = 0;
            end
            scaled = a / 2.0 ^ squarings;
            result = eye(n);
            term = eye(n);
            for k = 1:40
                term = term * scaled / k;
                result = result + term;
                if norm(term, 'fro') <= 1e-18 * norm(result, 'fro')
                    break;
                end
            end
            for t = 1:squarings
                result = result * result;
            end
        end

        function x = frobenius(a)
            %FROBENIUS Frobenius norm (2-norm for vectors).
            x = norm(double(a), 'fro');
        end

        function e = isometryError(reference, r)
            %ISOMETRYERROR ||R'MR - M||_F / (||M||_2 * max(1, ||R||_F^2)).
            m = reference.Metric;
            r = double(r);
            normSq = nuga.validations.GrassmannChecks.frobenius(r) ^ 2;
            e = nuga.validations.GrassmannChecks.frobenius(r.' * m * r - m) / (reference.MetricScale * max(1.0, normSq));
        end

        function h = referenceReflection(reference, w)
            %REFERENCEREFLECTION H(w) = I - 2*w*(Mw)'/(w'Mw); nuga:ValueError for a null normal.
            w = reshape(double(w), [], 1);
            mw = reference.Metric * w;
            q = w.' * mw;
            if q == 0.0
                error('nuga:ValueError', 'Reflection normal is null.');
            end
            h = eye(reference.Dimensions) - (2.0 / q) * (w * mw.');
        end

        function c = randomSkew(random, n, frobeniusNorm)
            %RANDOMSKEW Skew matrix with upper entries uniform in [-1, 1) (column order), scaled to a Frobenius norm.
            c = zeros(n, n);
            for j = 2:n
                for i = 1:j - 1
                    x = 2.0 * random.nextDouble() - 1.0;
                    c(i, j) = x;
                    c(j, i) = -x;
                end
            end
            nrm = nuga.validations.GrassmannChecks.frobenius(c);
            if nrm > 0.0
                c = c * (frobeniusNorm / nrm);
            end
        end

        function a = randomDense(random, rows, columns)
            %RANDOMDENSE rows x columns matrix, entries uniform in [-1, 1) drawn column by column.
            a = zeros(rows, columns);
            for j = 1:columns
                for i = 1:rows
                    a(i, j) = 2.0 * random.nextDouble() - 1.0;
                end
            end
        end

        function v = randomVector(random, n)
            %RANDOMVECTOR Column of n entries uniform in [-1, 1).
            v = zeros(n, 1);
            for i = 1:n
                v(i) = 2.0 * random.nextDouble() - 1.0;
            end
        end

        function q = randomOrthonormalColumns(random, n, k)
            %RANDOMORTHONORMALCOLUMNS Q factor (reduced QR) of a random n x k matrix.
            if k == 0
                q = zeros(n, 0);
                return;
            end
            [q, ~] = qr(nuga.validations.GrassmannChecks.randomDense(random, n, k), 'econ');
            q = q(:, 1:k);
        end

        function values = randomWideRangeArray(random, n)
            %RANDOMWIDERANGEARRAY Random signs times (0.5 + u) * 10^(16u' - 8): magnitudes over 16 decades.
            values = zeros(n, 1);
            for i = 1:n
                if random.next(2) == 0
                    sgn = -1.0;
                else
                    sgn = 1.0;
                end
                mantissa = 0.5 + random.nextDouble();
                exponent = 16.0 * random.nextDouble() - 8.0;
                values(i) = sgn * mantissa * 10.0 ^ exponent;
            end
        end

        function [c, l] = randomGenerator(reference, random, targetNorm)
            %RANDOMGENERATOR (C, L = C*M) with C skew and ||C||_F = targetNorm/||M||_2.
            c = nuga.validations.GrassmannChecks.randomSkew(random, reference.Dimensions, targetNorm / reference.MetricScale);
            l = c * reference.Metric;
        end

        function w = randomSignedNormal(reference, random, sgn, ratio)
            %RANDOMSIGNEDNORMAL A normal w with sign(w'Mw) = sgn and |w'Mw| >= ratio*|w|*|Mw| (200 draws, then a frame axis).
            if sgn > 0
                axes = reference.PositiveAxes;
            else
                axes = reference.NegativeAxes;
            end
            if isempty(axes)
                error('nuga:RuntimeError', 'The metric has no direction of the requested sign.');
            end
            n = reference.Dimensions;
            y = zeros(n, 1);
            for it = 1:200
                for i = 1:n
                    if reference.Signs(i) == sgn
                        bias = 1.5;
                    else
                        bias = 0.5;
                    end
                    y(i) = bias * (2.0 * random.nextDouble() - 1.0);
                end
                w = reference.Frame * y;
                mw = reference.Metric * w;
                q = w.' * mw;
                if sign(q) == sgn && abs(q) >= ratio * norm(w) * norm(mw)
                    return;
                end
            end
            w = reference.axis(axes(random.next(numel(axes)) + 1));
        end

        function w = randomNonNullNormal(reference, random, ratio)
            %RANDOMNONNULLNORMAL A non-null normal of a random available sign.
            if reference.Rank == 0
                error('nuga:RuntimeError', 'The metric has no non-null direction.');
            end
            if reference.PositiveCount == 0
                sgn = -1;
            elseif reference.NegativeCount == 0
                sgn = 1;
            elseif random.next(2) == 0
                sgn = 1;
            else
                sgn = -1;
            end
            w = nuga.validations.GrassmannChecks.randomSignedNormal(reference, random, sgn, ratio);
        end

        function result = randomReflectionProduct(reference, random, count, ratio)
            %RANDOMREFLECTIONPRODUCT Product of count reference reflections in random non-null normals.
            result = eye(reference.Dimensions);
            for t = 1:count
                w = nuga.validations.GrassmannChecks.randomNonNullNormal(reference, random, ratio);
                result = result * nuga.validations.GrassmannChecks.referenceReflection(reference, w);
            end
        end

        function m = signedPermutationIsometry(reference, random)
            %SIGNEDPERMUTATIONISOMETRY Random signed permutation inside each sign class (radical fixed), in user coordinates.
            n = reference.Dimensions;
            d = zeros(n, n);
            classes = {reference.PositiveAxes, reference.NegativeAxes};
            for c = 1:2
                axes = classes{c};
                permuted = random.shuffled(axes);
                for i = 1:numel(axes)
                    if random.next(2) == 0
                        d(permuted(i), axes(i)) = -1.0;
                    else
                        d(permuted(i), axes(i)) = 1.0;
                    end
                end
            end
            for z = reference.RadicalAxes
                d(z, z) = 1.0;
            end
            m = reference.fromCanonicalOperator(d);
        end

        function m = radicalScalingIsometry(reference)
            %RADICALSCALINGISOMETRY Scale the first radical axis by 2 (an isometry of a degenerate metric).
            if reference.RadicalCount == 0
                error('nuga:RuntimeError', 'The metric has no radical.');
            end
            d = eye(reference.Dimensions);
            z = reference.RadicalAxes(1);
            d(z, z) = 2.0;
            m = reference.fromCanonicalOperator(d);
        end

        function m = positiveNegativeFlipIsometry(reference, random)
            %POSITIVENEGATIVEFLIPISOMETRY Negate one positive and one negative axis (det +1, not in the exp image).
            d = eye(reference.Dimensions);
            a = reference.PositiveAxes(random.next(reference.PositiveCount) + 1);
            b = reference.NegativeAxes(random.next(reference.NegativeCount) + 1);
            d(a, a) = -1.0;
            d(b, b) = -1.0;
            m = reference.fromCanonicalOperator(d);
        end

        function m = negatedBoostIsometry(reference, random, rapidity)
            %NEGATEDBOOSTISOMETRY A negated boost times a (+,-) flip: det +1, outside the exp image.
            positive = random.shuffled(reference.PositiveAxes);
            positive = positive(1:min(2, end));
            negative = random.shuffled(reference.NegativeAxes);
            negative = negative(1:min(2, end));
            ch = cosh(rapidity);
            sh = sinh(rapidity);
            d = eye(reference.Dimensions);
            d(positive(1), positive(1)) = -ch;
            d(positive(1), negative(1)) = -sh;
            d(negative(1), positive(1)) = -sh;
            d(negative(1), negative(1)) = -ch;
            d(positive(2), positive(2)) = -1.0;
            d(negative(2), negative(2)) = -1.0;
            m = reference.fromCanonicalOperator(d);
        end

        function s = laneDot(a, b)
            %LANEDOT Sum a_i b_i in the documented kernel order (4 lanes, then the tail), as a plain loop.
            a = double(a(:));
            b = double(b(:));
            n = numel(a);
            if numel(b) ~= n
                error('nuga:ValueError', 'Vector lengths differ.');
            end
            l0 = 0.0;
            l1 = 0.0;
            l2 = 0.0;
            l3 = 0.0;
            i = 1;
            while i <= n - 3
                l0 = l0 + a(i) * b(i);
                l1 = l1 + a(i + 1) * b(i + 1);
                l2 = l2 + a(i + 2) * b(i + 2);
                l3 = l3 + a(i + 3) * b(i + 3);
                i = i + 4;
            end
            s = (l0 + l1) + (l2 + l3);
            while i <= n
                s = s + a(i) * b(i);
                i = i + 1;
            end
        end

        function e = expectThrows(exceptionTypes, action)
            %EXPECTTHROWS 1 if the throw expectation is not met (no error, or another identifier), else 0.
            %   exceptionTypes is a cell of identifiers (ARGUMENT_EXCEPTION, ...); action a function handle.
            try
                action();
                e = 1.0;
            catch ME
                nuga.validations.GrassmannChecks.rethrowIfMemory(ME);
                if any(strcmp(ME.identifier, exceptionTypes))
                    e = 0.0;
                else
                    e = 1.0;
                end
            end
        end
    end

    % =============================================================================================
    %  Exp image, isometry factorisation, input contracts, plane exponential branches
    % =============================================================================================
    methods (Static)
        function errors = expImageDecisionErrors(space, reference, random)
            %EXPIMAGEDECISIONERRORS Wrong isBivectorExp decisions on +-I, exp(L), reflections and their products.
            G = @nuga.validations.GrassmannChecks.decision;
            n = reference.Dimensions;
            p = reference.PositiveCount;
            q = reference.NegativeCount;
            r = reference.RadicalCount;
            identity = eye(n);
            errors = 0.0;

            errors = errors + G(space.isBivectorExp(identity), true);
            errors = errors + G(space.isBivectorExp(-identity), r == 0 && mod(p, 2) == 0 && mod(q, 2) == 0);

            if reference.Rank > 0
                [~, generator] = nuga.validations.GrassmannChecks.randomGenerator(reference, random, 0.5);
                errors = errors + G(space.isBivectorExp(nuga.validations.GrassmannChecks.referenceExp(generator)), true);
                w = nuga.validations.GrassmannChecks.randomNonNullNormal(reference, random, 0.25);
                errors = errors + G(space.isBivectorExp(nuga.validations.GrassmannChecks.referenceReflection(reference, w)), false);
            end

            if p >= 1
                product = nuga.validations.GrassmannChecks.signedReflectionPair(reference, random, 1, 1);
                errors = errors + G(space.isBivectorExp(product), true);
            end

            if q >= 1
                product = nuga.validations.GrassmannChecks.signedReflectionPair(reference, random, -1, -1);
                errors = errors + G(space.isBivectorExp(product), true);
            end

            if p >= 1 && q >= 1
                mixed = nuga.validations.GrassmannChecks.signedReflectionPair(reference, random, 1, -1);
                errors = errors + G(space.isBivectorExp(mixed), false);
                errors = errors + G(space.isBivectorExp(nuga.validations.GrassmannChecks.positiveNegativeFlipIsometry(reference, random)), false);
            end

            if p >= 2 && q >= 2
                errors = errors + G(space.isBivectorExp(nuga.validations.GrassmannChecks.negatedBoostIsometry(reference, random, 0.7)), false);
            end

            if r >= 1
                errors = errors + G(space.isBivectorExp(nuga.validations.GrassmannChecks.radicalScalingIsometry(reference)), false);
            end
        end

        function err = isometryFactorizationError(space, reference, random, caseIndex)
            %ISOMETRYFACTORIZATIONERROR similitudeFromIsometryMatrix on one of five isometry families (10 = error).
            %   caseIndex is taken modulo FACTORIZATION_CASE_COUNT (callers pass the 0-based trial).
            if reference.Rank == 0
                err = 0.0;
                return;
            end
            n = reference.Dimensions;
            caseNo = mod(caseIndex, nuga.validations.GrassmannChecks.FACTORIZATION_CASE_COUNT);
            nonRadical = [reference.PositiveAxes, reference.NegativeAxes];

            switch caseNo
                case 0
                    count = 1 + random.next(min(reference.Rank, n));
                    isometry = nuga.validations.GrassmannChecks.randomReflectionProduct(reference, random, count, 0.25);
                case 1
                    isometry = nuga.validations.GrassmannChecks.signedPermutationIsometry(reference, random);
                case 2
                    [~, l] = nuga.validations.GrassmannChecks.randomGenerator(reference, random, 3.0);
                    isometry = nuga.validations.GrassmannChecks.referenceExp(l);
                case 3
                    if reference.IsNonDegenerate
                        isometry = -eye(n);
                    else
                        isometry = eye(n);
                        for axisIndex = nonRadical
                            isometry = isometry * nuga.validations.GrassmannChecks.referenceReflection(reference, reference.axis(axisIndex));
                        end
                    end
                otherwise
                    isometry = eye(n);
                    for axisIndex = nonRadical
                        if random.next(2) == 0
                            isometry = isometry * nuga.validations.GrassmannChecks.referenceReflection(reference, reference.axis(axisIndex));
                        end
                    end
                    w = nuga.validations.GrassmannChecks.randomNonNullNormal(reference, random, 0.25);
                    isometry = isometry * nuga.validations.GrassmannChecks.referenceReflection(reference, w);
            end

            scale = 0.5 + 1.5 * random.nextDouble();
            F = @nuga.validations.GrassmannChecks.frobenius;
            try
                similitude = space.similitudeFromIsometryMatrix(isometry, scale);
                s = similitude.getSimilarityMatrix();
                err = F(s - scale * isometry) / (scale * max(1.0, F(isometry) ^ 2));
                err = err + abs(similitude.ScalingFactor - scale) / scale;
                count = size(similitude.ReflectionVectorsMatrix, 2);
                if mod(count, 2) == 0
                    parity = 1;
                else
                    parity = -1;
                end
                if parity ~= sign(det(isometry))
                    err = err + 1.0;
                end
                if count > n
                    err = err + 1.0;
                end
            catch ME
                nuga.validations.GrassmannChecks.rethrowIfMemory(ME);
                err = 10.0;
            end
        end

        function errors = factorizationContractErrors(space, reference)
            %FACTORIZATIONCONTRACTERRORS Degenerate metrics: radical scaling is an isometry, but not factorable (RuntimeError).
            if reference.RadicalCount == 0
                errors = 0.0;
                return;
            end
            INVALID = nuga.validations.GrassmannChecks.INVALID_OPERATION_EXCEPTION;
            T = @nuga.validations.GrassmannChecks.expectThrows;
            errors = 0.0;
            radicalScaling = nuga.validations.GrassmannChecks.radicalScalingIsometry(reference);
            minusIdentity = -eye(reference.Dimensions);
            if ~space.isIsometry(radicalScaling)
                errors = errors + 1.0;
            end
            errors = errors + T(INVALID, @() space.similitudeFromIsometryMatrix(radicalScaling, 1.0));
            errors = errors + T(INVALID, @() space.similitudeFromIsometryMatrix(minusIdentity, 1.0));
        end

        function errors = inputValidationErrors(space, reference, random)
            %INPUTVALIDATIONERRORS Unmet argument / state contracts of the space API (count).
            K = nuga.validations.GrassmannChecks();
            T = @nuga.validations.GrassmannChecks.expectThrows;
            n = reference.Dimensions;
            rank = reference.Rank;
            identity = eye(n);
            wrongSize = eye(n + 1);
            dense = K.randomDense(random, n, n);
            errors = 0.0;
            arg = K.ARGUMENT_EXCEPTION;

            if rank > 0
                errors = errors + T(arg, @() space.similitudeFromIsometryMatrix(dense, 1.0));
            end
            errors = errors + T(arg, @() space.similitudeFromIsometryMatrix(wrongSize, 1.0));
            errors = errors + T(arg, @() space.similitudeFromIsometryMatrix(identity, NaN));
            errors = errors + T(arg, @() space.similitudeFromIsometryMatrix(identity, Inf));

            withNan = eye(n);
            withNan(1, 1) = NaN;
            errors = errors + T(arg, @() space.similitudeFromIsometryMatrix(withNan, 1.0));

            if n >= 2
                errors = errors + T(arg, @() space.similitudeFromBivectorMatrix(dense));
            end
            errors = errors + T(arg, @() space.similitudeFromBivectorMatrix(zeros(n + 1, n + 1)));

            if rank > 0
                errors = errors + T(arg, @() space.similitudeFromSimilarityMatrix(dense));
            end
            errors = errors + T(arg, @() space.similitudeFromSimilarityMatrix(zeros(n, n)));
            if ~isnan(space.estimateSimilarityScale(zeros(n, n)))
                errors = errors + 1.0;
            end

            if n >= 2
                errors = errors + T(arg, @() space.bivectorSubspaceFromMatrix(dense));
                try
                    zero = space.bivectorSubspaceFromMatrix(zeros(n, n));
                    if ~(zero.Weight == 0.0 && zero.SubspaceDimensions == 2)
                        errors = errors + 1.0;
                    end
                catch ME
                    nuga.validations.GrassmannChecks.rethrowIfMemory(ME);
                    errors = errors + 1.0;
                end
            end

            if n >= 4
                nonSimple = zeros(n, n);
                nonSimple(1, 2) = 1.0;
                nonSimple(2, 1) = -1.0;
                nonSimple(3, 4) = 1.0;
                nonSimple(4, 3) = -1.0;
                errors = errors + T(arg, @() space.bivectorSubspaceFromMatrix(nonSimple));
            end

            errors = errors + T(arg, @() space.randomSimilitude(random.Generator, 0, 1.0));
            errors = errors + T(arg, @() space.randomSimilitude(random.Generator, n + 1, 1.0));
            if rank < n
                errors = errors + T(arg, @() space.randomSimilitude(random.Generator, rank + 1, 1.0));
            end

            if rank > 0
                normal = K.randomNonNullNormal(reference, random, 0.25);
                errors = errors + T(arg, @() space.bivectorFromRotorSimilitude(space.similitude(normal, 1.0)));
            end

            u = K.randomVector(random, n);
            longer = K.randomVector(random, n + 1);
            errors = errors + T(arg, @() space.innerProduct(u, longer));
            errors = errors + T(arg, @() space.distanceSquared(longer, u));

            try
                if space.isIsometry(wrongSize), errors = errors + 1.0; end
                if space.isSkewSymmetric(wrongSize), errors = errors + 1.0; end
                if space.isAntiIsometry(wrongSize), errors = errors + 1.0; end
            catch ME
                nuga.validations.GrassmannChecks.rethrowIfMemory(ME);
                errors = errors + 3.0;
            end

            if n >= 2
                vector = space.vector(K.randomVector(random, n));
                errors = errors + T(K.INVALID_OPERATION_EXCEPTION, @() space.similitudeFromBivector(vector, 1.0));
                v1 = K.randomVector(random, n);
                v2 = K.randomVector(random, n);
                plane = space.bivectorSubspace(v1, v2, 0.5);
                errors = errors + T(arg, @() space.similitudeFromBivector(plane, NaN));
            end

            nonSquare = K.randomDense(random, n, n + 1);
            errors = errors + T(arg, @() space.getGeneralizedEigenspaces(nonSquare));
            errors = errors + T(arg, @() space.getStandardEigenspaces(nonSquare));
            errors = errors + T(arg, @() space.getGeneralizedEigenspaces(withNan));
        end

        function cases = buildPlaneCases(reference, random)
            %BUILDPLANECASES The plane cases of every PlaneExponential branch the signature allows (1 x k cell of PlaneCase).
            cases = cell(1, 0);
            positive = random.shuffled(reference.PositiveAxes);
            negative = random.shuffled(reference.NegativeAxes);
            radical = random.shuffled(reference.RadicalAxes);
            nonRadical = random.shuffled([positive, negative]);
            epsilons = [1e-2, 1e-5, 1e-9];
            epsilon = epsilons(random.next(3) + 1);

            f = @(i) reference.axis(i);
            uniform = @(lo, hi) lo + (hi - lo) * random.nextDouble();
            P = @nuga.validations.PlaneCase;

            if numel(positive) >= 2
                cases{end + 1} = P('elliptic(+,+)', f(positive(1)), f(positive(2)), uniform(0.1, 3.1), true);
            end
            if numel(negative) >= 2
                cases{end + 1} = P('elliptic(-,-)', f(negative(1)), f(negative(2)), uniform(0.1, 3.1), true);
            end
            if ~isempty(positive) && ~isempty(negative)
                cases{end + 1} = P('hyperbolic', f(positive(1)), f(negative(1)), uniform(0.1, 4.0), true);
            end
            if numel(positive) >= 2 && ~isempty(negative)
                cases{end + 1} = P('parabolic', f(positive(1)), f(positive(2)) + f(negative(1)), uniform(0.1, 2.0), false);
                if random.next(2) == 0
                    sgn = -1.0;
                else
                    sgn = 1.0;
                end
                cases{end + 1} = P('near-parabolic', f(positive(1)), ...
                    f(positive(2)) + (1.0 + sgn * epsilon) * f(negative(1)), uniform(0.1, 2.0), false);
            end
            if numel(negative) >= 2 && ~isempty(positive)
                cases{end + 1} = P('parabolic(-)', f(negative(1)), f(negative(2)) + f(positive(1)), uniform(0.1, 2.0), false);
            end
            if numel(positive) >= 2 && numel(negative) >= 2
                cases{end + 1} = P('null', f(positive(1)) + f(negative(1)), f(positive(2)) + f(negative(2)), uniform(0.1, 2.0), false);
                cases{end + 1} = P('near-null', ...
                    f(positive(1)) + (1.0 - epsilon) * f(negative(1)), ...
                    f(positive(2)) + (1.0 + epsilon) * f(negative(2)), ...
                    uniform(0.1, 2.0), false);
            end
            if ~isempty(radical) && ~isempty(nonRadical)
                cases{end + 1} = P('radical', f(nonRadical(1)), f(radical(1)), uniform(0.1, 2.0), false);
            end
            if ~isempty(radical) && ~isempty(positive) && ~isempty(negative)
                cases{end + 1} = P('near-null(radical)', f(positive(1)) + (1.0 - epsilon) * f(negative(1)), ...
                    f(radical(1)), uniform(0.1, 2.0), false);
            end
            if numel(radical) >= 2
                cases{end + 1} = P('radical-radical', f(radical(1)), f(radical(2)), uniform(0.1, 2.0), false);
            end
        end

        function worst = planeExponentialBranchesError(space, reference, random)
            %PLANEEXPONENTIALBRANCHESERROR Worst relative error of similitudeFromBivector over the plane cases (10 = error).
            if reference.Dimensions < 2
                worst = 0.0;
                return;
            end
            F = @nuga.validations.GrassmannChecks.frobenius;
            scale = 1.25;
            worst = 0.0;
            cases = nuga.validations.GrassmannChecks.buildPlaneCases(reference, random);
            for t = 1:numel(cases)
                pc = cases{t};
                try
                    initial = space.bivectorSubspace(pc.U, pc.V, 1.0);
                    basis = initial.BasisMatrix;
                    a = basis(:, 1);
                    b = basis(:, 2);
                    ma = reference.Metric * a;
                    mb = reference.Metric * b;
                    dt = (a.' * ma) * (b.' * mb) - (a.' * mb) ^ 2;
                    if pc.AngleWeighted && abs(dt) > 1e-6 * reference.MetricScale ^ 2
                        weight = pc.Parameter / sqrt(abs(dt));
                    else
                        weight = pc.Parameter / reference.MetricScale;
                    end

                    plane = space.subspace(basis, weight, true);
                    similitude = space.similitudeFromBivector(plane, scale);
                    r = similitude.getSimilarityMatrix();

                    pa = plane.BasisMatrix(:, 1);
                    pb = plane.BasisMatrix(:, 2);
                    c = plane.Weight * (pa * pb.' - pb * pa.');
                    expected = nuga.validations.GrassmannChecks.referenceExp(c * reference.Metric);

                    err = F(r - scale * expected) / (scale * max(1.0, F(expected)));
                    err = err + abs(similitude.ScalingFactor - scale) / scale;
                    worst = max(worst, err);
                catch ME
                    nuga.validations.GrassmannChecks.rethrowIfMemory(ME);
                    worst = max(worst, 10.0);
                end
            end
        end

        function e = bladeTermsError(space, random, grade)
            %BLADETERMSERROR space.subspace(blade terms) must reproduce the Plucker coordinates of a random grade-k blade.
            n = space.Dimensions;
            if grade < 0 || grade > n
                error('nuga:ValueError', 'grade');
            end
            if random.next(2) == 0
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            weight = sgn * (0.5 + 1.5 * random.nextDouble());
            basis = nuga.validations.GrassmannChecks.randomDense(random, n, grade);

            indexSets = nuga.validations.GrassmannChecks.indexCombinations(n, grade);
            count = size(indexSets, 1);
            terms = struct('Indices', cell(1, count), 'Value', cell(1, count));
            expected = zeros(count, 1);
            for t = 1:count
                s = indexSets(t, :);
                value = weight * nuga.validations.GrassmannChecks.minor(basis, s);
                terms(t).Indices = s;
                terms(t).Value = value;
                expected(t) = value;
            end
            maxExpected = 0.0;
            if count
                maxExpected = nuga.validations.GrassmannChecks.pyMax(abs(expected(1)), abs(expected(2:end)));
            end

            try
                subspace = space.subspace(terms);
                if subspace.SubspaceDimensions ~= grade
                    e = 1.0;
                    return;
                end
                resultBasis = subspace.BasisMatrix;
                worst = 0.0;
                for t = 1:count
                    actual = subspace.Weight * nuga.validations.GrassmannChecks.minor(resultBasis, indexSets(t, :));
                    worst = max(worst, abs(actual - expected(t)));
                end
                e = worst / nuga.validations.GrassmannChecks.pyMax(maxExpected, 5e-324);
            catch ME
                nuga.validations.GrassmannChecks.rethrowIfMemory(ME);
                e = 10.0;
            end
        end

        function mismatches = kernelDeterminismMismatches(space, applyMetricExactly, random)
            %KERNELDETERMINISMMISMATCHES Bit mismatches of the metric products against laneDot (documented lane order).
            W = @nuga.validations.GrassmannChecks.randomWideRangeArray;
            B = @nuga.validations.GrassmannChecks.bitDiffers;
            L = @nuga.validations.GrassmannChecks.laneDot;
            n = space.Dimensions;
            u = W(random, n);
            v = W(random, n);

            mismatches = 0.0;
            mismatches = mismatches + B(space.innerProduct(u, v), L(u, applyMetricExactly(v)));
            mismatches = mismatches + B(space.normSquared(v), L(v, applyMetricExactly(v)));
            w = u - v;
            mismatches = mismatches + B(space.distanceSquared(u, v), L(w, applyMetricExactly(w)));

            k = min(n, 4);
            columns = cell(1, k);
            for i = 1:k
                columns{i} = W(random, n);
            end
            if k
                basis = [columns{:}];
            else
                basis = zeros(n, 0);
            end
            gram = space.getMetricGramMatrix(basis);
            for i = 1:k
                weighted = applyMetricExactly(columns{i});
                for j = 1:i
                    e = L(weighted, columns{j});
                    mismatches = mismatches + B(gram(i, j), e);
                    mismatches = mismatches + B(gram(j, i), e);
                end
            end
        end

        function err = randomGeneratorsError(space, reference, random)
            %RANDOMGENERATORSERROR Contracts of the random generators (skew, orthogonal, randomSimilitude); 10 = error.
            F = @nuga.validations.GrassmannChecks.frobenius;
            I = @nuga.validations.GrassmannChecks.isometryError;
            try
                err = 0.0;
                l = space.randomBivectorMatrix(random.Generator);
                ml = reference.Metric * l;
                err = err + F(ml + ml.') / (reference.MetricScale * nuga.validations.GrassmannChecks.pyMax(F(l), 5e-324));
                if ~space.isSkewSymmetric(l), err = err + 1.0; end

                r1 = space.randomOrthonormalMatrix(random.Generator);
                err = err + I(reference, r1) + double(~space.isIsometry(r1));
                r0 = space.randomOrthonormalMatrix();
                err = err + I(reference, r0) + double(~space.isIsometry(r0));

                if reference.Rank > 0
                    scale = 1.5;
                    k = 1 + random.next(reference.Rank);
                    similitude = space.randomSimilitude(random.Generator, k, scale);
                    err = err + I(reference, similitude.getSimilarityMatrix() / scale);
                    if size(similitude.ReflectionVectorsMatrix, 2) ~= k, err = err + 1.0; end
                    err = err + abs(similitude.ScalingFactor - scale) / scale;
                end

                coefficients = space.randomBivector(random.Generator).CoefficientsMatrix;
                if F(coefficients + coefficients.') ~= 0.0, err = err + 1.0; end
            catch ME
                nuga.validations.GrassmannChecks.rethrowIfMemory(ME);
                err = 10.0;
            end
        end

        function [err, improper] = optimalFrameMapsError(space, reference, random, euclideanRotation, euclideanIsometry)
            %OPTIMALFRAMEMAPSERROR Fit errors of the optimal frame rotation / isometry maps, and the improper-rotation rate.
            %   euclideanRotation / euclideanIsometry: function handles (the GAFL
            %   GetOptimalEuclideanFrame*Matrix extensions). [10, 1] on an error.
            if ~reference.IsNonDegenerate || reference.Dimensions < 2
                err = 0.0;
                improper = 0.0;
                return;
            end
            n = reference.Dimensions;
            k = min(n, 4);
            try
                a = nuga.validations.GrassmannChecks.randomDense(random, n, k);
                [~, l] = nuga.validations.GrassmannChecks.randomGenerator(reference, random, 0.3);
                b = nuga.validations.GrassmannChecks.referenceExp(l) * a;
                if random.next(2) == 0
                    pick = 1;
                else
                    pick = 3;
                end
                count = bitor(min(reference.Rank, pick), 1);
                reflections = nuga.validations.GrassmannChecks.randomReflectionProduct(reference, random, count, 0.5);
                bImproper = reflections * a;

                F = @nuga.validations.GrassmannChecks.frobenius;
                fit = @(x, target) nuga.validations.GrassmannChecks.isometryError(reference, x) + F(x * a - target) / max(1.0, F(target));

                rotation = euclideanRotation(a, b);
                rotationNewton = space.getOptimalFrameRotationMatrix(a, b);
                isometry = euclideanIsometry(a, bImproper);
                isometryNewton = space.getOptimalFrameIsometryMatrix(a, bImproper);

                err = fit(rotation, b) + fit(rotationNewton, b) + fit(isometry, bImproper) + fit(isometryNewton, bImproper);
                improper = 0.5 * double(~(det(rotation) > 0.0)) + 0.5 * double(~(det(rotationNewton) > 0.0));
            catch ME
                nuga.validations.GrassmannChecks.rethrowIfMemory(ME);
                err = 10.0;
                improper = 1.0;
            end
        end
    end

    % =============================================================================================
    %  Eigenspace checks (metric independent)
    % =============================================================================================
    methods (Static)
        function m = defectiveMap(random, n)
            %DEFECTIVEMAP Q*J*Q': a 2x2 Jordan block at 0.5, then the distinct eigenvalues 2, 3, ...; Q random orthogonal.
            j = zeros(n, n);
            j(1, 1) = 0.5;
            if n >= 2
                j(2, 2) = 0.5;
                j(1, 2) = 1.0;
            end
            for i = 2:n - 1
                j(i + 1, i + 1) = i;
            end
            [q, ~] = qr(nuga.validations.GrassmannChecks.randomDense(random, n, n));
            m = q * j * q.';
        end

        function d = eigenspaceDimensionAt(eigenspaces, lam)
            %EIGENSPACEDIMENSIONAT Total dimension of the eigenspaces whose eigenvalue is within 1e-6 of lam.
            d = 0;
            for t = 1:numel(eigenspaces)
                if abs(eigenspaces(t).Eigenvalue - lam) <= 1e-6
                    d = d + eigenspaces(t).Subspace.SubspaceDimensions;
                end
            end
        end

        function err = generalizedEigenspaceError(a, eigenspaces)
            %GENERALIZEDEIGENSPACEERROR Structure + invariance residual of generalized eigenspaces (struct array).
            F = @nuga.validations.GrassmannChecks.frobenius;
            a = double(a);
            n = size(a, 1);
            aNorm = nuga.validations.GrassmannChecks.pyMax(F(a), 5e-324);
            err = double(isempty(eigenspaces));
            total = 0;
            for t = 1:numel(eigenspaces)
                subspace = eigenspaces(t).Subspace;
                k = subspace.SubspaceDimensions;
                if k < 1
                    err = err + 1.0;
                    continue;
                end
                total = total + k;
                basis = subspace.BasisMatrix;
                ab = a * basis;
                err = err + F(ab - basis * (nuga.kernels.Utils.pinv(basis) * ab)) / (aNorm * F(basis));
            end
            if total ~= n
                err = err + 1.0;
            end
        end

        function err = standardEigenspaceError(a, eigenspaces)
            %STANDARDEIGENSPACEERROR Structure + eigen-residual of standard eigenspaces (complex pairs via (A - aI)^2 + b^2).
            F = @nuga.validations.GrassmannChecks.frobenius;
            a = double(a);
            n = size(a, 1);
            aNorm = nuga.validations.GrassmannChecks.pyMax(F(a), 5e-324);
            identity = eye(n);
            err = double(isempty(eigenspaces));
            total = 0;
            for t = 1:numel(eigenspaces)
                lam = complex(eigenspaces(t).Eigenvalue);
                subspace = eigenspaces(t).Subspace;
                k = subspace.SubspaceDimensions;
                basis = subspace.BasisMatrix;
                if k < 1 || F(basis) == 0.0
                    err = err + 1.0;
                    continue;
                end
                total = total + k;
                shifted = a - real(lam) * identity;
                shiftedBasis = shifted * basis;
                if imag(lam) == 0.0
                    residual = F(shiftedBasis) / aNorm;
                else
                    residual = F(shifted * shiftedBasis + imag(lam) ^ 2 * basis) / (aNorm * aNorm);
                end
                err = err + residual / F(basis);
            end
            if total > n
                err = err + 1.0;
            end
        end
    end

    % =============================================================================================
    %  Private helpers
    % =============================================================================================
    methods (Static, Hidden)
        function d = decision(actual, expected)
            %DECISION 0 when two decisions agree, 1 otherwise (Python _decision).
            if logical(actual) == logical(expected)
                d = 0.0;
            else
                d = 1.0;
            end
        end

        function d = bitDiffers(actual, expected)
            %BITDIFFERS 0 when two doubles are equal or both NaN, 1 otherwise (Python _bit_differs).
            if actual == expected || (isnan(actual) && isnan(expected))
                d = 0.0;
            else
                d = 1.0;
            end
        end

        function x = minor(basis, rows)
            %MINOR det(basis(rows, :)); 1 for no rows (Python _minor).
            if isempty(rows)
                x = 1.0;
                return;
            end
            x = det(basis(rows, :));
        end

        function m = pyMax(varargin)
            %PYMAX Python built-in max over the arguments (array arguments are expanded): NaN wins only in front.
            values = cellfun(@(x) reshape(double(x), 1, []), varargin, 'UniformOutput', false);
            values = [values{:}];
            m = values(1);
            for i = 2:numel(values)
                if values(i) > m
                    m = values(i);
                end
            end
        end

        function c = indexCombinations(n, k)
            %INDEXCOMBINATIONS 1-based k-subsets of 1..n as rows, lexicographic (itertools.combinations); one empty row for k = 0.
            if k == 0
                c = zeros(1, 0);
            elseif k > n
                c = zeros(0, k);
            elseif n == 1
                c = 1;
            else
                c = nchoosek(1:n, k);
            end
        end

        function rethrowIfMemory(ME)
            %RETHROWIFMEMORY Rethrow out-of-memory errors (Python "except MemoryError: raise").
            if any(strcmp(ME.identifier, {'MATLAB:nomem', 'MATLAB:array:SizeLimitExceeded'}))
                rethrow(ME);
            end
        end

        function product = signedReflectionPair(reference, random, firstSign, secondSign)
            %SIGNEDREFLECTIONPAIR H(w1)*H(w2) with sign(wi'Mwi) = the given signs (drawn in that order).
            w1 = nuga.validations.GrassmannChecks.randomSignedNormal(reference, random, firstSign, 0.25);
            h1 = nuga.validations.GrassmannChecks.referenceReflection(reference, w1);
            w2 = nuga.validations.GrassmannChecks.randomSignedNormal(reference, random, secondSign, 0.25);
            h2 = nuga.validations.GrassmannChecks.referenceReflection(reference, w2);
            product = h1 * h2;
        end
    end
end
