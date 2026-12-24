classdef QuadraticSubspaceSuite < handle
    %QUADRATICSUBSPACESUITE Generic reference suite of the quadratic subspace evaluators.
    %   Port of validations/quadratic_subspace_suite.py (C# QuadraticSubspaceAccuracyEvaluator),
    %   run by every *SubspaceAccuracyEvaluator wrapper (Euclidean, Canonical, Sylvester, Witt).
    %   Every result is compared with an independent model: Plucker coordinates
    %   (nuga.validations.ReferenceSubspace) and the reference metric M of a
    %   nuga.validations.ReferenceMetricContext. Result-line names and formulas follow the C# text.
    %
    %   suite = nuga.validations.QuadraticSubspaceSuite(space, reference, random, trials, printResults)
    %   suite.runAll()
    %
    %   random is the evaluator's nuga.validations.CsRandom; printResults is a function handle
    %   @(name, stats) called once per result line (an evaluator's printResults).
    %
    %   Porting notes
    %   - The module constants are Constant properties (CONSTRUCTED_ANGLES is a row, so that
    %     "for theta = CONSTRUCTED_ANGLES" iterates the angles); the module functions (guard,
    %     decision, angleError, relative, fro, l2, concat, column, columns, detValue, spanError,
    %     zeroBladeError, sameBlade) are Static methods.
    %   - Axis and column positions are 1-based: columns(m, start, count) takes a 1-based start,
    %     frameColumns takes 1-based axes, randomSubset returns elements of its pool.
    %   - Python None is []: referenceProjector returns [] (with the conditioning) when the
    %     reference Gram matrix is too ill-conditioned; nullVectorOrDefault returns [] when the
    %     metric has neither a null nor a radical direction.
    %   - Python's builtin max (NaN kept when it comes first) is reproduced where the suite
    %     uses it.

    properties (Constant)
        FAILURE_SCORE = 10.0                % score of a check that throws or is not finite
        MAX_REFERENCE_CONDITIONING = 1e4    % largest cond(Q'MQ) for which the reference projector is built
        CONSTRUCTED_ANGLES = [1e-12, 1e-9, 1e-6, 1e-3, 0.1, 0.7, 1.3]   % angles of the constructed pairs (row)
        ANGLE_FLOOR = 1e-8                  % floor of the relative angle errors
    end

    properties (Constant, Hidden)
        EPS = 5e-324                        % Python _EPS (smallest subnormal)
        % Identifiers accepted by expect_throws(ValueError / RuntimeError / ZeroDivisionError, ...):
        % Python's except clause also catches the subclasses (numpy LinAlgError is a ValueError,
        % NotImplementedError a RuntimeError).
        VALUE_ERRORS = {'nuga:ValueError', 'nuga:LinAlgError'}
        RUNTIME_ERRORS = {'nuga:RuntimeError', 'nuga:NotImplementedError'}
        ZERO_DIVISION_ERRORS = {'nuga:ZeroDivisionError'}
    end

    properties (SetAccess = protected)
        Trials                              % max(1, trials)
    end

    properties (SetAccess = protected, Hidden)
        Space                               % the quadratic space under test (Python _space)
        Reference                           % nuga.validations.ReferenceMetricContext (Python _reference)
        Random                              % nuga.validations.CsRandom (Python _random)
        Print                               % function handle @(name, stats) (Python _print)
    end

    properties (Dependent)
        N                                   % space dimension
        M                                   % reference metric matrix
        MetricNorm                          % max(||M||_2, 5e-324)
        HeavyTrials                         % max(1, min(Trials, 200))
    end

    methods
        function obj = QuadraticSubspaceSuite(space, reference, random, trials, printResults)
            %QUADRATICSUBSPACESUITE Suite of a space, its reference metric, a CsRandom, a trial count and a print handle.
            if reference.Dimensions ~= space.Dimensions
                error('nuga:ValueError', 'The reference metric must have the dimensions of the space.');
            end
            obj.Space = space;
            obj.Reference = reference;
            obj.Random = random;
            obj.Trials = max(1, fix(double(trials)));
            obj.Print = printResults;
        end

        % ------------------------------------------------------------------ properties
        function n = get.N(obj)
            n = obj.Space.Dimensions;
        end

        function m = get.M(obj)
            m = obj.Reference.Metric;
        end

        function x = get.MetricNorm(obj)
            x = nuga.validations.GrassmannChecks.pyMax(obj.Reference.MetricNorm, nuga.validations.QuadraticSubspaceSuite.EPS);
        end

        function t = get.HeavyTrials(obj)
            t = max(1, min(obj.Trials, 200));
        end

        function runAll(obj)
            %RUNALL Run every reference benchmark, in the C# order.
            obj.runConstructorReference();
            obj.runPluckerDictionaryReference();
            obj.runMetricScalarsReference();
            obj.runSignatureRules();
            obj.runCrossMatrixKernels();
            obj.runProjectorReference();
            obj.runOutermorphismReference();
            obj.runInvolutionSigns();
            obj.runOuterProductReference();
            obj.runContractionReference();
            obj.runDualityReference();
            obj.runComplementReference();
            obj.runInverseReference();
            obj.runGaExpReference();
            obj.runSetOperationsReference();
            obj.runAdditionReference();
            obj.runFactorizationReference();
            obj.runOrientationAndIncidenceReference();
            obj.runChordalDistanceReference();
            obj.runPrincipalAnglesReference();
            obj.runSlerpReference();
            obj.runKarcherMeanReference();
            obj.runVolumeContractionReference();
            obj.runDecomposeReference();
            obj.runLeastSquaresReference();
        end

        % ------------------------------------------------------------------ random draws
        function s = randomSign(obj)
            %RANDOMSIGN -1 or +1 with equal probability.
            if obj.Random.next(2) == 0
                s = -1.0;
            else
                s = 1.0;
            end
        end

        function w = randomWeight(obj)
            %RANDOMWEIGHT A random sign times a magnitude in [0.5, 2).
            w = obj.randomSign() * (0.5 + 1.5 * obj.Random.nextDouble());
        end

        function m = randomMatrix(obj, rows, cols)
            %RANDOMMATRIX rows x cols matrix with entries uniform in [-1, 1).
            m = nuga.validations.QuadraticChecks.randomDense(obj.Random, rows, cols);
        end

        function v = randomVector(obj)
            %RANDOMVECTOR N x 1 vector with entries uniform in [-1, 1).
            v = nuga.validations.QuadraticChecks.randomVector(obj.Random, obj.N);
        end

        function q = orthonormalColumns(obj, k)
            %ORTHONORMALCOLUMNS N x k matrix with random orthonormal columns.
            q = nuga.validations.QuadraticChecks.randomOrthonormalColumns(obj.Random, obj.N, k);
        end

        function b = randomBlade(obj, k, weight)
            %RANDOMBLADE Blade of grade k spanned by random columns; weight [] draws randomWeight().
            if nargin < 3 || isempty(weight)
                weight = obj.randomWeight();
            end
            if k == 0
                b = obj.Space.scalar(weight);
            else
                b = obj.Space.subspace(obj.randomMatrix(obj.N, k), weight);
            end
        end

        function b = unitBasisBlade(obj, k, weight)
            %UNITBASISBLADE Blade of grade k with a random orthonormal basis (assumeOrthonormal) and a weight.
            if k == 0
                b = obj.Space.scalar(weight);
                return;
            end
            b = obj.Space.subspace(obj.orthonormalColumns(k), weight, true);
        end

        function q = randomRotation(obj, k)
            %RANDOMROTATION k x k rotation (Q factor of a random matrix, det > 0).
            if k == 0
                q = zeros(0, 0);
                return;
            end
            [q, ~] = qr(obj.randomMatrix(k, k));
            if nuga.validations.ReferenceSubspace.determinant(q) < 0.0
                q(:, 1) = -q(:, 1);
            end
        end

        function out = randomSubset(obj, pool, count)
            %RANDOMSUBSET count elements of pool in a random order (row).
            pool = reshape(pool, 1, []);
            keys = zeros(1, numel(pool));
            for i = 1:numel(pool)
                keys(i) = obj.Random.next();
            end
            [~, order] = sort(keys);
            out = pool(order(1:min(count, numel(order))));
        end

        function result = frameColumns(obj, axisList)
            %FRAMECOLUMNS The reference frame columns of the 1-based axes axisList.
            result = zeros(obj.N, numel(axisList));
            for c = 1:numel(axisList)
                result(:, c) = obj.Reference.axis(axisList(c));
            end
        end

        function v = orthogonalUnitVector(obj, q)
            %ORTHOGONALUNITVECTOR A random unit vector Euclidean-orthogonal to the orthonormal columns q.
            for attempt = 1:8 %#ok<FXUP>
                v = obj.randomVector();
                if size(q, 2) > 0
                    v = v - q * (q.' * v);
                    v = v - q * (q.' * v);
                end
                nrm = nuga.validations.QuadraticSubspaceSuite.l2(v);
                if nrm > 1e-3
                    v = v / nrm;
                    return;
                end
            end
            error('nuga:RuntimeError', 'No orthogonal direction found.');
        end

        % ------------------------------------------------------------------ references
        function b = loweredBlade(obj, s)
            %LOWEREDBLADE Plucker coordinates of the blade with basis M*Q (the metric applied).
            if s.SubspaceDimensions == 0
                b = nuga.validations.ReferenceSubspace.blade(s);
            else
                b = nuga.validations.ReferenceSubspace.blade(obj.M * s.BasisMatrix, s.Weight);
            end
        end

        function g = referenceGram(obj, q)
            %REFERENCEGRAM Q'*M*Q.
            g = q.' * obj.M * q;
        end

        function d = referenceGramDeterminant(obj, q)
            %REFERENCEGRAMDETERMINANT det(Q'*M*Q) (1 for no columns).
            if size(q, 2) == 0
                d = 1.0;
            else
                d = nuga.validations.ReferenceSubspace.determinant(obj.referenceGram(q));
            end
        end

        function s = gramScale(obj, k)
            %GRAMSCALE MetricNorm^k.
            s = obj.MetricNorm ^ k;
        end

        function [p, conditioning] = referenceProjector(obj, q)
            %REFERENCEPROJECTOR [P, cond]: P = Q*G^-1*Q'*M, or [] when cond(G) > MAX_REFERENCE_CONDITIONING.
            if size(q, 2) == 0
                p = zeros(obj.N, obj.N);
                conditioning = 1.0;
                return;
            end
            g = obj.referenceGram(q);
            conditioning = nuga.validations.ReferenceSubspace.conditionNumber(g);
            if ~(conditioning <= nuga.validations.QuadraticSubspaceSuite.MAX_REFERENCE_CONDITIONING)
                p = [];
                return;
            end
            p = q * inv(g) * (q.' * obj.M); %#ok<MINV>
        end

        function v = nullVectorOrDefault(obj)
            %NULLVECTORORDEFAULT A null vector (positive + negative axis), else a radical axis, else [].
            r = obj.Reference;
            if ~isempty(r.PositiveAxes) && ~isempty(r.NegativeAxes)
                v = r.axis(r.PositiveAxes(1)) + r.axis(r.NegativeAxes(1));
            elseif ~isempty(r.RadicalAxes)
                v = r.axis(r.RadicalAxes(1));
            else
                v = [];
            end
        end

        function r = wedge(obj, a, b)
            %WEDGE Reference outer product of the blades a and b.
            ga = a.SubspaceDimensions;
            gb = b.SubspaceDimensions;
            if ga + gb > obj.N
                r = nuga.validations.ReferenceSubspace.ZERO;
                return;
            end
            if ga == 0
                r = nuga.validations.ReferenceSubspace.blade(b).scale(a.Weight);
                return;
            end
            if gb == 0
                r = nuga.validations.ReferenceSubspace.blade(a).scale(b.Weight);
                return;
            end
            r = nuga.validations.ReferenceSubspace.blade(nuga.validations.QuadraticSubspaceSuite.concat(obj.N, a.BasisMatrix, b.BasisMatrix), a.Weight * b.Weight);
        end

        function r = wedgeWithColumns(obj, b, cols, columnsWeight)
            %WEDGEWITHCOLUMNS Reference outer product of the blade b with the columns cols (weight columnsWeight).
            cols = reshape(cols, obj.N, []);
            if b.SubspaceDimensions == 0
                if size(cols, 2) == 0
                    r = nuga.validations.ReferenceBlade(0, b.Weight * columnsWeight);
                    return;
                end
                r = nuga.validations.ReferenceSubspace.blade(cols, b.Weight * columnsWeight);
                return;
            end
            r = nuga.validations.ReferenceSubspace.blade(nuga.validations.QuadraticSubspaceSuite.concat(obj.N, b.BasisMatrix, cols), b.Weight * columnsWeight);
        end

        % ============================================================================================
        function runConstructorReference(obj)
            %RUNCONSTRUCTORREFERENCE Constructor Plucker coordinates, QR structure and contracts.
            n = obj.N;
            rnd = obj.Random;
            values = nuga.validations.DataStatistics();
            structure = nuga.validations.DataStatistics();
            for trial = 0:obj.HeavyTrials - 1
                k = rnd.nextIn(1, n + 1);
                basis = obj.randomMatrix(n, k);
                if k >= 2 && mod(trial, 4) == 0
                    for i = 1:n
                        basis(i, k) = basis(i, 1) + 1e-4 * (2.0 * rnd.nextDouble() - 1.0);
                    end
                end
                weight = obj.randomSign() * 10.0 ^ (6.0 * rnd.nextDouble() - 3.0);
                hadamard = abs(weight);
                for j = 1:k
                    hadamard = hadamard * nuga.validations.QuadraticSubspaceSuite.l2(basis(:, j));
                end
                expected = nuga.validations.ReferenceSubspace.blade(basis, weight);
                values.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(obj.Space.subspace(basis, weight)), expected, hadamard)));
                structure.add(nuga.validations.QuadraticSubspaceSuite.guard(@structureError));
            end
            obj.Print('Constructor: Plücker coordinates = w·det(B[S,:]) (relative to w·Π‖bⱼ‖, cond(B) up to ~1e4)', values);
            obj.Print('Constructor: B = Q·R with QᵀQ = I, R upper triangular, diag(R) > 0', structure);

            contracts = nuga.validations.DataStatistics();
            errors = 0.0;
            nanBasis = obj.randomMatrix(n, 1);
            nanBasis(1, 1) = NaN;
            errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() obj.Space.subspace(nanBasis));
            infBasis = obj.randomMatrix(n, 1);
            infBasis(n, 1) = Inf;
            errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() obj.Space.subspace(infBasis));
            errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() obj.Space.subspace(obj.randomMatrix(n + 1, 1)));
            errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() obj.Space.subspace(obj.randomMatrix(n, 1)).withWeight(NaN));
            errors = errors + nuga.validations.QuadraticSubspaceSuite.guard(@zeroVector);
            errors = errors + nuga.validations.QuadraticSubspaceSuite.guard(@assumeOrthonormal);
            contracts.add(errors);
            obj.Print('Constructor contracts (non-finite / wrong size throw, zero vector, assumeOrthonormal)', contracts);

            function e = structureError()
                %STRUCTUREERROR Structure of the constructed blades: grade, orthonormal basis and weight.
                sub = obj.Space.subspace(basis, weight);
                if sub.SubspaceDimensions ~= k
                    e = 1.0;
                    return;
                end
                q = sub.BasisMatrix;
                r = q.' * basis;
                e = nuga.validations.QuadraticSubspaceSuite.fro(q.' * q - eye(k));
                e = e + sqrt(sum(sum(tril(r, -1) .^ 2))) / nuga.validations.QuadraticSubspaceSuite.fro(basis);
                for jj = 1:k
                    if ~(r(jj, jj) > 0.0)
                        e = e + 1.0;
                    end
                end
            end

            function e = zeroVector()
                %ZEROVECTOR A zero vector must give a zero blade.
                zero = obj.Space.vector(zeros(n, 1));
                e = double(~(zero.SubspaceDimensions == 0 && zero.Weight == 0.0));
            end

            function e = assumeOrthonormal()
                %ASSUMEORTHONORMAL An orthonormal basis must be stored unchanged.
                qo = obj.orthonormalColumns(min(2, n));
                wo = obj.randomWeight();
                so = obj.Space.subspace(qo, wo, true);
                e = double(~(so.Weight == wo && nuga.validations.ReferenceSubspace.sameValues(so.BasisMatrix, qo)));
            end
        end

        % --------------------------------------------------------------------------------------------
        function e = dictionaryError(obj, a)
            %DICTIONARYERROR GetGaBasisScalarDictionary of a vs its Plucker minors (relative to |w|) + missing keys.
            n = obj.N;
            k = a.SubspaceDimensions;
            dictionary = a.getGaBasisScalarDictionary();
            expected = nuga.validations.ReferenceSubspace.blade(a);
            ms = nuga.validations.ReferenceSubspace.masks(n, k);
            delta = zeros(numel(ms), 1);
            found = 0;
            for t = 1:numel(ms)
                key = nuga.validations.ReferenceSubspace.maskToIndices(ms(t));
                actual = 0.0;
                for d = 1:numel(dictionary)
                    if isequal(dictionary(d).Indices, key)
                        actual = dictionary(d).Value;
                        found = found + 1;
                        break;
                    end
                end
                delta(t) = actual - expected.Coordinates(t);
            end
            e = nuga.validations.ReferenceSubspace.norm(delta) / nuga.validations.GrassmannChecks.pyMax(abs(a.Weight), nuga.validations.QuadraticSubspaceSuite.EPS) + (numel(dictionary) - found);
        end

        function runPluckerDictionaryReference(obj)
            %RUNPLUCKERDICTIONARYREFERENCE GetGaBasisScalarDictionary = Plucker minors, wide weights, round trip.
            n = obj.N;
            rnd = obj.Random;
            normal = nuga.validations.DataStatistics();
            wide = nuga.validations.DataStatistics();
            roundTrip = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(0, n + 1);
                normal.add(nuga.validations.QuadraticSubspaceSuite.guard(@() obj.dictionaryError(obj.unitBasisBlade(k, obj.randomWeight()))));
                tiny = obj.randomSign() * 10.0 ^ (20.0 * rnd.nextDouble() - 10.0);
                wide.add(nuga.validations.QuadraticSubspaceSuite.guard(@() obj.dictionaryError(obj.unitBasisBlade(k, tiny))));
                roundTrip.add(nuga.validations.QuadraticSubspaceSuite.guard(@roundTripError));
            end
            obj.Print('GetGaBasisScalarDictionary = Plücker minors (all grades)', normal);
            obj.Print('GetGaBasisScalarDictionary over |w| ∈ [1e-10, 1e10] (absolute Zero drop threshold)', wide);
            obj.Print('Subspace(GetGaBasisScalarDictionary(A)) = A', roundTrip);

            function e = roundTripError()
                %ROUNDTRIPERROR One trial of runPluckerDictionaryReference: round trip error against the reference.
                a = obj.randomBlade(k);
                back = obj.Space.subspace(a.getGaBasisScalarDictionary());
                e = nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(back), nuga.validations.ReferenceSubspace.blade(a), abs(a.Weight));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runMetricScalarsReference(obj)
            %RUNMETRICSCALARSREFERENCE Magnitudes, Hermitian norms and metric Gram matrix vs w^2 det(Q'MQ).
            n = obj.N;
            rnd = obj.Random;
            magnitude = nuga.validations.DataStatistics();
            hermitian = nuga.validations.DataStatistics();
            gram = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials %#ok<FXUP>
                k = rnd.nextIn(0, n + 1);
                a = obj.randomBlade(k, obj.randomSign() * 10.0 ^ (4.0 * rnd.nextDouble() - 2.0));
                q = a.BasisMatrix;
                w = a.Weight;
                detG = obj.referenceGramDeterminant(q);
                gs = obj.gramScale(k);
                scale = nuga.validations.GrassmannChecks.pyMax(w * w, nuga.validations.QuadraticSubspaceSuite.EPS) * gs;
                s = nuga.validations.ReferenceSubspace.reverseSign(k);
                magnitude.add(nuga.validations.QuadraticSubspaceSuite.guard(@() abs(a.magnitudeSquared() - w * w * detG) / scale ...
                    + abs(a.squared() - s * w * w * detG) / scale ...
                    + abs(a.magnitude() - sqrt(abs(w * w * detG))) / sqrt(scale) ...
                    + nuga.validations.QuadraticSubspaceSuite.decision(a.innerProduct(a) == a.squared(), true)));
                hermitian.add(nuga.validations.QuadraticSubspaceSuite.guard(@() abs(a.hermitianNormSquared() - w * w * abs(detG)) / scale ...
                    + abs(a.hermitianNorm() - abs(w) * sqrt(abs(detG))) / sqrt(scale) ...
                    + abs(a.metricVolume() - sqrt(abs(detG))) / sqrt(gs)));
                gram.add(nuga.validations.QuadraticSubspaceSuite.guard(@gramError));
            end
            obj.Print('MagnitudeSquared / Squared / Magnitude vs w²·det(QᵀM_refQ) (relative to w²‖M‖^k)', magnitude);
            obj.Print('HermitianNormSquared / HermitianNorm / MetricVolume vs |det G_ref| (relative)', hermitian);
            obj.Print('MetricGramMatrix (exact symmetry) and its determinant vs QᵀM_refQ (relative)', gram);

            function e = gramError()
                %GRAMERROR One trial of runMetricScalarsReference: gram error against the reference.
                if k == 0
                    e = abs(nuga.validations.QuadraticSubspaceSuite.detValue(a.MetricGramMatrixDeterminant) - 1.0);
                    return;
                end
                g = a.MetricGramMatrix;
                e = nuga.validations.QuadraticSubspaceSuite.fro(g - obj.referenceGram(q)) / obj.MetricNorm;
                e = e + nuga.validations.QuadraticSubspaceSuite.decision(nuga.validations.ReferenceSubspace.isExactlySymmetric(g), true);
                e = e + abs(nuga.validations.QuadraticSubspaceSuite.detValue(a.MetricGramMatrixDeterminant) - detG) / gs;
            end
        end

        % --------------------------------------------------------------------------------------------
        function runSignatureRules(obj)
            %RUNSIGNATURERULES IsNull / IsOrthogonalTo decisions and MagnitudeSquared on frame constructions.
            n = obj.N;
            rnd = obj.Random;
            ref = obj.Reference;
            sp = obj.Space;
            mn = obj.MetricNorm;
            decisions = nuga.validations.DataStatistics();
            values = nuga.validations.DataStatistics();
            signs = ref.Signs;
            positive = ref.PositiveAxes;
            negative = ref.NegativeAxes;
            radical = ref.RadicalAxes;
            allAxes = 1:n;
            for trial = 1:obj.Trials %#ok<FXUP>
                de = 0.0;
                ve = 0.0;
                w = obj.randomWeight();
                i = rnd.next(n) + 1;
                f = ref.axis(i);
                de = de + nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.QuadraticSubspaceSuite.decision(sp.vector(f, 'Weight', w).isNull(), signs(i) == 0.0));
                ve = ve + nuga.validations.QuadraticSubspaceSuite.guard(@() abs(sp.vector(f, 'Weight', w).magnitudeSquared() - w * w * signs(i)) ...
                    / (w * w * (f.' * f) * mn));
                k = rnd.nextIn(1, n + 1);
                subset = obj.randomSubset(allAxes, k);
                basis = obj.frameColumns(subset) * obj.randomRotation(k);
                product = 1.0;
                for ax = subset
                    product = product * signs(ax);
                end
                hadamard = w * w * mn ^ k;
                for c = 1:k
                    hadamard = hadamard * (basis(:, c).' * basis(:, c));
                end
                de = de + nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.QuadraticSubspaceSuite.decision(sp.subspace(basis, w).isNull(), product == 0.0));
                ve = ve + nuga.validations.QuadraticSubspaceSuite.guard(@() abs(sp.subspace(basis, w).magnitudeSquared() - w * w * product) / hadamard);
                if ~isempty(positive) && ~isempty(negative)
                    p = positive(rnd.next(numel(positive)) + 1);
                    qn = negative(rnd.next(numel(negative)) + 1);
                    fp = ref.axis(p);
                    fq = ref.axis(qn);
                    u = fp + fq;
                    de = de + nuga.validations.QuadraticSubspaceSuite.guard(@nullDecisions);
                    ve = ve + nuga.validations.QuadraticSubspaceSuite.guard(@() abs(sp.vector(u, 'Weight', w).magnitudeSquared()) / (w * w * (u.' * u) * mn));
                    mixed = [fp, fq];
                    de = de + nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.QuadraticSubspaceSuite.decision(sp.subspace(mixed, w).isNull(), false));
                    ve = ve + nuga.validations.QuadraticSubspaceSuite.guard(@() abs(sp.subspace(mixed, w).squared() - w * w) ...
                        / (w * w * (fp.' * fp) * (fq.' * fq) * mn * mn));
                    others = positive(positive ~= p);
                    if ~isempty(others)
                        fo = ref.axis(others(rnd.next(numel(others)) + 1));
                        de = de + nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.QuadraticSubspaceSuite.decision(sp.subspace([u, fo], w).isNull(), true));
                    end
                end
                if ~isempty(radical) && n >= 2
                    r = radical(rnd.next(numel(radical)) + 1);
                    otherAxes = allAxes(allAxes ~= r);
                    other = otherAxes(rnd.next(n - 1) + 1);
                    plane = [ref.axis(r), ref.axis(other)];
                    de = de + nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.QuadraticSubspaceSuite.decision(sp.subspace(plane, w).isNull(), true));
                end
                decisions.add(de);
                values.add(ve);
            end
            obj.Print('Signature rules: IsNull / IsOrthogonalTo decisions on frame constructions (wrong answers)', decisions);
            obj.Print('Signature rules: MagnitudeSquared = w²·Π J of frame blades (relative)', values);

            function e = nullDecisions()
                %NULLDECISIONS Counts wrong decisions on null and non-null vectors.
                nv = sp.vector(u, 'Weight', w);
                e = nuga.validations.QuadraticSubspaceSuite.decision(nv.isNull(), true) + nuga.validations.QuadraticSubspaceSuite.decision(nv.isOrthogonalTo(nv), true);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runCrossMatrixKernels(obj)
            %RUNCROSSMATRIXKERNELS Metric cross products vs Q_A'*M*X and bit identity with the 4-lane kernel.
            n = obj.N;
            rnd = obj.Random;
            metric = obj.M;
            accuracy = nuga.validations.DataStatistics();
            bits = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(1, n + 1);
                a = obj.randomBlade(k);
                b = obj.randomBlade(rnd.nextIn(1, n + 1));
                m = rnd.nextIn(1, 4);
                x = zeros(n, m);
                for c = 1:m
                    x(:, c) = nuga.validations.QuadraticChecks.randomWideRangeArray(rnd, n);
                end
                accuracy.add(nuga.validations.QuadraticSubspaceSuite.guard(@accuracyError));
                bits.add(nuga.validations.QuadraticSubspaceSuite.guard(@bitMismatches));
            end
            obj.Print('Metric cross products vs Q_AᵀM_refX (relative, wide-range X)', accuracy);
            obj.Print('Metric cross products: bit identity with the 4-lane kernel (mismatching entries)', bits);

            function e = accuracyError()
                %ACCURACYERROR One trial of runCrossMatrixKernels: accuracy error against the reference.
                crossM = a.getMetricCrossMatrix(x);
                e = nuga.validations.QuadraticSubspaceSuite.fro(crossM - a.BasisMatrix.' * metric * x) / (obj.MetricNorm * nuga.validations.QuadraticSubspaceSuite.fro(x));
                e = e + nuga.validations.QuadraticSubspaceSuite.fro(a.getCrossGramMatrix(b) - a.BasisMatrix.' * metric * b.BasisMatrix) / obj.MetricNorm;
            end

            function mismatches = bitMismatches()
                %BITMISMATCHES Counts results that differ in at least one bit.
                crossM = a.getMetricCrossMatrix(x);
                mq = obj.Space.getMetricWeightedColumnVectors(a.BasisMatrix);
                mismatches = 0.0;
                for ii = 1:k
                    row = mq(:, ii);
                    for jj = 1:m
                        if crossM(ii, jj) ~= nuga.validations.QuadraticChecks.laneDot(row, x(:, jj))
                            mismatches = mismatches + 1;
                        end
                    end
                end
                cv = a.getMetricCrossVector(x(:, 1));
                for ii = 1:k
                    if cv(ii) ~= crossM(ii, 1)
                        mismatches = mismatches + 1;
                    end
                end
                if ~nuga.validations.ReferenceSubspace.sameValues(a.getCrossGramMatrix(b), a.getMetricCrossMatrix(b.BasisMatrix))
                    mismatches = mismatches + 1;
                end
                if ~nuga.validations.ReferenceSubspace.sameValues(a.getCrossGramMatrix(a), a.MetricGramMatrix)
                    mismatches = mismatches + 1;
                end
                if ~nuga.validations.ReferenceSubspace.isExactlySymmetric(a.MetricGramMatrix)
                    mismatches = mismatches + 1;
                end
            end
        end

        % --------------------------------------------------------------------------------------------
        function runProjectorReference(obj)
            %RUNPROJECTORREFERENCE Projection, rejection, reflection, reciprocal basis vs Q*G^-1*Q'*M.
            n = obj.N;
            rnd = obj.Random;
            metric = obj.M;
            mn = obj.MetricNorm;
            stats = nuga.validations.DataStatistics();
            edges = nuga.validations.DataStatistics();
            if n >= 2
                for trial = 1:obj.Trials %#ok<FXUP>
                    k = rnd.nextIn(1, n);
                    a = obj.randomBlade(k);
                    q = a.BasisMatrix;
                    [p, ~] = obj.referenceProjector(q);
                    if isempty(p)
                        stats.add(0.0);
                        continue;
                    end
                    identity = eye(n);
                    reflection = 2.0 * p - identity;
                    scale = nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticSubspaceSuite.fro(p));
                    v = obj.randomVector();
                    x = obj.randomMatrix(n, 3);
                    vScale = scale * nuga.validations.QuadraticSubspaceSuite.l2(v);
                    stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@projectorError));
                end
            end
            edges.add(nuga.validations.QuadraticSubspaceSuite.guard(@edgeError));
            obj.Print('Projector family vs Q·G⁻¹·QᵀM_ref (projection, rejection, reflection, reciprocal basis, M-isometry)', stats);
            obj.Print('Projector edge cases (k = 0 → 0, k = n → I exactly)', edges);

            function e = projectorError()
                %PROJECTORERROR One trial of runProjectorReference: projector error against the reference.
                e = nuga.validations.QuadraticSubspaceSuite.fro(a.getProjectionMatrix() - p) / scale;
                e = e + nuga.validations.QuadraticSubspaceSuite.l2(a.projectVector(v) - p * v) / vScale;
                e = e + nuga.validations.QuadraticSubspaceSuite.fro(a.projectColumnVectors(x) - p * x) / (scale * nuga.validations.QuadraticSubspaceSuite.fro(x));
                e = e + nuga.validations.QuadraticSubspaceSuite.l2(a.rejectVector(v) - (v - p * v)) / vScale;
                e = e + nuga.validations.QuadraticSubspaceSuite.l2(a.reflectVector(v) - reflection * v) / vScale;
                e = e + nuga.validations.QuadraticSubspaceSuite.fro(a.reflectColumnVectors(x) - reflection * x) / (scale * nuga.validations.QuadraticSubspaceSuite.fro(x));
                e = e + nuga.validations.QuadraticSubspaceSuite.fro(a.getReflectionMatrix() - reflection) / scale;
                reciprocal = q * inv(obj.referenceGram(q)); %#ok<MINV>
                e = e + nuga.validations.QuadraticSubspaceSuite.fro(a.getReciprocalBasis() - reciprocal) / nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticSubspaceSuite.fro(reciprocal));
                rm = a.getReflectionMatrix();
                e = e + nuga.validations.QuadraticSubspaceSuite.fro(rm.' * metric * rm - metric) / (mn * nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticSubspaceSuite.fro(rm) ^ 2));
            end

            function e = edgeError()
                %EDGEERROR One trial of runProjectorReference: edge error against the reference.
                e = 0.0;
                e = e + double(~(nuga.validations.QuadraticSubspaceSuite.fro(obj.Space.scalar(obj.randomWeight()).getProjectionMatrix()) == 0.0));
                fullBlade = obj.randomBlade(n);
                e = e + double(~nuga.validations.ReferenceSubspace.sameValues(fullBlade.getProjectionMatrix(), eye(n)));
                ve = obj.randomVector();
                e = e + double(~nuga.validations.ReferenceSubspace.sameValues(nuga.validations.QuadraticSubspaceSuite.column(fullBlade.projectVector(ve)), nuga.validations.QuadraticSubspaceSuite.column(ve)));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runOutermorphismReference(obj)
            %RUNOUTERMORPHISMREFERENCE Blade maps (MapUsing, projections, reflections, ZeroOut*) vs the outermorphism.
            n = obj.N;
            rnd = obj.Random;
            metric = obj.M;
            mn = obj.MetricNorm;
            names = {'MapUsing', 'ProjectSubspace', 'RejectSubspace', 'ReflectSubspace / ReflectInSubspace', ...
                'ReflectInHyperPlane', 'ProjectOnHyperPlane', 'ZeroOutFirstRows / ZeroOutLastRows'};
            stats = cell(1, numel(names));
            for i = 1:numel(names)
                stats{i} = nuga.validations.DataStatistics();
            end
            identity = eye(n);
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(1, n + 1);
                a = obj.randomBlade(k);
                qa = a.BasisMatrix;
                w = a.Weight;
                lmat = obj.randomMatrix(n, n);
                stats{1}.add(nuga.validations.QuadraticSubspaceSuite.guard(@() imageError(lmat, @() a.mapUsing(lmat))));
                if n >= 2
                    mirror = obj.randomBlade(rnd.nextIn(1, n));
                    [p, ~] = obj.referenceProjector(mirror.BasisMatrix);
                    if ~isempty(p)
                        stats{2}.add(nuga.validations.QuadraticSubspaceSuite.guard(@() imageError(p, @() mirror.projectSubspace(a))));
                        stats{3}.add(nuga.validations.QuadraticSubspaceSuite.guard(@() imageError(identity - p, @() mirror.rejectSubspace(a))));
                        stats{4}.add(nuga.validations.QuadraticSubspaceSuite.guard(@() imageError(2.0 * p - identity, @() mirror.reflectSubspace(a)) ...
                            + imageError(2.0 * p - identity, @() a.reflectInSubspace(mirror))));
                    end
                end
                normal = obj.randomVector();
                metricNormal = metric * normal;
                normalSq = normal.' * metricNormal;
                if abs(normalSq) > 1e-3 * mn * (normal.' * normal)
                    outer = (normal * metricNormal.') / normalSq;
                    stats{5}.add(nuga.validations.QuadraticSubspaceSuite.guard(@() imageError(identity - 2.0 * outer, @() a.reflectInHyperPlane(normal))));
                    stats{6}.add(nuga.validations.QuadraticSubspaceSuite.guard(@() imageError(identity - outer, @() a.projectOnHyperPlane(normal))));
                end
                if n >= 2
                    rows = rnd.nextIn(1, n);
                    first = eye(n);
                    last = eye(n);
                    for i = 1:rows
                        first(i, i) = 0.0;
                        last(n + 1 - i, n + 1 - i) = 0.0;
                    end
                    stats{7}.add(nuga.validations.QuadraticSubspaceSuite.guard(@() imageError(first, @() a.zeroOutFirstRows(rows)) ...
                        + imageError(last, @() a.zeroOutLastRows(rows))));
                end
            end
            for i = 1:numel(names)
                if stats{i}.count() > 0
                    obj.Print([names{i}, ' = outermorphism of the reference map (Plücker, relative)'], stats{i});
                end
            end

            function e = imageError(lmap, actualFn)
                %IMAGEERROR Distance between the mapped blade and the blade of the mapped basis.
                expected = nuga.validations.ReferenceSubspace.blade(lmap * qa, w);
                scale = abs(w) * nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticSubspaceSuite.fro(lmap)) ^ k;
                e = nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(actualFn()), expected, scale);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runInvolutionSigns(obj)
            %RUNINVOLUTIONSIGNS Reverse, grade involution, conjugate and scaling: bit-exact weights, same basis.
            n = obj.N;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(0, n + 1);
                a = obj.randomBlade(k);
                w = a.Weight;
                rev = nuga.validations.ReferenceSubspace.reverseSign(k);
                inv = nuga.validations.ReferenceSubspace.gradeInvolutionSign(k);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@() same(a.gaReverse(), rev * w) ...
                    + same(a.gaGradeInvolution(), inv * w) ...
                    + same(a.gaCliffordConjugate(), rev * inv * w) ...
                    + same(a.gaReverse(2.0), rev * 2.0 * w) ...
                    + same(a.negative(), -w) ...
                    + same(a.times(3.0), 3.0 * w) ...
                    + same(a.divide(4.0), w / 4.0) ...
                    + same(a.clone(), w) ...
                    + same(a.withWeight(7.0), 7.0)));
            end
            obj.Print('Involution and scaling sign rules (bit-exact weight, unchanged basis)', stats);

            function e = same(actual, expectedWeight)
                %SAME Error 0 when weight and basis agree exactly.
                ok = actual.Weight == expectedWeight && actual.SubspaceDimensions == k ...
                    && nuga.validations.ReferenceSubspace.sameValues(actual.BasisMatrix, a.BasisMatrix);
                e = double(~ok);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runOuterProductReference(obj)
            %RUNOUTERPRODUCTREFERENCE GaOp / DirectSum vs the reference wedge, anticommutation, dependent blades.
            n = obj.N;
            rnd = obj.Random;
            wedgeStats = nuga.validations.DataStatistics();
            anti = nuga.validations.DataStatistics();
            dependent = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                ga = rnd.nextIn(0, n + 1);
                gb = rnd.nextIn(0, min(n, n - ga + 1) + 1);
                a = obj.randomBlade(ga);
                b = obj.randomBlade(gb);
                scale = abs(a.Weight * b.Weight);
                expected = obj.wedge(a, b);
                wedgeStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaOp(b)), expected, scale) ...
                    + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.directSum(b)), expected, scale)));
                if mod(ga * gb, 2) == 0
                    sgn = 1.0;
                else
                    sgn = -1.0;
                end
                anti.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(b.gaOp(a)), expected.scale(sgn), scale)));
                gc = rnd.nextIn(0, 3);
                if ga + gb + gc <= n
                    c = obj.randomBlade(gc);
                    expected3 = nuga.validations.ReferenceSubspace.blade(nuga.validations.QuadraticSubspaceSuite.concat(n, a.BasisMatrix, b.BasisMatrix, c.BasisMatrix), ...
                        a.Weight * b.Weight * c.Weight);
                    wedgeStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.directSum(b, c)), expected3, scale * abs(c.Weight))));
                end
                if ga >= 1 && gb >= 1 && ga + gb <= n
                    basis = nuga.validations.QuadraticSubspaceSuite.concat(n, nuga.validations.QuadraticSubspaceSuite.columns(a.BasisMatrix, 1, 1), obj.randomMatrix(n, gb - 1));
                    shared = obj.Space.subspace(basis, obj.randomWeight());
                    dependent.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaOp(shared)), nuga.validations.ReferenceSubspace.ZERO, ...
                        abs(a.Weight * shared.Weight))));
                end
            end
            obj.Print('GaOp / DirectSum = w_A w_B·Q_A∧Q_B (Plücker, all grade pairs)', wedgeStats);
            obj.Print('GaOp anticommutation B∧A = (−1)^(ab)·A∧B (Plücker)', anti);
            if dependent.count() > 0
                obj.Print('GaOp of linearly dependent blades = 0', dependent);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runContractionReference(obj)
            %RUNCONTRACTIONREFERENCE Left/right contractions, scalar products and vector contractions vs (M A)_|_E B.
            n = obj.N;
            rnd = obj.Random;
            metric = obj.M;
            mn = obj.MetricNorm;
            left = nuga.validations.DataStatistics();
            right = nuga.validations.DataStatistics();
            scalarStats = nuga.validations.DataStatistics();
            vectorStats = nuga.validations.DataStatistics();
            maxGrade = min(n, 7);
            for trial = 0:obj.HeavyTrials - 1
                gb = rnd.nextIn(0, maxGrade + 1);
                ga = rnd.nextIn(0, gb + 1);
                b = obj.randomBlade(gb);
                a = obj.randomBlade(ga);
                if ga >= 1 && gb >= 1 && mod(trial, 4) == 0
                    [pb, ~] = obj.referenceProjector(b.BasisMatrix);
                    if ~isempty(pb)
                        basis = a.BasisMatrix;
                        first = basis(:, 1);
                        basis(:, 1) = first - pb * first;
                        if nuga.validations.QuadraticSubspaceSuite.l2(basis(:, 1)) > 1e-3
                            a = obj.Space.subspace(basis, a.Weight);
                        end
                    end
                end
                ga = a.SubspaceDimensions;
                bladeB = nuga.validations.ReferenceSubspace.blade(b);
                expectedLeft = nuga.validations.ReferenceSubspace.leftContraction(n, obj.loweredBlade(a), bladeB);
                scale = abs(a.Weight * b.Weight) * obj.gramScale(ga);
                left.add(nuga.validations.QuadraticSubspaceSuite.guard(@leftError));
                rightSign = nuga.validations.ReferenceSubspace.reverseSign(gb - ga) * nuga.validations.ReferenceSubspace.reverseSign(ga) * nuga.validations.ReferenceSubspace.reverseSign(gb);
                expectedRight = expectedLeft.scale(rightSign);
                right.add(nuga.validations.QuadraticSubspaceSuite.guard(@rightError));
                scalarStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@scalarError));
                gv = rnd.nextIn(0, n + 1);
                target = obj.randomBlade(gv);
                v = obj.randomVector();
                lowered = nuga.validations.ReferenceSubspace.blade(nuga.validations.QuadraticSubspaceSuite.column(metric * v), 1.0);
                expectedVector = nuga.validations.ReferenceSubspace.leftContraction(n, lowered, nuga.validations.ReferenceSubspace.blade(target));
                vectorScale = abs(target.Weight) * mn * nuga.validations.QuadraticSubspaceSuite.l2(v);
                if gv >= 1 && mod(gv - 1, 2) ~= 0
                    vectorSign = -1.0;
                else
                    vectorSign = 1.0;
                end
                vectorStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(target.vectorLeftContraction(v)), expectedVector, vectorScale) ...
                    + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(target.vectorRightContraction(v)), expectedVector.scale(vectorSign), vectorScale)));
            end
            obj.Print('LeftContraction / GaLcp / GaFdp = (M̃A)⌋_E B (Plücker, grades ≤ 7)', left);
            obj.Print('RightContraction / GaRcp / GaFdp = (B̃⌋Ã)~ (Plücker)', right);
            obj.Print('InnerProduct / GaSp = scalar product (relative)', scalarStats);
            obj.Print('VectorLeftContraction / VectorRightContraction (Plücker)', vectorStats);

            function e = leftError()
                %LEFTERROR One trial of runContractionReference: left error against the reference.
                e = nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.leftContraction(b)), expectedLeft, scale);
                e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaLcp(b)), expectedLeft, scale);
                e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaFdp(b)), expectedLeft, scale);
                if ga < gb
                    e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(b.leftContraction(a)), nuga.validations.ReferenceSubspace.ZERO, ...
                        abs(a.Weight * b.Weight) * obj.gramScale(gb));
                end
            end

            function e = rightError()
                %RIGHTERROR One trial of runContractionReference: right error against the reference.
                e = nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(b.rightContraction(a)), expectedRight, scale);
                e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(b.gaRcp(a)), expectedRight, scale);
                if ga < gb
                    e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(b.gaFdp(a)), expectedRight, scale);
                    e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.rightContraction(b)), nuga.validations.ReferenceSubspace.ZERO, scale);
                end
            end

            function e = scalarError()
                %SCALARERROR One trial of runContractionReference: scalar error against the reference.
                if ga ~= gb
                    e = abs(a.innerProduct(b)) + abs(a.gaSp(b).Weight);
                    return;
                end
                expectedScalar = expectedLeft.Coordinates(1);
                e = abs(a.innerProduct(b) - expectedScalar) / scale ...
                    + abs(b.innerProduct(a) - expectedScalar) / scale ...
                    + abs(a.gaSp(b).Weight - expectedScalar) / scale;
            end
        end

        % --------------------------------------------------------------------------------------------
        function runDualityReference(obj)
            %RUNDUALITYREFERENCE GaUndual, Hodge duals and GaDual vs the reference contraction with I.
            n = obj.N;
            rnd = obj.Random;
            metric = obj.M;
            ref = obj.Reference;
            undual = nuga.validations.DataStatistics();
            hodge = nuga.validations.DataStatistics();
            dual = nuga.validations.DataStatistics();
            pseudoscalar = nuga.validations.ReferenceSubspace.pseudoscalar(n);
            determinant = nuga.validations.ReferenceSubspace.determinant(metric);
            metricConditioning = obj.MetricNorm * nuga.validations.GrassmannChecks.pyMax(1.0, norm(ref.MetricPseudoInverse, 2));
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(0, n + 1);
                a = obj.randomBlade(k);
                w = a.Weight;
                blade = nuga.validations.ReferenceSubspace.blade(a);
                expectedUndual = nuga.validations.ReferenceSubspace.leftContraction(n, obj.loweredBlade(a), pseudoscalar);
                undualScale = abs(w) * obj.gramScale(k);
                undual.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaUndual()), expectedUndual, undualScale) ...
                    + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaUndual(2.5)), expectedUndual.scale(2.5), 2.5 * undualScale)));
                expectedHodge = nuga.validations.ReferenceSubspace.leftContraction(n, blade, pseudoscalar).scale(nuga.validations.ReferenceSubspace.reverseSign(k));
                scale = abs(w);
                hodge.add(nuga.validations.QuadraticSubspaceSuite.guard(@hodgeError));
                if ref.IsNonDegenerate
                    factor = nuga.validations.ReferenceSubspace.reverseSign(n) / determinant;
                    dual.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaDual()), expectedUndual.scale(factor), undualScale * abs(factor)) ...
                        + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaDual().gaUndual()), blade, scale * metricConditioning)));
                else
                    dual.add(nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() a.gaDual()));
                end
            end
            obj.Print('GaUndual = A⌋I = (M̃A)⌋_E I (Plücker, degenerate metrics included)', undual);
            obj.Print('HodgeDual = (−1)^(k(k−1)/2)·A⌋_E I, HodgeUndual inverse, GetHodgeDualData, hyperplane normal', hodge);
            if ref.IsNonDegenerate
                obj.Print('GaDual = A⌋I⁻¹ and GaUndual(GaDual(A)) = A (Plücker)', dual);
            else
                obj.Print('GaDual throws InvalidOperationException (degenerate metric)', dual);
            end

            function e = hodgeError()
                %HODGEERROR One trial of runDualityReference: hodge error against the reference.
                e = nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.hodgeDual()), expectedHodge, scale);
                e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.hodgeDual().hodgeUndual()), blade, scale);
                e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.hodgeUndual().hodgeDual()), blade, scale);
                if 0 < k && k < n
                    [dualWeight, dualBasis] = a.getHodgeDualData();
                    e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(dualBasis, dualWeight), expectedHodge, scale);
                    e = e + nuga.validations.QuadraticSubspaceSuite.fro(dualBasis.' * dualBasis - eye(n - k));
                    e = e + nuga.validations.QuadraticSubspaceSuite.fro(a.BasisMatrix.' * dualBasis);
                end
                if k == n - 1 && n >= 2
                    e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(nuga.validations.QuadraticSubspaceSuite.column(a.getEuclideanOrientedHyperplaneNormal()), 1.0), ...
                        expectedHodge, scale);
                end
            end
        end

        % --------------------------------------------------------------------------------------------
        function runComplementReference(obj)
            %RUNCOMPLEMENTREFERENCE Complement: M-orthogonal, dimension n - rank(MQ), weight, det[Q|C] > 0.
            n = obj.N;
            rnd = obj.Random;
            metric = obj.M;
            mn = obj.MetricNorm;
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(0, n + 1);
                a = obj.randomBlade(k);
                s = obj.randomWeight();
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@complementError));
            end
            obj.Print('Complement: M-orthogonal, dimension n − rank(MQ), weight, det[Q|C] > 0', stats);

            function e = complementError()
                %COMPLEMENTERROR One trial of runComplementReference: complement error against the reference.
                c = a.complement(s);
                if k == 0
                    e = nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(c), nuga.validations.ReferenceSubspace.pseudoscalar(n).scale(s), abs(s));
                    return;
                end
                if k == n
                    % Orientation rule det[Q | C] > 0: the scalar complement is sign(det Q) * s.
                    orientation = 1.0 - 2.0 * double(~(nuga.validations.ReferenceSubspace.determinant(a.BasisMatrix) > 0.0));
                    e = nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(c), nuga.validations.ReferenceBlade(0, orientation * s), abs(s));
                    return;
                end
                q = a.BasisMatrix;
                mq = metric * q;
                sv = svd(mq);
                rk = sum(sv > 1e-9 * mn);
                e = abs(c.SubspaceDimensions - (n - rk));
                e = e + abs(c.Weight - s) / abs(s);
                if c.SubspaceDimensions > 0
                    basis = c.BasisMatrix;
                    e = e + nuga.validations.QuadraticSubspaceSuite.fro(mq.' * basis) / mn;
                    e = e + nuga.validations.QuadraticSubspaceSuite.fro(basis.' * basis - eye(c.SubspaceDimensions));
                    if rk == k && c.SubspaceDimensions == n - k
                        e = e + double(~(nuga.validations.ReferenceSubspace.determinant(nuga.validations.QuadraticSubspaceSuite.concat(n, q, basis)) > 0.0));
                    end
                end
            end
        end

        % --------------------------------------------------------------------------------------------
        function runInverseReference(obj)
            %RUNINVERSEREFERENCE GaInverse / reciprocal / Hermitian inverse and conjugate, and their contracts.
            n = obj.N;
            rnd = obj.Random;
            values = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(0, n + 1);
                a = obj.randomBlade(k);
                q = a.BasisMatrix;
                w = a.Weight;
                detG = obj.referenceGramDeterminant(q);
                if k > 0 && ~(abs(detG) / obj.gramScale(k) > 1e-6)
                    values.add(0.0);
                    continue;
                end
                if k == 0
                    conditioning = 1.0;
                else
                    conditioning = nuga.validations.ReferenceSubspace.conditionNumber(obj.referenceGram(q));
                end
                blade = nuga.validations.ReferenceSubspace.blade(a);
                expected = blade.scale(nuga.validations.ReferenceSubspace.reverseSign(k) / (w * w * detG));
                scale = expected.Norm;
                conjugate = blade.scale(sign(detG) * nuga.validations.ReferenceSubspace.reverseSign(k));
                values.add(nuga.validations.QuadraticSubspaceSuite.guard(@inverseError));
            end
            obj.Print('GaInverse / GetReciprocalSubspace / GaHermitianInverse / GaHermitianConjugate (Plücker, relative to κ(G))', values);

            contracts = nuga.validations.DataStatistics();
            errors = 0.0;
            nv = obj.nullVectorOrDefault();
            if ~isempty(nv)
                nb = obj.Space.vector(nv, 'Weight', obj.randomWeight());
                errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() nb.gaInverse());
                errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() nb.getReciprocalSubspace());
                errors = errors + nuga.validations.QuadraticSubspaceSuite.guard(@() double(~(nb.gaHermitianConjugate().Weight == 0.0)));
            end
            zero = obj.unitBasisBlade(min(2, n), 1.0).withWeight(0.0);
            errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() zero.getReciprocalSubspace());
            errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() zero.gaInverse());
            contracts.add(errors);
            obj.Print('Inverse contracts (null and zero-weight blades throw, conjugate of null is 0)', contracts);

            function e = inverseError()
                %INVERSEERROR One trial of runInverseReference: inverse error against the reference.
                e = nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaInverse()), expected, scale);
                e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.getReciprocalSubspace()), expected, scale);
                e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaHermitianInverse()), expected, scale);
                e = e + abs(a.leftContraction(a.gaInverse()).Weight - 1.0);
                e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.gaHermitianConjugate()), conjugate, abs(w));
                e = e / conditioning;
            end
        end

        % --------------------------------------------------------------------------------------------
        function runGaExpReference(obj)
            %RUNGAEXPREFERENCE GaExp of 2-blades vs (cos/cosh a, A sin/sinh a / a); non-2-blades throw.
            n = obj.N;
            rnd = obj.Random;
            if n < 2
                return;
            end
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials %#ok<FXUP>
                a = obj.unitBasisBlade(2, obj.randomSign() * 2.0 * rnd.nextDouble() / obj.MetricNorm);
                w = a.Weight;
                square = -w * w * obj.referenceGramDeterminant(a.BasisMatrix);
                alpha = sqrt(abs(square));
                if alpha < 1e-8
                    expectedScalar = 1.0;
                    factor = 1.0;
                elseif square < 0.0
                    expectedScalar = cos(alpha);
                    factor = sin(alpha) / alpha;
                else
                    expectedScalar = cosh(alpha);
                    factor = sinh(alpha) / alpha;
                end
                expectedBlade = nuga.validations.ReferenceSubspace.blade(a).scale(factor);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@expError));
            end
            contract = nuga.validations.DataStatistics();
            contract.add(nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() obj.randomBlade(1).gaExp()));
            obj.Print('GaExp = (cos/cosh α, A·sin/sinh α/α) with α² = |w²det G_ref| (relative)', stats);
            obj.Print('GaExp of a non-2-blade throws InvalidOperationException', contract);

            function e = expError()
                %EXPERROR One trial of runGaExpReference: exp error against the reference.
                [s, b] = a.gaExp();
                e = abs(s - expectedScalar) / nuga.validations.GrassmannChecks.pyMax(1.0, abs(expectedScalar)) ...
                    + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(b), expectedBlade, nuga.validations.GrassmannChecks.pyMax(abs(w * factor), nuga.validations.QuadraticSubspaceSuite.EPS));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runSetOperationsReference(obj)
            %RUNSETOPERATIONSREFERENCE Join / Meet / SymmetricDifference on constructed intersections.
            n = obj.N;
            rnd = obj.Random;
            if n < 2
                return;
            end
            joinStats = nuga.validations.DataStatistics();
            meetStats = nuga.validations.DataStatistics();
            symmetricStats = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                while true
                    r = rnd.nextIn(0, n + 1);
                    xa = rnd.nextIn(0, n - r + 1);
                    yb = rnd.nextIn(0, n - r - xa + 1);
                    if ~(r + xa == 0 || r + yb == 0)
                        break;
                    end
                end
                total = r + xa + yb;
                w = obj.orthonormalColumns(total);
                c = nuga.validations.QuadraticSubspaceSuite.columns(w, 1, r);
                x = nuga.validations.QuadraticSubspaceSuite.columns(w, r + 1, xa);
                y = nuga.validations.QuadraticSubspaceSuite.columns(w, r + xa + 1, yb);
                a = obj.Space.subspace(nuga.validations.QuadraticSubspaceSuite.concat(n, c, x) * obj.randomMatrix(r + xa, r + xa), obj.randomWeight());
                b = obj.Space.subspace(nuga.validations.QuadraticSubspaceSuite.concat(n, c, y) * obj.randomMatrix(r + yb, r + yb), obj.randomWeight());
                joinStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@joinError));
                meetStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@meetError));
                symmetricStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@symmetricError));
            end
            obj.Print('Join = span(A ∪ B) with unit weight (constructed intersections)', joinStats);
            obj.Print('Meet = span(A ∩ B) with unit weight (constructed intersections)', meetStats);
            obj.Print('SymmetricDifference = join ⊖ meet with unit weight', symmetricStats);

            function e = joinError()
                %JOINERROR One trial of runSetOperationsReference: join error against the reference.
                result = a.join(b);
                e = nuga.validations.QuadraticSubspaceSuite.spanError(result, total, nuga.validations.ReferenceSubspace.spanProjector(w));
                e = e + nuga.validations.QuadraticSubspaceSuite.sameBlade(a.union(b), result);
                if r >= 1
                    e = e + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.directSum(b)), nuga.validations.ReferenceSubspace.ZERO, abs(a.Weight * b.Weight));
                end
            end

            function e = meetError()
                %MEETERROR One trial of runSetOperationsReference: meet error against the reference.
                result = a.meet(b);
                if r == 0
                    e = nuga.validations.QuadraticSubspaceSuite.zeroBladeError(result);
                else
                    e = nuga.validations.QuadraticSubspaceSuite.spanError(result, r, nuga.validations.ReferenceSubspace.spanProjector(c));
                end
                e = e + nuga.validations.QuadraticSubspaceSuite.sameBlade(a.intersection(b), result);
            end

            function e = symmetricError()
                %SYMMETRICERROR One trial of runSetOperationsReference: symmetric error against the reference.
                result = a.symmetricDifference(b);
                if xa + yb == 0
                    e = nuga.validations.QuadraticSubspaceSuite.zeroBladeError(result);
                    return;
                end
                e = nuga.validations.QuadraticSubspaceSuite.spanError(result, xa + yb, nuga.validations.ReferenceSubspace.spanProjector(nuga.validations.QuadraticSubspaceSuite.concat(n, x, y)));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runAdditionReference(obj)
            %RUNADDITIONREFERENCE AddSubspace / SubtractSubspace = p(A) +- p(B) and their contracts.
            n = obj.N;
            rnd = obj.Random;
            values = nuga.validations.DataStatistics();
            grades = [0, 1, n - 1, n];
            for trial = 0:obj.HeavyTrials - 1
                if mod(trial, 5) < 4
                    k = max(0, grades(mod(trial, 5) + 1));
                    a = obj.randomBlade(k);
                    b = obj.randomBlade(k);
                else
                    k = rnd.nextIn(1, n + 1);
                    a = obj.randomBlade(k);
                    rebased = a.randomizeBasis(rnd.Generator);
                    b = rebased.withScaledWeight(obj.randomSign() * (0.5 + rnd.nextDouble()));
                end
                bladeA = nuga.validations.ReferenceSubspace.blade(a);
                bladeB = nuga.validations.ReferenceSubspace.blade(b);
                scale = abs(a.Weight) + abs(b.Weight);
                values.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.addSubspace(b)), bladeA.add(bladeB), scale) ...
                    + nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.subtractSubspace(b)), bladeA.add(bladeB, -1.0), scale)));
            end
            obj.Print('AddSubspace / SubtractSubspace = p(A) ± p(B) (Plücker; k ∈ {0, 1, n−1, n} and parallel blades)', values);
            contracts = nuga.validations.DataStatistics();
            errors = 0.0;
            for grade = 2:n - 2
                errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() obj.randomBlade(grade).addSubspace(obj.randomBlade(grade)));
                errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() obj.randomBlade(grade).subtractSubspace(obj.randomBlade(grade)));
            end
            if n >= 2
                errors = errors + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() obj.randomBlade(1).addSubspace(obj.randomBlade(2)));
            end
            contracts.add(errors);
            obj.Print('AddSubspace contracts (non-parallel and mixed grades throw)', contracts);
        end

        % --------------------------------------------------------------------------------------------
        function runFactorizationReference(obj)
            %RUNFACTORIZATIONREFERENCE FactorOutVector / FactorOut / FactorOutProjectionOfVector and their contracts.
            n = obj.N;
            rnd = obj.Random;
            metric = obj.M;
            mn = obj.MetricNorm;
            vectorStats = nuga.validations.DataStatistics();
            subspaceStats = nuga.validations.DataStatistics();
            projectionStats = nuga.validations.DataStatistics();
            contracts = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(1, n + 1);
                a = obj.randomBlade(k);
                q = a.BasisMatrix;
                blade = nuga.validations.ReferenceSubspace.blade(a);
                scale = abs(a.Weight);
                v = q * nuga.validations.QuadraticChecks.randomVector(rnd, k);
                vectorStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@vectorError));
                m = rnd.nextIn(0, k + 1);
                if m == 0
                    u = zeros(k, 0);
                else
                    u = nuga.validations.QuadraticChecks.randomOrthonormalColumns(rnd, k, m);
                end
                wc = obj.randomWeight();
                subspaceStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@subspaceError));
                x = obj.randomVector();
                [p, ~] = obj.referenceProjector(q);
                if ~isempty(p)
                    px = p * x;
                    if nuga.validations.QuadraticSubspaceSuite.l2(px) > 1e-3 * nuga.validations.QuadraticSubspaceSuite.l2(x)
                        projectionStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@projectionError));
                    end
                end
                if k < n
                    outside = v + obj.orthogonalUnitVector(q) * nuga.validations.GrassmannChecks.pyMax(nuga.validations.QuadraticSubspaceSuite.l2(v), 1.0);
                    contracts.add(nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() a.factorOutVector(outside)) ...
                        + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() a.factorOut(obj.Space.vector(outside))) ...
                        + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() obj.Space.scalar(2.0).factorOutVector(v)));
                end
            end
            obj.Print('FactorOutVector: B∧v = A (Plücker)', vectorStats);
            obj.Print('FactorOut(C ⊆ A): B∧C = A (Plücker, m = 0 … k)', subspaceStats);
            if projectionStats.count() > 0
                obj.Print('FactorOutProjectionOfVector: B∧(P v) = A; InverseProjectionOfVector = P v/⟨P v, P v⟩', projectionStats);
            end
            if contracts.count() > 0
                obj.Print('Factorization contracts (v ∉ A, C ⊄ A, scalar subspace throw)', contracts);
            end

            function e = vectorError()
                %VECTORERROR One trial of runFactorizationReference: vector error against the reference.
                bf = a.factorOutVector(v);
                e = nuga.validations.QuadraticSubspaceSuite.decision(bf.SubspaceDimensions == k - 1, true) ...
                    + nuga.validations.ReferenceSubspace.error(obj.wedgeWithColumns(bf, nuga.validations.QuadraticSubspaceSuite.column(v), 1.0), blade, scale);
            end

            function e = subspaceError()
                %SUBSPACEERROR One trial of runFactorizationReference: subspace error against the reference.
                if m == 0
                    cf = obj.Space.scalar(wc);
                else
                    cf = obj.Space.subspace(q * u, wc, true);
                end
                bf = a.factorOut(cf);
                e = nuga.validations.ReferenceSubspace.error(obj.wedgeWithColumns(bf, cf.BasisMatrix, cf.Weight), blade, scale);
            end

            function e = projectionError()
                %PROJECTIONERROR One trial of runFactorizationReference: projection error against the reference.
                e = nuga.validations.ReferenceSubspace.error(obj.wedgeWithColumns(a.factorOutProjectionOfVector(x), nuga.validations.QuadraticSubspaceSuite.column(px), 1.0), blade, scale);
                normSq = px.' * (metric * px);
                if abs(normSq) > 1e-3 * mn * (px.' * px)
                    expectedVector = px / normSq;
                    actualVector = a.inverseProjectionOfVector(x).toVector();
                    e = e + nuga.validations.QuadraticSubspaceSuite.l2(actualVector(:) - expectedVector) / nuga.validations.QuadraticSubspaceSuite.l2(expectedVector);
                end
            end
        end

        % --------------------------------------------------------------------------------------------
        function runOrientationAndIncidenceReference(obj)
            %RUNORIENTATIONANDINCIDENCEREFERENCE Re-based copies, relative scale, span/incidence/orthogonality decisions.
            n = obj.N;
            rnd = obj.Random;
            ref = obj.Reference;
            sp = obj.Space;
            g = rnd.Generator;
            decisions = nuga.validations.DataStatistics();
            values = nuga.validations.DataStatistics();
            nonNullAxes = [ref.PositiveAxes, ref.NegativeAxes];
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(1, n + 1);
                a = obj.randomBlade(k);
                q = a.BasisMatrix;
                s = obj.randomSign() * (1.5 + rnd.nextDouble());
                values.add(nuga.validations.QuadraticSubspaceSuite.guard(@valuesError));
                decisions.add(nuga.validations.QuadraticSubspaceSuite.guard(@decisionsError));
                if numel(nonNullAxes) >= 2
                    decisions.add(nuga.validations.QuadraticSubspaceSuite.guard(@orthogonalityError));
                end
            end
            obj.Print('Orientation relations on re-based copies: Plücker identity and GetRelativeScale', values);
            obj.Print('Span / orientation / incidence / M-orthogonality decisions (wrong answers)', decisions);

            function e = valuesError()
                %VALUESERROR One trial of runOrientationAndIncidenceReference: values error against the reference.
                rebased = a.randomizeBasis(g);
                e = nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(rebased), nuga.validations.ReferenceSubspace.blade(a), abs(a.Weight));
                e = e + abs(a.getRelativeScale(rebased) - 1.0);
                e = e + abs(a.getRelativeScale(a.negative().randomizeBasis(g)) + 1.0);
                e = e + abs(a.times(s).randomizeBasis(g).getRelativeScale(a) - s) / abs(s);
            end

            function e = decisionsError()
                %DECISIONSERROR One trial of runOrientationAndIncidenceReference: decisions error against the reference.
                rebased = a.randomizeBasis(g);
                negativeCopy = a.negative().randomizeBasis(g);
                e = nuga.validations.QuadraticSubspaceSuite.decision(a.isSameSpan(rebased), true) ...
                    + nuga.validations.QuadraticSubspaceSuite.decision(a.isSameOrientedSpan(rebased), true) ...
                    + nuga.validations.QuadraticSubspaceSuite.decision(a.isSameSubspace(rebased), true) ...
                    + nuga.validations.QuadraticSubspaceSuite.decision(a.isNegativeSubspace(negativeCopy), true) ...
                    + nuga.validations.QuadraticSubspaceSuite.decision(a.isSameOrientedSpan(negativeCopy), false) ...
                    + nuga.validations.QuadraticSubspaceSuite.decision(a.isSameSubspace(a.times(s).randomizeBasis(g)), false);
                inside = q * nuga.validations.QuadraticChecks.randomVector(rnd, k);
                e = e + nuga.validations.QuadraticSubspaceSuite.decision(a.containsVector(inside), true);
                m = rnd.nextIn(1, k + 1);
                sub = sp.subspace(q * nuga.validations.QuadraticChecks.randomOrthonormalColumns(rnd, k, m), obj.randomWeight(), true);
                e = e + nuga.validations.QuadraticSubspaceSuite.decision(a.contains(sub), true);
                if k < n
                    u = obj.orthogonalUnitVector(q);
                    perturbed = q;
                    perturbed(:, 1) = cos(0.01) * q(:, 1) + sin(0.01) * u;
                    bp = sp.subspace(perturbed, a.Weight);
                    e = e + nuga.validations.QuadraticSubspaceSuite.decision(a.isSameSpan(bp), false) + nuga.validations.QuadraticSubspaceSuite.decision(a.isSameOrientedSpan(bp), false);
                    e = e + nuga.validations.QuadraticSubspaceSuite.decision(a.contains(bp), false);
                    e = e + nuga.validations.QuadraticSubspaceSuite.decision(a.containsVector(inside + 0.01 * nuga.validations.QuadraticSubspaceSuite.l2(inside) * u), false);
                end
            end

            function e = orthogonalityError()
                %ORTHOGONALITYERROR One trial of runOrientationAndIncidenceReference: orthogonality error against the reference.
                shuffled = obj.randomSubset(nonNullAxes, numel(nonNullAxes));
                k1 = rnd.nextIn(1, numel(shuffled));
                k2 = rnd.nextIn(1, numel(shuffled) - k1 + 1);
                first = sp.subspace(obj.frameColumns(shuffled(1:k1)) * obj.randomRotation(k1));
                second = sp.subspace(obj.frameColumns(shuffled(k1 + 1:k1 + k2)) * obj.randomRotation(k2));
                e = nuga.validations.QuadraticSubspaceSuite.decision(first.isOrthogonalTo(second), true) + nuga.validations.QuadraticSubspaceSuite.decision(first.isOrthogonalTo(first), false);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runChordalDistanceReference(obj)
            %RUNCHORDALDISTANCEREFERENCE Chordal / blade distance, volume overlap, Frechet variance, isoclinic decisions.
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            if n < 2
                return;
            end
            distances = nuga.validations.DataStatistics();
            isoclinic = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(1, n);
                w = obj.orthonormalColumns(k + 1);
                q = nuga.validations.QuadraticSubspaceSuite.columns(w, 1, k);
                weight = abs(obj.randomWeight());
                for theta = nuga.validations.QuadraticSubspaceSuite.CONSTRUCTED_ANGLES
                    rotated = q;
                    rotated(:, 1) = cos(theta) * q(:, 1) + sin(theta) * w(:, k + 1);
                    distances.add(nuga.validations.QuadraticSubspaceSuite.guard(@distanceError));
                end
                isoclinic.add(nuga.validations.QuadraticSubspaceSuite.guard(@isoclinicError));
            end
            obj.Print('Chordal / blade distance / volume overlap / Fréchet variance at θ ∈ [1e-12, 1.3] (relative, floor 1e-8)', distances);
            obj.Print('IsIsoclinicTo decisions (one tilted column / equal tilts / re-based copy)', isoclinic);

            function e = distanceError()
                %DISTANCEERROR One trial of runChordalDistanceReference: distance error against the reference.
                a = sp.subspace(q * obj.randomRotation(k), weight, true);
                b = sp.subspace(rotated * obj.randomRotation(k), weight, true);
                e = nuga.validations.QuadraticSubspaceSuite.angleError(a.getChordalDistance(b), sin(theta));
                e = e + nuga.validations.QuadraticSubspaceSuite.angleError(a.getBladeDistance(b) / weight, 2.0 * sin(0.5 * theta));
                e = e + abs(a.getVolumeOverlap(b) - cos(theta));
                variance = 0.5 * sin(theta) ^ 2;
                e = e + abs(a.getFrechetVariance({a, b}) - variance) ...
                    / nuga.validations.GrassmannChecks.pyMax(variance, nuga.validations.QuadraticSubspaceSuite.ANGLE_FLOOR * nuga.validations.QuadraticSubspaceSuite.ANGLE_FLOOR);
                if sp.IsEuclidean
                    angles = sort(a.getPrincipalAngles(b));
                    e = e + abs(numel(angles) - k);
                    e = e + nuga.validations.QuadraticSubspaceSuite.angleError(angles(end), theta);
                    for ii = 1:numel(angles) - 1
                        e = e + angles(ii) / nuga.validations.QuadraticSubspaceSuite.ANGLE_FLOOR;
                    end
                    e = e + nuga.validations.QuadraticSubspaceSuite.angleError(a.getGapDistance(b), sin(theta));
                    e = e + nuga.validations.QuadraticSubspaceSuite.angleError(a.getGeodesicDistance(b), theta / sqrt(k));
                end
            end

            function e = isoclinicError()
                %ISOCLINICERROR One trial of runChordalDistanceReference: isoclinic error against the reference.
                a = sp.subspace(q, weight, true);
                e = nuga.validations.QuadraticSubspaceSuite.decision(a.isIsoclinicTo(a.randomizeBasis(rnd.Generator)), true);
                if k >= 2
                    tiltedColumn = q;
                    tiltedColumn(:, 1) = cos(0.3) * q(:, 1) + sin(0.3) * w(:, k + 1);
                    e = e + nuga.validations.QuadraticSubspaceSuite.decision(a.isIsoclinicTo(sp.subspace(tiltedColumn)), false);
                end
                if 2 * k <= n
                    frame = obj.orthonormalColumns(2 * k);
                    first = nuga.validations.QuadraticSubspaceSuite.columns(frame, 1, k);
                    second = nuga.validations.QuadraticSubspaceSuite.columns(frame, k + 1, k);
                    tilt = 0.05 + 1.2 * rnd.nextDouble();
                    tilted = cos(tilt) * first + sin(tilt) * second;
                    e = e + nuga.validations.QuadraticSubspaceSuite.decision(sp.subspace(first).isIsoclinicTo(sp.subspace(tilted * obj.randomRotation(k))), true);
                end
            end
        end

        % --------------------------------------------------------------------------------------------
        function runPrincipalAnglesReference(obj)
            %RUNPRINCIPALANGLESREFERENCE Metric principal angles / gap / geodesic distance; hyperbolic angle.
            rnd = obj.Random;
            ref = obj.Reference;
            sp = obj.Space;
            positive = ref.PositiveAxes;
            negative = ref.NegativeAxes;
            if numel(positive) >= numel(negative)
                block = positive;
            else
                block = negative;
            end
            if numel(block) >= 2
                stats = nuga.validations.DataStatistics();
                for trial = 1:obj.HeavyTrials %#ok<FXUP>
                    k = rnd.nextIn(1, numel(block));
                    axisList = obj.randomSubset(block, k + 1);
                    frame = obj.frameColumns(axisList);
                    basis = nuga.validations.QuadraticSubspaceSuite.columns(frame, 1, k);
                    for theta = nuga.validations.QuadraticSubspaceSuite.CONSTRUCTED_ANGLES
                        rotated = basis;
                        rotated(:, 1) = cos(theta) * frame(:, 1) + sin(theta) * frame(:, k + 1);
                        stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@angleErrors));
                    end
                end
                obj.Print('Metric principal angles / gap / geodesic distance at θ ∈ [1e-12, 1.3] (relative, floor 1e-8)', stats);
            end
            if ~isempty(positive) && ~isempty(negative)
                hyperbolic = nuga.validations.DataStatistics();
                for trial = 1:obj.HeavyTrials %#ok<FXUP>
                    fp = ref.axis(positive(rnd.next(numel(positive)) + 1));
                    fq = ref.axis(negative(rnd.next(numel(negative)) + 1));
                    for phi = [0.5, 1.0, 2.0]
                        hyperbolic.add(nuga.validations.QuadraticSubspaceSuite.guard(@hyperbolicError));
                    end
                end
                obj.Print('Hyperbolic principal angle between space-like lines (acosh branch, relative)', hyperbolic);
            end

            function e = angleErrors()
                %ANGLEERRORS Errors of the principal angles between two frames with known angles.
                a = sp.subspace(basis * obj.randomRotation(k));
                b = sp.subspace(rotated * obj.randomRotation(k));
                angles = sort(a.getPrincipalAngles(b));
                e = abs(numel(angles) - k);
                e = e + nuga.validations.QuadraticSubspaceSuite.angleError(angles(end), theta);
                for ii = 1:numel(angles) - 1
                    e = e + angles(ii) / nuga.validations.QuadraticSubspaceSuite.ANGLE_FLOOR;
                end
                e = e + nuga.validations.QuadraticSubspaceSuite.angleError(a.getGapDistance(b), sin(theta));
                e = e + nuga.validations.QuadraticSubspaceSuite.angleError(a.getGeodesicDistance(b), theta / sqrt(k));
            end

            function e = hyperbolicError()
                %HYPERBOLICERROR One trial of runPrincipalAnglesReference: hyperbolic error against the reference.
                a = sp.vector(fp, 'Weight', obj.randomWeight());
                b = sp.vector(cosh(phi) * fp + sinh(phi) * fq, 'Weight', obj.randomWeight());
                angles = a.getPrincipalAngles(b);
                if numel(angles) == 1
                    e = abs(angles(1) - phi) / phi;
                else
                    e = 1.0;
                end
            end
        end

        % --------------------------------------------------------------------------------------------
        function runSlerpReference(obj)
            %RUNSLERPREFERENCE Slerp = constructed Grassmann geodesic with log-linear weight.
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            if n < 2
                return;
            end
            timeList = [0.0, 0.2, 0.5, 0.8, 1.0];
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(1, floor(n / 2) + 1);
                frame = obj.orthonormalColumns(2 * k);
                q = nuga.validations.QuadraticSubspaceSuite.columns(frame, 1, k);
                u = nuga.validations.QuadraticSubspaceSuite.columns(frame, k + 1, k);
                thetas = zeros(1, k);
                for j = 1:k
                    thetas(j) = 0.05 + 1.2 * rnd.nextDouble();
                end
                wa = obj.randomWeight();
                wb = obj.randomWeight();
                a = sp.subspace(q * obj.randomRotation(k), wa, true);
                b = sp.subspace(geodesic(1.0) * obj.randomRotation(k), wb, true);
                for t = timeList
                    magnitude = exp((1.0 - t) * log(abs(wa)) + t * log(abs(wb)));
                    sa = nuga.validations.QuadraticSubspaceSuite.copySign(1.0, wa);
                    sb = nuga.validations.QuadraticSubspaceSuite.copySign(1.0, wb);
                    if sa == sb || t < 0.5
                        sgn = sa;
                    else
                        sgn = sb;
                    end
                    expected = nuga.validations.ReferenceSubspace.blade(geodesic(t), sgn * magnitude);
                    stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(a.slerp(b, t)), expected, magnitude)));
                end
            end
            obj.Print('Slerp = constructed Grassmann geodesic with log-linear weight (Plücker)', stats);

            function g = geodesic(tv)
                %GEODESIC Point of the reference geodesic at the parameter t.
                g = zeros(n, k);
                for jj = 1:k
                    g(:, jj) = cos(tv * thetas(jj)) * q(:, jj) + sin(tv * thetas(jj)) * u(:, jj);
                end
            end
        end

        % --------------------------------------------------------------------------------------------
        function runKarcherMeanReference(obj)
            %RUNKARCHERMEANREFERENCE Karcher mean of Exp_C(+-Delta) = C with the mean weight.
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            if n < 2
                return;
            end
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(1, floor(n / 2) + 1);
                frame = obj.orthonormalColumns(2 * k);
                c = nuga.validations.QuadraticSubspaceSuite.columns(frame, 1, k);
                u = nuga.validations.QuadraticSubspaceSuite.columns(frame, k + 1, k);
                v = obj.randomRotation(k);
                sigma = zeros(1, k);
                for j = 1:k
                    sigma(j) = 0.05 + 0.6 * rnd.nextDouble();
                end
                cv = c * v;
                w1 = 0.5 + 1.5 * rnd.nextDouble();
                w2 = 0.5 + 1.5 * rnd.nextDouble();
                plusBlade = sp.subspace(point(1.0), w1, true);
                minusBlade = sp.subspace(point(-1.0), w2, true);
                expected = nuga.validations.ReferenceSubspace.blade(c, 0.5 * (w1 + w2));
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(plusBlade.getKarcherMean({plusBlade, minusBlade})), ...
                    expected, 0.5 * (w1 + w2))));
            end
            obj.Print('Karcher mean of Exp_C(±Δ) = C with the mean weight (Plücker)', stats);

            function pt = point(direction)
                %POINT Basis of the blade whose planes are turned by direction (+1 or -1) times the angles.
                pt = zeros(n, k);
                for jj = 1:k
                    pt(:, jj) = cos(sigma(jj)) * cv(:, jj) + direction * sin(sigma(jj)) * u(:, jj);
                end
                pt = pt * v.';
            end
        end

        % --------------------------------------------------------------------------------------------
        function runVolumeContractionReference(obj)
            %RUNVOLUMECONTRACTIONREFERENCE GetVolumeContractionFactor / Effective vs reference Gram determinants.
            n = obj.N;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials %#ok<FXUP>
                k = rnd.nextIn(1, n + 1);
                a = obj.randomBlade(k);
                b = obj.randomBlade(rnd.nextIn(1, n + 1));
                detA = obj.referenceGramDeterminant(a.BasisMatrix);
                detB = obj.referenceGramDeterminant(b.BasisMatrix);
                if ~(abs(detA) / obj.gramScale(k) > 1e-6) || ~(abs(detB) / obj.gramScale(b.SubspaceDimensions) > 1e-6)
                    stats.add(0.0);
                    continue;
                end
                conditioning = nuga.validations.GrassmannChecks.pyMax(nuga.validations.ReferenceSubspace.conditionNumber(obj.referenceGram(a.BasisMatrix)), ...
                    nuga.validations.ReferenceSubspace.conditionNumber(obj.referenceGram(b.BasisMatrix)));
                expected = sqrt(abs(detB) / abs(detA));
                expectedEffective = abs(b.Weight / a.Weight) * expected;
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@() (nuga.validations.QuadraticSubspaceSuite.relative(a.getVolumeContractionFactor(b), expected, 0.0) ...
                    + nuga.validations.QuadraticSubspaceSuite.relative(a.getEffectiveVolumeContractionFactor(b), expectedEffective, 0.0)) / conditioning));
            end
            obj.Print('GetVolumeContractionFactor / Effective vs reference Gram determinants (relative to κ)', stats);
            zeroStats = nuga.validations.DataStatistics();
            errors = 0.0;
            anyBlade = obj.randomBlade(min(2, n));
            errors = errors + nuga.validations.QuadraticSubspaceSuite.guard(@() double(~(anyBlade.getVolumeContractionFactor(anyBlade.withWeight(0.0)) == 0.0)));
            nv = obj.nullVectorOrDefault();
            if ~isempty(nv)
                nb = obj.Space.vector(nv);
                vb = obj.randomBlade(1);
                errors = errors + nuga.validations.QuadraticSubspaceSuite.guard(@() double(~(vb.getVolumeContractionFactor(nb) == 0.0 ...
                    && vb.getEffectiveVolumeContractionFactor(nb) == 0.0)));
            end
            zeroStats.add(errors);
            obj.Print('Volume contraction of null / zero-weight blades = 0', zeroStats);
        end

        % --------------------------------------------------------------------------------------------
        function runDecomposeReference(obj)
            %RUNDECOMPOSEREFERENCE Decompose: c_A + c_B = v, c_A in A, c_B in B; intersecting blades throw.
            n = obj.N;
            rnd = obj.Random;
            metric = obj.M;
            if n < 2 || ~obj.Reference.IsNonDegenerate
                return;
            end
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                ka = rnd.nextIn(1, n);
                a = obj.randomBlade(ka);
                b = obj.randomBlade(n - ka);
                v = obj.randomVector();
                tm = nuga.validations.QuadraticSubspaceSuite.concat(n, a.BasisMatrix, b.BasisMatrix);
                conditioning = nuga.validations.ReferenceSubspace.conditionNumber(tm.' * metric * tm);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@decomposeError));
            end
            obj.Print('Decompose: c_A + c_B = v, c_A ∈ A, c_B ∈ B (relative to κ); intersecting throw', stats);

            function e = decomposeError()
                %DECOMPOSEERROR One trial of runDecomposeReference: decompose error against the reference.
                [ca, cb] = a.decompose(v, b);
                ca = ca(:);
                cb = cb(:);
                qa = a.BasisMatrix;
                qb = b.BasisMatrix;
                denom = nuga.validations.QuadraticSubspaceSuite.l2(v) * conditioning;
                e = nuga.validations.QuadraticSubspaceSuite.l2(ca + cb - v) / denom;
                e = e + nuga.validations.QuadraticSubspaceSuite.l2(ca - qa * (qa.' * ca)) / denom;
                e = e + nuga.validations.QuadraticSubspaceSuite.l2(cb - qb * (qb.' * cb)) / denom;
                shared = obj.Space.subspace(nuga.validations.QuadraticSubspaceSuite.concat(n, nuga.validations.QuadraticSubspaceSuite.columns(qa, 1, 1), obj.randomMatrix(n, n - ka - 1)));
                e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, @() a.decompose(v, shared));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runLeastSquaresReference(obj)
            %RUNLEASTSQUARESREFERENCE Constrained (total) least squares: exact recovery, normal equations, x in span.
            n = obj.N;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                k = rnd.nextIn(1, n + 1);
                sub = obj.randomBlade(k);
                q = sub.BasisMatrix;
                a = obj.randomMatrix(n + 3, n);
                aq = a * q;
                conditioning = nuga.validations.ReferenceSubspace.conditionNumber(aq);
                z = nuga.validations.QuadraticChecks.randomVector(rnd, k);
                exact = q * z;
                b = a * exact;
                noisy = b + nuga.validations.QuadraticChecks.randomVector(rnd, n + 3);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@leastSquaresError));
            end
            obj.Print('Constrained (total) least squares: exact recovery, normal equations, x ∈ span', stats);

            function e = leastSquaresError()
                %LEASTSQUARESERROR One trial of runLeastSquaresReference: least squares error against the reference.
                x1 = sub.solveConstrainedLeastSquares(a, b);
                e = nuga.validations.QuadraticSubspaceSuite.l2(x1(:) - exact) / (nuga.validations.QuadraticSubspaceSuite.l2(exact) * conditioning);
                x2 = sub.solveConstrainedTotalLeastSquares(a, b);
                e = e + nuga.validations.QuadraticSubspaceSuite.l2(x2(:) - exact) / (nuga.validations.QuadraticSubspaceSuite.l2(exact) * conditioning);
                x = sub.solveConstrainedLeastSquares(a, noisy);
                x = x(:);
                e = e + nuga.validations.QuadraticSubspaceSuite.l2(aq.' * (a * x - noisy)) / (nuga.validations.QuadraticSubspaceSuite.fro(aq) * nuga.validations.QuadraticSubspaceSuite.l2(noisy) * conditioning);
                e = e + nuga.validations.QuadraticSubspaceSuite.l2(x - q * (q.' * x)) / nuga.validations.GrassmannChecks.pyMax(nuga.validations.QuadraticSubspaceSuite.l2(x), nuga.validations.QuadraticSubspaceSuite.EPS);
                e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() sub.solveConstrainedLeastSquares(obj.randomMatrix(n + 3, n + 1), b));
            end
        end
    end

    % =============================================================================================
    methods (Static)
        function e = guard(check)
            %GUARD check() as a finite double; FAILURE_SCORE when it throws or is not a finite real number.
            %   Out-of-memory errors are rethrown (Python re-raises MemoryError).
            try
                value = check();
            catch me
                if strcmp(me.identifier, 'MATLAB:nomem')
                    rethrow(me);
                end
                e = nuga.validations.QuadraticSubspaceSuite.FAILURE_SCORE;
                return;
            end
            if ~(isnumeric(value) || islogical(value)) || ~isscalar(value) || ~isreal(value)
                e = nuga.validations.QuadraticSubspaceSuite.FAILURE_SCORE;
                return;
            end
            e = double(value);
            if ~isfinite(e)
                e = nuga.validations.QuadraticSubspaceSuite.FAILURE_SCORE;
            end
        end

        function e = decision(actual, expected)
            %DECISION 0 when the two decisions agree, else 1.
            e = double(logical(actual) ~= logical(expected));
        end

        function e = angleError(actual, expected)
            %ANGLEERROR |actual - expected| / max(|expected|, ANGLE_FLOOR).
            e = abs(actual - expected) / nuga.validations.GrassmannChecks.pyMax(abs(expected), nuga.validations.QuadraticSubspaceSuite.ANGLE_FLOOR);
        end

        function e = relative(actual, expected, scale)
            %RELATIVE |actual - expected| / max(|expected|, scale, 5e-324).
            e = abs(actual - expected) / nuga.validations.GrassmannChecks.pyMax(abs(expected), scale, nuga.validations.QuadraticSubspaceSuite.EPS);
        end

        function x = fro(a)
            %FRO Frobenius norm (2-norm of a vector).
            x = norm(double(a), 'fro');
        end

        function x = l2(v)
            %L2 2-norm of all entries.
            x = norm(reshape(double(v), [], 1));
        end

        function m = concat(n, varargin)
            %CONCAT The arguments reshaped to n rows and concatenated side by side (n x 0 for none).
            if isempty(varargin)
                m = zeros(n, 0);
                return;
            end
            parts = cell(1, numel(varargin));
            for i = 1:numel(varargin)
                parts{i} = reshape(double(varargin{i}), n, []);
            end
            m = [parts{:}];
        end

        function c = column(v)
            %COLUMN The entries of v as a column (row-major order, as NumPy's reshape(-1, 1)).
            c = reshape(double(v).', [], 1);
        end

        function c = columns(m, start, count)
            %COLUMNS count columns of m from the 1-based column start (clipped at the last column).
            c = double(m(:, start:min(start + count - 1, size(m, 2))));
        end

        function v = detValue(detData)
            %DETVALUE sign*exp(logAbs) of a [sign, logAbs] pair (0 for sign 0).
            if detData(1) == 0
                v = 0.0;
            else
                v = double(detData(1)) * exp(detData(2));
            end
        end

        function e = spanError(actual, expectedDimensions, expectedProjector)
            %SPANERROR ||QQ' - P_expected||_F + |w - 1|, or 1 + |dimension mismatch|.
            if actual.SubspaceDimensions ~= expectedDimensions
                e = 1.0 + abs(actual.SubspaceDimensions - expectedDimensions);
                return;
            end
            q = actual.BasisMatrix;
            e = nuga.validations.QuadraticSubspaceSuite.fro(nuga.validations.ReferenceSubspace.spanProjector(q) - expectedProjector) + abs(actual.Weight - 1.0);
        end

        function e = zeroBladeError(actual)
            %ZEROBLADEERROR 0 for the zero blade (grade 0, weight 0), else 1.
            e = double(~(actual.SubspaceDimensions == 0 && actual.Weight == 0.0));
        end

        function e = sameBlade(actual, expected)
            %SAMEBLADE 0 when the weights and basis matrices are bitwise equal, else 1.
            e = double(~(actual.Weight == expected.Weight && nuga.validations.ReferenceSubspace.sameValues(actual.BasisMatrix, expected.BasisMatrix)));
        end
    end

    methods (Static, Hidden)
        function s = copySign(magnitude, signSource)
            %COPYSIGN Python math.copysign: |magnitude| with the sign of signSource (-0 is negative).
            if signSource < 0 || (signSource == 0 && 1 / signSource < 0)
                s = -abs(magnitude);
            else
                s = abs(magnitude);
            end
        end
    end
end
