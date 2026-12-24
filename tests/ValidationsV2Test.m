classdef ValidationsV2Test < matlab.unittest.TestCase
    %VALIDATIONSV2TEST The generic quadratic reference suites against NuGApy.
    %   Covers nuga.validations.QuadraticSubspaceSuite, QuadraticBivectorSuite (with FramePlane
    %   and FrameBivector) and QuadraticSimilitudeSuite. Reference data: tests/data_validations_v2.mat
    %   from tools/reference/gen_validations_v2.py (trials 20, seed 42).
    %
    %   The random streams of NumPy and MATLAB differ, so the suites' numbers are not comparable
    %   one by one. For every suite run on its own (stub EvaluatorBase, as a family evaluator runs
    %   it) and for every family evaluator that calls a suite, the test checks that
    %   - the benchmark names come in the same order;
    %   - every benchmark that passes in Python passes in MATLAB;
    %   - the maximum errors are of the same order: |log10(max_MATLAB / max_Python)| <= MaxDecades,
    %     both floored at ErrorFloor, for the benchmarks that pass in both (the ratios are logged;
    %     benchmarks that fail in Python are listed).
    %   The deterministic helpers (module functions and suite methods on explicit inputs) must
    %   match Python to about 1e-12. Family evaluators that do not exist yet are skipped.
    %
    %   Run time: the family evaluators already run every suite on Euclidean, Minkowski, Witt,
    %   degenerate and Sylvester spaces, so suiteRun only covers the other spaces by default
    %   (SuiteCase). The suite cases that repeat a family space (ExtendedSuiteCase) run in
    %   suiteRunExtended when the environment variable NUGA_VALIDATIONS_V2_EXTENDED is set
    %   (otherwise they are reported as incomplete).

    properties
        D   % reference data
    end

    properties (Constant)
        Tol = 1e-12             % relative tolerance of the deterministic helpers
        ErrorFloor = 1e-15      % floor of the maximum errors in the order-of-magnitude check
        MaxDecades = 4          % allowed |log10| ratio of the MATLAB and Python maximum errors
    end

    properties (TestParameter)
        SuiteCase = {'sub_neg2', 'sub_deg3', 'sub_syl3', 'biv_deg3', 'biv_mink5', 'biv_syl3', 'sim_mink4', ...
            'sim_neg2', 'sim_null2', 'sim_witt21', 'sim_syl3'}
        ExtendedSuiteCase = {'sub_euc2', 'sub_euc4', 'sub_mink3', 'sub_witt21', 'sub_witt22', 'biv_euc3', ...
            'biv_mink4', 'biv_witt22', 'sim_euc3', 'sim_deg3'}
        FamilyCase = {'euclidean_subspace', 'canonical_subspace', 'witt_subspace', 'sylvester_subspace', ...
            'euclidean_bivector', 'canonical_bivector', 'witt_bivector', 'sylvester_bivector', ...
            'euclidean_similitude', 'canonical_similitude', 'witt_similitude', 'sylvester_similitude'}
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.D = load(fullfile(here, 'data_validations_v2.mat'));
        end
    end

    % =============================================================================================
    %  Suites run on their own and through the family evaluators
    % =============================================================================================
    methods (Test)
        function suiteRun(tc, SuiteCase)
            tc.runSuiteCase(SuiteCase);
        end

        function suiteRunExtended(tc, ExtendedSuiteCase)
            tc.assumeNotEmpty(getenv('NUGA_VALIDATIONS_V2_EXTENDED'), ...
                'Set NUGA_VALIDATIONS_V2_EXTENDED to run the suite cases that repeat a family space.');
            tc.runSuiteCase(ExtendedSuiteCase);
        end

        function familyRun(tc, FamilyCase)
            rec = tc.D.families.(FamilyCase);
            cls = ['nuga.validations.', rec.evaluator];
            tc.assumeTrue(exist(cls, 'class') == 8, sprintf('%s is not ported yet.', rec.evaluator));
            recipe = rec.recipe;
            switch recipe.kind
                case 'euclidean'
                    ev = feval(cls, recipe.n, rec.trials, rec.seed);
                case 'sylvester'
                    testSpace = nuga.validations.SylvesterTestSpace(recipe.name, ValidationsV2Test.buildSpace(recipe), ...
                        recipe.frame, recipe.eigenvalues, false);
                    ev = feval(cls, testSpace, rec.trials, rec.seed);
                otherwise
                    ev = feval(cls, ValidationsV2Test.buildSpace(recipe), rec.spaceName, rec.trials, rec.seed);
            end
            results = ev.runFullBenchmark();
            tc.compareResults(FamilyCase, rec, results, logical(rec.fromSuite(:)));
        end
    end

    % =============================================================================================
    %  Deterministic helpers
    % =============================================================================================
    methods (Test)
        function subspaceStatics(tc)
            h = tc.D.helpers;
            Q = 'nuga.validations.QuadraticSubspaceSuite';
            tc.verifyEqual(nuga.validations.QuadraticSubspaceSuite.FAILURE_SCORE, h.FAILURE_SCORE);
            tc.verifyEqual(nuga.validations.QuadraticSubspaceSuite.MAX_REFERENCE_CONDITIONING, h.MAX_REFERENCE_CONDITIONING);
            tc.verifyEqual(nuga.validations.QuadraticSubspaceSuite.CONSTRUCTED_ANGLES, h.CONSTRUCTED_ANGLES(:).');
            tc.verifyEqual(nuga.validations.QuadraticSubspaceSuite.ANGLE_FLOOR, h.ANGLE_FLOOR);
            tc.verifyEqual(nuga.validations.QuadraticSimilitudeSuite.MACHINE_EPSILON, h.MACHINE_EPSILON);
            f = @(name, varargin) feval([Q, '.', name], varargin{:});
            tc.checkClose([f('decision', true, true), f('decision', true, false), f('decision', 0, false)], h.decision);
            tc.checkClose([f('angleError', 1.1e-9, 1e-9), f('angleError', 0.5, 0.0), f('angleError', -0.3, 0.2)], h.angleError);
            tc.checkClose([f('relative', 1.5, 1.0, 0.1), f('relative', 0.0, 0.0, 0.0), f('relative', 1e-300, 0.0, 0.0), ...
                f('relative', 2.0, 1.0, 4.0)], h.relative);
            tc.checkClose(f('fro', h.a34), h.froA);
            tc.checkClose(f('fro', h.v3), h.froV);
            tc.checkClose(f('l2', h.a34), h.l2A);
            tc.checkClose(f('concat', 3, h.b32, zeros(3, 0), h.v3), h.concat);
            tc.checkClose(f('column', h.v3), h.column);
            tc.verifySize(f('column', h.v3), [3, 1]);
            tc.checkClose(f('columns', h.a34, 2, 2), h.columns);            % Python columns(a34, 1, 2)
            tc.verifySize(f('concat', 3), [3, 0]);
            tc.checkClose([f('detValue', [1, log(2.0)]), f('detValue', [0, -Inf]), f('detValue', [-1, 0.5])], h.detValue);
            e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
            q2 = h.q2;
            bladeA = e3.subspace(q2, -1.75, true);
            bladeB = e3.subspace(fliplr(q2), 0.5, true);
            proj = nuga.validations.ReferenceSubspace.spanProjector(q2);
            tc.checkClose([f('spanError', bladeA, 2, proj), f('spanError', bladeA.withWeight(1.0), 2, proj), ...
                f('spanError', bladeA, 1, proj), ...
                f('spanError', bladeB.withWeight(1.0), 2, nuga.validations.ReferenceSubspace.spanProjector(q2(:, 1)))], h.spanError);
            tc.checkClose([f('zeroBladeError', e3.scalar(0.0)), f('zeroBladeError', bladeA), ...
                f('zeroBladeError', bladeA.withWeight(0.0))], h.zeroBladeError);
            tc.checkClose([f('sameBlade', bladeA, bladeA.clone()), f('sameBlade', bladeA, bladeB), ...
                f('sameBlade', bladeA, bladeA.withWeight(2.0))], h.sameBlade);
            % guard: thrown errors and non-finite / non-scalar results score FAILURE_SCORE
            tc.verifyEqual(f('guard', @() 0.25), 0.25);
            tc.verifyEqual(f('guard', @() error('nuga:ValueError', 'x')), 10.0);
            tc.verifyEqual(f('guard', @() NaN), 10.0);
            tc.verifyEqual(f('guard', @() Inf), 10.0);
        end

        function subspaceHelpers(tc)
            for c = {'mink3', 'witt21', 'deg3', 'euc3'}
                r = tc.D.helpers.(['sub_', c{1}]);
                space = ValidationsV2Test.buildSpace(r.recipe);
                reference = ValidationsV2Test.buildReference(r.recipe);
                s = ValidationsV2Test.stub('QuadraticSubspaceSuite', space, reference, 20);
                n = space.Dimensions;
                tc.verifyEqual(s.N, r.N);
                tc.checkClose(s.M, r.M);
                tc.checkClose(s.MetricNorm, r.metricNorm);
                tc.verifyEqual([s.Trials, s.HeavyTrials], [r.trials, r.heavyTrials]);
                tc.verifyEqual(ValidationsV2Test.stub('QuadraticSubspaceSuite', space, reference, 500).HeavyTrials, r.heavyTrials500);
                tc.verifyEqual(ValidationsV2Test.stub('QuadraticSubspaceSuite', space, reference, 0).Trials, r.trials0);
                q = r.q;
                tc.checkClose(s.referenceGram(q), r.referenceGram);
                tc.checkClose(s.referenceGramDeterminant(q), r.referenceGramDeterminant);
                tc.checkClose(s.referenceGramDeterminant(zeros(n, 0)), r.referenceGramDeterminant0);
                tc.checkClose(s.gramScale(2), r.gramScale2);
                [p, cond] = s.referenceProjector(q);
                tc.verifyEqual(isempty(p), logical(r.referenceProjectorIsNone));
                if ~isempty(p)
                    tc.checkClose(p, r.referenceProjector);
                end
                tc.checkClose(cond, r.referenceProjectorCond);
                [p0, cond0] = s.referenceProjector(zeros(n, 0));
                tc.checkClose(p0, r.referenceProjector0);
                tc.checkClose(cond0, r.referenceProjectorCond0);
                nv = s.nullVectorOrDefault();
                tc.verifyEqual(isempty(nv), isempty(r.nullVector));
                if ~isempty(nv)
                    tc.checkClose(nv, r.nullVector);
                    [pn, condn] = s.referenceProjector(nv);
                    tc.verifyEqual(isempty(pn), logical(r.nullProjectorIsNone));
                    tc.verifyTrue(isequal(condn, r.nullProjectorCond) || abs(condn - r.nullProjectorCond) <= 1e-6 * abs(r.nullProjectorCond));
                end
                tc.checkClose(s.frameColumns([n, 1]), r.frameColumns);       % Python frame_columns([n - 1, 0])
                a = space.subspace(r.ua, 1.25, true);
                b = space.subspace(r.ub, -0.8, true);
                sc = space.scalar(-2.5);
                tc.checkBlade(s.loweredBlade(a), r.loweredBlade);
                tc.checkBlade(s.loweredBlade(sc), r.loweredBladeScalar);
                tc.checkBlade(s.wedge(a, b), r.wedgeAB);
                tc.checkBlade(s.wedge(a, a), r.wedgeAA);
                tc.checkBlade(s.wedge(sc, b), r.wedgeScalarB);
                tc.checkBlade(s.wedge(a, sc), r.wedgeAScalar);
                tc.checkBlade(s.wedgeWithColumns(a, r.cols, 0.75), r.wedgeWithColumns);
                tc.checkBlade(s.wedgeWithColumns(sc, r.cols, 0.75), r.wedgeWithColumnsScalar);
                tc.checkBlade(s.wedgeWithColumns(sc, zeros(n, 0), 0.75), r.wedgeWithColumnsScalarEmpty);
                tc.checkClose([s.dictionaryError(a), s.dictionaryError(b), s.dictionaryError(sc)], r.dictionaryError, 1e-12, 'abs');
            end
        end

        function bivectorStatics(tc)
            h = tc.D.helpers;
            B = 'nuga.validations.QuadraticBivectorSuite';
            f = @(name, varargin) feval([B, '.', name], varargin{:});
            m3 = h.m3;
            tc.checkClose([f('norm', m3), f('norm', zeros(2))], h.bnorm);
            tc.checkClose([f('rel', m3, m3 * 1.001), f('rel', m3 * 1e-3, zeros(3))], h.rel);
            tc.checkClose([f('relTo', m3, m3 * 1.001, 0.5), f('relTo', m3, m3, 0.0), f('relTo', m3, 0.0 * m3, 0.0)], h.relTo);
            tc.checkClose([f('sameBits', m3, m3), f('sameBits', m3, m3(:, 1:2)), f('sameBits', m3, m3 + 1e-300), ...
                f('sameBits', zeros(0, 3), zeros(3, 0))], h.sameBits);
            tc.checkClose(f('power', m3, 3), h.power3);
            tc.checkClose(f('power', m3, 0), h.power0);
            % 1-based permutations of Python's [2, 0, 1, 3], [1, 0, 3, 2], [1, 0, 2], [0]
            tc.checkClose([f('permutationSign', [3, 1, 2, 4]), f('permutationSign', [2, 1, 4, 3]), ...
                f('permutationSign', [2, 1, 3]), f('permutationSign', 1)], h.permutationSign);
            tc.checkClose(double([f('anyPair', 0.0, 0.0), f('nonNullPair', 1.0, 0.0), f('nonNullPair', 1.0, -1.0)]), h.pairs);
            e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
            tc.checkClose(f('bladeMatrix', e3.subspace(h.q2, -1.75, true)), h.bladeMatrix);
            p = nuga.validations.FramePlane(2, 3, 0.5, -1);
            tc.verifyEqual([p.A, p.B, p.W, p.S], [2, 3, 0.5, -1]);
        end

        function bivectorHelpers(tc)
            for c = {'witt22', 'deg4', 'mink3'}
                r = tc.D.helpers.(['biv_', c{1}]);
                space = ValidationsV2Test.buildSpace(r.recipe);
                reference = ValidationsV2Test.buildReference(r.recipe);
                s = ValidationsV2Test.stub('QuadraticBivectorSuite', space, reference, 20);
                n = space.Dimensions;
                d = zeros(n);
                planes = cell(1, size(r.planes, 1));
                for k = 1:size(r.planes, 1)
                    a = r.planes(k, 1);
                    b = r.planes(k, 2);
                    w = r.planes(k, 3);
                    planes{k} = nuga.validations.FramePlane(a, b, w, reference.Signs(a) * reference.Signs(b));
                    d(a, b) = w;
                    d(b, a) = -w;
                end
                coefficients = r.frame * d * r.frame.';
                fb = nuga.validations.FrameBivector(space.bivectorFromCoefficientsMatrix(coefficients), coefficients, ...
                    r.frame, r.frameInverse, planes);
                tc.checkClose(coefficients, r.coefficients);
                tc.checkClose(s.MetricNorm, r.metricNorm);
                tc.checkClose(nuga.validations.QuadraticBivectorSuite.frameNormSquared(fb), r.frameNormSquared);
                tc.checkClose(s.frameExponential(fb), r.frameExponential);
                tc.checkClose(s.frameExponential(fb, -0.35), r.frameExponentialT);
                tc.checkClose(s.frameSupportProjector(fb), r.frameSupportProjector);
                tc.checkClose(s.planeMatrix(fb.Planes{1}, 2.5), r.planeMatrix);
                tc.checkClose(s.generator(fb.Bivector), r.generator);
                tc.checkClose(s.enumerationError(fb.Bivector), r.enumerationError, 1e-12, 'abs');
                canon = fb.Bivector.getCanonicalSubspaces();
                tc.checkClose(nuga.validations.QuadraticBivectorSuite.reconstructionError(canon, coefficients), r.reconstructionError, 1e-12, 'abs');
                identity = eye(n);
                tc.checkClose(nuga.validations.QuadraticBivectorSuite.reconstructionError([canon, {space.subspace(identity(:, 1))}], ...
                    coefficients), r.reconstructionErrorBad, 1e-12, 'abs');
                tc.checkClose(s.commutingDecompositionError(fb.Bivector, canon), r.commutingDecompositionError, 1e-12, 'abs');
            end
        end

        function similitudeHelpers(tc)
            h = tc.D.helpers;
            S = 'nuga.validations.QuadraticSimilitudeSuite';
            tc.checkClose([feval([S, '.spectral'], h.m3), feval([S, '.spectral'], zeros(0, 0)), feval([S, '.spectral'], h.v3)], h.spectral);
            for c = {'mink4', 'witt21', 'deg3', 'euc3'}
                r = h.(['sim_', c{1}]);
                space = ValidationsV2Test.buildSpace(r.recipe);
                reference = ValidationsV2Test.buildReference(r.recipe);
                s = ValidationsV2Test.stub('QuadraticSimilitudeSuite', space, reference, 20);
                sim = space.similitude(r.normals, r.scale);
                tc.checkClose(s.MetricNorm, r.metricNorm);
                tc.checkClose(s.reflection(r.normals(:, 1)), r.reflection);
                tc.checkClose(s.referenceMatrix(sim), r.referenceMatrix);
                tc.checkClose(s.referenceInverse(sim), r.referenceInverse);
                tc.checkClose(s.isometryChainNorm(sim), r.isometryChainNorm);
                tc.checkClose(s.chainNorm(sim), r.chainNorm);
                tc.verifyEqual(s.referenceNegativeCount(sim), r.referenceNegativeCount);
                tc.checkClose(s.reflectionSensitivity(sim), r.reflectionSensitivity);
                % double-double vs exact rationals: both round the same value to double
                tc.checkClose(s.exactMap(sim, r.v), r.exactMap, 1e-15);
                ns = s.nullSubspaceOrDefault();
                tc.verifyEqual(isempty(ns), isempty(r.nullSubspaceBasis));
                if ~isempty(ns)
                    tc.checkClose(ns.BasisMatrix, r.nullSubspaceBasis);
                    tc.checkClose(ns.Weight, r.nullSubspaceWeight);
                end
            end
        end

        function constructorContracts(tc)
            e3 = nuga.EuclideanQuadraticSpace.euclidean(3);
            ref2 = nuga.validations.ReferenceMetricContext.fromDiagonalSigns([1; 1]);
            rnd = nuga.validations.CsRandom(1);
            for cls = {'QuadraticSubspaceSuite', 'QuadraticBivectorSuite', 'QuadraticSimilitudeSuite'}
                tc.verifyError(@() feval(['nuga.validations.', cls{1}], e3, ref2, rnd, 5, @(varargin) []), 'nuga:ValueError');
            end
        end
    end

    % =============================================================================================
    %  Helpers
    % =============================================================================================
    methods
        function runSuiteCase(tc, caseName)
            %RUNSUITECASE Run one suite on its own (stub EvaluatorBase) and compare it with Python.
            rec = tc.D.suites.(caseName);
            recipe = rec.recipe;
            space = ValidationsV2Test.buildSpace(recipe);
            reference = ValidationsV2Test.buildReference(recipe);
            ev = nuga.validations.EvaluatorBase(space.Dimensions, rec.trials, rec.seed);
            printer = @(name, stats) ev.printResults(name, stats);
            switch rec.suite
                case 'subspace'
                    suite = nuga.validations.QuadraticSubspaceSuite(space, reference, ev.Random, ev.Trials, printer);
                case 'bivector'
                    suite = nuga.validations.QuadraticBivectorSuite(space, reference, ev.Random, ev.Trials, printer);
                otherwise
                    suite = nuga.validations.QuadraticSimilitudeSuite(space, reference, ev.Random, ev.Trials, printer);
            end
            suite.runAll();
            tc.compareResults(caseName, rec, ev.Results, true(size(ValidationsV2Test.resultNames(rec))));
        end

        function compareResults(tc, label, rec, results, checked)
            %COMPARERESULTS Names in order, Python pass => MATLAB pass (checked lines), order of magnitude of the maxima.
            pyNames = ValidationsV2Test.resultNames(rec);
            mNames = cellfun(@(r) r.Name, results, 'UniformOutput', false);
            mNames = mNames(:);
            tc.verifyEqual(mNames, pyNames, sprintf('%s: benchmark names / order differ', label));
            if numel(mNames) ~= numel(pyNames)
                return;
            end
            count = numel(pyNames);
            if count == 0
                tc.log(matlab.unittest.Verbosity.Terse, sprintf('%s: no benchmarks (as in Python)', label));
                return;
            end
            pyMax = rec.maxErrors(:);
            pyPassed = logical(rec.passed(:));
            mMax = cellfun(@(r) r.MaxError, results(:));
            mPassed = cellfun(@(r) r.Passed, results(:));
            ratio = log10(max(mMax, tc.ErrorFloor) ./ max(pyMax, tc.ErrorFloor));
            lines = {};
            for i = 1:count
                if ~checked(i)
                    if pyPassed(i) && ~mPassed(i)
                        lines{end + 1} = sprintf('  [evaluator line, not checked] fails in MATLAB only: %s (MATLAB %.3g, Python %.3g)', ...
                            pyNames{i}, mMax(i), pyMax(i)); %#ok<AGROW>
                    end
                    continue;
                end
                tc.verifyFalse(pyPassed(i) && ~mPassed(i), sprintf('%s: "%s" passes in Python (%.3g) but fails in MATLAB (%.3g)', ...
                    label, pyNames{i}, pyMax(i), mMax(i)));
                if ~pyPassed(i)
                    lines{end + 1} = sprintf('  fails in Python (%.3g), MATLAB %.3g [%d]: %s', pyMax(i), mMax(i), ~mPassed(i), pyNames{i}); %#ok<AGROW>
                end
                if pyPassed(i) && mPassed(i)
                    tc.verifyLessThanOrEqual(abs(ratio(i)), tc.MaxDecades, sprintf('%s: "%s" max error MATLAB %.3g vs Python %.3g', ...
                        label, pyNames{i}, mMax(i), pyMax(i)));
                end
            end
            both = checked & pyPassed & mPassed;
            c = ratio(both);
            [~, worst] = max(abs(ratio) .* both);
            tc.log(matlab.unittest.Verbosity.Terse, sprintf(['%s: %d benchmarks (%d suite lines), log10(max_MATLAB / max_Python): ' ...
                'median %+.2f, worst %+.2f (%s)\n%s'], label, count, nnz(checked), median(c), ratio(worst), pyNames{worst}, ...
                strjoin(lines, newline)));
        end

        function checkClose(tc, actual, expected, tol, mode)
            %CHECKCLOSE Same number of elements and |actual - expected| <= tol * max(1, max|expected|) ('rel') or tol ('abs').
            if nargin < 4, tol = tc.Tol; end
            if nargin < 5, mode = 'rel'; end
            actual = double(actual);
            expected = double(expected);
            tc.verifyEqual(numel(actual), numel(expected), 'element count');
            if numel(actual) ~= numel(expected)
                return;
            end
            if isequal(size(actual), size(expected).') || isvector(actual)
                actual = actual(:);
                expected = expected(:);
            else
                tc.verifyEqual(size(actual), size(expected), 'size');
            end
            if strcmp(mode, 'abs')
                bound = tol;
            else
                bound = tol * max([1; abs(expected(:))]);
            end
            same = (isnan(actual) & isnan(expected)) | (actual == expected) | abs(actual - expected) <= bound;
            tc.verifyTrue(all(same(:)), sprintf('max deviation %.3g (bound %.3g)', max(abs(actual(:) - expected(:))), bound));
        end

        function checkBlade(tc, actual, expected)
            %CHECKBLADE A nuga.validations.ReferenceBlade against a Python (grade, coordinates) record.
            tc.verifyEqual(actual.Grade, expected.grade);
            tc.checkClose(actual.Coordinates, expected.coordinates);
        end
    end

    methods (Static)
        function n = resultNames(rec)
            %RESULTNAMES Benchmark names of a record as a column cell (empty for no benchmarks).
            n = rec.names;
            if isempty(n)
                n = cell(0, 1);
            elseif ischar(n)
                n = {n};
            end
            n = n(:);
        end

        function space = buildSpace(recipe)
            %BUILDSPACE The space of a Python recipe (gen_validations_v2.build_space).
            switch recipe.kind
                case 'euclidean'
                    space = nuga.EuclideanQuadraticSpace.euclidean(recipe.n);
                case 'canonical'
                    space = nuga.CanonicalQuadraticSpace.canonical(recipe.diag(:));
                case 'witt'
                    space = nuga.WittQuadraticSpace.witt(recipe.p, recipe.q);
                case 'sylvester'
                    n = numel(recipe.diag);
                    space = nuga.SylvesterQuadraticSpace.sylvester(nuga.CanonicalQuadraticSpace.canonical(recipe.diag(:)), ...
                        recipe.scaling(:), recipe.frame, nuga.NumericalLinearAlgebraTolerances.fromDimensions(n));
            end
        end

        function reference = buildReference(recipe)
            %BUILDREFERENCE The reference metric of a Python recipe (gen_validations_v2.build_reference).
            switch recipe.kind
                case 'euclidean'
                    reference = nuga.validations.ReferenceMetricContext.fromDiagonalSigns(ones(recipe.n, 1));
                case 'canonical'
                    reference = nuga.validations.ReferenceMetricContext.fromDiagonalSigns(recipe.diag(:));
                case 'witt'
                    reference = nuga.validations.ReferenceMetricContext.fromWitt(recipe.p, recipe.q);
                case 'sylvester'
                    reference = nuga.validations.ReferenceMetricContext.fromEigenFrame(recipe.metric, recipe.frame, ...
                        recipe.eigenvalues(:));
            end
        end

        function s = stub(cls, space, reference, trials)
            %STUB A suite on a stub EvaluatorBase (seed 42), as gen_validations_v2.stub_suite.
            ev = nuga.validations.EvaluatorBase(space.Dimensions, trials, 42);
            s = feval(['nuga.validations.', cls], space, reference, ev.Random, trials, @(name, stats) ev.printResults(name, stats));
        end
    end
end
