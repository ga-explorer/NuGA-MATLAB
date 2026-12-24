classdef ValidationsX3Test < matlab.unittest.TestCase
    %VALIDATIONSX3TEST The X3 validation ports against NuGApy.
    %   Covers QuadraticBivectorsWittAccuracyEvaluator (+ CrossWittBivectorInputs),
    %   QuadraticSimilitudesWittAccuracyEvaluator (+ CrossWittSimilitudeInputs),
    %   WittMetricQuadraticValidations (+ the Hidden WittMetricQuadraticRand / Error / Failure /
    %   Report) and EuclideanMetricQuadraticValidations, run through their command-line entry
    %   points (runCrossBivectorsWitt, runCrossSimilitudesWitt, runWittMetricQuadratic,
    %   runEuclideanMetricQuadratic). The data (tests/data_validations_x3.json) comes from
    %   tools/reference/gen_validations_x3.py with the same small settings.
    %
    %   The random streams of NumPy and MATLAB differ, so the suite values are not compared one to
    %   one. For every evaluator / report the test verifies:
    %   - the same row names in the same order (report rows are the merged '<space> | <check>');
    %   - every row that passes in Python passes in MATLAB (reports: no unexpected failure and no
    %     exception for the check);
    %   - the maximum errors of rows passing in both are of the same order: both are floored at
    %     ERROR_FLOOR and log10(MATLAB / Python) must not exceed MAX_LOG10_RATIO decades (the
    %     ratios are printed per suite). Report checks whose MATLAB misses are all explained by
    %     the size of the compared values (Failure IsConditioning: a near-null reflection normal
    %     in the random draw, which the Python module itself exempts) are printed, not bounded;
    %   - the printed layout (numbers masked) and the CLI summary lines.
    %   The deterministic helpers are compared to ~1e-12 (relative, absolute below 1).
    %
    %   Run time: about 2 minutes.

    properties
        D       % decoded JSON
    end

    properties (Constant)
        Tol = 1e-12               % helpers: relative tolerance (absolute below 1)
        ERROR_FLOOR = 1e-15       % both maximum errors are floored here before the ratio
        MAX_LOG10_RATIO = 4       % "same order" bound (MATLAB above Python) for rows passing in both
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.D = jsondecode(fileread(fullfile(here, 'data_validations_x3.json')));
        end
    end

    % ================================================================== suites
    methods (Test)
        function crossBivectorsWitt(tc)
            ref = tc.D.bivectors;
            t0 = tic;
            [text, bad, evaluators] = ValidationsX3Test.runQuiet( ...
                @() nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.runCrossBivectorsWitt( ...
                ref.min, ref.max, ref.trials, ref.seed));
            fprintf('  cross-bivectors-witt (%d..%d, %d trials): %d evaluators, %.1f s\n', ref.min, ref.max, ...
                ref.trials, numel(evaluators), toc(t0));
            tc.checkEvaluators('cross-bivectors-witt', ref, evaluators);
            lines = ValidationsX3Test.splitLines(text);
            tc.verifyEqual(lines{end}, sprintf('cross-bivectors-witt: %d unexpected failures', bad), 'summary line');
            tc.verifyEqual(bad, ValidationsX3Test.failureCount(evaluators), 'bad = failed result lines');
            tc.compareLayout('cross-bivectors-witt', ValidationsX3Test.firstEvaluatorLines(lines), ref.lines);
        end

        function crossSimilitudesWitt(tc)
            ref = tc.D.similitudes;
            t0 = tic;
            [text, bad, evaluators] = ValidationsX3Test.runQuiet( ...
                @() nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.runCrossSimilitudesWitt( ...
                ref.min, ref.max, ref.trials, ref.seed));
            fprintf('  cross-similitudes-witt (%d..%d, %d trials): %d evaluators, %.1f s\n', ref.min, ref.max, ...
                ref.trials, numel(evaluators), toc(t0));
            tc.checkEvaluators('cross-similitudes-witt', ref, evaluators);
            lines = ValidationsX3Test.splitLines(text);
            tc.verifyEqual(lines{end}, sprintf('cross-similitudes-witt: %d unexpected failures', bad), 'summary line');
            tc.verifyEqual(bad, ValidationsX3Test.failureCount(evaluators), 'bad = failed result lines');
            tc.compareLayout('cross-similitudes-witt', ValidationsX3Test.firstEvaluatorLines(lines), ref.lines);
            % single evaluators on three-dimensional indefinite spaces
            for k = 1:numel(ref.singles)
                s = ref.singles(k);
                if strcmp(s.factory, 'minkowski')
                    space = nuga.WittQuadraticSpace.minkowski(s.n);
                else
                    space = nuga.WittQuadraticSpace.witt(s.p, s.q);
                end
                t0 = tic;
                e = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator(space, s.space_name, s.trials, 42);
                e.Out = @(line) [];
                e.runFullBenchmark();
                fprintf('  similitudes %s (%d,%d): %.1f s\n', s.space_name, s.p, s.q, toc(t0));
                tc.verifyEqual([space.PositiveDimensions, space.NegativeDimensions], [s.p, s.q], 'signature');
                tc.compareRows(sprintf('similitudes %s', s.space_name), ValidationsX3Test.pyRows(s.rows), ...
                    ValidationsX3Test.resultRows(e.Results));
            end
        end

        function wittMetricQuadratic(tc)
            ref = tc.D.witt_metric;
            W = 'nuga.validations.WittMetricQuadraticValidations';
            feval([W '.trialCount'], ref.trials);
            restore = onCleanup(@() feval([W '.trialCount'], []));
            t0 = tic;
            [text, bad, reports] = ValidationsX3Test.runQuiet( ...
                @() nuga.validations.WittMetricQuadraticValidations.runWittMetricQuadratic(ref.max_dim));
            fprintf('  witt-metric-quadratic (max %d, %d trials): %.1f s\n', ref.max_dim, ref.trials, toc(t0));
            tc.verifyEqual(numel(reports), 2, 'two reports');
            tc.checkReport('witt metric', ref.metric, reports{1});
            tc.checkReport('witt quadratic', ref.quadratic, reports{2});
            lines = ValidationsX3Test.splitLines(text);
            tc.verifyEqual(lines{end}, sprintf('witt-metric-quadratic: %d unexpected failures', bad), 'summary line');
            tc.compareRunLines('witt-metric-quadratic', lines(1:end - 1), [ref.metric.lines; ref.quadratic.lines]);
            delete(restore);
            tc.verifyEqual(feval([W '.trialCount']), 100, 'trialCount() restored to TRIALS');
        end

        function euclideanMetricQuadratic(tc)
            ref = tc.D.euclidean;
            W = 'nuga.validations.WittMetricQuadraticValidations';
            feval([W '.trialCount'], ref.trials);
            restore = onCleanup(@() feval([W '.trialCount'], []));
            t0 = tic;
            [text, bad, reports] = ValidationsX3Test.runQuiet( ...
                @() nuga.validations.EuclideanMetricQuadraticValidations.runEuclideanMetricQuadratic(ref.max_dim));
            fprintf('  euclidean-metric-quadratic (max %d, %d trials): %.1f s\n', ref.max_dim, ref.trials, toc(t0));
            tc.verifyEqual(numel(reports), numel(ref.reports), 'three reports');
            for k = 1:min(numel(reports), numel(ref.reports))
                tc.checkReport(sprintf('euclidean %s', ref.reports(k).space), ref.reports(k), reports{k});
            end
            lines = ValidationsX3Test.splitLines(text);
            tc.verifyEqual(lines{end}, sprintf('euclidean-metric-quadratic: %d unexpected failures', bad), ...
                'summary line');
            tc.compareRunLines('euclidean-metric-quadratic', lines(1:end - 1), ref.lines);
        end
    end

    % ================================================================== helpers
    methods (Test)
        function bivectorHelpers(tc)
            h = tc.D.helpers.bivector;
            E = 'nuga.validations.QuadraticBivectorsWittAccuracyEvaluator';
            B = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.helpers();
            ws = nuga.WittQuadraticSpace.witt(2, 1);
            e = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator(ws, '  ', 3, 42);
            tc.verifyEqual(e.SpaceName, h.space_name, 'blank name -> Witt(p,q)');
            tc.verifyEqual(feval([E '.fromDimensions'], 5, 3, 42).SpaceName, h.from_dimensions_name);
            tc.verifyEqual(feval([E '.fromSignature'], 1, 3, 3, 42).SpaceName, h.from_signature_name);
            tc.verifyError(@() nuga.validations.QuadraticBivectorsWittAccuracyEvaluator([]), 'nuga:ValueError');
            c = e.CanonicalFrame;
            tc.near(c.Orientation, h.orientation, 'orientation');
            tc.near(e.ForeignBivector.CoefficientsMatrix, h.foreign, 'foreign bivector');
            w = ws.bivectorFromCoefficientsMatrix(ValidationsX3Test.arr(h.C));
            zero = ws.bivectorFromCoefficientsMatrix(zeros(3, 3));
            o = B.transport(e.CanonicalSpace, c, w);
            tc.near(o.CoefficientsMatrix, h.transport, 'transport');
            tc.near(B.copyWitt(w).CoefficientsMatrix, h.copy, 'copyWitt');
            lus = B.logUnitScale(w);
            tc.near(lus, h.log_unit_scale, 'logUnitScale');
            tc.near(B.logUnitScale(zero), h.log_unit_scale_zero, 'logUnitScale(0)');
            tc.near(B.pfaffianPair(w), h.pfaffian_w, 'pfaffian w');
            tc.near(B.pfaffianPair(o), h.pfaffian_o, 'pfaffian o');
            tc.near(B.determinantPair(w), h.determinant_w, 'determinant w');
            tc.near(B.determinantPair(o), h.determinant_o, 'determinant o');
            tc.near(B.scaledInvariantError(B.pfaffianPair(w), B.pfaffianPair(o), sign(c.Orientation), 0.5 * 3 * lus), ...
                h.pfaffian_error, 'pfaffian error');
            tc.near(B.scaledInvariantError(B.determinantPair(w), B.determinantPair(o), 1, 3 * lus), ...
                h.determinant_error, 'determinant error');
            for k = 1:numel(h.scaled)
                s = h.scaled(k);
                tc.near(B.scaledInvariant(ValidationsX3Test.arr(s.value), ValidationsX3Test.arr(s.log_scale)), ...
                    s.result, sprintf('scaledInvariant %d', k));
            end
            for k = 1:numel(h.scaled_error)
                s = h.scaled_error(k);
                tc.near(B.scaledInvariantError(ValidationsX3Test.arr(s.expected), ValidationsX3Test.arr(s.actual), ...
                    s.orientation, ValidationsX3Test.arr(s.log_scale)), s.result, sprintf('scaledInvariantError %d', k));
            end
            tc.verifyError(@() B.scaledInvariant([1, 800], 0), 'nuga:OverflowError');
            tc.near([B.skewStorageBitMismatches(ValidationsX3Test.arr(h.C)), ...
                B.skewStorageBitMismatches(ValidationsX3Test.arr(h.bad_storage))], h.skew_storage, 'skew storage');
            tc.near([B.enumerationBitMismatches(w), B.enumerationBitMismatches(o)], h.enumeration, 'enumeration');
            B1 = [1 0; 0 1; 0 0];
            B2 = [0 0; 0.6 0.8; 0.8 -0.6];
            blades = {ws.subspace(B1, 0.8, true), ws.subspace(B2, -0.3, true), ws.subspace([1; 0; 0], 1.0, true)};
            tc.near(B.bladeReconstructionError(o, blades, c, w), h.blade_error_canonical, 'blade error (canonical)');
            tc.near(B.bladeReconstructionError(w, blades(1:2), nuga.validations.CrossRepCommon.IDENTITY_FRAME, w), ...
                h.blade_error_identity, 'blade error (identity)');
            tsub = B.transportSubspace(e.CanonicalSpace, c, ws.subspace(B2, -0.3, true));
            tc.near(tsub.getBasisMatrix(), h.transport_subspace.basis, 'transportSubspace basis');
            tc.near(tsub.Weight, h.transport_subspace.weight, 'transportSubspace weight');
            tscalar = B.transportSubspace(e.CanonicalSpace, c, ws.scalar(2.5));
            tc.near(tscalar.Weight, h.transport_subspace.scalar_weight, 'transportSubspace scalar');
            tc.verifyEqual(tscalar.SubspaceDimensions, h.transport_subspace.scalar_dims, 'transportSubspace grade 0');
            % the trial inputs
            in = e.drawInputs(1);
            tc.verifyClass(in, 'nuga.validations.CrossWittBivectorInputs');
            tc.verifyEqual(size(in.Vector), [3 1], 'input vector shape');
            tc.verifyTrue(in.KrylovDimension >= 1 && in.KrylovDimension <= 3, 'Krylov dimension range');
            tc.verifyEqual(in.Foreign.Dimensions, 4, 'foreign dimension');
        end

        function similitudeHelpers(tc)
            h = tc.D.helpers.similitude;
            A = @ValidationsX3Test.arr;
            S = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.helpers();
            ws = nuga.WittQuadraticSpace.witt(2, 1);
            e = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator(ws, '', 3, 42);
            tc.verifyEqual(e.SpaceName, h.space_name, 'default name');
            tc.near([nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.EIGEN_MATCH_TOLERANCE, ...
                nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.MIN_NORM_RATIO, ...
                nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.MIN_GRAM_RATIO], ...
                h.constants, 'constants');
            c = e.CanonicalFrame;
            identity = nuga.validations.CrossRepCommon.IDENTITY_FRAME;
            N = A(h.N);
            sim = ws.similitude(N, h.scale);
            o = S.transportSimilitude(e.CanonicalSpace, c, sim);
            tc.near(S.withColumn(N, 0.5), h.with_column, 'withColumn');
            tc.near(S.withColumn(zeros(3, 0), 2.0), h.with_column_empty, 'withColumn (no column)');
            tc.near(S.columnMatrix(A(h.v).'), h.column_matrix, 'columnMatrix');
            tc.near(S.enumeratedColumns(sim), h.enumerated, 'enumeratedColumns');
            tc.near(S.similitudeMismatch(o, sim, c), h.mismatch_transport, 'similitudeMismatch (transport)');
            tc.near(S.similitudeMismatch(ws.similitude(N * 1.001, h.scale), sim, identity), h.mismatch_perturbed, ...
                'similitudeMismatch (perturbed)');
            tc.near(S.similitudeMismatch(ws.similitude(N(:, 1), h.scale), sim, identity), h.mismatch_count, ...
                'similitudeMismatch (count)');
            X = A(h.X);
            Bm = A(h.B);
            M = A(h.A);
            tc.near(S.pinvResidual(Bm, X), h.pinv_residual, 'pinvResidual');
            tc.near(S.spanResidual(Bm, X), h.span_residual, 'spanResidual');
            tc.near(S.spanResidual(Bm, X(:, 1)), h.span_residual_count, 'spanResidual (count)');
            tc.near(S.spanResidual(zeros(3, 0), zeros(3, 0)), h.span_residual_empty, 'spanResidual (empty)');
            tc.near(S.invarianceResidual(M, Bm), h.invariance_residual, 'invarianceResidual');
            tc.near(S.invarianceResidual(M, zeros(3, 0)), h.invariance_residual_empty, 'invarianceResidual (empty)');
            tc.near(S.stackBases({Bm, X}), h.stack, 'stackBases');
            tc.verifyEqual(size(S.stackBases({})), A(h.stack_empty_shape).', 'stackBases({})');
            th = h.theta;
            cs = cos(th);
            sn = sin(th);
            R = [cs -sn 0; sn cs 0; 0 0 1];
            vr = [1; 0; 0] / sqrt(2);
            vi = [0; -1; 0] / sqrt(2);
            e2 = [0; 0; 1];
            P = @(lams, vecs) struct('Eigenvalue', lams, 'Eigenvector', vecs);
            pairs = P({complex(1, 0), complex(cs, sn), complex(cs, -sn)}, {e2, vr, vi});
            pairsFar = P({complex(cs, -sn), complex(2, 0), complex(cs, sn)}, {vi, e2, vr});
            lonely = P({complex(cs, sn)}, {vr});
            evExpected = P({complex(1, 0), complex(0.6, 0.8), complex(0.6, -0.8)}, {e2, vr, vi});
            evActual = P({complex(1.0000001, 0), complex(0.6, -0.8), complex(2, 0)}, {e2, vi, e2});
            tc.near(S.eigenvalueListError(evExpected, evActual), h.eigenvalue_list_error, 'eigenvalueListError');
            tc.near(S.eigenvalueListError(evExpected, evExpected), h.eigenvalue_list_error_self, ...
                'eigenvalueListError (self)');
            tc.near(S.eigenpairResidual(R, pairs, identity, 1e-12), h.eigenpair_identity, 'eigenpairResidual');
            tc.near(S.eigenpairResidual(R, pairs, c, 1e-12), h.eigenpair_canonical, 'eigenpairResidual (canonical)');
            tc.near(S.eigenpairResidual(R, pairsFar, identity, 1e-12), h.eigenpair_far, 'eigenpairResidual (far)');
            tc.near(S.eigenpairResidual(R, lonely, identity, 1e-12), h.eigenpair_lonely, 'eigenpairResidual (lonely)');
            H = double(ws.getHadamardMatrix());
            cspace = e.CanonicalSpace;
            plane = [1 0; 0 1; 0 0];
            tilted = [1 0; 0 1; 0 0.01];
            ES = @(lams, subs) struct('Eigenvalue', lams, 'Subspace', subs);
            expectedEs = ES({complex(1, 0), complex(cs, sn), complex(cs, -sn)}, ...
                {ws.subspace(e2, 1.0, true), ws.subspace(plane, 1.0, true), ws.subspace(plane, 1.0, true)});
            actualEs = ES({complex(cs, sn) + 1e-9, complex(1, 0), complex(-1, 0)}, ...
                {cspace.subspace(H.' * plane, 1.0, true), cspace.subspace(H.' * e2, 1.0, true), ...
                cspace.subspace(H.' * tilted, 1.0, false)});
            tc.near(S.eigenspaceErrors(expectedEs, actualEs, c), h.eigenspace_errors, 'eigenspaceErrors');
            invExpected = {ws.subspace(e2, 1.0, true), ws.subspace(plane, 1.0, true)};
            invActual = {cspace.subspace(H.' * e2, 1.0, true), cspace.subspace(H.' * tilted, 1.0, false)};
            tc.near(S.invariantListErrors(invExpected, invActual, R, c), h.invariant_list_errors, 'invariantListErrors');
            tc.near(S.invariantListErrors(invExpected, invActual(1), R, c), h.invariant_list_errors_count, ...
                'invariantListErrors (count)');
            tc.near([S.similaritySelfBits(sim), S.similaritySelfBits(o)], h.similarity_self_bits, 'similaritySelfBits');
            v = A(h.v);
            tc.near(e.wittNormSq(v), h.witt_norm_sq, 'wittNormSq');
            tc.near(e.canonicalNormSq(v), h.canonical_norm_sq, 'canonicalNormSq');
            tc.near(e.wittNormSq(zeros(3, 1)), h.witt_norm_sq_zero, 'wittNormSq(0)');
            % the trial inputs
            in = e.drawInputs(2);
            tc.verifyClass(in, 'nuga.validations.CrossWittSimilitudeInputs');
            tc.verifyEqual(in.A.Count, 2, 'reflection count');
            tc.verifyEqual(in.ZeroScale.ScalingFactor, 0.0, 'zero scale');
            tc.verifyTrue(in.Index >= 0 && in.Index < max(1, in.A.Count), 'index range (0-based)');
            tc.verifyTrue(isempty(in.NullNormal) || abs(e.wittNormSq(in.NullNormal)) <= 1e-8 * (in.NullNormal.' * ...
                in.NullNormal), 'null normal');
        end

        function metricHelpers(tc)
            h = tc.D.helpers.metric;
            A = @ValidationsX3Test.arr;
            M = nuga.validations.WittMetricQuadraticValidations.helpers();
            W = 'nuga.validations.WittMetricQuadraticValidations';
            tc.verifyEqual(nuga.validations.WittMetricQuadraticValidations.TRIALS, h.trials_constant, 'TRIALS');
            tc.verifyEqual(numel(nuga.validations.WittMetricQuadraticValidations.METRIC_VALIDATIONS), 9, ...
                'METRIC_VALIDATIONS');
            tc.verifyEqual(numel(nuga.validations.WittMetricQuadraticValidations.QUADRATIC_VALIDATIONS), 10, ...
                'QUADRATIC_VALIDATIONS');
            ws = nuga.WittQuadraticSpace.witt(2, 1);
            Ma = A(h.Ma);
            Mb = A(h.Mb);
            tc.near(M.fro(Ma), h.fro_matrix, 'fro (matrix)');
            tc.near(M.fro(Ma(:, 1)), h.fro_vector, 'fro (vector)');
            tc.nearError(M.dist(Ma, Mb), h.dist_matrix, 'dist (matrix)');
            tc.nearError(M.dist(Ma(:, 1), Mb(:, 1).'), h.dist_vector, 'dist (vector, any orientation)');
            N = [1.0 0.2; 0.3 -1.0; 0.5 0.4];
            sim = ws.similitude(N, 1.7);
            simNear = ws.similitude(A(h.near_null), 0.9);
            tc.near(M.reflectionConditioning(sim), h.conditioning, 'reflectionConditioning');
            tc.near(M.reflectionConditioning(simNear), h.conditioning_near, 'reflectionConditioning (near null)');
            tc.near(M.reflectionConditioning(ws.similitude(zeros(3, 0), 2.0)), h.conditioning_identity, ...
                'reflectionConditioning (identity)');
            other = sim.getSimilarityMatrix() + 1e-3;
            tc.nearError(M.simDist(sim, other), h.sim_dist, 'simDist');
            tc.nearError(M.simDist(simNear, other), h.sim_dist_near, 'simDist (near null)');
            sa = ws.subspace([0 0; 0.6 0.8; 0.8 -0.6], -0.3, true);
            sb = ws.subspace([1 0; 0 1; 0 0], 0.8, true);
            sv = ws.subspace([1; 0; 0], 1.5, true);
            tc.nearError(M.kvectorDistance(sa, sb), h.kvector_same, 'kvectorDistance (same grade)');
            tc.nearError(M.kvectorDistance(sa, sv), h.kvector_grades, 'kvectorDistance (grades)');
            tc.nearError(M.kvectorDistance(ws.scalar(2.0), ws.scalar(-0.5)), h.kvector_scalars, ...
                'kvectorDistance (scalars)');
            % Failure
            F = @nuga.validations.WittMetricQuadraticFailure;
            failures = {F('WittSpace (2, 1)', 'Space: norm squared', 3, 2.5e-9, 1e-10, 40.0), ...
                F('S', 'C', 0, NaN, 1e-10), F('S', 'C', 7, 3e-6, 1e-6, Inf)};
            for k = 1:numel(failures)
                tc.verifyEqual(failures{k}.toString(), h.failures(k).text, sprintf('Failure %d text', k));
                tc.near(failures{k}.RelativeError, h.failures(k).relative, sprintf('Failure %d relative', k));
                tc.verifyEqual(failures{k}.IsConditioning, h.failures(k).conditioning, sprintf('Failure %d cond.', k));
            end
            % Report
            E = @nuga.validations.WittMetricQuadraticError;
            r = nuga.validations.WittMetricQuadraticReport('WittSpace (2, 1)');
            r.check('a', 0, @() 1e-12, 1e-10);
            r.check('a', 1, @() -3e-10, 1e-10);
            r.check('b', 0, @() E(5e-10, 100.0), 1e-10);
            r.check('b', 1, @() ValidationsX3Test.raise('nuga:ZeroDivisionError', 'division by zero'), 1e-10);
            r.check('c', 0, @() E(2e-11, 3.0), 1e-10);
            r.check('b', 2, @() 1e-11, 1e-10);
            total = nuga.validations.WittMetricQuadraticReport('Total');
            total.merge(r);
            total.merge(r);
            tc.compareReport('Report', r, h.report);
            tc.compareReport('merged Report', total, h.total);
            tc.near(r.maxError('a'), 3e-10, 'maxError');
            tc.verifyError(@() r.tolerance('missing'), 'nuga:KeyError');
            % a custom validation run (FAILED line, worst failure) and the AssertionError message
            [out, sink] = ValidationsX3Test.collector();
            rep = feval([W '.validateAllMetricSpaces'], 3, out, {@ValidationsX3Test.customValidation});
            tc.verifyEqual(ValidationsX3Test.linesOf(sink), h.custom_lines, 'custom run lines');
            try
                feval([W '.raiseOnFailures'], {rep}, true);
                tc.verifyFail('raiseOnFailures did not raise');
            catch ME
                tc.verifyEqual(ME.identifier, 'nuga:AssertionError', 'AssertionError identifier');
                tc.verifyEqual(ME.message, h.custom_raise, 'AssertionError message');
            end
            % space lists
            spaces = feval([W '.getMetricSpaces'], 5);
            tc.verifyEqual({spaces.Name}.', h.metric_space_names, 'getMetricSpaces names');
            tc.verifyEqual(reshape(arrayfun(@(s) s.Converter.Dimensions, spaces), [], 1), h.metric_space_dims(:), ...
                'getMetricSpaces dims');
            spaces = feval([W '.getQuadraticSpaces'], 5);
            tc.verifyEqual({spaces.Name}.', h.quadratic_space_names, 'getQuadraticSpaces names');
            tc.verifyClass(spaces(1).QuadraticSpace, 'nuga.SylvesterQuadraticSpace');
            % the random source
            source = nuga.validations.WittMetricQuadraticRand(7);
            s = source.skewMatrix(4);
            tc.verifyEqual(s, -s.', 'skewMatrix is skew');
            tc.verifyTrue(all(abs(s(:)) <= 1), 'skewMatrix range');
            k = arrayfun(@(t) source.getInt32(1, 4), 1:50);
            tc.verifyTrue(all(k >= 1 & k <= 3), 'getInt32 range');
            x = source.getFloat64(0.1, 3.1);
            tc.verifyTrue(x >= 0.1 && x < 3.1, 'getFloat64 range');
            tc.verifyEqual(double(E(2.5, 0.5)), 2.5, 'double(Error)');
            tc.verifyEqual(E(2.5, 0.5).Scale, 1.0, 'Error scale floor');
            tc.verifyEqual(E(2.5, NaN).Scale, 1.0, 'Error scale NaN -> 1 (Python max)');
        end

        function euclideanHelpers(tc)
            h = tc.D.helpers.euclidean;
            E = 'nuga.validations.EuclideanMetricQuadraticValidations';
            tc.verifyEqual(nuga.validations.EuclideanMetricQuadraticValidations.DEFAULT_TOLERANCE, h.default_tolerance, ...
                'DEFAULT_TOLERANCE');
            overrides = nuga.validations.EuclideanMetricQuadraticValidations.TOLERANCE_OVERRIDES;
            kinds = {'Witt', 'Canonical', 'Sylvester'};
            for k = 1:numel(kinds)
                m = overrides.(kinds{k});
                ref = h.overrides.(kinds{k});
                tc.verifyEqual(numel(m.keys()), numel(ref.keys), sprintf('overrides %s count', kinds{k}));
                if ~isempty(ref.keys)
                    tc.verifyEqual(m.keys().', ref.keys, sprintf('overrides %s keys', kinds{k}));
                    tc.near(cell2mat(m.values()), ref.values, sprintf('overrides %s values', kinds{k}));
                end
                spaces = feval([E '.getSpaces'], kinds{k}, 4);
                tc.verifyEqual({spaces.Name}.', h.spaces.(kinds{k}).names, sprintf('getSpaces %s names', kinds{k}));
                tc.verifyEqual(reshape(arrayfun(@(s) s.Space.Dimensions, spaces), [], 1), h.spaces.(kinds{k}).dims(:), ...
                    sprintf('getSpaces %s dims', kinds{k}));
                tc.verifyEqual(arrayfun(@(s) {erase(class(s.Space), 'nuga.')}, spaces).', ...
                    h.spaces.(kinds{k}).classes, sprintf('getSpaces %s classes', kinds{k}));
            end
            tc.verifyError(@() feval([E '.getSpaces'], 'Galilean', 4), 'nuga:KeyError');
            tc.verifyEqual(numel(nuga.validations.EuclideanMetricQuadraticValidations.ALL_VALIDATIONS), 10, 'ALL_VALIDATIONS');
            r = nuga.validations.WittMetricQuadraticReport('X');
            check = feval([E '.checker'], r, overrides.Canonical);
            check('Subspace: gap distance', 0, @() 5e-8);
            check('Space: norm squared', 0, @() 5e-8);
            check('Bivector: exp', 0, @() nuga.validations.WittMetricQuadraticError(5e-12, 2.0));
            tc.verifyEqual(r.Names.', h.checker.names, 'checker names');
            tc.near(r.Tolerances, h.checker.tol, 'checker tolerances');
            tc.near(r.MaxErrors, h.checker.max, 'checker max errors');
            tc.verifyEqual(numel(r.Failures), h.checker.failures, 'checker failures');
        end
    end

    % ================================================================== comparison plumbing
    methods
        function checkEvaluators(tc, tag, ref, evaluators)
            % Same evaluator list (names, signatures, trials) and row comparison per evaluator.
            tc.verifyEqual(numel(evaluators), numel(ref.evaluators), sprintf('%s: evaluator count', tag));
            allPy = cell(0, 4);
            allMl = cell(0, 4);
            for k = 1:min(numel(evaluators), numel(ref.evaluators))
                e = evaluators{k};
                r = ref.evaluators(k);
                label = sprintf('%s %s (%d,%d)', tag, r.space_name, r.p, r.q);
                tc.verifyEqual({e.SpaceName, e.Dimensions, e.Trials, e.WittSpace.PositiveDimensions, ...
                    e.WittSpace.NegativeDimensions}, {r.space_name, r.dims, r.trials, r.p, r.q}, [label ': evaluator']);
                py = ValidationsX3Test.pyRows(r.rows);
                ml = ValidationsX3Test.resultRows(e.Results);
                tc.compareRows(label, py, ml, false);
                if size(py, 1) == size(ml, 1)
                    allPy = [allPy; py]; %#ok<AGROW>
                    allMl = [allMl; ml]; %#ok<AGROW>
                end
            end
            ValidationsX3Test.printRatios([tag ' (all evaluators)'], allPy, allMl);
        end

        function checkReport(tc, tag, ref, report)
            % Same counts where Python has none, rows compared by name / pass / order of magnitude.
            fprintf('  %s: %d rows, %d failures (%d unexpected, %d exceptions); Python: %d rows, %d failures (%d unexpected, %d exceptions)\n', ...
                tag, numel(report.Names), numel(report.Failures), numel(report.UnexpectedFailures), ...
                numel(report.Exceptions), numel(ref.rows), ref.failures, ref.unexpected, ref.exceptions);
            tc.verifyEqual(report.Space, ref.space, [tag ': report label']);
            tc.compareRows(tag, ValidationsX3Test.pyRows(ref.rows), ValidationsX3Test.reportRows(report));
            if ref.unexpected == 0 && ref.exceptions == 0
                tc.verifyTrue(report.Passed, [tag ': report passes in Python but not in MATLAB']);
            end
        end

        function compareRows(tc, tag, py, ml, printRatios)
            % Names in order, Python pass => MATLAB pass, same order of magnitude of the maxima.
            if nargin < 5
                printRatios = true;
            end
            tc.verifyEqual(ml(:, 1), py(:, 1), sprintf('%s: row names', tag));
            n = min(size(py, 1), size(ml, 1));
            lost = {};
            for k = 1:n
                if py{k, 4} && ~ml{k, 4}
                    lost{end + 1} = sprintf('%s: Python %.3g, MATLAB %.3g', ml{k, 1}, py{k, 2}, ml{k, 2}); %#ok<AGROW>
                end
            end
            tc.verifyEmpty(lost, sprintf('%s: rows passing in Python and failing in MATLAB:\n%s', tag, ...
                strjoin(lost, newline)));
            ratios = ValidationsX3Test.ratiosOf(py(1:n, :), ml(1:n, :));
            if printRatios
                ValidationsX3Test.printRatios(tag, py(1:n, :), ml(1:n, :));
            end
            conditioning = false(n, 1);
            if size(ml, 2) >= 5
                conditioning = cellfun(@(x) logical(x), ml(1:n, 5));
            end
            for k = find(ratios > ValidationsX3Test.MAX_LOG10_RATIO & conditioning)'
                fprintf(['    (absolute-tolerance misses within relative tolerance in MATLAB, ratio not checked: ' ...
                    '%s: MATLAB %.3g, Python %.3g)\n'], ml{k, 1}, ml{k, 2}, py{k, 2});
            end
            far = find(ratios > ValidationsX3Test.MAX_LOG10_RATIO & ~conditioning);
            tc.verifyEmpty(far, sprintf('%s: MATLAB maximum errors more than %d decades above Python: %s', tag, ...
                ValidationsX3Test.MAX_LOG10_RATIO, strjoin(ml(far, 1), '; ')));
            for k = find(ratios < -ValidationsX3Test.MAX_LOG10_RATIO)'
                fprintf('    (MATLAB much smaller than Python: %s: MATLAB %.3g, Python %.3g)\n', ml{k, 1}, ...
                    ml{k, 2}, py{k, 2});
            end
        end

        function compareLayout(tc, tag, ml, py)
            % The first evaluator's printed lines with the numbers masked.
            mask = @(c) regexprep(c, '(-?\d\.\d{5}E[+-]\d{2}|NAN|-?INF)', '#');
            tc.verifyEqual(mask(ml(:)), mask(py(:)), sprintf('%s: printed layout', tag));
        end

        function compareRunLines(tc, tag, ml, py)
            % Progress lines of the metric / quadratic drivers; result lines up to their notes.
            tc.verifyEqual(numel(ml), numel(py), sprintf('%s: line count', tag));
            n = min(numel(ml), numel(py));
            strip = @(s) regexprep(s, ' \(\d+ absolute-tolerance misses within relative tolerance\)', '');
            for k = 1:n
                if contains(py{k}, 'validation FAILED')
                    continue;       % Python failures need not reproduce (none at these settings)
                end
                tc.verifyEqual(strip(ml{k}), strip(py{k}), sprintf('%s: line %d', tag, k));
            end
        end

        function compareReport(tc, tag, r, ref)
            tc.verifyEqual(r.Space, ref.space, [tag ': space']);
            tc.verifyEqual(r.Names.', ref.names, [tag ': names']);
            tc.near(r.MaxErrors, ref.max, [tag ': max errors']);
            tc.near(r.Tolerances, ref.tol, [tag ': tolerances']);
            tc.verifyEqual(cellfun(@(f) f.toString(), r.Failures, 'UniformOutput', false).', ref.failures, ...
                [tag ': failures']);
            tc.verifyEqual(numel(r.UnexpectedFailures), ref.unexpected, [tag ': unexpected']);
            tc.verifyEqual(r.Passed, ref.passed, [tag ': passed']);
            tc.verifyEqual(numel(r.Exceptions), numel(ref.exceptions), [tag ': exceptions']);
            for k = 1:min(numel(r.Exceptions), numel(ref.exceptions))
                x = r.Exceptions(k);
                y = ref.exceptions(k);
                tc.verifyEqual({x.Space, x.Check, x.Trial, x.Message}, {y.space, y.check, y.trial, y.message}, ...
                    sprintf('%s: exception %d', tag, k));
            end
        end

        function nearError(tc, e, ref, label)
            tc.verifyClass(e, 'nuga.validations.WittMetricQuadraticError', [label ': class']);
            tc.near(e.Value, ref.value, [label ': value']);
            tc.near(e.Scale, ref.scale, [label ': scale']);
        end

        function near(tc, actual, expected, label)
            actual = double(actual);
            expected = ValidationsX3Test.arr(expected);
            if isvector(actual) && isvector(expected)
                actual = actual(:);
                expected = expected(:);
            end
            tc.verifyEqual(size(actual), size(expected), [label ': size']);
            if ~isequal(size(actual), size(expected))
                return;
            end
            same = (isnan(actual) & isnan(expected)) | (actual == expected);
            scale = max(1, abs(expected));
            err = abs(actual - expected) ./ scale;
            err(same) = 0;
            tc.verifyLessThanOrEqual(max([err(:); 0]), ValidationsX3Test.Tol, label);
        end
    end

    methods (Static, Access = private)
        function varargout = runQuiet(fn) %#ok<INUSD> (used inside the evalc string)
            % [text, outputs...] = runQuiet(fn): fn's outputs with its console output captured.
            n = max(nargout - 1, 0);
            outputs = cell(1, n);
            text = evalc('[outputs{:}] = fn();');
            varargout = [{text}, outputs];
        end

        function customValidation(~, rep)
            % The custom metric validation of gen_validations_x3.py.
            E = @nuga.validations.WittMetricQuadraticError;
            rep.check('Custom: absolute', 0, @() E(3e-9, 2.0), 1e-10);
            rep.check('Custom: absolute', 1, @() E(4e-9, 1e3), 1e-10);
            rep.check('Custom: raises', 0, @() ValidationsX3Test.raise('nuga:ZeroDivisionError', ...
                'division by zero'), 1e-10);
        end

        function n = failureCount(evaluators)
            n = 0;
            for k = 1:numel(evaluators)
                n = n + numel(evaluators{k}.failures());
            end
        end

        function lines = splitLines(text)
            lines = regexp(text, '\n', 'split').';     % keeps empty lines (strsplit collapses them)
            if ~isempty(lines) && isempty(lines{end})
                lines(end) = [];
            end
        end

        function lines = firstEvaluatorLines(lines)
            starts = find(startsWith(lines, '--- Accuracy Benchmark'));
            if numel(starts) > 1
                lines = lines(1:starts(2) - 1);
            end
        end

        function ratios = ratiosOf(py, ml)
            % log10(MATLAB / Python) of the floored maxima of rows passing in both (0 for the others).
            ratios = zeros(size(py, 1), 1);
            fl = ValidationsX3Test.ERROR_FLOOR;
            for k = 1:size(py, 1)
                p = py{k, 2};
                m = ml{k, 2};
                if py{k, 4} && ml{k, 4} && isfinite(p) && isfinite(m)
                    ratios(k) = log10(max(abs(m), fl) / max(abs(p), fl));
                end
            end
        end

        function printRatios(tag, py, ml)
            ratios = ValidationsX3Test.ratiosOf(py, ml);
            used = cellfun(@(x) x, py(:, 4)) & cellfun(@(x) x, ml(:, 4));
            if any(used)
                r = ratios(used);
                names = ml(used, 1);
                pv = py(used, 2);
                mv = ml(used, 2);
                [~, worst] = max(abs(r));
                fprintf(['  %s: %d rows, log10(MATLAB/Python max error): median %+.2f, mean |.| %.2f, ' ...
                    'max |.| %.2f (%s: MATLAB %.3g, Python %.3g)\n'], tag, nnz(used), median(r), mean(abs(r)), ...
                    abs(r(worst)), names{worst}, mv{worst}, pv{worst});
            end
        end

        function rows = pyRows(s)
            % JSON rows (struct array name/max/tol/passed) as an n x 4 cell.
            rows = cell(numel(s), 4);
            for k = 1:numel(s)
                rows(k, :) = {s(k).name, ValidationsX3Test.arr(s(k).max), ValidationsX3Test.arr(s(k).tol), ...
                    logical(s(k).passed)};
            end
        end

        function rows = resultRows(results)
            % A cell of BenchmarkResult as an n x 4 cell {name, max, tol, passed}.
            rows = cell(numel(results), 4);
            for k = 1:numel(results)
                r = results{k};
                rows(k, :) = {r.Name, r.MaxError, r.DisplayTolerance, logical(r.Passed)};
            end
        end

        function rows = reportRows(report)
            % A report as an n x 5 cell {name, max, tol, passed, conditioning}: passed = no unexpected
            % failure and no exception for the merged check '<space> | <check>'; conditioning = the
            % check has misses explained by the size of the compared values (Failure.IsConditioning:
            % near-null reflection normals), whose maximum error is not bounded against Python's.
            explained = {};
            for k = 1:numel(report.Failures)
                f = report.Failures{k};
                if f.IsConditioning
                    explained{end + 1} = sprintf('%s | %s', f.Space, f.Check); %#ok<AGROW>
                end
            end
            bad = {};
            unexpected = report.UnexpectedFailures;
            for k = 1:numel(unexpected)
                bad{end + 1} = sprintf('%s | %s', unexpected{k}.Space, unexpected{k}.Check); %#ok<AGROW>
            end
            for k = 1:numel(report.Exceptions)
                bad{end + 1} = sprintf('%s | %s', report.Exceptions(k).Space, report.Exceptions(k).Check); %#ok<AGROW>
            end
            rows = cell(numel(report.Names), 5);
            for k = 1:numel(report.Names)
                rows(k, :) = {report.Names{k}, report.MaxErrors(k), report.Tolerances(k), ...
                    ~any(strcmp(bad, report.Names{k})), any(strcmp(explained, report.Names{k}))};
            end
        end

        function v = arr(x)
            % JSON value -> double: "NaN"/"Infinity"/"-Infinity" strings, nested cells of rows.
            if isnumeric(x) || islogical(x)
                v = double(x);
            elseif ischar(x)
                switch x
                    case 'NaN', v = NaN;
                    case 'Infinity', v = Inf;
                    case '-Infinity', v = -Inf;
                    otherwise, error('ValidationsX3Test:json', 'Unexpected JSON string %s', x);
                end
            elseif iscell(x)
                parts = cellfun(@ValidationsX3Test.arr, x, 'UniformOutput', false);
                if all(cellfun(@isscalar, parts))
                    v = reshape(cell2mat(parts), [], 1);
                else
                    v = cell2mat(cellfun(@(p) reshape(p, 1, []), parts(:), 'UniformOutput', false));
                end
            else
                error('ValidationsX3Test:json', 'Unexpected JSON value of class %s', class(x));
            end
        end

        function [out, sink] = collector()
            % out(line) appends line to sink (a containers.Map index -> line).
            sink = containers.Map('KeyType', 'double', 'ValueType', 'any');
            out = @(line) ValidationsX3Test.appendLine(sink, line);
        end

        function appendLine(sink, line)
            sink(sink.Count + 1) = line; %#ok<NASGU> (a handle: containers.Map)
        end

        function lines = linesOf(sink)
            lines = sink.values()';
        end

        function v = raise(identifier, message)
            % A callable that throws (Python 1 / 0).
            v = [];
            error(identifier, '%s', message);
        end
    end
end
