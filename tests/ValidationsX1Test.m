classdef ValidationsX1Test < matlab.unittest.TestCase
    %VALIDATIONSX1TEST The Euclidean cross-representation evaluators (spaces, subspaces, bivectors, similitudes) against NuGApy.
    %   The data (tests/data_validations_x1.json) comes from tools/reference/gen_validations_x1.py:
    %   for each of the four evaluators (quadratic_{spaces,subspaces,bivectors,similitudes}_euclidean),
    %   the result lines of the full benchmark at small settings (dimensions 2..5, 4 trials, seed 42),
    %   the per-trial values, the flags of native NumPy runs at probe seeds, and reference values of the
    %   deterministic helpers on explicit inputs.
    %
    %   Same inputs: the generator runs the Python evaluators with a replica of the MATLAB CsRandom
    %   stream (checked here through the drawn inputs, to 1e-12), so both sides evaluate the very same
    %   trial inputs; only the library's own random draws (rng(seed), randomizeBasis, the global
    %   stream) differ, and the evaluators compare those within one language. The checks are:
    %   - the same result lines (dimension, name) in the same order; lines Python prints only in some
    %     runs (the "[<rep> failures]" lines) are matched by key;
    %   - every line that passes in Python at seed 42 and at every probe seed ("robust") passes in MATLAB;
    %   - the maximum errors are of the same order: log10 of the MATLAB / Python ratio (both floored at
    %     ERROR_FLOOR) at most MAX_LOG10_RATIO for lines passing in both (all ratios are logged);
    %   - the per-trial values: same counts and |MATLAB - Python| <= VALUE_TOL * max(1, |Python|)
    %     (the largest differences are logged);
    %   - the helpers (module functions, per-representation error functions on explicit inputs, the
    %     drawn inputs and random helpers) to ~1e-12;
    %   - the command-line entry points (run*Euclidean) and the constructor checks.
    %
    %   Run time: about 50 s (the four evaluators at the generator settings take about 40 s).

    properties
        D       % decoded JSON
    end

    properties (TestParameter)
        Evaluator = {'QuadraticSpacesEuclideanAccuracyEvaluator', 'QuadraticSubspacesEuclideanAccuracyEvaluator', ...
            'QuadraticBivectorsEuclideanAccuracyEvaluator', 'QuadraticSimilitudesEuclideanAccuracyEvaluator'}
    end

    properties (Constant)
        Tol = 1e-12               % helpers: relative tolerance (absolute below 1)
        ERROR_FLOOR = 1e-15       % both maximum errors are floored here before the ratio
        MAX_LOG10_RATIO = 3       % "same order" bound for lines passing in both
        VALUE_TOL = 1e-9          % per-trial values: |MATLAB - Python| / max(1, |Python|)
        REPS = {'Canonical', 'Sylvester', 'Witt'}
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.D = jsondecode(fileread(fullfile(here, 'data_validations_x1.json')));
        end
    end

    methods (Test)
        function benchmarks(tc, Evaluator)
            ref = tc.D.evaluators.(Evaluator);
            py = ValidationsX1Test.pythonLines(ref.results);
            t0 = tic;
            results = {};
            for n = reshape(double(ref.dims), 1, [])
                e = feval(['nuga.validations.', Evaluator], n, double(ref.trials), double(ref.seed));
                e.Out = @(s) [];
                e.runFullBenchmark();
                results = [results, e.Results]; %#ok<AGROW>
            end
            elapsed = toc(t0);
            ml = ValidationsX1Test.matlabLines(results);

            % same lines in the same order (optional lines aside)
            pyReq = py(~py.Optional, :);
            mlReq = ml(~ismember(ml.Key, py.Key(py.Optional)) & ~ValidationsX1Test.isFailureLine(ml.Name), :);
            tc.verifyEqual(height(mlReq), height(pyReq), sprintf('%s: %d required lines in MATLAB, %d in Python.', ...
                Evaluator, height(mlReq), height(pyReq)));
            count = min(height(mlReq), height(pyReq));
            orderDiffs = find(~strcmp(mlReq.Key(1:count), pyReq.Key(1:count)));
            tc.verifyEmpty(orderDiffs, sprintf('%s: lines differ, first at %d:\n  Python: %s\n  MATLAB: %s', Evaluator, ...
                firstOr(orderDiffs), keyAt(pyReq, orderDiffs), keyAt(mlReq, orderDiffs)));

            % optional lines: matched by key
            pyOpt = py(py.Optional, :);
            mlOpt = ml(~ismember(ml.Key, mlReq.Key), :);
            [~, ip, im] = intersect(pyOpt.Key, mlOpt.Key, 'stable');
            pairsP = [pyReq(1:count, :); pyOpt(ip, :)];
            pairsM = [mlReq(1:count, :); mlOpt(im, :)];
            onlyM = setdiff(mlOpt.Key, pyOpt.Key, 'stable');
            tc.verifyEmpty(onlyM, sprintf('%s: lines printed only in MATLAB:\n%s', Evaluator, strjoin(onlyM, newline)));

            % every robust Python pass is a MATLAB pass
            lost = find(pairsP.Robust & ~pairsM.Passed);
            lostText = arrayfun(@(i) sprintf('  %s: Python %.3g (probe max %.3g), MATLAB %.3g', pairsP.Key{i}, ...
                pairsP.MaxError(i), pairsP.ProbeMaxError(i), pairsM.MaxError(i)), lost, 'UniformOutput', false);
            tc.verifyEmpty(lost, sprintf('%s: %d lines pass in Python (every seed) but fail in MATLAB:\n%s', Evaluator, ...
                numel(lost), strjoin(lostText, newline)));
            tc.verifyEqual(pairsM.Tolerance, pairsP.Tolerance, sprintf('%s: display tolerances differ.', Evaluator));
            chance = find(pairsP.Passed & ~pairsP.Robust & ~pairsM.Passed);

            % maximum errors of the same order
            floorP = max(pairsP.MaxError, ValidationsX1Test.ERROR_FLOOR);
            floorM = max(pairsM.MaxError, ValidationsX1Test.ERROR_FLOOR);
            ratio = log10(floorM ./ floorP);
            finite = isfinite(ratio);
            both = pairsP.Passed & pairsM.Passed & finite;
            far = find(both & abs(ratio) > ValidationsX1Test.MAX_LOG10_RATIO);
            farText = arrayfun(@(i) sprintf('  %s: Python %.3g, MATLAB %.3g', pairsP.Key{i}, pairsP.MaxError(i), ...
                pairsM.MaxError(i)), far, 'UniformOutput', false);
            tc.verifyEmpty(far, sprintf('%s: %d maximum errors differ from Python''s by more than %d decades:\n%s', ...
                Evaluator, numel(far), ValidationsX1Test.MAX_LOG10_RATIO, strjoin(farText, newline)));

            % per-trial values (same inputs on both sides): same counts, values within VALUE_TOL
            % (relative above 1: mismatch counts must agree)
            sizeDiffs = find(cellfun(@numel, pairsP.Values) ~= cellfun(@numel, pairsM.Values));
            tc.verifyEmpty(sizeDiffs, sprintf('%s: per-trial value counts differ, first at %s.', Evaluator, ...
                keyAt(pairsP, sizeDiffs)));
            same = setdiff(1:height(pairsP), sizeDiffs);
            diffs = zeros(height(pairsP), 1);
            for i = same
                d = abs(pairsM.Values{i} - pairsP.Values{i}) ./ max(1, abs(pairsP.Values{i}));
                d(isnan(d) & isnan(pairsM.Values{i}) & isnan(pairsP.Values{i})) = 0;
                d(pairsM.Values{i} == pairsP.Values{i}) = 0;      % equal infinities
                diffs(i) = max([0; d(:)], [], 'includenan');
            end
            exact = sum(diffs(same) == 0);
            off = find(diffs > ValidationsX1Test.VALUE_TOL | isnan(diffs));
            offText = arrayfun(@(i) sprintf('  %s: largest per-trial difference %.3g (Python max %.3g, MATLAB max %.3g)', ...
                pairsP.Key{i}, diffs(i), pairsP.MaxError(i), pairsM.MaxError(i)), off, 'UniformOutput', false);
            tc.verifyEmpty(off, sprintf('%s: %d lines with per-trial values differing by more than %g:\n%s', Evaluator, ...
                numel(off), ValidationsX1Test.VALUE_TOL, strjoin(offText, newline)));
            [~, order] = sort(diffs, 'descend');
            worstDiff = order(1:min(3, end));
            worstDiffText = arrayfun(@(i) sprintf('    %.3g  %s (Python max %.3g, MATLAB max %.3g)', diffs(i), ...
                pairsP.Key{i}, pairsP.MaxError(i), pairsM.MaxError(i)), worstDiff, 'UniformOutput', false);

            [~, order] = sort(abs(ratio(finite)), 'descend');
            fr = find(finite);
            worst = fr(order(1:min(3, end)));
            worstText = arrayfun(@(i) sprintf('    %+.2f  %s (Python %.3g, MATLAB %.3g)', ratio(i), pairsP.Key{i}, ...
                pairsP.MaxError(i), pairsM.MaxError(i)), worst, 'UniformOutput', false);
            tc.log(matlab.unittest.Verbosity.Terse, sprintf(['%s: %.1f s, %d lines (Python %d), failing %d (Python %d), ' ...
                'lines passing in Python by chance only and failing in MATLAB %d\n' ...
                '  log10(MATLAB/Python max error), floored at %.0e: median |r| %.2f, max %.2f, |r| <= 0.5: %d of %d; ' ...
                'largest:\n%s\n' ...
                '  per-trial values: %d of %d lines identical; largest differences (relative above 1):\n%s'], ...
                Evaluator, elapsed, height(ml), height(py), sum(~ml.Passed), sum(~py.Passed), numel(chance), ...
                ValidationsX1Test.ERROR_FLOOR, median(abs(ratio(finite))), max(abs(ratio(finite))), ...
                sum(abs(ratio(finite)) <= 0.5), sum(finite), strjoin(worstText, newline), exact, numel(same), ...
                strjoin(worstDiffText, newline)));
        end

        function subspaceComparisonHelpers(tc)
            % subspace_mismatch / subspace_bit_mismatches (spaces), _subspace_mismatch / _subspace_bits
            % (subspaces) and _subspace_error (similitudes) on explicit blade pairs.
            S = 'nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.';
            U = 'nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.';
            M = 'nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.';
            cases = tc.D.helpers.subspace_pairs;
            for i = 1:numel(cases)
                c = cases(i);
                sp = ValidationsX1Test.spacesOf(3);
                actual = sp.(c.rep).subspace(ValidationsX1Test.mat(c.actual_basis), ValidationsX1Test.num(c.actual_weight), ...
                    logical(c.orthonormal));
                expected = sp.Euclidean.subspace(ValidationsX1Test.mat(c.expected_basis), ...
                    ValidationsX1Test.num(c.expected_weight), logical(c.orthonormal));
                what = sprintf('subspace pair %d (%s)', i, c.rep);
                ValidationsX1Test.verifyClose(tc, feval([S, 'subspaceMismatch'], actual, expected), ...
                    ValidationsX1Test.num(c.spaces_mismatch), [what, ': spaces subspaceMismatch']);
                ValidationsX1Test.verifyClose(tc, feval([S, 'subspaceBitMismatches'], actual, expected), ...
                    ValidationsX1Test.num(c.spaces_bits), [what, ': spaces subspaceBitMismatches']);
                ValidationsX1Test.verifyClose(tc, feval([U, 'subspaceMismatch'], actual, expected), ...
                    ValidationsX1Test.num(c.subspaces_mismatch), [what, ': subspaces subspaceMismatch']);
                ValidationsX1Test.verifyClose(tc, feval([U, 'subspaceBits'], actual, expected), ...
                    ValidationsX1Test.num(c.subspaces_bits), [what, ': subspaces subspaceBits']);
                ValidationsX1Test.verifyClose(tc, feval([M, 'subspaceError'], actual, expected), ...
                    ValidationsX1Test.num(c.similitudes_error), [what, ': similitudes subspaceError']);
            end
        end

        function spacesHelpers(tc)
            h = tc.D.helpers.spaces;
            S = 'nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator';
            for i = 1:numel(h.det_parts)
                c = h.det_parts(i);
                ValidationsX1Test.verifyClose(tc, feval([S, '.detParts'], ValidationsX1Test.num(c.data).'), ...
                    ValidationsX1Test.num(c.value).', sprintf('detParts %d', i));
            end
            for i = 1:numel(h.cases)
                c = h.cases(i);
                n = double(c.n);
                what = sprintf('spaces n=%d', n);
                ev = feval(S, n, 1, 42);
                sp = ValidationsX1Test.spacesOf(n);
                ValidationsX1Test.verifyClose(tc, ev.referenceReflectionProduct(ValidationsX1Test.mat(c.normals)), ...
                    ValidationsX1Test.mat(c.reflection_product), [what, ': referenceReflectionProduct']);
                m = ValidationsX1Test.mat(c.eig_m);
                mp = ValidationsX1Test.mat(c.eig_mp);
                kinds = {'standard', 'invariant', 'generalized'};
                for k = 1:numel(kinds)
                    fn = ['get', upper(kinds{k}(1)), kinds{k}(2:end), 'Eigenspaces'];
                    got = feval([S, '.eigenspaceMismatch'], sp.Euclidean.(fn)(m), sp.Canonical.(fn)(mp));
                    ValidationsX1Test.verifyClose(tc, got, ValidationsX1Test.num(c.eigenspace_mismatch.(kinds{k})), ...
                        [what, ': eigenspaceMismatch ', kinds{k}]);
                end
                v = ValidationsX1Test.num(c.v);
                frame = ValidationsX1Test.mat(c.frame);
                ValidationsX1Test.verifyClose(tc, ev.sylvesterApiErrors(v, frame, ValidationsX1Test.mat(c.square), ...
                    ValidationsX1Test.mat(c.form), ValidationsX1Test.mat(c.biv)), ...
                    ValidationsX1Test.num(c.sylvester_api_errors), [what, ': sylvesterApiErrors']);
                ValidationsX1Test.verifyClose(tc, ev.metricOrthogonalizationErrors( ...
                    ValidationsX1Test.mat(c.orthogonalization_input), frame), ...
                    ValidationsX1Test.num(c.orthogonalization_errors), [what, ': metricOrthogonalizationErrors']);
                x = struct('Weight', ValidationsX1Test.num(c.x.weight), 'Vector', ValidationsX1Test.num(c.x.vector), ...
                    'SecondVector', ValidationsX1Test.num(c.x.second_vector), 'Normal', ValidationsX1Test.num(c.x.normal), ...
                    'VectorArray', ValidationsX1Test.num(c.x.vector_array), ...
                    'ShortArray', ValidationsX1Test.num(c.x.short_array), 'Basis', ValidationsX1Test.mat(c.x.basis), ...
                    'OrthonormalBasis', ValidationsX1Test.mat(c.x.orthonormal_basis), ...
                    'PlaneSkew', ValidationsX1Test.mat(c.x.plane_skew));
                for r = 1:numel(ValidationsX1Test.REPS)
                    rep = ValidationsX1Test.REPS{r};
                    ValidationsX1Test.verifyClose(tc, ev.factoryOverloadErrors(rep), ...
                        ValidationsX1Test.num(c.factory_overload.(rep)), [what, ': factoryOverloadErrors ', rep]);
                    ValidationsX1Test.verifyClose(tc, ev.representationMetricDataErrors(rep, eye(n)), ...
                        ValidationsX1Test.num(c.metric_data.(rep)), [what, ': representationMetricDataErrors ', rep]);
                    [mm, bb] = ev.subspaceConstructionErrors(sp.(rep), x);
                    ValidationsX1Test.verifyClose(tc, [mm; bb], ValidationsX1Test.num(c.construction.(rep)), ...
                        [what, ': subspaceConstructionErrors ', rep]);
                end
                ev2 = feval(S, n, 1, 42);
                grade = min(2, max(1, n - 1));
                for r = 1:numel(ValidationsX1Test.REPS)
                    rep = ValidationsX1Test.REPS{r};
                    ValidationsX1Test.verifyClose(tc, ev2.randomGeneratorErrors(sp.(rep), 0, grade), ...
                        ValidationsX1Test.num(c.random_generator_errors.(rep)), [what, ': randomGeneratorErrors ', rep]);
                end
            end
        end

        function subspacesHelpers(tc)
            h = tc.D.helpers.subspaces;
            U = 'nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator';
            for i = 1:numel(h.det_value)
                c = h.det_value(i);
                d = ValidationsX1Test.num(c.det).';
                ValidationsX1Test.verifyClose(tc, feval([U, '.detValue'], d), ValidationsX1Test.num(c.value), ...
                    sprintf('detValue %d', i));
                ValidationsX1Test.verifyClose(tc, feval([U, '.detValueInverse'], d), ValidationsX1Test.num(c.inverse), ...
                    sprintf('detValueInverse %d', i));
            end
            for i = 1:numel(h.enumerable_deviation)
                c = h.enumerable_deviation(i);
                ValidationsX1Test.verifyClose(tc, feval([U, '.enumerableDeviation'], ValidationsX1Test.num(c.a), ...
                    ValidationsX1Test.num(c.b)), ValidationsX1Test.num(c.value), sprintf('enumerableDeviation %d', i));
            end
            for i = 1:numel(h.cases)
                c = h.cases(i);
                n = double(c.n);
                what = sprintf('subspaces n=%d', n);
                ev = feval(U, n, 1, 42);
                sp = ValidationsX1Test.spacesOf(n);
                inputs = struct('Basis', ValidationsX1Test.mat(c.inputs.basis), 'Vector', ValidationsX1Test.num(c.inputs.vector), ...
                    'Weight', ValidationsX1Test.num(c.inputs.weight), 'OtherWeight', ValidationsX1Test.num(c.inputs.other_weight), ...
                    'Scale', ValidationsX1Test.num(c.inputs.scale));
                for r = 1:numel(ValidationsX1Test.REPS)
                    rep = ValidationsX1Test.REPS{r};
                    got = ev.constructionStateErrors(sp.(rep), ValidationsX1Test.mat(c.basis), ...
                        ValidationsX1Test.mat(c.other_basis), ValidationsX1Test.num(c.weight), ...
                        ValidationsX1Test.num(c.other_weight), ValidationsX1Test.num(c.unit_weight), ...
                        ValidationsX1Test.mat(c.pseudo), double(c.grade));
                    ValidationsX1Test.verifyClose(tc, got, ValidationsX1Test.num(c.state.(rep)), ...
                        [what, ': constructionStateErrors ', rep]);
                    ValidationsX1Test.verifyClose(tc, ev.operatorErrors(sp.(rep), inputs), ...
                        ValidationsX1Test.num(c.operator.(rep)), [what, ': operatorErrors ', rep]);
                end
                ValidationsX1Test.verifyClose(tc, ev.factoryErrors(sp.Canonical, 'nuga.CanonicalSubspace', inputs), ...
                    ValidationsX1Test.num(c.factory.Canonical), [what, ': factoryErrors Canonical']);
                ValidationsX1Test.verifyClose(tc, ev.factoryErrors(sp.Witt, 'nuga.WittSubspace', inputs), ...
                    ValidationsX1Test.num(c.factory.Witt), [what, ': factoryErrors Witt']);
                random = nuga.validations.CsRandom(42 + n);
                ks = [2, 0, n + 1];
                for k = 1:numel(ks)
                    ValidationsX1Test.verifyClose(tc, feval([U, '.randomFrame'], random, n, ks(k)), ...
                        ValidationsX1Test.mat(c.random_frames(k)), sprintf('%s: randomFrame(%d)', what, ks(k)));
                end
            end
        end

        function bivectorsHelpers(tc)
            h = tc.D.helpers.bivectors;
            B = 'nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator';
            kinds = {'construction', 'norm', 'algebra', 'commutator', 'exponential', 'mapping', 'contraction', ...
                'decomposition'};
            for i = 1:numel(h.cases)
                c = h.cases(i);
                n = double(c.n);
                ev = feval(B, n, 1, 42);
                x = ValidationsX1Test.bivectorInputs(c.inputs);
                for k = 1:numel(kinds)
                    for r = 1:numel(ValidationsX1Test.REPS)
                        rep = ValidationsX1Test.REPS{r};
                        got = ev.([kinds{k}, 'Errors'])(ev.([rep, 'Space']), x);
                        ValidationsX1Test.verifyClose(tc, got, ValidationsX1Test.num(c.errors.(kinds{k}).(rep)), ...
                            sprintf('bivectors n=%d: %sErrors %s', n, kinds{k}, rep));
                    end
                end
            end
            for i = 1:numel(h.draws)
                c = h.draws(i);
                n = double(c.n);
                ev = feval(B, n, 1, 42);
                for t = 1:numel(c.inputs)
                    ValidationsX1Test.verifyInputs(tc, ev.drawInputs(), ValidationsX1Test.bivectorInputs(c.inputs(t)), ...
                        sprintf('bivectors n=%d: drawInputs trial %d', n, t));
                end
                random = nuga.validations.CsRandom(7 + n);
                ValidationsX1Test.verifyClose(tc, feval([B, '.randomVector'], random, n), ...
                    ValidationsX1Test.num(c.helpers.vector), sprintf('bivectors n=%d: randomVector', n));
                ValidationsX1Test.verifyClose(tc, feval([B, '.randomMatrix'], random, n, 3), ...
                    ValidationsX1Test.mat(c.helpers.matrix), sprintf('bivectors n=%d: randomMatrix', n));
                ValidationsX1Test.verifyClose(tc, feval([B, '.randomSkew'], random, n, 2.0), ...
                    ValidationsX1Test.mat(c.helpers.skew), sprintf('bivectors n=%d: randomSkew', n));
                ValidationsX1Test.verifyClose(tc, feval([B, '.randomFrame'], random, n, 2), ...
                    ValidationsX1Test.mat(c.helpers.frame), sprintf('bivectors n=%d: randomFrame', n));
            end
        end

        function similitudesHelpers(tc)
            h = tc.D.helpers.similitudes;
            M = 'nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator';
            kinds = {'construction', 'factory', 'mapping', 'reflection', 'composition', 'logarithm', 'invariant_subspace'};
            fns = {'constructionErrors', 'factoryErrors', 'mappingErrors', 'reflectionErrors', ...
                'compositionErrors', 'logarithmErrors', 'invariantSubspaceErrors'};
            for i = 1:numel(h.cases)
                c = h.cases(i);
                n = double(c.n);
                ev = feval(M, n, 1, 42);
                x = ValidationsX1Test.similitudeInputs(c.inputs);
                for k = 1:numel(kinds)
                    for r = 1:numel(ValidationsX1Test.REPS)
                        rep = ValidationsX1Test.REPS{r};
                        got = ev.(fns{k})(ev.([rep, 'Space']), x);
                        ValidationsX1Test.verifyClose(tc, got, ValidationsX1Test.num(c.errors.(kinds{k}).(rep)), ...
                            sprintf('similitudes n=%d: %s %s', n, fns{k}, rep));
                    end
                end
                ValidationsX1Test.verifyClose(tc, ev.rotationAngleErrors(x), ValidationsX1Test.num(c.errors.rotation_angle), ...
                    sprintf('similitudes n=%d: rotationAngleErrors', n));
            end
            for i = 1:numel(h.draws)
                c = h.draws(i);
                n = double(c.n);
                ev = feval(M, n, 1, 42);
                for t = 1:numel(c.inputs)
                    ValidationsX1Test.verifyInputs(tc, ev.drawInputs(), ValidationsX1Test.similitudeInputs(c.inputs(t)), ...
                        sprintf('similitudes n=%d: drawInputs trial %d', n, t));
                end
            end
            for i = 1:numel(h.rotation_angles)
                c = h.rotation_angles(i);
                ValidationsX1Test.verifyClose(tc, feval([M, '.referencePrimaryRotationAngle'], ...
                    ValidationsX1Test.mat(c.rotation)), ValidationsX1Test.num(c.angle), sprintf('referencePrimaryRotationAngle %d', i));
            end
        end

        function representationStatistics(tc)
            % CrossEuclideanRepresentationStatistics: successes, failures (errors and non-finite values), first message.
            s = nuga.validations.CrossEuclideanRepresentationStatistics();
            tc.verifyEqual(s.Names, ValidationsX1Test.REPS);
            s.record('Canonical', @() 1e-16);
            s.record('Canonical', @() ValidationsX1Test.raise('nuga:ValueError', 'bad input'));
            s.record('Canonical', @() NaN);
            s.record('Witt', @() Inf);
            tc.verifyEqual([s.Successes.Canonical, s.Failures.Canonical], [1, 2]);
            tc.verifyEqual(s.Errors.Canonical.Values, 1e-16);
            tc.verifyEqual(s.FirstFailure.Canonical, 'ValueError: bad input');
            tc.verifyEqual(s.FirstFailure.Witt, 'RuntimeError: Non-finite error value.');
            tc.verifyEqual([s.Successes.Sylvester, s.Failures.Sylvester], [0, 0]);
            tc.verifyEqual(s.FirstFailure.Sylvester, '');
        end

        function failureLines(tc)
            % A representation that fails records "<test> [<rep> failures]" and, without successes, no result line.
            ev = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator(2, 2, 42);
            ev.Out = @(s) [];
            ev.runInternal('Probe', @(space, inputs) ValidationsX1Test.failOn(space, 'nuga.WittQuadraticSpace'));
            names = cellfun(@(r) r.Name, ev.Results, 'UniformOutput', false);
            tc.verifyEqual(names, {'Probe [Canonical]', 'Probe [Sylvester]', 'Probe [Witt failures]'});
            tc.verifyEqual(ev.Results{3}.MaxError, 2);
            tc.verifyFalse(ev.Results{3}.Passed);
            text = evalc('ev2 = nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator(2, 1, 42); ev2.runInternal(''Probe'', @(space, inputs) ValidationsX1Test.failOn(space, ''nuga.CanonicalQuadraticSpace''));');
            tc.verifySubstring(text, 'Canonical | no successful trials, 1 failed: RuntimeError: probe failure');
        end

        function entryPoints(tc)
            % The command-line runners print "<suite>: <bad> unexpected failures" and return [bad, evaluators].
            suites = {'QuadraticSpacesEuclideanAccuracyEvaluator', 'runCrossSpacesEuclidean', 'cross-spaces-euclidean'; ...
                'QuadraticSubspacesEuclideanAccuracyEvaluator', 'runCrossSubspacesEuclidean', 'cross-subspaces-euclidean'; ...
                'QuadraticBivectorsEuclideanAccuracyEvaluator', 'runCrossBivectorsEuclidean', 'cross-bivectors-euclidean'; ...
                'QuadraticSimilitudesEuclideanAccuracyEvaluator', 'runCrossSimilitudesEuclidean', 'cross-similitudes-euclidean'};
            for i = 1:size(suites, 1)
                fn = ['nuga.validations.', suites{i, 1}, '.', suites{i, 2}];
                bad = [];
                evaluators = {};
                text = evalc('[bad, evaluators] = feval(fn, 2, 2, 1, 42);');
                tc.verifyEqual(bad, 0, fn);
                tc.verifyEqual(numel(evaluators), 1, fn);
                tc.verifyClass(evaluators{1}, ['nuga.validations.', suites{i, 1}]);
                tc.verifySubstring(text, sprintf('%s: 0 unexpected failures', suites{i, 3}), fn);
                tc.verifySubstring(text, '--- Accuracy Benchmark: Euclidean Metric Cross-Representation', fn);
            end
            % dimensionsList replaces the range (bivectors, subspaces and similitudes)
            evaluators = {};
            evalc('evaluators = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.runFullBenchmarks(1, 42, 2, 9, [3, 2]);');
            tc.verifyEqual(cellfun(@(e) e.Dimensions, evaluators), [3, 2]);
        end

        function constructorChecks(tc)
            tc.verifyError(@() nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator(1, 5, 42), 'nuga:ValueError');
            tc.verifyError(@() nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator(3, 0, 42), 'nuga:ValueError');
            tc.verifyError(@() nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator(1, 5, 42), 'nuga:ValueError');
            tc.verifyError(@() nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator(3, 0, 42), 'nuga:ValueError');
            ev = nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator(3);
            tc.verifyEqual([ev.Trials, ev.Seed, ev.Dimensions], [1000, 42, 3]);
            tc.verifyEqual({ev.NamedOthers.Name}, ValidationsX1Test.REPS);
            tc.verifyEqual(numel(ev.benchmarks()), 17);
        end
    end

    methods (Static)
        function v = raise(id, message)
            %RAISE error(id, message) from a function with an output (a measure that throws).
            v = 0.0;
            error(id, message);
        end

        function v = failOn(space, cls)
            %FAILON Error when space is of class cls, 1e-17 otherwise (failureLines probe).
            if isa(space, cls)
                error('nuga:RuntimeError', 'probe failure');
            end
            v = 1e-17;
        end

        function sp = spacesOf(n)
            %SPACESOF The four Euclidean spaces of a dimension (struct Euclidean, Canonical, Sylvester, Witt).
            sp = struct('Euclidean', nuga.EuclideanQuadraticSpace.euclidean(n), ...
                'Canonical', nuga.CanonicalQuadraticSpace.euclidean(n), ...
                'Sylvester', nuga.SylvesterQuadraticSpace.euclidean(n), 'Witt', nuga.WittQuadraticSpace.euclidean(n));
        end

        function x = bivectorInputs(c)
            %BIVECTORINPUTS The BivectorInputs struct of decoded JSON inputs.
            N = @ValidationsX1Test.num;
            A = @ValidationsX1Test.mat;
            x = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.bivectorInputs(A(c.coefficients_a), ...
                A(c.coefficients_b), N(c.scale), N(c.parameter), N(c.vector_a), N(c.vector_b), N(c.probe), ...
                N(c.normal), A(c.frame), A(c.mapping), A(c.rotation));
        end

        function x = similitudeInputs(c)
            %SIMILITUDEINPUTS The SimilitudeInputs struct of decoded JSON inputs.
            N = @ValidationsX1Test.num;
            A = @ValidationsX1Test.mat;
            x = nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.similitudeInputs(A(c.normals), ...
                A(c.normals2), N(c.scale), N(c.scale2), A(c.skew), A(c.frame), A(c.rotation), N(c.probe), ...
                A(c.block), N(c.normal), double(c.seed));
        end

        function verifyInputs(tc, actual, expected, what)
            %VERIFYINPUTS Every field of two input structs to Tol.
            fields = fieldnames(expected);
            tc.verifyEqual(fieldnames(actual), fields, [what, ': fields']);
            for f = 1:numel(fields)
                ValidationsX1Test.verifyClose(tc, actual.(fields{f}), expected.(fields{f}), [what, ': ', fields{f}]);
            end
        end

        function verifyClose(tc, actual, expected, what, tol)
            %VERIFYCLOSE max |a - e| / max(1, |e|) <= tol (default Tol); sizes and non-finite entries must match.
            if nargin < 5
                tol = ValidationsX1Test.Tol;
            end
            actual = double(actual);
            expected = double(expected);
            tc.verifyEqual(size(actual), size(expected), [what, ': size']);
            if ~isequal(size(actual), size(expected))
                return;
            end
            finite = isfinite(expected);
            tc.verifyEqual(actual(~finite), expected(~finite), [what, ': non-finite entries']);
            d = abs(actual(finite) - expected(finite)) ./ max(1, abs(expected(finite)));
            err = max([0; d(:)]);
            tc.verifyLessThanOrEqual(err, tol, what);
        end

        function t = pythonLines(results)
            %PYTHONLINES Table (Key, Name, MaxError, ProbeMaxError, Tolerance, Passed, Robust, Optional, Values) of the Python lines.
            if iscell(results)
                results = [results{:}];
            end
            n = numel(results);
            dims = zeros(n, 1);
            names = cell(n, 1);
            maxErr = zeros(n, 1);
            probeErr = zeros(n, 1);
            tol = zeros(n, 1);
            passed = false(n, 1);
            robust = false(n, 1);
            always = false(n, 1);
            values = cell(n, 1);
            for i = 1:n
                r = results(i);
                dims(i) = double(r.dimensions);
                names{i} = char(r.name);
                maxErr(i) = ValidationsX1Test.num(r.max_error);
                probeErr(i) = ValidationsX1Test.num(r.probe_max_error);
                tol(i) = ValidationsX1Test.num(r.display_tolerance);
                passed(i) = logical(r.passed);
                robust(i) = logical(r.robust);
                always(i) = logical(r.always_printed);
                values{i} = ValidationsX1Test.num(r.values);
            end
            keys = ValidationsX1Test.lineKeys(dims, names);
            t = table(keys, names, maxErr, probeErr, tol, passed, robust, ...
                ~always | ValidationsX1Test.isFailureLine(names), values, ...
                'VariableNames', {'Key', 'Name', 'MaxError', 'ProbeMaxError', 'Tolerance', 'Passed', 'Robust', ...
                'Optional', 'Values'});
        end

        function t = matlabLines(results)
            %MATLABLINES The same table for a cell of nuga.validations.BenchmarkResult.
            n = numel(results);
            dims = zeros(n, 1);
            names = cell(n, 1);
            maxErr = zeros(n, 1);
            tol = zeros(n, 1);
            passed = false(n, 1);
            values = cell(n, 1);
            for i = 1:n
                r = results{i};
                dims(i) = double(r.Dimensions);
                names{i} = char(r.Name);
                maxErr(i) = r.MaxError;
                tol(i) = r.DisplayTolerance;
                passed(i) = r.Passed;
                values{i} = r.Statistics.Values(:);
            end
            keys = ValidationsX1Test.lineKeys(dims, names);
            t = table(keys, names, maxErr, maxErr, tol, passed, passed, ValidationsX1Test.isFailureLine(names), values, ...
                'VariableNames', {'Key', 'Name', 'MaxError', 'ProbeMaxError', 'Tolerance', 'Passed', 'Robust', ...
                'Optional', 'Values'});
        end

        function keys = lineKeys(dims, names)
            %LINEKEYS "dimension | name | occurrence" (occurrence counts repeated lines from 0).
            n = numel(dims);
            keys = cell(n, 1);
            seen = containers.Map('KeyType', 'char', 'ValueType', 'double');
            for i = 1:n
                base = sprintf('%d | %s', dims(i), names{i});
                if isKey(seen, base)
                    k = seen(base);
                else
                    k = 0;
                end
                seen(base) = k + 1;
                keys{i} = sprintf('%s | %d', base, k);
            end
        end

        function tf = isFailureLine(names)
            %ISFAILURELINE The "[<rep> failures]" lines, recorded only when a representation failed in some trial.
            tf = endsWith(names(:), ' failures]');
        end

        function x = num(v)
            %NUM Numbers stored as repr strings (a list of them is a cell, an empty list []).
            if isempty(v)
                x = zeros(0, 1);
            elseif iscell(v) || ischar(v) || isstring(v)
                x = str2double(v);
                x = x(:);
            else
                x = double(v(:));
            end
        end

        function m = mat(s)
            %MAT A {rows, cols, data (column-major)} matrix.
            m = reshape(ValidationsX1Test.num(s.data), double(s.rows), double(s.cols));
        end
    end
end

function i = firstOr(list)
if isempty(list)
    i = 0;
else
    i = list(1);
end
end

function s = keyAt(t, list)
if isempty(list) || list(1) > height(t)
    s = '';
else
    s = t.Key{list(1)};
end
end
