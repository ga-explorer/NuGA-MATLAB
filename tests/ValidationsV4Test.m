classdef ValidationsV4Test < matlab.unittest.TestCase
    %VALIDATIONSV4TEST The V4 validation evaluators (Sylvester / Witt space, subspace, bivector, similitude) against NuGApy.
    %   The data (tests/data_validations_v4.json) comes from tools/reference/gen_validations_v4.py:
    %   for each of the eight evaluators, the result lines of run_full_benchmarks at small settings
    %   (Witt dimensions 2..5, Sylvester dimensions 2..3, seed 42), with the flags of extra runs at
    %   probe seeds, and reference values of the deterministic helpers.
    %
    %   The trial random streams of NumPy and MATLAB differ, so the evaluator values are not
    %   compared. The test spaces are the same: the Witt spaces are deterministic, and the
    %   generator builds the Sylvester spaces with a replica of the MATLAB CsRandom stream (checked
    %   here to 1e-12). The checks are:
    %   - the same result lines (dimension, note, name) in the same order; the lines Python prints
    %     only when a random condition held in some trial (absent from a probe run, or in
    %     OPTIONAL_LINES) are matched separately;
    %   - every line that passes in Python at seed 42 and at every probe seed ("robust") with its
    %     largest error at least MARGIN below the tolerance passes in MATLAB. A robust line closer
    %     to the tolerance (the suites' angle and distance lines, relative with a 1e-8 floor against
    %     1e-7, fail in Python at a few percent of the seeds) must stay within MARGIN of the largest
    %     Python error; its MATLAB failures are logged. Lines passing in Python only by chance are
    %     logged;
    %   - the maximum errors of the matched lines are of the same order (the log10 ratios are
    %     logged; a line passing in both may not exceed the largest Python error by more than
    %     MAX_LOG10_RATIO decades, both errors floored at ERROR_FLOOR);
    %   - the helpers (Witt partner/sign metric products, the Sylvester evaluator helpers, the
    %     test-space names, frames and metrics) to ~1e-12.
    %
    %   Run time: about 3 minutes (the eight evaluators at the generator settings).

    properties
        D       % decoded JSON
    end

    properties (TestParameter)
        Evaluator = {'WittSpaceAccuracyEvaluator', 'WittSubspaceAccuracyEvaluator', ...
            'WittBivectorAccuracyEvaluator', 'WittSimilitudeAccuracyEvaluator', ...
            'SylvesterSpaceAccuracyEvaluator', 'SylvesterSubspaceAccuracyEvaluator', ...
            'SylvesterBivectorAccuracyEvaluator', 'SylvesterSimilitudeAccuracyEvaluator'}
    end

    properties (Constant)
        Tol = 1e-12               % helpers: relative tolerance (absolute below 1)
        ERROR_FLOOR = 1e-15       % both maximum errors are floored here before the ratio
        MAX_LOG10_RATIO = 4       % "same order" bound for lines passing in both
        MARGIN = 10               % a robust Python pass within MARGIN of the tolerance is "near-tolerance"
        % Result lines printed only when a random condition held in at least one trial.
        OPTIONAL_LINES = {'GaOp of linearly dependent blades = 0', ...
            ' = outermorphism of the reference map (Plücker, relative)', ...
            'FactorOutProjectionOfVector:', 'Factorization contracts', 'Screw bivector', ...
            'ProjectVector on a simple blade', 'GetMetricOrthogonalBasisViaMgs (diagonal Gram'}
        % Suites each evaluator needs (the test is skipped while one is missing).
        DEPENDENCIES = struct( ...
            'WittSpaceAccuracyEvaluator', {{}}, ...
            'WittSubspaceAccuracyEvaluator', {{'QuadraticSubspaceSuite'}}, ...
            'WittBivectorAccuracyEvaluator', {{'QuadraticSubspaceSuite', 'QuadraticBivectorSuite'}}, ...
            'WittSimilitudeAccuracyEvaluator', {{'QuadraticSubspaceSuite', 'QuadraticSimilitudeSuite'}}, ...
            'SylvesterSpaceAccuracyEvaluator', {{}}, ...
            'SylvesterSubspaceAccuracyEvaluator', {{'QuadraticSubspaceSuite'}}, ...
            'SylvesterBivectorAccuracyEvaluator', {{'QuadraticSubspaceSuite', 'QuadraticBivectorSuite'}}, ...
            'SylvesterSimilitudeAccuracyEvaluator', {{'QuadraticSubspaceSuite', 'QuadraticSimilitudeSuite'}})
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.D = jsondecode(fileread(fullfile(here, 'data_validations_v4.json')));
        end
    end

    methods (Test)
        function benchmarks(tc, Evaluator)
            deps = ValidationsV4Test.DEPENDENCIES.(Evaluator);
            for i = 1:numel(deps)
                tc.assumeTrue(exist(['nuga.validations.', deps{i}], 'class') == 8, ...
                    sprintf('nuga.validations.%s is not available yet.', deps{i}));
            end
            ref = tc.D.evaluators.(Evaluator);
            py = ValidationsV4Test.pythonLines(ref.results);
            t0 = tic;
            results = feval(['nuga.validations.', Evaluator, '.runFullBenchmarks'], ...
                reshape(double(ref.dims), 1, []), double(ref.trials), double(ref.seed), false);
            elapsed = toc(t0);
            ml = ValidationsV4Test.matlabLines(results);

            % same lines in the same order (optional lines aside)
            pyReq = py(~py.Optional, :);
            mlReq = ml(~ismember(ml.Key, py.Key(py.Optional)) & ~ml.Optional, :);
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

            % every robust Python pass is a MATLAB pass
            firm = pairsP.Robust & pairsP.ProbeMaxError <= pairsP.Tolerance / ValidationsV4Test.MARGIN;
            marginal = pairsP.Robust & ~firm;
            lost = find(firm & ~pairsM.Passed);
            lostText = arrayfun(@(i) sprintf('  %s: Python %.3g (probe max %.3g), MATLAB %.3g (tolerance %.3g)', ...
                pairsP.Key{i}, pairsP.MaxError(i), pairsP.ProbeMaxError(i), pairsM.MaxError(i), pairsM.Tolerance(i)), ...
                lost, 'UniformOutput', false);
            tc.verifyEmpty(lost, sprintf('%s: %d lines pass in Python (every seed) but fail in MATLAB:\n%s', Evaluator, ...
                numel(lost), strjoin(lostText, newline)));
            % lines passing in Python at every seed but within MARGIN of the tolerance: MATLAB stays within
            % MARGIN of the largest Python error (a MATLAB failure there is logged)
            outside = find(marginal & ~(pairsM.MaxError <= ValidationsV4Test.MARGIN * pairsP.ProbeMaxError));
            outsideText = arrayfun(@(i) sprintf('  %s: Python probe max %.3g, MATLAB %.3g', pairsP.Key{i}, ...
                pairsP.ProbeMaxError(i), pairsM.MaxError(i)), outside, 'UniformOutput', false);
            tc.verifyEmpty(outside, sprintf('%s: %d near-tolerance lines exceed %g x the largest Python error:\n%s', ...
                Evaluator, numel(outside), ValidationsV4Test.MARGIN, strjoin(outsideText, newline)));
            nearLost = find(marginal & ~pairsM.Passed);
            nearText = arrayfun(@(i) sprintf('    %s: Python %.3g (probe max %.3g), MATLAB %.3g (tolerance %.3g)', ...
                pairsP.Key{i}, pairsP.MaxError(i), pairsP.ProbeMaxError(i), pairsM.MaxError(i), pairsM.Tolerance(i)), ...
                nearLost, 'UniformOutput', false);
            tc.verifyEqual(pairsM.Tolerance, pairsP.Tolerance, sprintf('%s: display tolerances differ.', Evaluator));
            chance = find(pairsP.Passed & ~pairsP.Robust & ~pairsM.Passed);
            chanceText = arrayfun(@(i) sprintf('    %s: Python %.3g (probe max %.3g), MATLAB %.3g', pairsP.Key{i}, ...
                pairsP.MaxError(i), pairsP.ProbeMaxError(i), pairsM.MaxError(i)), chance, 'UniformOutput', false);

            % maximum errors of the same order: a line passing in both may not exceed the largest
            % Python error (seed 42 and probe seeds) by more than MAX_LOG10_RATIO decades
            floorP = max(pairsP.MaxError, ValidationsV4Test.ERROR_FLOOR);
            floorM = max(pairsM.MaxError, ValidationsV4Test.ERROR_FLOOR);
            ratio = log10(floorM ./ floorP);
            finite = isfinite(ratio);
            above = log10(floorM ./ max(floorP, max(pairsP.ProbeMaxError, ValidationsV4Test.ERROR_FLOOR)));
            both = pairsP.Passed & pairsM.Passed & finite;
            far = find(both & above > ValidationsV4Test.MAX_LOG10_RATIO);
            farText = arrayfun(@(i) sprintf('  %s: Python %.3g (probe max %.3g), MATLAB %.3g', pairsP.Key{i}, ...
                pairsP.MaxError(i), pairsP.ProbeMaxError(i), pairsM.MaxError(i)), far, 'UniformOutput', false);
            tc.verifyEmpty(far, sprintf('%s: %d maximum errors exceed Python''s by more than %d decades:\n%s', Evaluator, ...
                numel(far), ValidationsV4Test.MAX_LOG10_RATIO, strjoin(farText, newline)));

            gained = find(~pairsP.Passed & pairsM.Passed);
            onlyP = setdiff(pyOpt.Key, mlOpt.Key, 'stable');
            onlyM = setdiff(mlOpt.Key, pyOpt.Key, 'stable');
            [~, order] = sort(abs(ratio(finite)), 'descend');
            fr = find(finite);
            worst = fr(order(1:min(3, end)));
            worstText = arrayfun(@(i) sprintf('    %+.2f  %s (Python %.3g, MATLAB %.3g)', ratio(i), pairsP.Key{i}, ...
                pairsP.MaxError(i), pairsM.MaxError(i)), worst, 'UniformOutput', false);
            tc.log(matlab.unittest.Verbosity.Terse, sprintf(['%s: %.1f s, %d lines (Python %d), failing %d (Python %d), ' ...
                'Python-only failures passing in MATLAB %d, optional lines only in Python %d / only in MATLAB %d\n' ...
                '  log10(MATLAB/Python max error), floored at %.0e: median |r| %.2f, 95%% %.2f, max %.2f; largest:\n%s\n' ...
                '  near-tolerance lines (Python passes at every seed) failing in MATLAB: %d of %d\n%s\n' ...
                '  lines passing in Python by chance only (not at every probe seed) and failing in MATLAB: %d\n%s'], ...
                Evaluator, elapsed, height(ml), height(py), sum(~ml.Passed), sum(~py.Passed), numel(gained), ...
                numel(onlyP), numel(onlyM), ValidationsV4Test.ERROR_FLOOR, median(abs(ratio(finite))), ...
                prctile(abs(ratio(finite)), 95), max(abs(ratio(finite))), strjoin(worstText, newline), ...
                numel(nearLost), sum(marginal), strjoin(nearText, newline), numel(chance), strjoin(chanceText, newline)));
        end

        function sylvesterTestSpaces(tc)
            % The generator's replica of the MATLAB stream builds the same Sylvester test spaces.
            h = tc.D.helpers.sylvester_spaces;
            dims = unique(arrayfun(@(c) double(c.n), h)).';
            for n = dims
                spaces = nuga.validations.SylvesterEvaluatorBase.getSpacesFor(n, 42);
                expected = h(arrayfun(@(c) double(c.n) == n, h));
                tc.verifyEqual(cellfun(@(t) t.Name, spaces, 'UniformOutput', false), ...
                    reshape(arrayfun(@(c) char(c.name), expected, 'UniformOutput', false), 1, []), ...
                    sprintf('getSpacesFor(%d) names', n));
                for i = 1:min(numel(spaces), numel(expected))
                    t = spaces{i};
                    c = expected(i);
                    what = sprintf('n=%d %s', n, c.name);
                    ValidationsV4Test.verifyClose(tc, t.Frame, ValidationsV4Test.mat(c.frame), [what, ': frame']);
                    ValidationsV4Test.verifyClose(tc, t.Eigenvalues(:), ValidationsV4Test.num(c.eigenvalues), [what, ': eigenvalues']);
                    tc.verifyEqual(logical(t.FromMatrix), logical(c.from_matrix), [what, ': fromMatrix']);
                    ValidationsV4Test.verifyClose(tc, t.ReferenceMetric, ValidationsV4Test.mat(c.reference_metric), ...
                        [what, ': reference metric']);
                    ValidationsV4Test.verifyClose(tc, t.Space.MetricMatrix, ValidationsV4Test.mat(c.metric_matrix), ...
                        [what, ': metric matrix']);
                end
            end
        end

        function wittHelpers(tc)
            h = tc.D.helpers.witt;
            for i = 1:numel(h.cases)
                c = h.cases(i);
                what = sprintf('Witt(%d,%d)', c.p, c.q);
                space = nuga.WittQuadraticSpace.witt(double(c.p), double(c.q));
                ev = nuga.validations.WittSpaceAccuracyEvaluator(space, 'case', 1, 42, false);
                x = ValidationsV4Test.num(c.x);
                a = ValidationsV4Test.mat(c.a);
                s = ValidationsV4Test.mat(c.s);
                tc.verifyEqual(ev.Partner, double(c.partner(:)), [what, ': Partner']);
                tc.verifyEqual(ev.Sign, ValidationsV4Test.num(c.sign), [what, ': Sign']);
                tc.verifyEqual(ev.M, ValidationsV4Test.mat(c.m), [what, ': M']);
                % partner / sign products are exact (a permutation and sign changes)
                tc.verifyEqual(ev.applyReferenceMetric(x), ValidationsV4Test.num(c.apply), [what, ': applyReferenceMetric']);
                tc.verifyEqual(ev.referenceLeftMultiply(a), ValidationsV4Test.mat(c.left), [what, ': referenceLeftMultiply']);
                tc.verifyEqual(ev.referenceRightMultiply(s), ValidationsV4Test.mat(c.right), [what, ': referenceRightMultiply']);
                tc.verifyEqual(nuga.validations.WittSpaceAccuracyEvaluator.relative(s, s + 1e-3 * (x * x.')), ...
                    ValidationsV4Test.num(c.relative), 'RelTol', ValidationsV4Test.Tol, [what, ': relative']);
                tc.verifyEqual(nuga.validations.WittSpaceAccuracyEvaluator.relative(1e-3 * s, 2e-3 * s), ...
                    ValidationsV4Test.num(c.relative_small), 'RelTol', ValidationsV4Test.Tol, [what, ': relative (small)']);
            end
            for i = 1:numel(h.space_names)
                c = h.space_names(i);
                configs = nuga.validations.WittEvaluatorBase.getSpaces(c.n, c.n);
                tc.verifyEqual({configs.Name}, reshape(cellstr(c.names), 1, []), sprintf('getSpaces(%d) names', c.n));
            end
        end

        function sylvesterHelpers(tc)
            h = tc.D.helpers.sylvester;
            S = 'nuga.validations.SylvesterSpaceAccuracyEvaluator';
            for i = 1:numel(h.cases)
                c = h.cases(i);
                what = sprintf('n=%d %s', c.n, c.name);
                spaces = nuga.validations.SylvesterEvaluatorBase.getSpacesFor(double(c.n), 42);
                ts = spaces{strcmp(cellfun(@(t) t.Name, spaces, 'UniformOutput', false), c.name)};
                spaceEv = nuga.validations.SylvesterSpaceAccuracyEvaluator(ts, 1, 42, false);
                subEv = nuga.validations.SylvesterSubspaceAccuracyEvaluator(ts, 1, 42, false);
                simEv = nuga.validations.SylvesterSimilitudeAccuracyEvaluator(ts, 1, 42, false);
                sp = ts.Space;
                r = ValidationsV4Test.mat(c.r);
                w = ValidationsV4Test.num(c.w);
                normals = ValidationsV4Test.mat(c.normals);
                frame = ValidationsV4Test.mat(c.frame);
                [q, ~] = qr(frame, 0);
                projector = q * q.';
                sub = sp.subspace(ValidationsV4Test.mat(c.basis), ValidationsV4Test.num(c.weight));
                biv = sp.bivectorFromCoefficientsMatrix(ValidationsV4Test.mat(c.coefficients));
                sim = sp.similitude(normals, ValidationsV4Test.num(c.scale));

                ValidationsV4Test.verifyClose(tc, spaceEv.isometryError(r), ValidationsV4Test.num(c.isometry_error), [what, ': isometryError']);
                ValidationsV4Test.verifyClose(tc, spaceEv.metricReflection(w), ValidationsV4Test.mat(c.metric_reflection), ...
                    [what, ': metricReflection']);
                ValidationsV4Test.verifyClose(tc, spaceEv.metricReflectionProduct(normals), ...
                    ValidationsV4Test.mat(c.metric_reflection_product), [what, ': metricReflectionProduct']);
                ratios = [1e-3, 0.25, 0.9];
                for j = 1:3
                    tc.verifyEqual(spaceEv.acceptable(w, ratios(j)), logical(c.acceptable(j)), ...
                        sprintf('%s: acceptable(w, %g)', what, ratios(j)));
                end
                ValidationsV4Test.verifyClose(tc, spaceEv.offDiagonalGramError(frame), ...
                    ValidationsV4Test.num(c.off_diagonal_gram_error), [what, ': offDiagonalGramError']);
                ValidationsV4Test.verifyClose(tc, feval([S, '.spanResidual'], projector, normals), ...
                    ValidationsV4Test.num(c.span_residual), [what, ': spanResidual']);
                ValidationsV4Test.verifyClose(tc, feval([S, '.fro'], r), ValidationsV4Test.num(c.fro), [what, ': fro']);
                ValidationsV4Test.verifyClose(tc, feval([S, '.l2'], w), ValidationsV4Test.num(c.l2), [what, ': l2']);
                ValidationsV4Test.verifyClose(tc, arrayfun(@(k) subEv.gramScale(k), 0:3).', ...
                    ValidationsV4Test.num(c.gram_scale), [what, ': gramScale']);
                ValidationsV4Test.verifyClose(tc, subEv.weightedGramScale(sub), ValidationsV4Test.num(c.weighted_gram_scale), ...
                    [what, ': weightedGramScale']);
                ValidationsV4Test.verifyClose(tc, subEv.offDiagonalGramError(frame), ...
                    ValidationsV4Test.num(c.sub_off_diagonal_gram_error), [what, ': subspace offDiagonalGramError']);
                ValidationsV4Test.verifyClose(tc, subEv.gramConditionNumber(sub), ValidationsV4Test.num(c.gram_condition_number), ...
                    [what, ': gramConditionNumber'], 1e-9);
                ValidationsV4Test.verifyClose(tc, nuga.validations.SylvesterBivectorAccuracyEvaluator.coefficients(biv), ...
                    ValidationsV4Test.num(c.bivector_coefficients), [what, ': bivector coefficients']);
                tc.verifyEqual(simEv.acceptable(w), logical(c.similitude_acceptable), [what, ': similitude acceptable']);
                ValidationsV4Test.verifyClose(tc, simEv.reflectionNorm(w), ValidationsV4Test.num(c.reflection_norm), ...
                    [what, ': reflectionNorm']);
                ValidationsV4Test.verifyClose(tc, simEv.reflectionChainNorm(sim), ValidationsV4Test.num(c.reflection_chain_norm), ...
                    [what, ': reflectionChainNorm']);
            end
            for i = 1:numel(h.factory_error)
                c = h.factory_error(i);
                n = double(c.n);
                switch c.label
                    case 'minkowski'
                        space = nuga.SylvesterQuadraticSpace.minkowski(n);
                    otherwise
                        space = nuga.SylvesterQuadraticSpace.euclidean(n);
                end
                got = feval([S, '.factoryError'], space, ValidationsV4Test.num(c.diagonal));
                ValidationsV4Test.verifyClose(tc, got, ValidationsV4Test.num(c.value), sprintf('factoryError n=%d %s', n, c.label));
            end
        end
    end

    methods (Static)
        function verifyClose(tc, actual, expected, what, tol)
            %VERIFYCLOSE max |a - e| / max(1, |e|) <= tol (default Tol); sizes and non-finite entries must match.
            if nargin < 5
                tol = ValidationsV4Test.Tol;
            end
            actual = double(actual);
            expected = double(expected);
            tc.verifyEqual(size(actual), size(expected), [what, ': size']);
            if ~isequal(size(actual), size(expected))
                return;
            end
            finite = isfinite(expected);
            tc.verifyEqual(actual(~finite), expected(~finite), [what, ': non-finite entries']);
            err = max([0; abs(actual(finite) - expected(finite)) ./ max(1, abs(expected(finite)))]);
            tc.verifyLessThanOrEqual(err, tol, what);
        end

        function t = pythonLines(results)
            %PYTHONLINES Table (Key, Name, MaxError, ProbeMaxError, Tolerance, Passed, Robust, Optional) of the Python lines.
            if iscell(results)
                results = [results{:}];
            end
            n = numel(results);
            dims = zeros(n, 1);
            notes = cell(n, 1);
            names = cell(n, 1);
            maxErr = zeros(n, 1);
            probeErr = zeros(n, 1);
            tol = zeros(n, 1);
            passed = false(n, 1);
            robust = false(n, 1);
            always = false(n, 1);
            for i = 1:n
                r = results(i);
                dims(i) = double(r.dimensions);
                notes{i} = char(r.note);
                names{i} = char(r.name);
                maxErr(i) = ValidationsV4Test.num(r.max_error);
                probeErr(i) = ValidationsV4Test.num(r.probe_max_error);
                tol(i) = ValidationsV4Test.num(r.display_tolerance);
                passed(i) = logical(r.passed);
                robust(i) = logical(r.robust);
                always(i) = logical(r.always_printed);
            end
            keys = ValidationsV4Test.lineKeys(dims, notes, names);
            t = table(keys, names, maxErr, probeErr, tol, passed, robust, ...
                ~always | ValidationsV4Test.isOptional(names), ...
                'VariableNames', {'Key', 'Name', 'MaxError', 'ProbeMaxError', 'Tolerance', 'Passed', 'Robust', 'Optional'});
        end

        function t = matlabLines(results)
            %MATLABLINES The same table for a cell of nuga.validations.BenchmarkResult.
            n = numel(results);
            dims = zeros(n, 1);
            notes = cell(n, 1);
            names = cell(n, 1);
            maxErr = zeros(n, 1);
            tol = zeros(n, 1);
            passed = false(n, 1);
            for i = 1:n
                r = results{i};
                dims(i) = double(r.Dimensions);
                notes{i} = char(r.Note);
                names{i} = char(r.Name);
                maxErr(i) = r.MaxError;
                tol(i) = r.DisplayTolerance;
                passed(i) = r.Passed;
            end
            keys = ValidationsV4Test.lineKeys(dims, notes, names);
            t = table(keys, names, maxErr, maxErr, tol, passed, passed, ValidationsV4Test.isOptional(names), ...
                'VariableNames', {'Key', 'Name', 'MaxError', 'ProbeMaxError', 'Tolerance', 'Passed', 'Robust', 'Optional'});
        end

        function keys = lineKeys(dims, notes, names)
            %LINEKEYS "dimension | note | name | occurrence" (occurrence counts repeated lines from 0).
            n = numel(dims);
            keys = cell(n, 1);
            seen = containers.Map('KeyType', 'char', 'ValueType', 'double');
            for i = 1:n
                base = sprintf('%d | %s | %s', dims(i), notes{i}, names{i});
                if isKey(seen, base)
                    k = seen(base);
                else
                    k = 0;
                end
                seen(base) = k + 1;
                keys{i} = sprintf('%s | %d', base, k);
            end
        end

        function tf = isOptional(names)
            %ISOPTIONAL Lines printed only when a random condition held (OPTIONAL_LINES).
            tf = false(numel(names), 1);
            for i = 1:numel(ValidationsV4Test.OPTIONAL_LINES)
                tf = tf | contains(names(:), ValidationsV4Test.OPTIONAL_LINES{i});
            end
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
            m = reshape(ValidationsV4Test.num(s.data), double(s.rows), double(s.cols));
        end
    end
end

function i = firstOr(v)
if isempty(v), i = 0; else, i = v(1); end
end

function s = keyAt(t, v)
if isempty(v) || v(1) > height(t), s = ''; else, s = t.Key{v(1)}; end
end
