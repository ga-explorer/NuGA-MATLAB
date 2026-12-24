classdef ValidationsV3Test < matlab.unittest.TestCase
    %VALIDATIONSV3TEST The V3 validation evaluators (Euclidean / Canonical subspace, bivector, similitude, space) against NuGApy.
    %   The data (tests/data_validations_v3.json) comes from tools/reference/gen_validations_v3.py:
    %   for each of the seven evaluators, the result lines of run_full_benchmarks at small settings
    %   (dimensions 2..5, seed 42; 10 trials for the Euclidean, 3 for the Canonical evaluators) and
    %   reference values of the deterministic module helpers.
    %
    %   The random streams of NumPy and MATLAB differ, so the evaluator values are not compared.
    %   The checks are:
    %   - the same benchmark lines (dimension, note, name) in the same order. A few lines are
    %     printed only when a random condition held in some trial (OPTIONAL_LINES); they are left
    %     out of the order check and matched by key;
    %   - every line that passes in Python passes in MATLAB, with two documented exceptions that
    %     are logged: the Python oddities of KNOWN_RANDOM_FAILURES (they fail in Python for some
    %     random draws, with a fixed error value), and the lines of a canonical test space whose
    %     random diagonal ("Random Indefinite", "Degenerate Indefinite") has another signature in
    %     MATLAB than in Python (CsRandom draws differ), so that it is another metric;
    %   - the maximum errors are of the same order: over the lines passing in both, with both
    %     errors floored at ERROR_FLOOR, the median |log10(MATLAB/Python)| is at most
    %     MAX_MEDIAN_DECADES and its 95th percentile at most MAX_P95_DECADES. Single lines may
    %     differ by up to ~7 decades (an angle at 1e-12 or a nearly degenerate Gram determinant
    %     gives 1e-8 in one stream and 1e-15 in the other); the extremes are logged;
    %   - the helpers (spanDistance, mismatches, fingerprint on the four Euclidean
    %     representations, euclideanRepresentations, bitMismatches, the canonical isometryError /
    %     metricReflection helpers, the canonical test-space names) to ~1e-12. In the fingerprint,
    %     the basis of a join built from an SVD (2k > n) is compared through its projector: its
    %     column signs are LAPACK's choice of singular vectors.
    %
    %   Run time: about 2.5 minutes (the seven evaluators at the generator settings).

    properties
        D       % decoded JSON
    end

    properties (TestParameter)
        Evaluator = {'EuclideanSubspaceAccuracyEvaluator', 'EuclideanBivectorAccuracyEvaluator', ...
            'EuclideanSimilitudeAccuracyEvaluator', 'CanonicalSpaceAccuracyEvaluator', ...
            'CanonicalSubspaceAccuracyEvaluator', 'CanonicalBivectorAccuracyEvaluator', ...
            'CanonicalSimilitudeAccuracyEvaluator'}
    end

    properties (Constant)
        Tol = 1e-12               % helpers: relative tolerance (absolute below 1)
        ERROR_FLOOR = 1e-15       % both maximum errors are floored here before the ratio
        MAX_MEDIAN_DECADES = 0.5  % bound of the median |log10(MATLAB/Python)| (lines passing in both)
        MAX_P95_DECADES = 2.5     % bound of its 95th percentile
        % Result lines printed only when a random condition held in at least one trial
        % (quadratic_subspace_suite / quadratic_bivector_suite: "if len(stats) > 0", "if count == 0: return").
        OPTIONAL_LINES = {'GaOp of linearly dependent blades = 0', ...
            ' = outermorphism of the reference map (Plücker, relative)', ...
            'FactorOutProjectionOfVector:', 'Factorization contracts', 'Screw bivector', ...
            'ProjectVector = M-orthogonal support projector', 'SolveSupport(L²z)'}
        % Python oddities whose outcome depends on the random draws, with the error value of a
        % failure. Complement: for k = n, a.complement(s) is the scalar orientation(a)*s while the
        % reference expects s, so the line fails (error 2) whenever a negatively oriented
        % full-space blade is drawn (Python fails it at d = 5 for 11 of 20 seeds).
        KNOWN_RANDOM_FAILURES = struct('Name', {'Complement: M-orthogonal, dimension n − rank(MQ), weight, det[Q|C] > 0'}, ...
            'Error', {2.0})
        % Suites each evaluator needs (the test is skipped while one is missing).
        DEPENDENCIES = struct( ...
            'EuclideanSubspaceAccuracyEvaluator', {{'QuadraticSubspaceSuite'}}, ...
            'EuclideanBivectorAccuracyEvaluator', {{'QuadraticSubspaceSuite', 'QuadraticBivectorSuite'}}, ...
            'EuclideanSimilitudeAccuracyEvaluator', {{'QuadraticSubspaceSuite', 'QuadraticSimilitudeSuite'}}, ...
            'CanonicalSpaceAccuracyEvaluator', {{}}, ...
            'CanonicalSubspaceAccuracyEvaluator', {{'QuadraticSubspaceSuite'}}, ...
            'CanonicalBivectorAccuracyEvaluator', {{'QuadraticSubspaceSuite', 'QuadraticBivectorSuite'}}, ...
            'CanonicalSimilitudeAccuracyEvaluator', {{'QuadraticSubspaceSuite', 'QuadraticSimilitudeSuite'}})
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.D = jsondecode(fileread(fullfile(here, 'data_validations_v3.json')));
        end
    end

    methods (Test)
        function benchmarks(tc, Evaluator)
            deps = ValidationsV3Test.DEPENDENCIES.(Evaluator);
            for i = 1:numel(deps)
                tc.assumeTrue(exist(['nuga.validations.', deps{i}], 'class') == 8, ...
                    sprintf('nuga.validations.%s is not available yet.', deps{i}));
            end
            ref = tc.D.evaluators.(Evaluator);
            seed = double(ref.seed);
            py = ValidationsV3Test.pythonLines(ref.results);
            t0 = tic;
            results = feval(['nuga.validations.', Evaluator, '.runFullBenchmarks'], ...
                reshape(double(ref.dims), 1, []), double(ref.trials), seed, false);
            elapsed = toc(t0);
            ml = ValidationsV3Test.matlabLines(results);

            % 1. the same lines in the same order (optional lines aside)
            pyReq = py.Key(~py.Optional);
            mlReq = ml.Key(~ml.Optional);
            count = min(numel(pyReq), numel(mlReq));
            first = find(~strcmp(pyReq(1:count), mlReq(1:count)), 1);
            if isempty(first) && numel(pyReq) ~= numel(mlReq)
                first = count + 1;
            end
            tc.verifyEmpty(first, sprintf('%s: %d required lines in Python, %d in MATLAB; first difference at %d:\n  Python: %s\n  MATLAB: %s', ...
                Evaluator, numel(pyReq), numel(mlReq), firstOr(first), entry(pyReq, first), entry(mlReq, first)));

            % 2. every Python pass is a MATLAB pass (lines paired by their unique key)
            [~, ip, im] = intersect(py.Key, ml.Key, 'stable');
            P = py(ip, :);
            M = ml(im, :);
            tc.verifyEqual(M.Tolerance, P.Tolerance, sprintf('%s: display tolerances differ.', Evaluator));
            known = false(height(P), 1);
            for i = 1:numel(ValidationsV3Test.KNOWN_RANDOM_FAILURES)
                k = ValidationsV3Test.KNOWN_RANDOM_FAILURES(i);
                known = known | (strcmp(P.Name, k.Name) & abs(M.MaxError - k.Error) <= 1e-9 * k.Error);
            end
            other = ismember(P.Space, ValidationsV3Test.otherSignatureSpaces(tc.D.helpers.space_names, seed));
            lost = P.Passed & ~M.Passed;
            tolerated = lost & (known | other);
            bad = find(lost & ~tolerated);
            tc.verifyEmpty(bad, sprintf('%s: %d lines pass in Python but fail in MATLAB:\n%s', Evaluator, ...
                numel(bad), ValidationsV3Test.describe(P, M, bad)));

            % 3. maximum errors of the same order
            ratio = log10(max(M.MaxError, ValidationsV3Test.ERROR_FLOOR) ./ max(P.MaxError, ValidationsV3Test.ERROR_FLOOR));
            both = find(P.Passed & M.Passed & isfinite(ratio));
            r = abs(ratio(both));
            medianR = median(r);
            p95 = ValidationsV3Test.percentile(r, 95);
            tc.verifyLessThanOrEqual(medianR, ValidationsV3Test.MAX_MEDIAN_DECADES, ...
                sprintf('%s: median |log10(MATLAB/Python max error)| = %.2f.', Evaluator, medianR));
            tc.verifyLessThanOrEqual(p95, ValidationsV3Test.MAX_P95_DECADES, ...
                sprintf('%s: 95th percentile of |log10(MATLAB/Python max error)| = %.2f.', Evaluator, p95));

            % report
            [~, order] = sort(r, 'descend');
            worst = both(order(1:min(3, end)));
            gained = find(~P.Passed & M.Passed);
            onlyP = setdiff(py.Key(py.Optional), ml.Key(ml.Optional), 'stable');
            onlyM = setdiff(ml.Key(ml.Optional), py.Key(py.Optional), 'stable');
            tc.log(matlab.unittest.Verbosity.Terse, sprintf(['%s: %.1f s, %d lines (Python %d), failing %d (Python %d); ' ...
                'optional lines only in Python %d / only in MATLAB %d\n' ...
                '  log10(MATLAB/Python max error) over %d lines passing in both (floor %.0e): median |r| %.2f, 95%% %.2f, max %.2f; largest:\n%s\n' ...
                '  failing in Python, passing in MATLAB (%d):\n%s\n' ...
                '  passing in Python, failing in MATLAB, tolerated (%d: known random Python failures / other random signature):\n%s'], ...
                Evaluator, elapsed, height(ml), height(py), sum(~ml.Passed), sum(~py.Passed), numel(onlyP), numel(onlyM), ...
                numel(both), ValidationsV3Test.ERROR_FLOOR, medianR, p95, max([r; 0]), ValidationsV3Test.describe(P, M, worst), ...
                numel(gained), ValidationsV3Test.describe(P, M, gained), sum(tolerated), ValidationsV3Test.describe(P, M, find(tolerated))));
        end

        function spanDistanceAndMismatches(tc)
            h = tc.D.helpers;
            for i = 1:numel(h.span_distance)
                c = h.span_distance(i);
                got = nuga.validations.EuclideanSubspaceAccuracyEvaluator.spanDistance(ValidationsV3Test.mat(c.q1), ValidationsV3Test.mat(c.q2));
                tc.verifyEqual(got, ValidationsV3Test.num(c.value), 'AbsTol', ValidationsV3Test.Tol, sprintf('spanDistance case %d', i));
            end
            for i = 1:numel(h.mismatches)
                c = h.mismatches(i);
                got = nuga.validations.EuclideanSubspaceAccuracyEvaluator.mismatches(ValidationsV3Test.num(c.expected), ValidationsV3Test.num(c.actual));
                tc.verifyEqual(got, ValidationsV3Test.num(c.value), sprintf('mismatches case %d', i));
            end
            for i = 1:numel(h.bit_mismatches)
                c = h.bit_mismatches(i);
                got = nuga.validations.CanonicalSpaceAccuracyEvaluator.bitMismatches(ValidationsV3Test.mat(c.a), ValidationsV3Test.mat(c.b));
                tc.verifyEqual(got, ValidationsV3Test.num(c.value), sprintf('bitMismatches case %d', i));
            end
        end

        function fingerprints(tc)
            h = tc.D.helpers;
            for i = 1:numel(h.euclidean_representations)
                c = h.euclidean_representations(i);
                got = nuga.validations.EuclideanSubspaceAccuracyEvaluator.euclideanRepresentations(c.n);
                tc.verifyEqual(numel(got), c.count, sprintf('euclideanRepresentations(%d)', c.n));
            end
            factories = struct('Euclidean', @nuga.EuclideanQuadraticSpace.euclidean, ...
                'Canonical', @nuga.CanonicalQuadraticSpace.euclidean, ...
                'Witt', @nuga.WittQuadraticSpace.euclidean, ...
                'Sylvester', @nuga.SylvesterQuadraticSpace.euclidean);
            keys = fieldnames(factories);
            for i = 1:numel(h.fingerprint)
                c = h.fingerprint(i);
                n = double(c.n);
                k = double(c.k);
                for j = 1:numel(keys)
                    space = factories.(keys{j})(n);
                    basis = ValidationsV3Test.mat(c.basis);
                    basis2 = ValidationsV3Test.mat(c.basis2);
                    got = nuga.validations.EuclideanSubspaceAccuracyEvaluator.fingerprint(space, basis, ...
                        ValidationsV3Test.num(c.weight), basis2, ValidationsV3Test.num(c.v));
                    expected = ValidationsV3Test.num(c.(keys{j}));
                    what = sprintf('fingerprint n=%d k=%d %s', n, k, keys{j});
                    tc.verifyEqual(numel(got), numel(expected), [what, ': length']);
                    if numel(got) ~= numel(expected)
                        continue;
                    end
                    % The join of two k-blades with 2k > n is built from the SVD of the n x 2k frame
                    % [A B]: its basis signs (and orientation, the weight being reset to 1) are
                    % LAPACK's choice of singular vectors (PORTING_CONVENTIONS section 8, non-unique
                    % results). Its span is compared through the projector QQ'.
                    joinDims = space.subspace(basis, 1.0).join(space.subspace(basis2, 1.0)).SubspaceDimensions;
                    last = numel(got) - (2 + n * k);
                    first = last - (2 + n * joinDims) + 1;
                    qGot = reshape(got(first + 2:last), n, joinDims);
                    qExpected = reshape(expected(first + 2:last), n, joinDims);
                    tc.verifyLessThanOrEqual(norm(qGot * qGot.' - qExpected * qExpected.', 'fro'), ValidationsV3Test.Tol, ...
                        [what, ': join projector']);
                    keep = true(size(got));
                    if 2 * k > n
                        keep(first + 2:last) = false;
                    end
                    tc.verifyLessThanOrEqual(max(abs(got(keep) - expected(keep)) ./ max(1, abs(expected(keep)))), ...
                        ValidationsV3Test.Tol, what);
                end
            end
        end

        function canonicalHelpers(tc)
            h = tc.D.helpers;
            for i = 1:numel(h.canonical_helpers)
                c = h.canonical_helpers(i);
                space = nuga.CanonicalQuadraticSpace.canonical(ValidationsV3Test.num(c.diag));
                ev = nuga.validations.CanonicalSpaceAccuracyEvaluator(space, 'case', 1, 42, false);
                r = ValidationsV3Test.mat(c.r);
                w = ValidationsV3Test.num(c.w);
                tc.verifyEqual(ev.isometryError(r), ValidationsV3Test.num(c.isometry_error), 'RelTol', ValidationsV3Test.Tol, ...
                    sprintf('isometryError case %d', i));
                tc.verifyEqual(ev.metricReflection(w), ValidationsV3Test.mat(c.metric_reflection), 'AbsTol', ValidationsV3Test.Tol, ...
                    sprintf('metricReflection case %d', i));
                tc.verifyEqual(ev.isometryError(ev.metricReflection(w)), ValidationsV3Test.num(c.isometry_error_of_reflection), ...
                    'AbsTol', ValidationsV3Test.Tol, sprintf('isometryError(metricReflection) case %d', i));
            end
            for i = 1:numel(h.space_names)
                c = h.space_names(i);
                configs = nuga.validations.CanonicalEvaluatorBase.getSpaces(c.n, c.n, 42);
                tc.verifyEqual({configs.Name}, reshape(cellstr(c.names), 1, []), sprintf('getSpaces(%d) names', c.n));
            end
        end
    end

    methods (Static)
        function t = pythonLines(results)
            %PYTHONLINES Table (Key, Name, MaxError, Tolerance, Passed, Optional) of the Python result lines.
            if iscell(results)
                results = [results{:}];
            end
            n = numel(results);
            keys = cell(n, 1);
            names = cell(n, 1);
            spaces = cell(n, 1);
            maxErr = zeros(n, 1);
            tol = zeros(n, 1);
            passed = false(n, 1);
            for i = 1:n
                r = results(i);
                names{i} = char(r.name);
                keys{i} = ValidationsV3Test.lineKey(r.dimensions, r.note, r.name);
                spaces{i} = sprintf('%d | %s', double(r.dimensions), char(r.note));
                maxErr(i) = ValidationsV3Test.num(r.max_error);
                tol(i) = ValidationsV3Test.num(r.display_tolerance);
                passed(i) = logical(r.passed);
            end
            t = table(keys, names, spaces, maxErr, tol, passed, ValidationsV3Test.isOptional(names), ...
                'VariableNames', {'Key', 'Name', 'Space', 'MaxError', 'Tolerance', 'Passed', 'Optional'});
        end

        function t = matlabLines(results)
            %MATLABLINES The same table for a cell of nuga.validations.BenchmarkResult.
            n = numel(results);
            keys = cell(n, 1);
            names = cell(n, 1);
            spaces = cell(n, 1);
            maxErr = zeros(n, 1);
            tol = zeros(n, 1);
            passed = false(n, 1);
            for i = 1:n
                r = results{i};
                names{i} = char(r.Name);
                keys{i} = ValidationsV3Test.lineKey(r.Dimensions, r.Note, r.Name);
                spaces{i} = sprintf('%d | %s', double(r.Dimensions), char(r.Note));
                maxErr(i) = r.MaxError;
                tol(i) = r.DisplayTolerance;
                passed(i) = r.Passed;
            end
            t = table(keys, names, spaces, maxErr, tol, passed, ValidationsV3Test.isOptional(names), ...
                'VariableNames', {'Key', 'Name', 'Space', 'MaxError', 'Tolerance', 'Passed', 'Optional'});
        end

        function keys = otherSignatureSpaces(spaceNames, seed)
            %OTHERSIGNATURESPACES "n | name" of the canonical test spaces whose MATLAB diagonal has another
            %   signature (counts of +1, -1, 0) than the Python one (random diagonals from CsRandom).
            keys = {};
            for i = 1:numel(spaceNames)
                c = spaceNames(i);
                configs = nuga.validations.CanonicalEvaluatorBase.getSpaces(c.n, c.n, seed);
                pyNames = cellstr(c.names);
                pyDiagonals = c.diagonals;
                if ~iscell(pyDiagonals)
                    pyDiagonals = num2cell(pyDiagonals, 1);
                end
                for j = 1:numel(configs)
                    at = find(strcmp(pyNames, configs(j).Name), 1);
                    d = configs(j).Space.MetricMatrixDiagonal(:);
                    if isempty(at)
                        continue;
                    end
                    e = ValidationsV3Test.num(pyDiagonals{at});
                    if ~isequal([sum(d > 0), sum(d < 0), sum(d == 0)], [sum(e > 0), sum(e < 0), sum(e == 0)])
                        keys{end + 1} = sprintf('%d | %s', double(c.n), configs(j).Name); %#ok<AGROW>
                    end
                end
            end
        end

        function s = describe(P, M, rows)
            %DESCRIBE One line per row: key, Python and MATLAB maximum errors, log10 ratio.
            parts = arrayfun(@(i) sprintf('    %s: Python %.3g, MATLAB %.3g', P.Key{i}, P.MaxError(i), M.MaxError(i)), ...
                rows(:), 'UniformOutput', false);
            s = strjoin(parts, newline);
        end

        function x = percentile(v, p)
            %PERCENTILE The p-th percentile of v (nearest rank; 0 for an empty v).
            v = sort(v(:));
            if isempty(v)
                x = 0;
            else
                x = v(max(1, ceil(p / 100 * numel(v))));
            end
        end

        function k = lineKey(dimensions, note, name)
            %LINEKEY "dimension | note | name".
            k = sprintf('%d | %s | %s', double(dimensions), char(note), char(name));
        end

        function tf = isOptional(names)
            %ISOPTIONAL Lines printed only when a random condition held (OPTIONAL_LINES).
            tf = false(numel(names), 1);
            for i = 1:numel(ValidationsV3Test.OPTIONAL_LINES)
                tf = tf | contains(names(:), ValidationsV3Test.OPTIONAL_LINES{i});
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
            %MAT A {rows, cols, values (column-major)} matrix.
            m = reshape(ValidationsV3Test.num(s.values), double(s.rows), double(s.cols));
        end
    end
end

function i = firstOr(v)
if isempty(v), i = 0; else, i = v(1); end
end

function s = entry(keys, i)
if isempty(i) || i > numel(keys), s = '(none)'; else, s = keys{i}; end
end
