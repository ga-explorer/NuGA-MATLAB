classdef ValidationsV1Test < matlab.unittest.TestCase
    %VALIDATIONSV1TEST The V1 part of nuga.validations against NuGApy (tools/reference/gen_validations_v1.py).
    %   Evaluators (Grassmann, Euclidean): the MATLAB random streams differ from NumPy's, so only
    %   the structure is compared for dims 2..5, 20 trials, seed 42: benchmark names, notes and
    %   tolerances in the same order, every benchmark that passes in Python passes in MATLAB, and
    %   the max errors are of the same order (the ratios are printed).
    %   Deterministic helpers: ReferenceMetricContext factories, the Plucker model
    %   (ReferenceSubspace / ReferenceBlade), the grassmann_space module functions, the Sylvester
    %   and Witt test spaces, and the check functions of GrassmannChecks / QuadraticChecks run on
    %   fixed spaces with a scripted random source (V1ScriptedRandom, the same sequence of doubles
    %   as Python's ScriptedRandom). Their values match to ~1e-12 and they consume the same number
    %   of draws. Check functions return rounding-level errors computed through LAPACK, so those
    %   are compared with an absolute tolerance of 1e-12 (counts are compared exactly).

    properties
        R       % deterministic reference values (data_validations_v1.mat)
        J       % benchmark lists and space names (data_validations_v1.json)
        Root    % NuGA-MATLAB folder
    end

    properties (Constant)
        DIMS = 2:5
        TRIALS = 20
        SEED = 42
        NOISE = 1e-12       % max errors below this on both sides are rounding noise (no ratio test)
        DECADES = 3         % allowed |log10(MATLAB / Python)| of the other max errors
    end

    properties (TestParameter)
        Evaluator = {'GrassmannSpaceAccuracyEvaluator', 'EuclideanSpaceAccuracyEvaluator'}
        CaseName = {'grassmann4', 'euclid4', 'mink4', 'gal3', 'degind5', 'anti3', ...
            'witt22', 'witt31', 'witt12', 'sylv4', 'sylvdeg4'}
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            tc.Root = fileparts(here);
            addpath(tc.Root);
            addpath(here);
            tc.R = load(fullfile(here, 'data_validations_v1.mat'));
            tc.J = jsondecode(fileread(fullfile(here, 'data_validations_v1.json')));
        end
    end

    % =============================================================================================
    %  Helpers
    % =============================================================================================
    methods (Access = private)
        function near(tc, actual, expected, rel, msg)
            % Same size and |actual - expected| <= rel * max(1, max|expected|).
            actual = double(actual);
            expected = double(expected);
            scale = max([1; abs(expected(:))]);
            tc.verifyEqual(size(actual), size(expected), [msg ' (size)']);
            if isequal(size(actual), size(expected))
                tc.verifyEqual(actual, expected, 'AbsTol', rel * scale, msg);
            end
        end

        function sameRow(tc, actual, expected, msg)
            % Equal as row vectors (1 x 0 and 0 x 0 are both empty).
            tc.verifyEqual(reshape(double(actual), 1, []), reshape(double(expected), 1, []), msg);
        end

        function compareContext(tc, ctx, e, label)
            tc.verifyEqual(ctx.Dimensions, double(e.Dimensions), [label ' Dimensions']);
            tc.near(ctx.Metric, e.Metric, 1e-12, [label ' Metric']);
            tc.near(ctx.Frame, e.Frame, 1e-12, [label ' Frame']);
            tc.near(ctx.FrameInverse, e.FrameInverse, 1e-12, [label ' FrameInverse']);
            tc.near(ctx.Signs, e.Signs, 0, [label ' Signs']);
            tc.sameRow(ctx.PositiveAxes, e.PositiveAxes, [label ' PositiveAxes']);
            tc.sameRow(ctx.NegativeAxes, e.NegativeAxes, [label ' NegativeAxes']);
            tc.sameRow(ctx.RadicalAxes, e.RadicalAxes, [label ' RadicalAxes']);
            tc.near(ctx.MetricNorm, e.MetricNorm, 1e-12, [label ' MetricNorm']);
            tc.near(ctx.MetricScale, e.MetricScale, 1e-12, [label ' MetricScale']);
            tc.near(ctx.MetricPseudoInverse, e.MetricPseudoInverse, 1e-12, [label ' MetricPseudoInverse']);
            tc.near(ctx.RadicalProjector, e.RadicalProjector, 1e-12, [label ' RadicalProjector']);
            tc.verifyEqual(ctx.Rank, double(e.Rank), [label ' Rank']);
            tc.verifyEqual(logical(ctx.IsNonDegenerate), logical(e.IsNonDegenerate), [label ' IsNonDegenerate']);
        end

        function compareCheck(tc, d, key, fn, offset, label, nout)
            % Run fn(V1ScriptedRandom at offset) and compare value(s) or error, and the draw count.
            if nargin < 7, nout = 1; end
            tc.assertTrue(isfield(d, key), sprintf('%s: no reference for %s', label, key));
            expected = d.(key);
            rnd = V1ScriptedRandom(tc.R.seq, offset);
            out = cell(1, nout);
            err = '';
            msg = '';
            try
                [out{:}] = fn(rnd);
            catch ME
                err = ME.identifier;
                msg = ME.message;
            end
            where = sprintf('%s.%s', label, key);
            if isfield(expected, 'Error')
                tc.verifyEqual(err, ['nuga:' char(expected.Error)], [where ' (error)']);
            else
                tc.verifyEmpty(err, sprintf('%s raised %s: %s', where, err, msg));
                if isempty(err)
                    value = cellfun(@double, out);
                    tc.verifyEqual(value, reshape(double(expected.Value), 1, []), 'AbsTol', 1e-12, where);
                end
            end
            tc.verifyEqual(rnd.Position, double(expected.Position), [where ' (draws)']);
        end

        function [space, ref, chk, apply] = spaceCase(tc, name)
            % The fixed spaces of gen_validations_v1.space_cases.
            RM = @nuga.validations.ReferenceMetricContext.fromDiagonalSigns;
            apply = [];
            switch name
                case 'grassmann4'
                    space = nuga.GrassmannSpace.grassmann(4);
                    ref = RM(ones(1, 4));
                    chk = nuga.validations.GrassmannChecks();
                    apply = @(x) x;
                case 'euclid4'
                    space = nuga.EuclideanQuadraticSpace.euclidean(4);
                    ref = RM(ones(1, 4));
                    chk = nuga.validations.QuadraticChecks();
                    apply = @(x) x;
                case {'mink4', 'gal3', 'degind5', 'anti3'}
                    switch name
                        case 'mink4', space = nuga.CanonicalQuadraticSpace.minkowski(4);
                        case 'gal3', space = nuga.CanonicalQuadraticSpace.galilean(3);
                        case 'degind5', space = nuga.CanonicalQuadraticSpace.canonical([1 -1 0 1 -1]);
                        otherwise, space = nuga.CanonicalQuadraticSpace.antiEuclidean(3);
                    end
                    eta = double(space.MetricMatrixDiagonal(:));
                    ref = RM(eta);
                    chk = nuga.validations.QuadraticChecks();
                    apply = @(x) eta .* x(:);
                case {'witt22', 'witt31', 'witt12'}
                    p = name(5) - '0';
                    q = name(6) - '0';
                    space = nuga.WittQuadraticSpace.witt(p, q);
                    ref = nuga.validations.ReferenceMetricContext.fromWitt(p, q);
                    chk = nuga.validations.QuadraticChecks();
                    apply = @(x) ValidationsV1Test.wittApply(x, p, q);
                otherwise
                    s = tc.R.sylv;
                    if strcmp(name, 'sylv4')
                        ev = [0.5; -2.0; 1.5; -0.7];
                    else
                        ev = [1.2; -0.8; 0.0; 2.0];
                    end
                    m = nuga.validations.SylvesterEvaluatorBase.symmetricCongruence(s.Q, ev);
                    space = nuga.SylvesterQuadraticSpace.sylvester(m);
                    ref = nuga.validations.ReferenceMetricContext.fromEigenFrame(m, s.Q, ev);
                    chk = nuga.validations.QuadraticChecks();
            end
        end

        function rows = benchmarkRows(tc, evaluator)
            rows = tc.J.benchmarks.(evaluator);
            if iscell(rows)
                rows = [rows{:}];
            end
        end
    end

    methods (Static, Access = private)
        function y = wittApply(x, p, q)
            % The exact metric of WittQuadraticSpace.witt(p, q): swap the null pairs, sign the tail.
            x = double(x(:));
            r = min(p, q);
            if p >= q, tail = 1.0; else, tail = -1.0; end
            y = x;
            for c = 0:r - 1
                y(2 * c + 1) = x(2 * c + 2);
                y(2 * c + 2) = x(2 * c + 1);
            end
            y(2 * r + 1:end) = tail * x(2 * r + 1:end);
        end

        function x = pyNumber(v)
            % A JSON max error: number, or "nan" / "inf" / "-inf".
            if ischar(v) || isstring(v)
                x = str2double(v);
            else
                x = double(v);
            end
        end

        function s = normaliseSylvesterName(s)
            % Random signatures in Sylvester space names, (1,2) or (2,1,1), become #.
            s = regexprep(s, '\d+(,\d+)+', '#');
        end
    end

    % =============================================================================================
    %  Evaluators
    % =============================================================================================
    methods (Test)
        function benchmarkLists(tc, Evaluator)
            % Same names / notes / tolerances in order; Python pass => MATLAB pass; max errors of the same order.
            rows = tc.benchmarkRows(Evaluator);
            ctor = str2func(['nuga.validations.' Evaluator]);
            results = {};
            for n = tc.DIMS
                evaluator = ctor(n, tc.TRIALS, tc.SEED, false);
                results = [results, evaluator.runFullBenchmark()]; %#ok<AGROW>
            end
            tc.verifyEqual(numel(results), numel(rows), [Evaluator ': number of results']);
            m = min(numel(results), numel(rows));
            ratios = nan(1, m);
            onlyOneZero = {};
            matlabOnlyFail = {};
            pythonOnlyFail = {};
            outliers = {};
            for i = 1:m
                r = results{i};
                p = rows(i);
                label = sprintf('%s n=%d [%s]', Evaluator, p.dimensions, p.name);
                tc.verifyEqual(r.Dimensions, double(p.dimensions), [label ' dimensions']);
                tc.verifyEqual(r.Name, char(p.name), sprintf('%s: result %d name', Evaluator, i));
                tc.verifyEqual(char(r.Note), char(p.note), [label ' note']);
                tc.verifyEqual(r.DisplayTolerance, double(p.display_tolerance), 'RelTol', 1e-15, [label ' tolerance']);
                pm = ValidationsV1Test.pyNumber(p.max_error);
                mm = r.MaxError;
                if p.passed
                    tc.verifyTrue(r.Passed, sprintf('%s passes in Python (%.3g) but not in MATLAB (%.3g)', label, pm, mm));
                    if ~r.Passed, matlabOnlyFail{end + 1} = label; end %#ok<AGROW>
                elseif r.Passed
                    pythonOnlyFail{end + 1} = label; %#ok<AGROW>
                end
                if isfinite(pm) && isfinite(mm) && pm > 0 && mm > 0
                    ratios(i) = mm / pm;
                elseif xor(pm == 0, mm == 0)
                    onlyOneZero{end + 1} = sprintf('%s: python %.3g, matlab %.3g', label, pm, mm); %#ok<AGROW>
                end
                if max(abs(pm), abs(mm)) > tc.NOISE
                    ok = isfinite(ratios(i)) && abs(log10(ratios(i))) <= tc.DECADES;
                    tc.verifyTrue(ok, sprintf('%s: max errors of different order (python %.3g, matlab %.3g)', label, pm, mm));
                    if ~ok, outliers{end + 1} = sprintf('%s: python %.3g, matlab %.3g', label, pm, mm); end %#ok<AGROW>
                end
            end
            % report
            fin = ratios(isfinite(ratios));
            lr = log10(fin);
            fprintf('\n=== %s: %d results (Python %d), %d MATLAB failures, %d Python failures\n', ...
                Evaluator, numel(results), numel(rows), ...
                sum(cellfun(@(r) ~r.Passed, results)), sum(~[rows.passed]));
            fprintf('    max-error ratios MATLAB/Python over %d benchmarks with both > 0: min %.3g, median %.3g, max %.3g\n', ...
                numel(fin), min(fin), median(fin), max(fin));
            fprintf('    |log10 ratio| <= 1: %d, <= 2: %d, > 2: %d; one side exactly 0: %d\n', ...
                sum(abs(lr) <= 1), sum(abs(lr) > 1 & abs(lr) <= 2), sum(abs(lr) > 2), numel(onlyOneZero));
            big = find(abs(log10(ratios)) > 1);
            for i = big
                fprintf('    ratio %.3g  n=%d %s (python %.3g)\n', ratios(i), rows(i).dimensions, rows(i).name, ...
                    ValidationsV1Test.pyNumber(rows(i).max_error));
            end
            for i = 1:numel(onlyOneZero), fprintf('    zero on one side: %s\n', onlyOneZero{i}); end
            for i = 1:numel(matlabOnlyFail), fprintf('    FAILS ONLY IN MATLAB: %s\n', matlabOnlyFail{i}); end
            for i = 1:numel(pythonOnlyFail), fprintf('    fails only in Python: %s\n', pythonOnlyFail{i}); end
            for i = 1:numel(outliers), fprintf('    order outlier: %s\n', outliers{i}); end
            fails = results(cellfun(@(r) ~r.Passed, results));
            for i = 1:numel(fails)
                fprintf('    MATLAB failure: n=%d %s (%.3g)\n', fails{i}.Dimensions, fails{i}.Name, fails{i}.MaxError);
            end
        end

        function runFullBenchmarksStatic(tc, Evaluator)
            % The module-level run_full_benchmarks: one evaluator per dimension, results concatenated.
            rows = tc.benchmarkRows(Evaluator);
            rows = rows([rows.dimensions] == 2);
            run = str2func(['nuga.validations.' Evaluator '.runFullBenchmarks']);
            results = run(2, 2, 7, false);
            tc.verifyEqual(cellfun(@(r) r.Name, results, 'UniformOutput', false), {rows.name}, 'names');
            tc.verifyTrue(all(cellfun(@(r) r.Dimensions == 2, results)), 'dimensions');
        end
    end

    % =============================================================================================
    %  Test-space families
    % =============================================================================================
    methods (Test)
        function canonicalSpaces(tc)
            configs = nuga.validations.CanonicalEvaluatorBase.getSpaces(2, 7);
            tc.verifyEqual({configs.Name}, reshape(tc.J.spaces.canonical, 1, []), 'names');
            for k = 1:numel(configs)
                ev = nuga.validations.CanonicalEvaluatorBase(configs(k).Space, configs(k).Name, 5, 42, false);
                tc.verifyEqual(ev.Reference.Signs, double(configs(k).Space.MetricMatrixDiagonal(:)), configs(k).Name);
                tc.verifyEqual(ev.SpaceName, configs(k).Name);
                tc.verifyEqual(ev.N, configs(k).Space.Dimensions);
            end
        end

        function wittSpaces(tc)
            configs = nuga.validations.WittEvaluatorBase.getSpaces(2, 8);
            tc.verifyEqual({configs.Name}, reshape(tc.J.spaces.witt, 1, []), 'names');
            w = tc.R.sylv.wittSpaces;
            configs = nuga.validations.WittEvaluatorBase.getSpaces(2, 7);
            tc.verifyEqual(numel(configs), numel(fieldnames(w)), 'count (2..7)');
            for k = 1:min(numel(configs), numel(fieldnames(w)))
                e = w.(sprintf('s%d', k));
                tc.verifyEqual(configs(k).Name, char(e.Name));
                tc.near(configs(k).Space.MetricMatrix, e.Metric, 0, [e.Name ' metric']);
                ev = nuga.validations.WittEvaluatorBase(configs(k).Space, configs(k).Name, 5, 42, false);
                tc.near(ev.Reference.Frame, e.Frame, 1e-15, [e.Name ' frame']);
                tc.near(ev.Reference.Signs, e.Signs, 0, [e.Name ' signs']);
            end
        end

        function sylvesterSpaces(tc)
            % Names (random signatures normalised), and the deterministic members of the list.
            normalise = @ValidationsV1Test.normaliseSylvesterName;
            total = 0;
            for n = 2:5
                spaces = nuga.validations.SylvesterEvaluatorBase.getSpacesFor(n);
                names = cellfun(@(t) t.Name, spaces, 'UniformOutput', false);
                expected = reshape(tc.J.spaces.sylvester.(sprintf('n%d', n)), 1, []);
                tc.verifyEqual(cellfun(normalise, names, 'UniformOutput', false), ...
                    cellfun(normalise, expected, 'UniformOutput', false), sprintf('n=%d names', n));
                total = total + numel(spaces);
                for t = 1:numel(spaces)
                    ts = spaces{t};
                    tc.verifyEqual(ts.Dimensions, n, ts.Name);
                    tc.verifyClass(ts.Space, 'nuga.SylvesterQuadraticSpace');
                end
            end
            everything = nuga.validations.SylvesterEvaluatorBase.getSpaces(2, 5);
            tc.verifyEqual(numel(everything), total, 'getSpaces count');
        end

        function runFamily(tc)
            % runFamily with stub evaluators (a struct whose runFullBenchmark returns the space name).
            stub = @(space, name, trials, seed, verbose) struct('runFullBenchmark', @() {name});
            r = nuga.validations.WittEvaluatorBase.runFamily(stub, [2 3], 5, 42, false);
            c2 = nuga.validations.WittEvaluatorBase.getSpaces(2, 2);
            c3 = nuga.validations.WittEvaluatorBase.getSpaces(3, 3);
            tc.verifyEqual(r, [{c2.Name}, {c3.Name}], 'Witt runFamily');
            stub = @(ts, trials, seed, verbose) struct('runFullBenchmark', @() {ts.Name});
            r = nuga.validations.SylvesterEvaluatorBase.runFamily(stub, 3, 5, 42, false);
            names = cellfun(@(t) t.Name, nuga.validations.SylvesterEvaluatorBase.getSpacesFor(3, 42), ...
                'UniformOutput', false);
            tc.verifyEqual(r, names, 'Sylvester runFamily');
        end
    end

    % =============================================================================================
    %  Reference metric and Plucker model
    % =============================================================================================
    methods (Test)
        function referenceMetric(tc)
            RMC = 'nuga.validations.ReferenceMetricContext';
            rm = tc.R.refmetric;
            tc.compareContext(feval([RMC '.fromDiagonalSigns'], [1 -1 0 1 0]), rm.diag, 'diag');
            pq = [2 1; 1 2; 2 2; 3 1; 0 3; 3 0; 2 3];
            for k = 1:size(pq, 1)
                key = sprintf('witt_%d_%d', pq(k, 1), pq(k, 2));
                tc.compareContext(nuga.validations.ReferenceMetricContext.fromWitt(pq(k, 1), pq(k, 2)), rm.(key), key);
            end
            for key = {'eigen', 'eigendeg'}
                e = rm.(key{1});
                m = nuga.validations.SylvesterEvaluatorBase.symmetricCongruence(e.Q, e.Lambda);
                tc.compareContext(nuga.validations.ReferenceMetricContext.fromEigenFrame(m, e.Q, e.Lambda), e, key{1});
            end
            w = nuga.validations.ReferenceMetricContext.fromWitt(2, 1);
            tc.near(w.fromCanonicalOperator(rm.canonical_operator_in), rm.canonical_operator_out, 1e-14, 'fromCanonicalOperator');
            tc.verifyEqual(w.axis(2), w.Frame(:, 2), 'axis');
            % MATLAB-only: error identifiers of the factories
            tc.verifyError(@() nuga.validations.ReferenceMetricContext.fromDiagonalSigns([1 2]), 'nuga:ValueError');
            tc.verifyError(@() nuga.validations.ReferenceMetricContext.fromWitt(-1, 2), 'nuga:ValueError');
            tc.verifyError(@() nuga.validations.ReferenceMetricContext(eye(2), eye(3), eye(3), [1; 1; 1]), 'nuga:ValueError');
            tc.verifyError(@() nuga.validations.ReferenceMetricContext(eye(2), [1 0; 0 2], eye(2), [1; 1]), 'nuga:RuntimeError');
        end

        function referenceSubspace(tc)
            S = tc.R.refsub;
            for nk = [5 2; 4 0; 6 3; 4 4; 3 1].'
                key = sprintf('masks_%d_%d', nk(1), nk(2));
                m = nuga.validations.ReferenceSubspace.masks(nk(1), nk(2));
                tc.verifyClass(m, 'uint64');
                tc.verifyEqual(double(m), reshape(S.(key), 1, []), key);
                map = nuga.validations.ReferenceSubspace.index(nk(1), nk(2));
                tc.verifyEqual(cell2mat(values(map, num2cell(m))), 1:numel(m), [key ' index']);
            end
            tc.verifyEqual(nuga.validations.ReferenceSubspace.maskToIndices(45), reshape(S.mask_to_indices_45, 1, []));
            tc.verifyEqual(arrayfun(@nuga.validations.ReferenceSubspace.reverseSign, 0:7), reshape(S.reverse_sign, 1, []));
            tc.verifyEqual(arrayfun(@nuga.validations.ReferenceSubspace.gradeInvolutionSign, 0:7), ...
                reshape(S.grade_involution_sign, 1, []));
            pairs = S.reorder_pairs;
            tc.verifyEqual(arrayfun(@(i) nuga.validations.ReferenceSubspace.reorderSign(pairs(i, 1), pairs(i, 2)), ...
                1:size(pairs, 1)), reshape(S.reorder_sign, 1, []), 'reorderSign');
            values_ = cellfun(@nuga.validations.ReferenceSubspace.norm, S.norm_inputs);
            tc.verifyEqual(values_, reshape(S.norm_values, 1, []), 'RelTol', 1e-15, 'norm');
            tc.verifyEqual(nuga.validations.ReferenceSubspace.norm(zeros(0, 1)), double(S.norm_empty), 'norm empty');
            dets = cellfun(@nuga.validations.ReferenceSubspace.determinant, S.det_inputs);
            tc.verifyEqual(dets, reshape(S.det_values, 1, []), 'AbsTol', 1e-12, 'determinant');

            n = 5;
            blades = cell(1, n + 1);
            for k = 0:n
                blades{k + 1} = nuga.validations.ReferenceSubspace.blade(S.blade_bases{k + 1}, S.blade_weights(k + 1));
                tc.verifyEqual(blades{k + 1}.Grade, k);
                tc.near(blades{k + 1}.Coordinates, S.blade_coords{k + 1}, 1e-12, sprintf('blade grade %d', k));
            end
            for ga = 0:n
                for gb = 0:n
                    e = S.left_contraction.(sprintf('a%d_b%d', ga, gb));
                    r = nuga.validations.ReferenceSubspace.leftContraction(n, blades{ga + 1}, blades{gb + 1});
                    tc.verifyEqual(r.Grade, double(e.Grade), sprintf('lc grade a%d b%d', ga, gb));
                    tc.near(r.Coordinates, e.Coordinates, 1e-12, sprintf('lc a%d b%d', ga, gb));
                end
            end
            a = nuga.validations.ReferenceBlade(2, S.error_coords_a);
            b = nuga.validations.ReferenceBlade(2, S.error_coords_b);
            tc.near(nuga.validations.ReferenceSubspace.error(a, b, 0.5), S.error_same_grade, 1e-12, 'error same grade');
            tc.near(nuga.validations.ReferenceSubspace.error(blades{2}, blades{3}, 0.5), S.error_other_grade, 1e-12, ...
                'error other grade');
            conds = cellfun(@nuga.validations.ReferenceSubspace.conditionNumber, S.cond_inputs);
            expected = reshape(S.cond_values, 1, []);
            % singular inputs give s_min at rounding level: only "ill-conditioned" is comparable there
            singular = ~isfinite(expected) | expected > 1e12;
            tc.verifyTrue(all(conds(singular) > 1e12), 'condition (singular)');
            tc.verifyEqual(conds(~singular), expected(~singular), 'RelTol', 1e-10, 'condition');
            tc.near(nuga.validations.ReferenceSubspace.spanProjector(S.span_q), S.span_projector, 1e-14, 'spanProjector');
            tc.near(nuga.validations.ReferenceSubspace.spanProjector(zeros(4, 0)), S.span_projector_empty, 0, 'spanProjector empty');
            tc.near(nuga.validations.ReferenceSubspace.pseudoscalar(4).Coordinates, S.pseudoscalar_coords, 0, 'pseudoscalar');
            % MATLAB-only: ReferenceBlade arithmetic and ZERO
            z = nuga.validations.ReferenceSubspace.ZERO;
            tc.verifyEqual([z.Grade, z.Coordinates], [0, 0], 'ZERO');
            c = blades{3}.add(blades{3}.scale(2), -0.5);
            tc.verifyEqual(c.Coordinates, zeros(size(c.Coordinates)), 'AbsTol', 1e-15, 'add / scale');
            tc.verifyEqual(blades{3}.Norm, nuga.validations.ReferenceSubspace.norm(blades{3}.Coordinates), 'Norm');
            tc.verifyError(@() blades{2}.add(blades{3}), 'nuga:ValueError');
            tc.verifyTrue(nuga.validations.ReferenceSubspace.sameValues([1 2], [1 2]));
            tc.verifyFalse(nuga.validations.ReferenceSubspace.sameValues([1 NaN], [1 NaN]));
            tc.verifyTrue(nuga.validations.ReferenceSubspace.isExactlySymmetric([1 2; 2 3]));
            tc.verifyError(@() nuga.validations.ReferenceSubspace.conditionNumber([1 NaN; 0 1]), 'nuga:LinAlgError');
        end

        function grassmannSpaceFunctions(tc)
            E = 'nuga.validations.GrassmannSpaceAccuracyEvaluator';
            g = tc.R.gspace;
            tc.near(feval([E '.referencePlaneRotation'], g.plane_a, g.plane_b, 0.83), g.plane_rotation, 1e-14, 'plane rotation');
            tc.near(feval([E '.referenceSubspaceReflection'], g.subspace_q, 5), g.subspace_reflection, 1e-14, 'subspace reflection');
            tc.near(feval([E '.referenceSubspaceReflection'], zeros(5, 0), 5), g.subspace_reflection_empty, 0, ...
                'subspace reflection (empty)');
            tc.near(feval([E '.spanMismatch'], g.mismatch_x, g.mismatch_y), g.span_mismatch, 1e-12, 'span mismatch');
            tc.verifyEqual(feval([E '.spanMismatch'], g.mismatch_x, g.mismatch_y(:, 1:2)), double(g.span_mismatch_dims), ...
                'span mismatch (dims)');
            tc.near(feval([E '.spanMismatch'], zeros(5, 0), zeros(5, 0)), g.span_mismatch_empty, 0, 'span mismatch (empty)');
            tc.verifyEqual(feval([E '.bitMismatches'], g.bits_a, g.bits_b), double(g.bit_mismatches), 'bit mismatches');
            tc.verifyEqual(feval([E '.bitMismatches'], g.bits_a, g.bits_a(:, 1:3)), double(g.bit_mismatches_shape), ...
                'bit mismatches (shape)');
            tc.near(feval([E '.referenceReflectionProduct'], g.normals, 1.7), g.reflection_product, 1e-13, ...
                'reflection product');
        end
    end

    % =============================================================================================
    %  Check functions with the scripted random source
    % =============================================================================================
    methods (Test)
        function checkFunctions(tc, CaseName)
            d = tc.R.checks.(CaseName);
            [space, ref, chk, apply] = tc.spaceCase(CaseName);
            n = ref.Dimensions;
            tc.verifyEqual(n, double(d.N));
            if strcmp(d.Module, 'grassmann')
                tc.verifyClass(chk, 'nuga.validations.GrassmannChecks');
            end
            L = CaseName;
            tc.compareCheck(d, 'expImage', @(r) chk.expImageDecisionErrors(space, ref, r), 0, L);
            for c = 0:4
                tc.compareCheck(d, sprintf('factorization%d', c), ...
                    @(r) chk.isometryFactorizationError(space, ref, r, c), 100 + 37 * c, L);
            end
            tc.verifyEqual(chk.factorizationContractErrors(space, ref), double(d.factorizationContract), ...
                [L '.factorizationContract']);
            tc.compareCheck(d, 'inputValidation', @(r) chk.inputValidationErrors(space, ref, r), 400, L);
            tc.compareCheck(d, 'planeBranches', @(r) chk.planeExponentialBranchesError(space, ref, r), 700, L);
            for g = 0:n
                tc.compareCheck(d, sprintf('bladeTerms%d', g), @(r) chk.bladeTermsError(space, r, g), 900 + 13 * g, L);
            end
            if ~isempty(apply)
                tc.compareCheck(d, 'kernelDeterminism', @(r) chk.kernelDeterminismMismatches(space, apply, r), 1100, L);
            end
            if isa(chk, 'nuga.validations.QuadraticChecks')
                tc.compareCheck(d, 'generatorConversion', @(r) chk.generatorConversionError(space, ref, r), 1300, L);
                tc.compareCheck(d, 'storagePaths', @(r) chk.storagePathConsistency(space, r), 1500, L, 2);
                tc.compareCheck(d, 'optimalFrameMaps', @(r) chk.optimalFrameMapsError(space, ref, r), 1700, L, 2);
            else
                tc.compareCheck(d, 'optimalFrameMaps', @(r) chk.optimalFrameMapsError(space, ref, r, ...
                    @nuga.kernels.Linalg.optimalEuclideanFrameRotation, ...
                    @nuga.kernels.Linalg.optimalEuclideanFrameIsometry), 1700, L, 2);
            end
        end

        function planeCasesAndHelpers(tc, CaseName)
            G = 'nuga.validations.GrassmannChecks';
            d = tc.R.checks.(CaseName);
            [~, ref] = tc.spaceCase(CaseName);
            n = ref.Dimensions;
            L = CaseName;
            % plane cases
            pc = d.planeCases;
            rnd = V1ScriptedRandom(tc.R.seq, 1900);
            cases = feval([G '.buildPlaneCases'], ref, rnd);
            tc.verifyEqual(cellfun(@(c) c.Name, cases, 'UniformOutput', false), reshape(pc.Names, 1, []), [L ' plane names']);
            if numel(cases) == numel(pc.Names)
                tc.near(cell2mat(cellfun(@(c) c.U(:), cases, 'UniformOutput', false)), reshape(pc.U, n, []), 1e-15, [L ' plane U']);
                tc.near(cell2mat(cellfun(@(c) c.V(:), cases, 'UniformOutput', false)), reshape(pc.V, n, []), 1e-15, [L ' plane V']);
                tc.near(cellfun(@(c) c.Parameter, cases), reshape(pc.Parameter, 1, []), 1e-15, [L ' plane parameter']);
                tc.verifyEqual(cellfun(@(c) logical(c.AngleWeighted), cases), reshape(logical(pc.AngleWeighted), 1, []), ...
                    [L ' plane angle-weighted']);
            end
            tc.verifyEqual(rnd.Position, double(pc.Position), [L ' plane draws']);

            % reference-based random helpers
            h = d.helpers;
            rnd = V1ScriptedRandom(tc.R.seq, 2100);
            [c, l] = feval([G '.randomGenerator'], ref, rnd, 0.7);
            tc.near(c, h.generatorC, 1e-13, [L ' generator C']);
            tc.near(l, h.generatorL, 1e-13, [L ' generator L']);
            r = feval([G '.referenceExp'], l);
            tc.near(r, h.expL, 1e-12, [L ' expL']);
            tc.verifyEqual(feval([G '.isometryError'], ref, r), double(h.isometryErrorExpL), 'AbsTol', 1e-12, [L ' isometry error']);
            dense = reshape(0:n * n - 1, n, n).' / 10;
            tc.near(feval([G '.isometryError'], ref, dense), h.isometryErrorDense, 1e-12, [L ' isometry error (dense)']);
            if ref.Rank > 0
                w = feval([G '.randomNonNullNormal'], ref, rnd, 0.25);
                tc.near(w, h.nonNullNormal, 1e-13, [L ' non-null normal']);
                tc.near(feval([G '.referenceReflection'], ref, w), h.reflection, 1e-12, [L ' reflection']);
                tc.near(feval([G '.randomReflectionProduct'], ref, rnd, 3, 0.25), h.reflectionProduct, 1e-12, ...
                    [L ' reflection product']);
            end
            if ref.PositiveCount > 0
                tc.near(feval([G '.randomSignedNormal'], ref, rnd, 1, 0.25), h.positiveNormal, 1e-13, [L ' positive normal']);
            end
            if ref.NegativeCount > 0
                tc.near(feval([G '.randomSignedNormal'], ref, rnd, -1, 0.25), h.negativeNormal, 1e-13, [L ' negative normal']);
            end
            tc.near(feval([G '.signedPermutationIsometry'], ref, rnd), h.signedPermutation, 1e-13, [L ' signed permutation']);
            if ref.PositiveCount > 0 && ref.NegativeCount > 0
                tc.near(feval([G '.positiveNegativeFlipIsometry'], ref, rnd), h.flip, 1e-13, [L ' flip']);
            end
            if ref.PositiveCount >= 2 && ref.NegativeCount >= 2
                tc.near(feval([G '.negatedBoostIsometry'], ref, rnd, 0.7), h.negatedBoost, 1e-13, [L ' negated boost']);
            end
            if ref.RadicalCount > 0
                tc.near(feval([G '.radicalScalingIsometry'], ref), h.radicalScaling, 1e-13, [L ' radical scaling']);
            end
            tc.verifyEqual(rnd.Position, double(h.Position), [L ' helper draws']);
        end

        function plainRandomHelpers(tc)
            G = 'nuga.validations.GrassmannChecks';
            p = tc.R.plain;
            rnd = V1ScriptedRandom(tc.R.seq, 3000);
            tc.near(feval([G '.randomSkew'], rnd, 4, 2.0), p.skew, 1e-14, 'randomSkew');
            tc.near(feval([G '.randomDense'], rnd, 3, 4), p.dense, 0, 'randomDense');
            tc.near(feval([G '.randomVector'], rnd, 5), p.vector, 0, 'randomVector');
            tc.near(feval([G '.randomOrthonormalColumns'], rnd, 5, 3), p.orthonormalColumns, 1e-13, 'randomOrthonormalColumns');
            wide = feval([G '.randomWideRangeArray'], rnd, 6);
            tc.verifyEqual(size(wide), size(p.wideRange), 'randomWideRangeArray (size)');
            tc.verifyEqual(wide, p.wideRange, 'RelTol', 1e-14, 'randomWideRangeArray');
            tc.near(feval([G '.defectiveMap'], rnd, 4), p.defectiveMap, 1e-14, 'defectiveMap');
            tc.near(rnd.orthogonalMatrix(4, 3), p.orthogonalMatrix, 1e-13, 'orthogonalMatrix');
            tc.verifyEqual(rnd.Position, double(p.Position), 'draws');
            % lane-order dot product: bit for bit
            tc.verifyEqual(feval([G '.laneDot'], p.laneA, p.laneB), p.laneDot, 'laneDot');
            tc.verifyEqual(feval([G '.laneDot'], p.laneA(1:3), p.laneB(1:3)), p.laneDot3, 'laneDot (3)');
            % reference exponential
            tc.near(feval([G '.referenceExp'], p.expIn), p.expOut, 1e-13, 'referenceExp');
            tc.verifyEqual(feval([G '.referenceExp'], p.expInLarge), p.expOutLarge, 'RelTol', 1e-12, 'referenceExp (large)');
            tc.verifyError(@() feval([G '.referenceExp'], [Inf 0; 0 0]), 'nuga:OverflowError');
            % eigenspace checks (invariants of non-unique bases)
            space = nuga.GrassmannSpace.grassmann(4);
            a = p.eigA;
            tc.verifyEqual(feval([G '.standardEigenspaceError'], a, space.getStandardEigenspaces(a)), p.stdErrA, ...
                'AbsTol', 1e-10, 'standard eigenspace error');
            tc.verifyEqual(feval([G '.generalizedEigenspaceError'], a, space.getGeneralizedEigenspaces(a)), p.genErrA, ...
                'AbsTol', 1e-10, 'generalized eigenspace error');
            dm = feval([G '.defectiveMap'], V1ScriptedRandom(tc.R.seq, 3500), 4);
            tc.near(dm, p.eigDefective, 1e-14, 'defective map');
            stdSpaces = space.getStandardEigenspaces(dm);
            genSpaces = space.getGeneralizedEigenspaces(dm);
            tc.verifyEqual(feval([G '.standardEigenspaceError'], dm, stdSpaces), p.stdErrDefective, 'AbsTol', 1e-8, ...
                'standard eigenspace error (defective)');
            tc.verifyEqual(feval([G '.generalizedEigenspaceError'], dm, genSpaces), p.genErrDefective, 'AbsTol', 1e-8, ...
                'generalized eigenspace error (defective)');
            tc.verifyEqual(feval([G '.eigenspaceDimensionAt'], stdSpaces, 0.5), double(p.stdDimAt05), 'standard dimension at 0.5');
            tc.verifyEqual(feval([G '.eigenspaceDimensionAt'], genSpaces, 0.5), double(p.genDimAt05), 'generalized dimension at 0.5');
            % MATLAB-only: exception matching by identifier
            A = nuga.validations.GrassmannChecks.ARGUMENT_EXCEPTION;
            I = nuga.validations.GrassmannChecks.INVALID_OPERATION_EXCEPTION;
            % Python except ValueError / RuntimeError also catch their subclasses (conventions §5)
            tc.verifyEqual(A, {'nuga:ValueError', 'nuga:LinAlgError', 'nuga:StatisticsError'});
            tc.verifyEqual(I, {'nuga:RuntimeError', 'nuga:NotImplementedError'});
            tc.verifyEqual(feval([G '.expectThrows'], A, @() error('nuga:LinAlgError', 'x')), 0);
            tc.verifyEqual(feval([G '.expectThrows'], A, @() error('nuga:ValueError', 'x')), 0);
            tc.verifyEqual(feval([G '.expectThrows'], A, @() error('nuga:RuntimeError', 'x')), 1);
            tc.verifyEqual(feval([G '.expectThrows'], I, @() error('nuga:RuntimeError', 'x')), 0);
            tc.verifyEqual(feval([G '.expectThrows'], A, @() disp('')), 1);
        end

        function sylvesterHelpers(tc)
            SB = 'nuga.validations.SylvesterEvaluatorBase';
            s = tc.R.sylv;
            m = feval([SB '.symmetricCongruence'], s.Q, s.ev);
            tc.near(m, s.congruence, 1e-14, 'symmetricCongruence');
            ts = nuga.validations.SylvesterTestSpace('custom', nuga.SylvesterQuadraticSpace.sylvester(m), s.Q, s.ev, true, m);
            tc.near(ts.ReferenceMetricInverse, s.ReferenceMetricInverse, 1e-13, 'ReferenceMetricInverse');
            tc.sameRow(ts.PositiveIndices, s.PositiveIndices, 'PositiveIndices');
            tc.sameRow(ts.NegativeIndices, s.NegativeIndices, 'NegativeIndices');
            tc.sameRow(ts.NullIndices, s.NullIndices, 'NullIndices');
            tc.near(ts.MetricNorm, s.MetricNorm, 1e-15, 'MetricNorm');
            tc.near(ts.MinNonZeroEigenvalueMagnitude, s.MinNonZero, 1e-15, 'MinNonZero');
            tc.near(ts.BaseMapConditionSquared, s.BaseMapConditionSquared, 1e-14, 'BaseMapConditionSquared');
            tc.near(ts.MetricConditionNumber, s.MetricConditionNumber, 1e-14, 'MetricConditionNumber');
            tc.near(ts.pseudoOrthonormalFrame(), s.PseudoOrthonormalFrame, 1e-14, 'pseudoOrthonormalFrame');
            tc.near(ts.metricSquareRootFactor(), s.MetricSquareRootFactor, 1e-14, 'metricSquareRootFactor');
            tc.near(ts.lightLikeVector(2.0), s.LightLike, 1e-14, 'lightLikeVector');
            tc.verifyEqual(ts.toString(), char(s.Text), 'toString');
            ev = nuga.validations.SylvesterEvaluatorBase(ts, 5, 42, false);
            tc.near(ev.Reference.Frame, s.RefFrame, 1e-12, 'reference frame');
            tc.near(ev.ReferenceMetric, m, 0, 'ReferenceMetric');
            tc.verifyEqual(ev.MetricNorm, max(ts.MetricNorm, 5e-324), 'evaluator MetricNorm');
            % private helpers with the scripted random source
            rnd = V1ScriptedRandom(tc.R.seq, 4000);
            tc.near(feval([SB '.randomSigns'], rnd, 5), s.randomSigns, 0, 'randomSigns');
            tc.near(feval([SB '.randomScaling'], rnd, 4, 0.25, 4.0), s.randomScaling, 1e-15, 'randomScaling');
            tc.near(feval([SB '.logSpacedScaling'], rnd, 5, 1e3), s.logSpaced, 1e-13, 'logSpacedScaling');
            tc.verifyEqual(rnd.Position, double(s.helperPosition), 'helper draws');
            tc.near(feval([SB '.cyclicPermutationFrame'], 4), s.cyclic, 0, 'cyclicPermutationFrame');
            for n = 4:5
                for kind = {'wittNull', 'conformal'}
                    e = s.(sprintf('%s%d', kind{1}, n));
                    if strcmp(kind{1}, 'wittNull')
                        t = feval([SB '.wittNullPairs'], n);
                    else
                        t = feval([SB '.conformalNullBasis'], n);
                    end
                    label = sprintf('%s%d', kind{1}, n);
                    tc.verifyEqual(t.Name, char(e.Name), [label ' name']);
                    tc.near(t.ReferenceMetric, e.Metric, 1e-14, [label ' metric']);
                    tc.near(t.Frame, e.Frame, 1e-14, [label ' frame']);
                    tc.near(t.Eigenvalues, e.Ev, 1e-14, [label ' eigenvalues']);
                end
            end
            base = nuga.CanonicalQuadraticSpace.fromSignature(2, 1, 1);
            fb = feval([SB '.fromBase'], 'fb', base, [0.5, 2.0, 3.0, 7.0], s.Q);
            tc.near(fb.Eigenvalues, s.fromBaseEv, 1e-14, 'fromBase eigenvalues');
            tc.near(fb.Space.MetricMatrix, s.fromBaseMetric, 1e-13, 'fromBase metric');
            tc.near(fb.ReferenceMetric, s.fromBaseRefMetric, 1e-13, 'fromBase reference metric');
        end
    end
end
