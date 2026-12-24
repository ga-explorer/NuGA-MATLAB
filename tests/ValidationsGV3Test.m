classdef ValidationsGV3Test < matlab.unittest.TestCase
    %VALIDATIONSGV3TEST The GV3 geometry validations against NuGApy (data_validations_gv3.json).
    %   Reference data: tools/reference/gen_validations_gv3.py. Covers
    %   nuga.validations.CGaGeometricSpaceValidations, CanonicalCGaValidations and
    %   CGaImplementationComparisonEvaluator (with BackendSummary, ComparisonResult and the Hidden
    %   CGaComparison* helpers).
    %
    %   The random streams differ from NumPy's, so the random runs are compared by structure (the
    %   same rows in the same order), pass flags (every row that passes in Python passes here) and
    %   error orders (the MATLAB / Python ratios of the worst errors are printed). Deterministic
    %   helpers and every comparison trial on explicit inputs are compared numerically.

    properties
        Data
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            fid = fopen(fullfile(here, 'data_validations_gv3.json'), 'r', 'n', 'UTF-8');
            text = fread(fid, '*char')';
            fclose(fid);
            tc.Data = jsondecode(text);
        end
    end

    % =============================================================================== helpers
    methods (Static)
        function x = num(v)
            %NUM JSON number (or 'NaN' / 'Inf' / '-Inf' text, or a cell of them) to double; [] (null) stays [].
            if iscell(v)
                x = cellfun(@ValidationsGV3Test.num, v);
            elseif ischar(v) || isstring(v)
                x = str2double(v);
            else
                x = double(v);
            end
        end

        function m = asMatrix(v)
            %ASMATRIX JSON matrix (list of rows) to a double matrix.
            if iscell(v)
                m = cell2mat(cellfun(@(r) ValidationsGV3Test.num(r(:)'), v(:), 'UniformOutput', false));
            else
                m = ValidationsGV3Test.num(v);
            end
        end

        function x = decodeValue(v, E)
            %DECODEVALUE A tagged comparison-trial input value (see to_json in the generator).
            switch v.t
                case 'sub'
                    x = E.subspace(ValidationsGV3Test.asMatrix(v.basis), ValidationsGV3Test.num(v.weight), true);
                case 'tuple'
                    items = v.v;
                    if ~iscell(items)
                        items = num2cell(items);
                    end
                    x = cellfun(@(y) ValidationsGV3Test.decodeValue(y, E), items(:)', 'UniformOutput', false);
                case {'cols', 'mat'}
                    x = ValidationsGV3Test.asMatrix(v.v);
                case 'vec'
                    x = ValidationsGV3Test.num(v.v);
                    x = x(:);
                otherwise
                    x = ValidationsGV3Test.num(v.v);
            end
        end

        function r = logRatio(m, p, floor)
            %LOGRATIO log10 of the MATLAB / Python error ratio, both floored at floor (default 1e-15).
            %   Normalised checkApprox errors |a - e| / tol use floor 1e-6 (rounding level for tol ~ 1e-10).
            if nargin < 3, floor = 1e-15; end
            r = log10(max(m, floor) / max(p, floor));
        end

        function reportRatios(label, ratios)
            %REPORTRATIOS Print the distribution of log10 error ratios.
            ratios = ratios(isfinite(ratios));
            if isempty(ratios)
                fprintf('[GV3] %s: no numeric errors\n', label);
                return;
            end
            fprintf('[GV3] %s: %d ratios MATLAB/Python, log10 median %.2f, min %.2f, max %.2f (max ratio %.3g)\n', ...
                label, numel(ratios), median(ratios), min(ratios), max(ratios), 10 ^ max(abs(ratios)));
        end
    end

    methods
        function [errs, tols] = attachProbe(~, v)
            %ATTACHPROBE Record |actual - expected| and the tolerance of every checkApprox of v.
            errs = nuga.validations.DataStatistics();
            tols = nuga.validations.DataStatistics();
            v.ApproxObserver = @(a, e, t) ValidationsGV3Test.probe(errs, tols, a, e, t);
        end
    end

    methods (Static)
        function probe(errs, tols, a, e, t)
            errs.add(abs(double(a) - double(e)));
            tols.add(double(t));
        end

        function [err, tol] = worst(errs, tols)
            %WORST |actual - expected| and tolerance of the call with the largest ratio ([] without calls).
            err = [];
            tol = [];
            if errs.count() == 0
                return;
            end
            ratio = errs.Values ./ tols.Values;
            [~, k] = max(ratio);
            err = errs.Values(k);
            tol = tols.Values(k);
        end
    end

    % =============================================================================== CGaGeometricSpaceValidations
    methods (Test)
        function geometricSpaceValidations(tc)
            g = tc.Data.geometric;
            tc.verifyEqual(nuga.validations.CGaGeometricSpaceValidations.CHECKS, g.checks', 'CHECKS (names and order)');
            ratios = [];
            for s = 1:numel(g.spaces)
                sp = g.spaces(s);
                v = nuga.validations.CGaGeometricSpaceValidations(sp.space);
                v.Iterations = g.iterations;
                isWitt = contains(sp.space, 'Witt');
                rows = struct('n', {}, 'check', {}, 'passed', {}, 'error', {}, 'err', {}, 'tol', {});
                for n = g.min:g.max
                    v.initSpaces(n);
                    for c = 1:numel(v.CHECKS)
                        name = v.CHECKS{c};
                        if strcmp(name, 'validateEmbedEuclideanSubspace') && isWitt
                            continue;
                        end
                        [errs, tols] = tc.attachProbe(v);
                        passed = true;
                        message = '';
                        try
                            v.(name)();
                        catch ME
                            passed = false;
                            message = ME.message;
                        end
                        [err, tol] = ValidationsGV3Test.worst(errs, tols);
                        rows(end + 1) = struct('n', n, 'check', name, 'passed', passed, 'error', message, ...
                            'err', err, 'tol', tol); %#ok<AGROW>
                    end
                end
                pyRows = sp.rows;
                tc.verifyEqual(numel(rows), numel(pyRows), [sp.space ': row count']);
                for k = 1:min(numel(rows), numel(pyRows))
                    p = pyRows(k);
                    m = rows(k);
                    label = sprintf('%s n=%d %s', sp.space, p.n, p.check);
                    tc.verifyEqual([m.n, string(m.check)], [p.n, string(p.check)], [label ': row identity']);
                    if p.passed
                        tc.verifyTrue(m.passed, [label ' fails in MATLAB but passes in Python: ' m.error]);
                    end
                    tc.verifyEqual(isempty(m.err), isempty(p.max_err), [label ': checkApprox calls']);
                    if ~isempty(m.err) && ~isempty(p.max_err)
                        % worst call by |a - e| / tolerance (it may be another assertion than Python's)
                        ratios(end + 1) = ValidationsGV3Test.logRatio(m.err / m.tol, ...
                            ValidationsGV3Test.num(p.max_err) / ValidationsGV3Test.num(p.tol), 1e-6); %#ok<AGROW>
                    end
                end
                % run(): every Python-passing (n, check) passes
                r = nuga.validations.CGaGeometricSpaceValidations(sp.space);
                r.Iterations = g.iterations;
                f = r.run(g.min, g.max);
                tc.verifyEqual(fieldnames(f)', {'N', 'Check', 'Error'});
                pyRun = sp.run;
                for j = 1:numel(f)
                    inPython = any(arrayfun(@(q) q.n == f(j).N && strcmp(q.check, f(j).Check), pyRun));
                    tc.verifyTrue(inPython, sprintf('%s run(): n=%d %s fails only in MATLAB: %s', sp.space, ...
                        f(j).N, f(j).Check, f(j).Error));
                end
                fprintf('[GV3] %s: %d rows, %d failing in MATLAB, %d in Python; run() %d failures\n', sp.space, ...
                    numel(rows), sum(~[rows.passed]), sum(~[pyRows.passed]), numel(f));
            end
            ValidationsGV3Test.reportRatios('CGaGeometricSpaceValidations checkApprox worst |a-e|/tol', ratios);
        end
    end

    % =============================================================================== CanonicalCGaValidations
    methods (Test)
        function canonicalCgaValidations(tc)
            c = tc.Data.canonical;
            checks = nuga.validations.CanonicalCGaValidations.CHECKS;
            tc.verifyEqual({checks.Name}, c.checks', 'CHECKS names and order');
            tc.verifyEqual([checks.Arity], c.arity', 'CHECKS arity');
            v = nuga.validations.CanonicalCGaValidations();
            rows = struct('n', {}, 'check', {}, 'passed', {}, 'error', {}, 'err', {}, 'tol', {}, 'ratio', {});
            for n = c.min:c.max
                space = v.getGeometricSpace(n);
                for rep = 1:c.repeats %#ok<FXUP>
                    for k = 1:numel(checks)
                        name = checks(k).Name;
                        idx = find([rows.n] == n & strcmp({rows.check}, name), 1);
                        if isempty(idx)
                            rows(end + 1) = struct('n', n, 'check', name, 'passed', true, 'error', '', ...
                                'err', [], 'tol', [], 'ratio', []); %#ok<AGROW>
                            idx = numel(rows);
                        end
                        if ~rows(idx).passed
                            continue;
                        end
                        [errs, tols] = tc.attachProbe(v);
                        try
                            v.runCheck(checks(k), space, n);
                        catch ME
                            rows(idx).passed = false;
                            rows(idx).error = ME.message;
                        end
                        [err, tol] = ValidationsGV3Test.worst(errs, tols);
                        if ~isempty(err) && (isempty(rows(idx).ratio) || err / tol > rows(idx).ratio)
                            rows(idx).err = err;
                            rows(idx).tol = tol;
                            rows(idx).ratio = err / tol;
                        end
                    end
                end
            end
            v.ApproxObserver = [];
            pyRows = c.rows;
            tc.verifyEqual(numel(rows), numel(pyRows), 'row count');
            ratios = [];
            for k = 1:min(numel(rows), numel(pyRows))
                p = pyRows(k);
                m = rows(k);
                label = sprintf('n=%d %s', p.n, p.check);
                tc.verifyEqual([m.n, string(m.check)], [p.n, string(p.check)], [label ': row identity']);
                if p.passed
                    tc.verifyTrue(m.passed, [label ' fails in MATLAB but passes in Python: ' m.error]);
                end
                tc.verifyEqual(isempty(m.err), isempty(p.max_err), [label ': checkApprox calls']);
                if ~isempty(m.err) && ~isempty(p.max_err)
                    % worst call by |a - e| / tolerance (it may be another assertion than Python's)
                    ratios(end + 1) = ValidationsGV3Test.logRatio(m.err / m.tol, ...
                        ValidationsGV3Test.num(p.max_err) / ValidationsGV3Test.num(p.tol), 1e-6); %#ok<AGROW>
                end
            end
            ValidationsGV3Test.reportRatios('CanonicalCGaValidations checkApprox worst |a-e|/tol', ratios);
            % run()
            f = nuga.validations.CanonicalCGaValidations().run(c.min, c.max, c.repeats);
            tc.verifyEqual(numel(f), numel(c.run), 'run() failures (Python has none)');
            % run() on the Witt space: the layout-dependent checks fail in both languages
            fw = nuga.validations.CanonicalCGaValidations('nuga.geometry.WittCGaGeometricSpace').run(4, 5, 1);
            mKeys = sort(arrayfun(@(q) sprintf('%d %s', q.N, q.Check), fw, 'UniformOutput', false));
            pKeys = sort(arrayfun(@(q) sprintf('%d %s', q.n, q.check), c.witt_run, 'UniformOutput', false));
            tc.verifyEqual(mKeys(:), pKeys(:), 'run() on the Witt space: failing (n, check)');
            for j = 1:numel(fw)
                tc.verifyMatches(fw(j).Error, '^\S+ at line -?\d+: ', 'run() error format');
            end
            fprintf('[GV3] CanonicalCGaValidations: %d rows, %d failing in MATLAB; Witt run(): %d failures (Python %d)\n', ...
                numel(rows), sum(~[rows.passed]), numel(fw), numel(c.witt_run));
        end
    end

    % =============================================================================== comparison evaluator
    methods (Test)
        function comparisonEvaluator(tc)
            c = tc.Data.comparison;
            tc.verifyEqual(nuga.validations.CGaImplementationComparisonEvaluator.FAILURE_SCORE, 10.0);
            tc.verifyEqual(nuga.validations.CGaImplementationComparisonEvaluator.SIGNIFICANT_RATIO, 2.0);
            tc.verifyEqual(nuga.validations.CGaImplementationComparisonEvaluator.EPSILON, realmin * eps);
            tc.verifyEqual(nuga.validations.CGaImplementationComparisonEvaluator.EPSILON, 4.9406564584124654e-324);
            evaluators = nuga.validations.CGaImplementationComparisonEvaluator.runFullComparisons( ...
                c.trials, c.seed, c.min, c.max, false);
            tc.verifyEqual(numel(evaluators), numel(c.evaluators));
            ratios = [];
            stressRatios = [];
            for k = 1:numel(evaluators)
                e = evaluators{k};
                p = c.evaluators(k);
                tc.verifyEqual(e.EuclideanDimensions, p.n);
                fields = cellfun(@(s) [upper(s(1)) regexprep(s(2:end), '_(\w)', '${upper($1)}')], p.summary_fields', ...
                    'UniformOutput', false);
                tc.verifyEqual(properties('nuga.validations.BackendSummary')', fields, 'BackendSummary fields');
                tc.verifyEqual(properties('nuga.validations.ComparisonResult')', {'TestName', 'Canonical', 'Witt'});
                tc.verifyEqual(numel(e.Results), numel(p.results), 'number of tests');
                for j = 1:min(numel(e.Results), numel(p.results))
                    r = e.Results{j};
                    q = p.results(j);
                    tc.verifyClass(r, 'nuga.validations.ComparisonResult');
                    tc.verifyEqual(r.TestName, q.name, sprintf('n=%d test %d name', p.n, j));
                    stress = startsWith(q.name, 'Stress:');
                    sides = {'Canonical', 'canonical'; 'Witt', 'witt'};
                    for s = 1:2
                        ms = r.(sides{s, 1});
                        ps = q.(sides{s, 2});
                        tc.verifyClass(ms, 'nuga.validations.BackendSummary');
                        tc.verifyEqual(ms.Failures, round(ms.Failures));
                        tc.verifyGreaterThanOrEqual(ms.ElapsedMilliseconds, 0);
                        ratio = ValidationsGV3Test.logRatio(ms.Max, ValidationsGV3Test.num(ps.max));
                        if stress
                            stressRatios(end + 1) = ratio; %#ok<AGROW>
                        else
                            ratios(end + 1) = ratio; %#ok<AGROW>
                            if ps.failures == 0
                                tc.verifyEqual(ms.Failures, 0, sprintf('n=%d %s (%s) fails in MATLAB but not in Python', ...
                                    p.n, q.name, sides{s, 1}));
                            end
                        end
                    end
                end
                tc.verifyEqual({e.Agreement.Name}, {p.agreement.name}, 'agreement names (insertion order)');
                for j = 1:min(numel(e.Agreement), numel(p.agreement))
                    tc.verifyEqual(e.Agreement(j).Statistics.count(), p.agreement(j).count);
                    ratios(end + 1) = ValidationsGV3Test.logRatio(e.Agreement(j).Statistics.getMax(), ...
                        ValidationsGV3Test.num(p.agreement(j).max)); %#ok<AGROW>
                end
                if isempty(p.failures)
                    tc.verifyEmpty(e.failures(), sprintf('n=%d failures() (Python has none)', p.n));
                end
                tc.verifyClass(e.failures(), 'cell');
            end
            ValidationsGV3Test.reportRatios('comparison max errors (non-stress rows and agreement)', ratios);
            ValidationsGV3Test.reportRatios('comparison max errors (stress rows)', stressRatios);
        end

        function comparisonErrors(tc)
            tc.verifyError(@() nuga.validations.CGaImplementationComparisonEvaluator(1), 'nuga:ValueError');
            tc.verifyError(@() nuga.validations.CGaImplementationComparisonEvaluator(2, 0), 'nuga:ValueError');
            b = nuga.validations.CGaComparisonBackend(nuga.geometry.CanonicalCGaGeometricSpace.create(2));
            tc.verifyError(@() b.toEuclidean([1; 2; 3; 4]), 'nuga:NotImplementedError');
        end
    end

    % =============================================================================== deterministic helpers
    methods (Test)
        function comparisonHelpers(tc)
            h = tc.Data.helpers;
            N = @ValidationsGV3Test.num;
            M = @ValidationsGV3Test.asMatrix;
            for k = 1:numel(h.dims)
                d = h.dims(k);
                n = d.n;
                e = nuga.validations.CGaImplementationComparisonEvaluator(n, 1, 7);
                E = e.Euclidean;
                a = N(d.a);
                b = N(d.b);
                tol = {'AbsTol', 1e-12, 'RelTol', 1e-12};
                tc.verifyEqual(e.relativeError(a, b), N(d.relative_error), tol{:});
                tc.verifyEqual([e.scalarError(0.3, -2.5), e.scalarError(1.25, 0.5)], N(d.scalar_error)', tol{:});
                tc.verifyEqual(e.strictRelativeError(1.0 + 1e-9, 1.0), N(d.strict_relative_error), 'RelTol', 1e-6);
                s1 = E.subspace(M(d.m1));
                s2 = E.subspace(M(d.m2));
                pyAtt = N(d.attitude_error);
                tc.verifyEqual(e.attitudeError(s1, s2), pyAtt(1), tol{:});
                tc.verifyEqual(e.attitudeError(s2, s1), pyAtt(2), tol{:});
                tc.verifyEqual(e.attitudeError(s1, E.subspace(eye(n))), 1.0);   % different grades
                pyBlade = N(d.blade_error);
                tc.verifyEqual(e.bladeError(s1, s2), pyBlade(1), tol{:});
                tc.verifyEqual(e.bladeError(s1, s1.times(-2.0)), pyBlade(2), tol{:});
                q = M(d.q);
                pySub = N(d.subspace_error);
                tc.verifyEqual(e.subspaceError(s2, q), pySub(1), tol{:});
                tc.verifyEqual(e.subspaceError(s1, q(:, 1)), pySub(2), tol{:});
                tc.verifyEqual(e.projectOnto(q, a), N(d.project_onto), tol{:});
                tc.verifyEqual(e.footPoint(q, a), N(d.foot_point), tol{:});
                tc.verifyEqual(e.distanceToRound(q, a, 1.7, b), N(d.distance_to_round), tol{:});
                u = N(d.u);
                v = N(d.v);
                tc.verifyEqual(e.rotateInPlane(a, u, v, 0.7), N(d.rotate_in_plane), tol{:});
                rot = e.rotateAttitude(s1, u, v, 0.7);
                % same oriented blade (the basis of s1 is not unique): compare via bladeError
                ref = E.subspace(M(d.rotate_attitude.basis), N(d.rotate_attitude.weight), true);
                tc.verifyLessThan(e.bladeError(rot, ref), 1e-12, 'rotateAttitude');
                tc.verifyEqual(e.unitBasisVector(2), N(d.unit_basis_vector_2));
                tc.verifyEqual([e.flag(true), e.flag(false)], N(d.flag)');
                % Witt <-> canonical coordinates
                w = e.Witt;
                vc = N(d.vc);
                tc.verifyEqual(w.toCanonicalVector(vc), N(d.to_canonical_vector), tol{:});
                tc.verifyEqual(w.fromCanonicalVector(vc), N(d.from_canonical_vector), tol{:});
                tc.verifyEqual(w.ToCanonical, M(d.to_canonical_matrix), tol{:});
                tc.verifyEqual(w.FromCanonical, M(d.from_canonical_matrix), tol{:});
                x = N(d.x);
                tc.verifyEqual(w.Space.point(x).toVector(), N(d.witt_point), tol{:});
                tc.verifyEqual(w.toEuclidean(w.Space.point(x).toVector() * 2.5), N(d.witt_to_euclidean), tol{:});
                tc.verifyEqual(e.Canonical.toEuclidean(e.Canonical.Space.point(x).toVector() * 2.5), ...
                    N(d.canonical_to_euclidean), tol{:});
                cb = w.toCanonicalBlade(w.Space.opnsRound(x, s1, 2.0));
                refBlade = e.CanonicalSpace.MinkowskiSpaceBase.subspace(M(d.to_canonical_blade.basis), ...
                    N(d.to_canonical_blade.weight), true);
                tc.verifyLessThan(e.bladeError(cb, refBlade), 1e-11, 'toCanonicalBlade');
                t = N(d.t);
                tc.verifyEqual(e.Canonical.canonicalSimilarityMatrix(e.Canonical.translation(t)), ...
                    M(d.canonical_similarity_canonical), tol{:});
                tc.verifyEqual(w.canonicalSimilarityMatrix(w.translation(t)), M(d.canonical_similarity_witt), tol{:});
                tc.verifyEqual(e.mapPoint(e.Canonical, e.Canonical.translation(t), x), N(d.map_point(1).v), tol{:});
                tc.verifyEqual(e.mapPoint(w, w.translation(t), x), N(d.map_point(2).v), tol{:});
                for j = 1:numel(d.plane_orthogonal_to_3d)
                    pa = d.plane_orthogonal_to_3d(j);
                    [e1, e2] = e.planeOrthogonalTo3d(N(pa.axis));
                    tc.verifyEqual(e1, N(pa.e1), tol{:});
                    tc.verifyEqual(e2, N(pa.e2), tol{:});
                end
                tc.checkZoo(e, d.zoo);
                tc.checkTrials(n, d.trials);
            end
        end

        function formatting(tc)
            f = tc.Data.helpers.format;
            e = nuga.validations.CGaImplementationComparisonEvaluator(2, 1, 1);
            values = ValidationsGV3Test.num(f.values);
            for j = 1:numel(values)
                tc.verifyEqual(e.formatError(values(j)), f.format_error{j});
            end
            for j = 1:numel(f.g2)
                tc.verifyEqual(nuga.validations.CGaImplementationComparisonEvaluator.pyFormat(f.g2(j).x, '.2G'), f.g2(j).s);
            end
            e3 = f.e3;
            if ~iscell(e3), e3 = num2cell(e3); end
            for j = 1:numel(e3)
                tc.verifyEqual(nuga.validations.CGaImplementationComparisonEvaluator.pyFormat( ...
                    ValidationsGV3Test.num(e3{j}.x), '.3E'), e3{j}.s);
            end
        end

        function originReflectionSum(tc)
            % A column plus a vector subspace is the subspace of their sum.
            space = nuga.geometry.CanonicalCGaGeometricSpace.create(3);
            rows = tc.Data.helpers.origin_reflection;
            for j = 1:numel(rows)
                r = rows(j);
                point1 = ValidationsGV3Test.num(r.point);
                q = space.originReflection().mapSubspace(space.point(point1));
                q = q / q.getCgaVectorEoScalar();
                point2 = space.getCgaEuclideanPart(q);
                s = point1 * r.scale + point2;
                tc.verifyEqual(s.SubspaceDimensions, r.dims);
            end
        end

        function suites(tc)
            s = tc.Data.suites;
            [out, bad] = evalc('nuga.validations.CanonicalCGaValidations.runCanonicalCgaValidations(2, 2)');
            lines = strsplit(strtrim(out), newline);
            tc.verifyEqual(bad, s.canonical.bad);
            tc.verifyEqual(lines{end}, s.canonical.summary);
            [out, bad] = evalc('nuga.validations.CGaImplementationComparisonEvaluator.runCgaComparison(2, 2, 2, 42)');
            lines = strsplit(strtrim(out), newline);
            tc.verifyEqual(bad, s.comparison.bad);
            tc.verifyEqual(lines{end}, s.comparison.summary);
            tc.verifyTrue(contains(out, '=== CGA implementation comparison: Canonical vs Witt (Euclidean dim = 2, 2 trials) ==='));
            tc.verifyTrue(contains(out, 'Summary (dim 2): Canonical more accurate in '));
            tc.verifyTrue(contains(out, 'Cross-implementation agreement (Witt → canonical coordinates, dim 2, 2 trials):'));
        end
    end

    methods
        function checkZoo(tc, e, z)
            %CHECKZOO Similarity matrices (canonical coordinates) of the whole versor zoo on explicit parameters.
            N = @ValidationsGV3Test.num;
            M = @ValidationsGV3Test.asMatrix;
            u = N(z.u);
            v = N(z.v);
            args = {u, v, nuga.geometry.PolarAngle(z.radians), e.Euclidean.subspace([u, v]), N(z.normal), N(z.center), ...
                N(z.source), N(z.sink), N(z.t), N(z.w), z.scale, z.r_sq, z.factor, M(z.rotation), N(z.glide), N(z.normal_b)};
            backends = {e.Canonical, e.Witt};
            refs = {z.canonical, z.witt};
            for b = 1:2
                versors = e.versorZoo(backends{b}, args{:});
                ref = refs{b};
                tc.verifyEqual(numel(versors), numel(ref), 'versor zoo size');
                for j = 1:min(numel(versors), numel(ref))
                    m = backends{b}.canonicalSimilarityMatrix(versors{j});
                    p = M(ref(j).m);
                    tc.verifyLessThan(norm(m - p, 'fro'), 1e-11 * max(1, norm(p, 'fro')), ...
                        sprintf('n=%d %s versor %d', e.EuclideanDimensions, backends{b}.Name, j));
                    if b == 1
                        tc.verifyEqual(versors{j}.ScalingFactor, N(z.scaling_factors(j)), 'RelTol', 1e-12);
                    end
                end
            end
        end

        function checkTrials(tc, n, trials)
            %CHECKTRIALS Every comparison trial on the Python inputs, both backends.
            e = nuga.validations.CGaImplementationComparisonEvaluator(n, 1, 99);
            ratios = [];
            for j = 1:numel(trials)
                t = trials(j);
                method = regexprep(t.method(9:end), '_(\w)', '${upper($1)}');
                inp = struct();
                names = fieldnames(t.input);
                for f = 1:numel(names)
                    inp.(names{f}) = ValidationsGV3Test.decodeValue(t.input.(names{f}), e.Euclidean);
                end
                sides = {e.Canonical, t.canonical; e.Witt, t.witt};
                for s = 1:2
                    label = sprintf('n=%d %s #%d (%s)', n, method, t.rep, sides{s, 1}.Name);
                    py = sides{s, 2};
                    if ischar(py) && startsWith(py, 'error')
                        tc.verifyError(@() e.([method 'Trial'])(sides{s, 1}, inp), ?MException, label);
                        continue;
                    end
                    py = ValidationsGV3Test.num(py);
                    m = e.([method 'Trial'])(sides{s, 1}, inp);
                    if py >= 0.5
                        % gross errors (kind mismatches, failed checks) must match
                        tc.verifyEqual(m, py, 'RelTol', 0.1, label);
                    else
                        % rounding-level errors: the same order
                        tc.verifyLessThan(m, max(1e-12, 100 * py), label);
                        ratios(end + 1) = ValidationsGV3Test.logRatio(m, py); %#ok<AGROW>
                    end
                end
            end
            ValidationsGV3Test.reportRatios(sprintf('comparison trials on Python inputs, n=%d', n), ratios);
        end
    end
end
