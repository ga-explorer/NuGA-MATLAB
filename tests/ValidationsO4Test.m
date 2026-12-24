classdef ValidationsO4Test < matlab.unittest.TestCase
    %VALIDATIONSO4TEST The similitude oracle against NuGApy (tools/reference/gen_validations_o4.py).
    %   Covers nuga.validations.SimilitudesAccuracyEvaluator and SimilitudeTolerances
    %   (validations/similitudes_oracle.py). Needs the Symbolic Math Toolbox.
    %
    %   Deterministic parts (explicit inputs): the module functions on a problem record in the
    %   canonical frame of Lorentzian Witt(1,2) (DD values to 1e-28 relative, eigenvalues to
    %   1e-25, eigenspaces by span distance) and the catalog on trial inputs drawn by Python
    %   (every stratum, both home frames, no perturbations): every truth in both frames, every
    %   contestant's outcome (identical), and the algorithmic errors of accurate results within
    %   DECADES decades (errors below ERROR_FLOOR are rounding noise of two different libraries).
    %   Truths are compared to max(TRUTH_TOL, KAPPA_TOL * |isometry|_F^2) relative: the DD
    %   rounding (1e-32 in Python, 1e-34 in vpa) times the conditioning of the trial's isometries,
    %   which reaches 1e14 in the near-null stratum. There, eigen entries that Python's own oracle
    %   flags ambiguous (the seeds of an isometry of condition 1e13 come from LAPACK, and the two
    %   sides refine different seeds) are compared by count and flags only.
    %   Random runs: MATLAB's random streams differ from NumPy's. The row names and order are
    %   compared for every configuration of getWittConfigurations(2, 4); the n = 2 configurations
    %   are run through runFullBenchmarks (the CLI path, with a CSV file) with RUN_TRIALS trials,
    %   and every row of an operation that passes for every contestant in Python's 60-trial run
    %   must pass in MATLAB. (The library fails intermittently on near-null inputs of indefinite
    %   metrics in both languages, and which representation trips on a given input is decided by
    %   BLAS / logm rounding.)
    %
    %   Known difference (reported, not compared): mpmath's logm does not converge on the rotor of
    %   Lorentzian Witt(1,2) trial 1 (an oracle limitation in Python), where vpa's logm converges. The
    %   rotor has a norm of 1e14, so its logarithm has no correct digits in double precision.

    properties
        J                   % decoded reference data
        OldDigits
        SkippedEntries = 0  % eigen entries flagged ambiguous by Python (compared by count and flags only)
    end

    properties (Constant)
        RUN_TRIALS = 3          % MATLAB trials per n = 2 configuration (Python: 60)
        DD_TOL = 1e-28          % explicit DD inputs
        TRUTH_TOL = 1e-28       % catalog truths of well-conditioned problems
        KAPPA_TOL = 1e-31       % ... otherwise KAPPA_TOL * |isometry|_F^2 (the DD rounding times the conditioning)
        DECADES = 1.5           % allowed |log10(MATLAB / Python)| of the algorithmic errors (fixed problems)
        ERROR_FLOOR = 1e-17     % algorithmic errors are floored at this value before the ratio
        RUN_DECADES = 2         % allowed log10(MATLAB / Python) of the maximum normalised errors (random runs)
        NOISE = 1.0             % normalised maxima below this are rounding level
    end

    methods (TestClassSetup)
        function setup(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.J = jsondecode(fileread(fullfile(here, 'data_validations_o4.json')));
            tc.OldDigits = digits;
            digits(nuga.validations.DD.DIGITS);
            tc.addTeardown(@() digits(tc.OldDigits));
        end
    end

    % =============================================================================================
    %  Module constants and functions
    % =============================================================================================
    methods (Test)
        function constantsAndHelpers(tc)
            fn = tc.J.functions;
            tc.verifyEqual(nuga.validations.SimilitudesAccuracyEvaluator.GENERIC_NORM_RATIO, ...
                fn.constants.generic_norm_ratio, 'GENERIC_NORM_RATIO');
            tc.verifyEqual(nuga.validations.SimilitudesAccuracyEvaluator.GENERIC_GRAM_RATIO, ...
                fn.constants.generic_gram_ratio, 'GENERIC_GRAM_RATIO');
            tc.verifyEqual(nuga.validations.SimilitudesAccuracyEvaluator.STRATA, reshape(fn.constants.strata, 1, []), 'STRATA');
            % KINDS: Python's _KINDS order (perturbation draws) with MATLAB field names
            kinds = nuga.validations.SimilitudesAccuracyEvaluator.KINDS;
            names = fieldnames(fn.input);
            tc.verifyEqual(fieldnames(kinds), names(~strcmp(names, 'NullNormal')), 'KINDS order');
            tc.verifyEqual(nuga.validations.SimilitudesAccuracyEvaluator.VECTORS, {'Vector', 'HyperplaneNormal'}, 'VECTORS');
            for k = 1:numel(fn.bit_mismatches)
                b = fn.bit_mismatches(k);
                tc.verifyEqual(nuga.validations.SimilitudesAccuracyEvaluator.bitMismatches(mat(b.a), mat(b.b)), ...
                    double(b.count), sprintf('bitMismatches #%d', k));
            end
            q = nuga.validations.SimilitudesAccuracyEvaluator.orthonormal(mat(fn.orthonormal.in));
            tc.verifyEqual(q, mat(fn.orthonormal.out), 'AbsTol', 1e-15, 'orthonormal');
            t = nuga.validations.SimilitudeTolerances(1e-12, 1e-9, 1e-10, 1e-11);
            tc.verifyEqual([t.Zero, t.Geometric, t.Equivalence, t.Rank], [1e-12, 1e-9, 1e-10, 1e-11], 'SimilitudeTolerances');
        end

        function moduleFunctions(tc)
            fn = tc.J.functions;
            configs = nuga.validations.OracleCommon.getWittConfigurations(3, 3);
            k = find(arrayfun(@(c) strcmp(c.Name, 'Lorentzian Witt(1,2)'), configs), 1);
            e = nuga.validations.SimilitudesAccuracyEvaluator(configs(k).Space, configs(k).Name, 1, 42);
            tc.verifyEqual(e.ConfigurationName, fn.configuration, 'configuration');
            frame = e.CanonicalFrame;
            tc.verifyEqual(frame.Metric.toReal(), mat(fn.metric), 'canonical metric');
            p = e.toProblem(problemOf(fn.input), frame);
            tc.verifyEqual([p.Tol.Zero, p.Mu], [fn.zero, fn.mu], 'tolerance and metric scale');
            X = @nuga.validations.SimilitudesAccuracyEvaluator.normalsValid;

            for j = 1:numel(fn.normals_valid)
                x = fn.normals_valid(j);
                normals = nuga.validations.DDMatrix(ddmat(x.normals));
                tc.verifyEqual(X(p, normals), logical([x.valid, x.ambiguous]), ['normalsValid ' x.name]);
            end
            sets = struct('normals_a', p.NormalsA, 'normals_b', p.NormalsB, 'empty', nuga.validations.DDMatrix(3, 0), ...
                'near', nuga.validations.DDMatrix(ddmat(fn.normals_valid(strcmp({fn.normals_valid.name}, 'near')).normals)));
            for j = 1:numel(fn.identity_component)
                x = fn.identity_component(j);
                tc.verifyDecision(nuga.validations.SimilitudesAccuracyEvaluator.identityComponent(p, sets.(x.name)), ...
                    x.decision, ['identityComponent ' x.name]);
            end
            for j = 1:numel(fn.scaled_rotation)
                x = fn.scaled_rotation(j);
                tc.verifyDecision(nuga.validations.SimilitudesAccuracyEvaluator.scaledRotation(p, p.NormalsA, ...
                    nuga.validations.DD.dd(x.scale)), x.decision, sprintf('scaledRotation(%g)', x.scale));
            end

            tc.ddNear(nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p).A, fn.isometry_a, 'isometryA');
            tc.ddNear(nuga.validations.SimilitudesAccuracyEvaluator.isometryRotor(p).A, fn.isometry_rotor, 'isometryRotor');
            eigA = nuga.validations.SimilitudesAccuracyEvaluator.eigenA(p);
            eigR = nuga.validations.SimilitudesAccuracyEvaluator.eigenRotor(p);
            tc.compareEigenTruths(eigA, fn.eigen_a, 'eigenA');
            tc.compareEigenTruths(eigR, fn.eigen_rotor, 'eigenRotor');
            [ex, amb] = nuga.validations.SimilitudesAccuracyEvaluator.realLogarithmExists(eigA);
            tc.verifyEqual([ex, amb], logical(fn.real_log_a(:).'), 'realLogarithmExists(eigenA)');
            [ex, amb] = nuga.validations.SimilitudesAccuracyEvaluator.realLogarithmExists(eigR);
            tc.verifyEqual([ex, amb], logical(fn.real_log_rotor(:).'), 'realLogarithmExists(eigenRotor)');
            for j = 1:numel(fn.real_log_synthetic)
                x = fn.real_log_synthetic(j);
                items = asCell(x.items);
                eigen = cell(1, numel(items));
                for i = 1:numel(items)
                    it = items{i};
                    eigen{i} = nuga.validations.EigenTruth(nuga.validations.DD.mpc(it.re, it.im), it.is_real, ...
                        double(it.algebraic), double(it.geometric), nuga.validations.DDMatrix(3, 0), ...
                        nuga.validations.DDMatrix(3, 0), it.ambiguous);
                end
                [ex, amb] = nuga.validations.SimilitudesAccuracyEvaluator.realLogarithmExists(eigen);
                tc.verifyEqual([ex, amb], logical([x.exists, x.ambiguous]), ['realLogarithmExists ' x.name]);
            end

            validRotor = nuga.validations.SimilitudesAccuracyEvaluator.validRotor(p);
            flags = [false, true];
            for j = 1:2
                v = nuga.validations.SimilitudesAccuracyEvaluator.logarithmTruth(p, p.NormalsRotor, p.ScaleRotor, ...
                    nuga.validations.SimilitudesAccuracyEvaluator.isometryRotor(p), eigR, flags(j), validRotor);
                tc.compareTruth(v, fn.logarithm(j), sprintf('logarithmTruth(coefficients = %d)', flags(j)));
            end
            v = nuga.validations.SimilitudesAccuracyEvaluator.logarithmTruth(p, p.NormalsA, p.ScaleA, ...
                nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p), eigA, false, ...
                nuga.validations.SimilitudesAccuracyEvaluator.validA(p));
            tc.compareTruth(v, fn.logarithm_a, 'logarithmTruth(NormalsA)');
            nullNormal = nuga.validations.DDMatrix(ddmat(fn.normals_valid(strcmp({fn.normals_valid.name}, 'null')).normals));
            v = nuga.validations.SimilitudesAccuracyEvaluator.logarithmTruth(p, nullNormal, p.ScaleA, ...
                nuga.validations.SimilitudesAccuracyEvaluator.isometryA(p), eigA, false, X(p, nullNormal));
            tc.compareTruth(v, fn.logarithm_invalid, 'logarithmTruth(null normal)');

            bases = {p.SubspaceBasis, p.InvariantBasis, nuga.validations.DDMatrix(3, 0)};
            for j = 1:3
                tc.verifyDecision(nuga.validations.SimilitudesAccuracyEvaluator.invariance(p, bases{j}), ...
                    fn.invariance(j), sprintf('invariance #%d', j));
            end
            if ~isempty(fn.invariance_eigenspace)
                b = nuga.validations.DDMatrix(ddmat(fn.invariance_eigenspace.basis));
                tc.verifyDecision(nuga.validations.SimilitudesAccuracyEvaluator.invariance(p, b), ...
                    fn.invariance_eigenspace.decision, 'invariance (eigenspace)');
            end
            tc.compareTruth(nuga.validations.SimilitudesAccuracyEvaluator.hyperplane(p, p.NormalsB.column(2)), ...
                fn.hyperplane, 'hyperplane');
            tc.ddNear(nuga.validations.SimilitudesAccuracyEvaluator.normalizedNormals(p, p.NormalsB).A, ...
                fn.normalized_normals, 'normalizedNormals');
            tc.ddNear(nuga.validations.SimilitudesAccuracyEvaluator.reverseColumns(p.NormalsB).A, ...
                fn.reverse_columns, 'reverseColumns');
            ap = @nuga.validations.SimilitudesAccuracyEvaluator.appendInternal;
            empty = nuga.validations.DDMatrix(3, 0);
            pairs = {{p.NormalsA, p.NormalsB}, {empty, p.NormalsB}, {p.NormalsA, empty}};
            for j = 1:3
                tc.ddNear(ap(pairs{j}{1}, pairs{j}{2}).A, fn.append(j), sprintf('appendInternal #%d', j));
            end
            big = nuga.validations.DDMatrix.fromReal(mat(fn.mark_unresolved.matrix));
            marked = nuga.validations.SimilitudesAccuracyEvaluator.markUnresolved(nuga.validations.EigenOracle.analyze(big), big);
            tc.verifyEqual(cellfun(@(t) t.Ambiguous, marked), logical(fn.mark_unresolved.ambiguous(:).'), 'markUnresolved');
            sets = fn.sets;
            tc.compareTruth(nuga.validations.SimilitudesAccuracyEvaluator.standardSet(eigA), sets.standard, 'standardSet');
            tc.compareTruth(nuga.validations.SimilitudesAccuracyEvaluator.generalizedSet(eigA), sets.generalized, 'generalizedSet');
            tc.compareTruth(nuga.validations.SimilitudesAccuracyEvaluator.invariantLines(eigA), sets.lines, 'invariantLines');
            tc.compareTruth(nuga.validations.SimilitudesAccuracyEvaluator.invariantPlanes(eigA), sets.planes, 'invariantPlanes');
            tc.compareTruth(nuga.validations.SimilitudesAccuracyEvaluator.invariantPlanes(eigR), sets.planes_rotor, ...
                'invariantPlanes(rotor)');
            st = nuga.validations.SimilitudesAccuracyEvaluator.storageTruth(p);
            tc.verifyEqual(st.Data, nums(fn.storage_truth), 'storageTruth');
            for j = 1:numel(fn.norm_ratio)
                x = fn.norm_ratio(j);
                tc.verifyEqual(nuga.validations.SimilitudesAccuracyEvaluator.normRatio(frame, mat(x.v)), num(x.ratio), ...
                    'AbsTol', 1e-300, sprintf('normRatio #%d', j));
            end
        end
    end

    % =============================================================================================
    %  The similitude catalog on Python's trial inputs
    % =============================================================================================
    methods (Test)
        function fixedProblems(tc)
            configs = nuga.validations.OracleCommon.getWittConfigurations(2, 4);
            worstTruth = zeros(1, 3);           % per stratum: worst relative truth difference
            worstScaled = 0;                    % worst difference / (1e-32 * kappa)
            worstLabel = repmat({''}, 1, 3);
            ratios = [];
            outcomes = 0;
            known = {};
            tc.SkippedEntries = 0;
            tStart = tic;
            for ci = 1:numel(tc.J.fixed)
                fx = tc.J.fixed(ci);
                k = find(arrayfun(@(c) strcmp(c.Name, fx.name) && c.Space.Dimensions == fx.n, configs), 1);
                trialList = asCell(fx.trials);
                e = nuga.validations.SimilitudesAccuracyEvaluator(configs(k).Space, fx.name, ...
                    max(cellfun(@(t) t.trial, trialList)) + 1, 42);
                e.PerturbationCount = 0;
                tc.verifyEqual(e.ConfigurationName, fx.configuration, 'configuration name');
                catalog = e.Catalog;
                contestants = e.Contestants;
                for ti = 1:numel(trialList)
                    tr = trialList{ti};
                    [stratum, home, homeFrame] = e.trialLayout(tr.trial);
                    tc.verifyEqual([stratum, home], double([tr.stratum, tr.home]), 'trial layout');
                    homeProblem = e.toProblem(problemOf(tr.home_input), homeFrame);
                    frames = {e.WittFrame, e.CanonicalFrame};
                    for fi = 1:2
                        frame = frames{fi};
                        fr = tr.frames(fi);
                        label = sprintf('%s trial %d frame %s', fx.configuration, tr.trial, frame.Name);
                        endToEnd = e.transport(homeProblem, homeFrame, frame);
                        rounded = e.round(endToEnd);
                        tc.compareInput(rounded, fr.input, label);
                        % Hadamard transports can land within 1e-32 of a rounding tie, which 106-bit
                        % mpmath and 34-digit vpa may round to neighbouring doubles: the contestants
                        % get Python's rounded input, so that both sides score the same data.
                        rounded = problemOf(fr.input);
                        algorithmic = e.toProblem(rounded, frame);
                        ft = nuga.validations.AccuracyEvaluatorBase.frameTrial(frame, rounded, algorithmic, endToEnd, {});
                        % DD truths carry about kappa * 1e-32 with kappa ~ |isometry|_F^2 (the near-null
                        % stratum reaches kappa ~ 1e14): tolerance max(TRUTH_TOL, KAPPA_TOL * kappa)
                        kappa = max([1, nuga.validations.SimilitudesAccuracyEvaluator.isometryA(algorithmic).Norm, ...
                            nuga.validations.SimilitudesAccuracyEvaluator.isometryRotor(algorithmic).Norm]) ^ 2;
                        opts = struct('Tol', max(tc.TRUTH_TOL, tc.KAPPA_TOL * kappa), ...
                            'EigTol', max(1e-25, tc.KAPPA_TOL * kappa), 'SpanTol', max(1e-20, tc.KAPPA_TOL * kappa), ...
                            'SkipAmbiguous', true);
                        ops = asCell(fr.ops);
                        tc.verifyEqual(numel(ops), numel(catalog), [label ' operation count']);
                        for o = 1:min(numel(catalog), numel(ops))
                            op = catalog{o};
                            x = ops{o};
                            opLabel = [label ' / ' op.Name];
                            tc.verifyEqual(op.Name, x.name, [opLabel ' name']);
                            truth = e.computeTruth(op, ft);
                            if x.failed && startsWith(txt(x.failure), 'NoConvergence')
                                % mpmath's logm did not converge; vpa's does (see the class help)
                                known{end + 1} = sprintf('%s: Python oracle %s, MATLAB truth %s', opLabel, ...
                                    txt(x.failure), describeTruth(truth)); %#ok<AGROW>
                                continue;
                            end
                            if oracleDidNotConverge(x.truth) && ~truth.Failed ...
                                    && ~isa(truth.Algorithmic, 'nuga.validations.UndefinedValue')
                                known{end + 1} = sprintf('%s: Python %s, MATLAB truth %s', opLabel, ...
                                    txt(x.truth.reason), describeTruth(truth)); %#ok<AGROW>
                                continue;
                            end
                            tc.verifyEqual(truth.Failed, logical(x.failed), [opLabel ' oracle failed: ' txt(truth.FailureMessage)]);
                            w = tc.compareTruth(truth.Algorithmic, x.truth, opLabel, opts);
                            if w > worstTruth(stratum + 1)
                                worstTruth(stratum + 1) = w;
                                worstLabel{stratum + 1} = opLabel;
                            end
                            worstScaled = max(worstScaled, w / (1e-32 * kappa));
                            recs = asCell(x.records);
                            r = 0;
                            for c = 1:numel(contestants)
                                if contestants{c}.Frame ~= frame
                                    continue;
                                end
                                r = r + 1;
                                xr = recs{r};
                                tc.verifyEqual(contestants{c}.Name, xr.contestant, [opLabel ' contestant']);
                                if strcmp(xr.outcome, 'NotApplicable')
                                    tc.verifyTrue(isempty(truth.Algorithmic) && ~truth.Failed, [opLabel ' not applicable']);
                                    continue;
                                end
                                record = e.scoreContestant(op, contestants{c}, ft, truth, tr.trial, stratum, home);
                                outcomes = outcomes + 1;
                                tc.verifyEqual(record.Outcome.Value, xr.outcome, sprintf('%s / %s outcome (MATLAB: %s; Python: %s)', ...
                                    opLabel, xr.contestant, txt(record.Detail), txt(xr.detail)));
                                if strcmp(xr.outcome, 'Accurate') && record.Outcome == nuga.validations.Outcome.ACCURATE
                                    am = max(record.Algorithmic, tc.ERROR_FLOOR);
                                    ap = max(num(xr.algorithmic), tc.ERROR_FLOOR);
                                    ratio = log10(am / ap);
                                    ratios(end + 1) = ratio; %#ok<AGROW>
                                    tc.verifyLessThanOrEqual(abs(ratio), tc.DECADES, sprintf('%s / %s algorithmic error %g vs %g', ...
                                        opLabel, xr.contestant, record.Algorithmic, num(xr.algorithmic)));
                                end
                            end
                        end
                    end
                end
            end
            seconds = toc(tStart);
            trials = sum(arrayfun(@(c) numel(c.trials), tc.J.fixed));
            fprintf(['\nfixedProblems: %d trials (both frames, no perturbations) in %.1f s (%.1f s/trial); %d contestant ', ...
                'outcomes compared; log10(MATLAB/Python) algorithmic error (floored at %g): %d values, median %.2f, ', ...
                'worst |.| %.2f\n'], trials, seconds, seconds / trials, outcomes, tc.ERROR_FLOOR, numel(ratios), ...
                median(ratios), max(abs(ratios)));
            strata = nuga.validations.SimilitudesAccuracyEvaluator.STRATA;
            for k = 1:3
                fprintf('  worst relative truth difference, %s stratum: %.2e (%s)\n', strata{k}, worstTruth(k), worstLabel{k});
            end
            fprintf(['  worst truth difference / (1e-32 * |isometry|_F^2): %.2e; eigen entries flagged ambiguous by ', ...
                'Python and not compared by value: %d\n'], worstScaled, tc.SkippedEntries);
            for k = 1:numel(known)
                fprintf('  known difference: %s\n', known{k});
            end
        end
    end

    % =============================================================================================
    %  Random runs
    % =============================================================================================
    methods (Test)
        function rowNames(tc)
            configs = nuga.validations.OracleCommon.getWittConfigurations(2, 4);
            rows = asCell(tc.J.rows);
            tc.verifyEqual(numel(configs), numel(rows), 'configuration count');
            for k = 1:min(numel(configs), numel(rows))
                e = nuga.validations.SimilitudesAccuracyEvaluator(configs(k).Space, configs(k).Name, 1, 42);
                x = rows{k};
                tc.verifyEqual(e.ConfigurationName, x.configuration, 'configuration');
                tc.verifyEqual(cellfun(@(c) c.Name, e.Contestants, 'UniformOutput', false), reshape(x.contestants, 1, []), ...
                    [x.configuration ' contestants']);
                tc.verifyEqual(cellfun(@(o) o.Name, e.Catalog, 'UniformOutput', false), reshape(x.operations, 1, []), ...
                    [x.configuration ' operations']);
                tc.verifyEqual(cellfun(@(o) o.Group, e.Catalog, 'UniformOutput', false), reshape(x.groups, 1, []), ...
                    [x.configuration ' groups']);
                tc.verifyEqual(cellfun(@(o) o.Kind.Value, e.Catalog, 'UniformOutput', false), reshape(x.kinds, 1, []), ...
                    [x.configuration ' kinds']);
                notes = asCellText(x.startup_notes);
                tc.verifyEqual(numel(e.StartupNotes), numel(notes), [x.configuration ' startup notes']);
                for j = 1:min(numel(notes), numel(e.StartupNotes))
                    tc.verifyEqual(e.StartupNotes{j}, notes{j}, [x.configuration ' startup note text']);
                end
            end
        end

        function oracleRuns(tc)
            % The CLI path: runFullBenchmarks over getWittConfigurations(2, 2) with a CSV file.
            csv = [tempname, '.csv'];
            cleanup = onCleanup(@() deleteIfExists(csv));
            t0 = tic;
            evaluators = nuga.validations.SimilitudesAccuracyEvaluator.runFullBenchmarks(tc.RUN_TRIALS, 42, 2, 2, csv, @(s) []);
            seconds = toc(t0);
            fprintf('\nrunFullBenchmarks n = 2: %d configurations x %d trials in %.1f s (%.2f s/trial)\n', ...
                numel(evaluators), tc.RUN_TRIALS, seconds, seconds / (numel(evaluators) * tc.RUN_TRIALS));

            % CSV: header + one row per operation, contestant and stratum ('all' first) for each configuration
            lines = splitlines(strtrim(fileread(csv)));
            expectedRows = 1;
            for k = 1:numel(evaluators)
                expectedRows = expectedRows + numel(evaluators{k}.Catalog) * numel(evaluators{k}.Contestants) * 4;
            end
            tc.verifyEqual(numel(lines), expectedRows, 'CSV rows');
            tc.verifyTrue(startsWith(lines{1}, 'evaluator,configuration,dimensions,operation'), 'CSV header');
            tc.verifyTrue(startsWith(lines{2}, 'Similitudes,"Euclidean (2,0)",2,"Stored normals, scale and counts"'), ...
                'CSV quoting');
            % report, coverage and the CLI line
            evaluators{1}.Out = @(s) fprintf('%s\n', s);
            report = evalc('evaluators{1}.printReport()');
            tc.verifyTrue(contains(report, sprintf('=== Similitudes accuracy [Euclidean (2,0)] n=2, %d trials', ...
                tc.RUN_TRIALS)), 'report header');
            coverage = evalc('evaluators{1}.printCoverage()');
            tc.verifyTrue(contains(coverage, '--- API coverage of Similitudes: 11/12 public members covered by 37 operations'), ...
                'coverage');
            tc.verifyTrue(contains(coverage, 'not covered: countNegativeNormReflections'), 'coverage (Python: count_negative_norm_reflections)');
            fprintf('%s', coverage);
            bad = -1;
            cliText = evalc('bad = nuga.validations.SimilitudesAccuracyEvaluator.cli(''Min'', 3, ''Max'', 2, ''Trials'', 1);');
            tc.verifyEqual(strtrim(cliText), 'similitudes-oracle: 0 unexpected failures', 'cli line');
            tc.verifyEqual(bad, 0, 'cli count');
            % run(): the startup notes come first (a run without trials)
            e = nuga.validations.SimilitudesAccuracyEvaluator(evaluators{3}.WittSpace, 'Minkowski', 0, 42);
            e.Out = @(s) fprintf('%s\n', s);
            text = evalc('e.run()');
            tc.verifyTrue(startsWith(text, '[Minkowski (1,1)] note: the Sylvester metric differs'), 'startup note first');

            ratios = [];
            labels = {};
            passedRows = 0;
            for k = 1:numel(evaluators)
                e = evaluators{k};
                x = tc.J.runs(strcmp(arrayfun(@(r) r.configuration, tc.J.runs, 'UniformOutput', false), e.ConfigurationName));
                tc.assertNumElements(x, 1, ['Python run of ' e.ConfigurationName]);
                tc.verifyEqual(e.GenerationFailures, double(x.generation_failures), [x.configuration ' generation failures']);
                rows = asCell(x.rows);
                % An operation passes in Python when it passes for every contestant: on near-null inputs of
                % indefinite metrics the library fails intermittently, and which representation trips on a
                % given input is decided by BLAS / logm rounding (on Minkowski trial 1 Python's Canonical
                % contestant throws where Witt and Sylvester return; MATLAB's three throw).
                nc = numel(e.Contestants);
                operationPassed = all(reshape(cellfun(@(z) logical(z.passed), rows), nc, []), 1);
                r = 0;
                for o = 1:numel(e.Catalog)
                    for c = 1:numel(e.Contestants)
                        r = r + 1;
                        xr = rows{r};
                        label = sprintf('%s: %s / %s', x.configuration, xr.operation, xr.contestant);
                        tc.verifyEqual([e.Catalog{o}.Name ' / ' e.Contestants{c}.Name], [xr.operation ' / ' xr.contestant], ...
                            [label ' row']);
                        s = nuga.validations.AccuracyEvaluatorBase.summarize(e.Records{o, c});
                        if operationPassed(o)
                            passedRows = passedRows + 1;
                            tc.verifyEqual(s.Failures, 0, sprintf('%s passes in Python (%d trials), fails in MATLAB: %s', ...
                                label, x.trials, txt(s.WorstDetail)));
                        elseif s.Failures > 0
                            fprintf('  %s fails in MATLAB (%s); the operation also fails in Python (this row: %s)\n', ...
                                label, txt(s.WorstDetail), txt(xr.worst_detail));
                        end
                        if double(xr.oracle_failure) == 0
                            tc.verifyEqual(s.OracleFailure, 0, sprintf('%s oracle failures: %s', label, ...
                                txt(firstDetail(e.Records{o, c}))));
                        end
                        if double(xr.count) == 0
                            tc.verifyEqual(s.Count, 0, [label ' applies in MATLAB only']);
                        end
                        pm = num(xr.normalized_max);
                        mm = s.NormalizedMax;
                        if isfinite(pm) && isfinite(mm) && (pm > tc.NOISE || mm > tc.NOISE)
                            q = log10(max(mm, tc.NOISE) / max(pm, tc.NOISE));
                            ratios(end + 1) = q; %#ok<AGROW>
                            labels{end + 1} = label; %#ok<AGROW>
                            tc.verifyLessThanOrEqual(q, tc.RUN_DECADES, sprintf('%s normalised max %g vs %g', label, mm, pm));
                        end
                    end
                end
            end
            fprintf('oracleRuns: %d rows of operations passing in Python (%d trials) pass in MATLAB; ', passedRows, ...
                tc.J.run_settings.trials);
            if ~isempty(ratios)
                [~, worst] = max(ratios);
                fprintf(['%d rows above the noise level; log10(MATLAB/Python) of the maximum normalised error ', ...
                    '(floored at 1): median %.2f, worst %.2f (%s)\n'], numel(ratios), median(ratios), ratios(worst), labels{worst});
            else
                fprintf('no row above the noise level\n');
            end
        end
    end

    % =============================================================================================
    %  Helpers
    % =============================================================================================
    methods (Access = private)
        function worst = ddNear(tc, actual, expected, label, tol, naturalScale)
            % actual: sym matrix; expected: {rows, cols, data}. Relative to max |expected| (or naturalScale).
            if nargin < 5 || isempty(tol)
                tol = tc.DD_TOL;
            end
            if nargin < 6 || isempty(naturalScale) || isnan(naturalScale)
                naturalScale = 0;
            end
            worst = 0;
            e = ddmat(expected);
            tc.verifyEqual(size(actual), size(e), [label ' (size)']);
            if ~isequal(size(actual), size(e)) || isempty(e)
                return;
            end
            ed = double(e);
            if ~all(isfinite(ed(:)))
                tc.verifyEqual(isnan(double(actual)), isnan(ed), [label ' NaN pattern']);
                return;
            end
            scale = max([abs(ed(:)); naturalScale; 1e-300]);
            worst = double(max(abs(actual(:) - e(:)))) / scale;
            tc.verifyLessThanOrEqual(worst, tol, sprintf('%s: relative difference %.3e', label, worst));
        end

        function worst = ddScalarNear(tc, actual, expected, label, tol)
            e = parseDD(expected);
            ed = double(e);
            worst = 0;
            if ~isfinite(ed)
                tc.verifyEqual(double(actual), ed, label);
                return;
            end
            worst = double(abs(actual - e)) / max(abs(ed), 1e-300);
            if ed == 0
                worst = double(abs(actual));
            end
            tc.verifyLessThanOrEqual(worst, tol, sprintf('%s: relative difference %.3e', label, worst));
        end

        function verifyDecision(tc, v, x, label)
            tc.verifyEqual(v.Value, logical(x.value), [label ' value']);
            tc.verifyEqual(v.Quantity, num(x.quantity), 'RelTol', 1e-12, 'AbsTol', 1e-25, [label ' quantity']);
            tc.verifyEqual(v.Threshold, num(x.threshold), [label ' threshold']);
            tc.verifyEqual(v.Ambiguous, logical(x.ambiguous), [label ' ambiguous']);
        end

        function compareEigenTruths(tc, truths, expected, label, opts)
            % EigenTruth lists: eigenvalues, flags and spans; entries Python flags ambiguous only by IsReal and Ambiguous.
            if nargin < 5
                opts = tc.defaultOptions();
            end
            expected = asCell(expected);
            tc.verifyEqual(numel(truths), numel(expected), [label ' count']);
            for j = 1:min(numel(truths), numel(expected))
                t = truths{j};
                x = expected{j};
                l = sprintf('%s #%d', label, j);
                if opts.SkipAmbiguous && x.ambiguous
                    tc.verifyEqual([t.IsReal, t.Ambiguous], [x.is_real, x.ambiguous], [l ' flags (ambiguous entry)']);
                    tc.SkippedEntries = tc.SkippedEntries + 1;
                    continue;
                end
                tc.verifyEigenvalue(t.Lam, x.lam, l, opts.EigTol);
                tc.verifyEqual([t.IsReal, t.Algebraic, t.Geometric, t.Ambiguous], ...
                    [x.is_real, x.algebraic, x.geometric, x.ambiguous], [l ' flags']);
                tc.verifySpan(t.Standard, x.standard, [l ' standard'], opts.SpanTol);
                tc.verifySpan(t.Generalized, x.generalized, [l ' generalized'], opts.SpanTol);
            end
        end

        function verifyEigenvalue(tc, lam, x, label, tol)
            z = parseDD(x{1}) + 1i * parseDD(x{2});
            d = double(abs(lam - z)) / max(1.0, double(abs(z)));
            tc.verifyLessThanOrEqual(d, tol, sprintf('%s eigenvalue: difference %.3e', label, d));
        end

        function verifySpan(tc, basis, x, label, tol)
            b = nuga.validations.DDMatrix(ddmat(x));
            tc.verifyEqual(basis.Columns, b.Columns, [label ' dimension']);
            if basis.Columns == b.Columns && b.Columns > 0
                d = nuga.validations.DDMatrix.spanDistance(basis, b);
                tc.verifyLessThan(d, tol, sprintf('%s span distance %.3e', label, d));
            end
        end

        function skipped = compareEntries(tc, entries, expected, label, opts)
            % EigenEntry lists (count, then per entry); returns the entries Python flags ambiguous (not compared by value).
            expected = asCell(expected);
            skipped = false(1, numel(expected));
            tc.verifyEqual(numel(entries), numel(expected), [label ' entry count']);
            for j = 1:min(numel(entries), numel(expected))
                l = sprintf('%s entry %d', label, j);
                tc.verifyEqual(entries{j}.Ambiguous, logical(expected{j}.ambiguous), [l ' ambiguous']);
                if opts.SkipAmbiguous && expected{j}.ambiguous
                    skipped(j) = true;
                    tc.SkippedEntries = tc.SkippedEntries + 1;
                    continue;
                end
                tc.verifyEigenvalue(entries{j}.Lam, expected{j}.lam, l, opts.EigTol);
                tc.verifySpan(entries{j}.Basis, expected{j}.basis, l, opts.SpanTol);
            end
        end

        function opts = defaultOptions(tc)
            % Explicit, well-conditioned inputs: DD_TOL for values, 1e-25 for eigenvalues, 1e-20 for spans.
            opts = struct('Tol', tc.DD_TOL, 'EigTol', 1e-25, 'SpanTol', 1e-20, 'SkipAmbiguous', false);
        end

        function compareInput(tc, rounded, expected, label)
            names = fieldnames(expected);
            for k = 1:numel(names)
                v = expected.(names{k});
                got = rounded.(names{k});
                if strcmp(names{k}, 'NullNormal') && isempty(v)
                    tc.verifyEmpty(got, sprintf('%s input NullNormal (None)', label));
                    continue;
                end
                if isstruct(v)
                    want = mat(v);
                else
                    want = num(v);
                end
                tc.verifyEqual(size(got), size(want), sprintf('%s input %s size', label, names{k}));
                if isequal(size(got), size(want)) && ~isempty(want)
                    % one ulp: rounding ties of the Hadamard transport (see fixedProblems)
                    tc.verifyLessThanOrEqual(abs(got - want), eps(abs(want)) + realmin, ...
                        sprintf('%s input %s', label, names{k}));
                end
            end
        end

        function worst = compareTruth(tc, truth, x, label, opts)
            % Truth value against Python's; returns the worst relative difference of the DD values.
            if nargin < 5
                opts = tc.defaultOptions();
            end
            worst = 0;
            if strcmp(x.type, 'None')
                tc.verifyEmpty(truth, [label ' truth None']);
                return;
            end
            tc.verifyEqual(nuga.validations.Harness.shortName(truth), x.type, [label ' truth type']);
            if ~strcmp(nuga.validations.Harness.shortName(truth), x.type)
                return;
            end
            tc.verifyEqual(truth.DomainAmbiguous, logical(x.domain_ambiguous), [label ' domain ambiguous']);
            tol = opts.Tol;
            switch x.type
                case 'MatrixValue'
                    worst = tc.ddNear(truth.Matrix.A, x.matrix, [label ' truth matrix'], tol, truth.NaturalScale);
                    tc.verifyEqual(truth.NaturalScale, num(x.scale), 'RelTol', 1e-12, [label ' natural scale']);
                case 'SimilitudeValue'
                    worst = max(tc.ddNear(truth.Normals.A, x.normals, [label ' normals'], tol), ...
                        tc.ddScalarNear(truth.Scale, x.scale, [label ' scale'], tol));
                case 'SpanValue'
                    tc.verifyEqual(truth.IsZeroBlade, logical(x.is_zero_blade), [label ' zero blade']);
                    worst = tc.ddNear(truth.Basis.A, x.basis, [label ' basis'], tol);
                case 'SpanListValue'
                    items = asCell(x.items);
                    tc.verifyEqual(numel(truth.Items), numel(items), [label ' items']);
                    for j = 1:min(numel(items), numel(truth.Items))
                        worst = max(worst, tc.compareTruth(truth.Items{j}, items{j}, sprintf('%s item %d', label, j), opts));
                    end
                case 'DecisionValue'
                    tc.verifyDecision(truth, x, label);
                case 'StorageValue'
                    tc.verifyEqual(truth.Data, nums(x.data), [label ' storage']);
                case 'UndefinedValue'
                    tc.verifyEqual(truth.Reason, x.reason, [label ' reason']);
                    tc.verifyEqual(truth.Ambiguous, logical(x.ambiguous), [label ' ambiguous']);
                case 'LogarithmValue'
                    worst = tc.ddNear(truth.Rotor.A, x.rotor, [label ' rotor'], tol);
                    if isempty(x.target)
                        tc.verifyEmpty(truth.Target, [label ' target (None)']);
                    else
                        tc.verifyNotEmpty(truth.Target, [label ' target']);
                        if ~isempty(truth.Target)
                            worst = max(worst, tc.ddNear(truth.Target.A, x.target, [label ' target'], tol));
                        end
                    end
                    if isempty(x.to_generator)
                        tc.verifyEmpty(truth.ToGenerator, [label ' toGenerator (None)']);
                    else
                        tc.verifyNotEmpty(truth.ToGenerator, [label ' toGenerator']);
                        if ~isempty(truth.ToGenerator)
                            tc.ddNear(truth.ToGenerator.A, x.to_generator, [label ' toGenerator'], tol);
                        end
                    end
                case 'EigenSetValue'
                    tc.compareEntries(truth.Entries, x.entries, label, opts);
                case 'InvariantListValue'
                    skipped = tc.compareEntries(truth.Source.Entries, x.entries, label, opts);
                    % the spaces are the standard bases of the real (grade 1) or complex (grade 2) entries, in order
                    entries = asCell(x.entries);
                    isRealEntry = cellfun(@(z) double(parseDD(z.lam{2})) == 0, entries);
                    if double(x.grade) == 1
                        spaceSkipped = skipped(isRealEntry);
                    else
                        spaceSkipped = skipped(~isRealEntry);
                    end
                    spaces = asCell(x.spaces);
                    tc.verifyEqual(numel(truth.Spaces), numel(spaces), [label ' spaces']);
                    for j = 1:min(numel(spaces), numel(truth.Spaces))
                        if j <= numel(spaceSkipped) && spaceSkipped(j)
                            continue;
                        end
                        tc.verifySpan(truth.Spaces{j}, spaces{j}, sprintf('%s space %d', label, j), opts.SpanTol);
                    end
                    tc.verifyEqual([truth.Grade, truth.AnyAmbiguous], [double(x.grade), x.any_ambiguous], ...
                        [label ' grade/ambiguous']);
                    if ~any(spaceSkipped)
                        tc.verifyEqual(truth.ExpectedCount, double(x.expected_count), [label ' expected count']);
                    end
                case 'EigenpairTruthValue'
                    worst = tc.ddNear(truth.Matrix.A, x.matrix, [label ' matrix'], tol);
                    tc.compareEntries(truth.Source.Entries, x.entries, label, opts);
                    tc.compareEigenTruths(truth.Truths, x.truths, [label ' truths'], opts);
            end
        end
    end
end

% =================================================================================================
function x = num(v)
% JSON number (or "NaN", "Infinity", "-Infinity") as a double.
if isnumeric(v) || islogical(v)
    x = double(v);
elseif ischar(v) || isstring(v)
    switch char(v)
        case 'NaN', x = NaN;
        case 'Infinity', x = Inf;
        case '-Infinity', x = -Inf;
        otherwise, x = str2double(v);
    end
elseif isempty(v)
    x = NaN;
else
    error('num: unexpected %s', class(v));
end
end

function x = nums(v)
% JSON array of numbers (possibly with "NaN" strings) as a column of doubles.
if iscell(v)
    x = cellfun(@num, v);
    x = x(:);
elseif isempty(v)
    x = zeros(0, 1);
else
    x = double(v(:));
end
end

function m = mat(s)
% {rows, cols, data (column-major)} as a double matrix.
d = nums(s.data);
m = reshape(d, s.rows, s.cols);
end

function v = parseDD(text)
% A decimal string (or a cell of them) as vpa values at the current digits.
if iscell(text)
    if isempty(text)
        v = sym(zeros(0, 1));
        return;
    end
    special = ismember(text, {'NaN', 'Infinity', '-Infinity'});
    if any(special)
        v = sym(zeros(numel(text), 1));
        for k = 1:numel(text)
            v(k) = parseDD(text{k});
        end
        return;
    end
    v = vpa(str2sym(['[', strjoin(text(:).', ','), ']'])).';
    return;
end
switch char(text)
    case 'NaN', v = sym(NaN);
    case 'Infinity', v = sym(Inf);
    case '-Infinity', v = sym(-Inf);
    otherwise, v = vpa(str2sym(char(text)));
end
end

function m = ddmat(s)
% {rows, cols, data (strings, column-major)} as a sym matrix.
if s.rows * s.cols == 0
    m = sym(zeros(s.rows, s.cols));
    return;
end
data = s.data;
if ~iscell(data)
    data = cellstr(data);
end
m = reshape(parseDD(data), s.rows, s.cols);
end

function c = asCell(x)
% jsondecode gives a struct array or a cell array for a JSON array of objects.
if iscell(x)
    c = reshape(x, 1, []);
elseif isempty(x)
    c = {};
else
    c = num2cell(reshape(x, 1, []));
end
end

function c = asCellText(x)
% A JSON array of strings as a cell row.
if isempty(x)
    c = {};
elseif ischar(x)
    c = {x};
else
    c = reshape(cellstr(x), 1, []);
end
end

function p = problemOf(values)
% The input ProblemRecord of a similitude trial from Python's values (doubles; Index 1-based; NullNormal [] for None).
names = fieldnames(values);
s = struct();
nullNormal = [];
for k = 1:numel(names)
    v = values.(names{k});
    if strcmp(names{k}, 'NullNormal')
        if ~isempty(v)
            nullNormal = mat(v);
        end
        continue;
    end
    if isstruct(v)
        s.(names{k}) = mat(v);
    else
        s.(names{k}) = num(v);
    end
end
p = nuga.validations.ProblemRecord(nuga.validations.SimilitudesAccuracyEvaluator.KINDS, s, [], [], ...
    nuga.validations.SimilitudesAccuracyEvaluator.VECTORS);
p.setField('NullNormal', nullNormal);
end

function s = txt(x)
% Text of a value that may be [] (Python None).
if isempty(x)
    s = '';
else
    s = char(string(x));
end
end

function s = describeTruth(truth)
if truth.Failed
    s = ['failed (' truth.FailureMessage ')'];
elseif isempty(truth.Algorithmic)
    s = 'None';
else
    s = truth.Algorithmic.describe();
end
end

function deleteIfExists(path)
if isfile(path)
    delete(path);
end
end

function d = firstDetail(records)
d = '';
for k = 1:numel(records)
    if records(k).Outcome == nuga.validations.Outcome.ORACLE_FAILURE
        d = records(k).Detail;
        return;
    end
end
end

function tf = oracleDidNotConverge(x)
% True for a Python truth that is undefined because the reference logarithm did not converge.
tf = isstruct(x) && isfield(x, 'reason') && contains(txt(x.reason), 'logm did not converge');
end
