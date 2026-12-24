classdef ValidationsO2Test < matlab.unittest.TestCase
    %VALIDATIONSO2TEST The spaces oracle against NuGApy (tools/reference/gen_validations_o2.py).
    %   Covers nuga.validations.SpacesAccuracyEvaluator and SpaceTolerances (spaces_oracle.py).
    %   Needs the Symbolic Math Toolbox.
    %
    %   moduleFunctions: the module functions and the deterministic helpers on explicit inputs
    %   (DD values to 1e-28 relative; double results of DD computations to rounding).
    %   fixedProblems: the catalog on trial inputs drawn by Python (no perturbations, kappa = 1)
    %   for Euclidean (2,0) trials 0-2 (Witt home frame), Minkowski (1,1) trials 3-5 (canonical
    %   home frame) and Lorentzian Witt(1,2) trial 4: the rounded inputs, every truth in both
    %   frames (TRUTH_TOL relative to the truth, or to the size of the terms its formula sums:
    %   the natural scale, mu*|A|^2 for the similarity fits, |A|_F for eigenvalues), every
    %   contestant's outcome (identical) and algorithmic error (within FIXED_DECADES of Python's
    %   above ROUNDING, except the random draws, whose random streams differ). Eigen operations
    %   whose LAPACK seeds differ between numpy and MATLAB on a matrix with undetermined
    %   eigenvalues (PORTING_CONVENTIONS section 6) are skipped and listed.
    %   generation: MATLAB's own generator for every stratum and home frame (properties: shapes,
    %   ranges, exact relations, frame round trip, near-threshold quantities).
    %   rowNames: the same configurations, contestants, operations, groups, kinds, startup notes
    %   and (operation, contestant) rows as Python for every configuration of getWittConfigurations(2, 4).
    %   oracleRuns: runFullBenchmarks over the n = 2 configurations (the CLI path, with a CSV
    %   file), RUN_TRIALS trials each (MATLAB's random streams differ from NumPy's): every row
    %   that passes in Python (12 trials) passes in MATLAB, no oracle failure where Python has
    %   none, and maximum normalised errors at most RUN_DECADES above Python's (one-sided: Python's
    %   maxima cover more trials; the log10 ratios are printed).

    properties
        J       % decoded reference data
        OldDigits
    end

    properties (Constant)
        RUN_TRIALS = 1          % trials of each n = 2 configuration in oracleRuns (17 s per trial)
        DD_TOL = 1e-28          % DD values on explicit inputs
        TRUTH_TOL = 1e-28       % catalog truths
        FIXED_DECADES = 1.5     % allowed |log10(MATLAB / Python)| of the algorithmic errors on Python's inputs
        RUN_DECADES = 3         % allowed |log10(MATLAB / Python)| of the maximum normalised errors of the runs
        NOISE = 1.0             % normalised maxima below this on both sides are rounding level
        ROUNDING = 1e-16        % algorithmic errors below this (half an ulp) are rounding level on both sides
    end

    methods (TestClassSetup)
        function setup(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.J = jsondecode(fileread(fullfile(here, 'data_validations_o2.json')));
            tc.OldDigits = digits;
            digits(nuga.validations.DD.DIGITS);
            tc.addTeardown(@() digits(tc.OldDigits));
        end
    end

    % =============================================================================================
    %  Module functions
    % =============================================================================================
    methods (Test)
        function moduleFunctions(tc)
            S = 'nuga.validations.SpacesAccuracyEvaluator';
            DM = @nuga.validations.DDMatrix.fromReal;
            F = tc.J.functions;
            tc.verifyEqual(nuga.validations.SpacesAccuracyEvaluator.GENERIC_NORM_RATIO, F.constants.generic_norm_ratio);
            tc.verifyEqual(nuga.validations.SpacesAccuracyEvaluator.STRATA, reshape(F.constants.strata, 1, []));
            a = mat(F.a);
            b = mat(F.b);
            cs = mat(F.c);
            q = mat(F.q);
            metrics = asCell(F.metrics);
            rows = asCell(F.quantities);
            for k = 1:numel(metrics)
                m = mat(metrics{k});
                dm = DM(m);
                x = rows{k};
                mu = max(abs(m(:)));
                tc.verifyEqual(mu, num(x.mu));
                label = sprintf('metric %d', k);
                tc.near(feval([S '.gramQuantity'], dm, mu, DM(a), +1.0), x.gram_plus, [label ' gram +']);
                tc.near(feval([S '.gramQuantity'], dm, mu, DM(a), -1.0), x.gram_minus, [label ' gram -']);
                tc.near(feval([S '.gramQuantity'], dm, mu, DM(q), +1.0), x.gram_q, [label ' gram q']);
                tc.near(feval([S '.columnGramQuantity'], dm, mu, DM(b), true), x.column_pseudo, [label ' column pseudo']);
                tc.near(feval([S '.columnGramQuantity'], dm, mu, DM(b), false), x.column_strict, [label ' column strict']);
                tc.near(feval([S '.columnGramQuantity'], dm, mu, DM(q(:, 1:2)), false), x.column_q, [label ' column q']);
                tc.near(feval([S '.skewQuantity'], dm, DM(a)), x.skew, [label ' skew']);
                tc.near(feval([S '.skewQuantity'], dm, DM(nuga.validations.OracleCommon.skewReal(cs)) * dm), ...
                    x.skew_generator, [label ' skew generator']);
                [sigma, residual] = feval([S '.similarityFit'], dm, DM(a));
                tc.ddNear(sigma, x.sigma, [label ' sigma']);
                tc.ddNear(residual, x.residual, [label ' residual']);
                [sigma, residual] = feval([S '.similarityFit'], dm, DM(2.0 * q));
                tc.ddNear(sigma, x.sigma_q, [label ' sigma q']);
                tc.ddNear(residual, x.residual_q, [label ' residual q'], tc.DD_TOL, 4.0);   % ~1e-16: absolute to |A|^2
                tc.near(feval([S '.similarityQuantity'], dm, mu, DM(a)), x.similarity_quantity, [label ' similarity']);
                tc.near(feval([S '.similarityQuantity'], dm, mu, DM(2.0 * q)), x.similarity_quantity_q, ...
                    [label ' similarity q']);
            end
            tc.verifyEqual(feval([S '.skewQuantity'], DM(mat(metrics{1})), nuga.validations.DDMatrix(3, 3)), num(F.skew_zero));

            configs = nuga.validations.OracleCommon.getWittConfigurations(2, 4);
            cases = asCell(F.cases);
            for k = 1:numel(cases)
                x = cases{k};
                label = sprintf('%s n=%d %s', x.name, x.n, x.frame);
                e = evaluatorFor(configs, x.name, x.n, 1);
                if strcmp(x.frame, 'canonical')
                    frame = e.CanonicalFrame;
                else
                    frame = e.WittFrame;
                end
                m = frame.Metric;
                gen = DM(nuga.validations.OracleCommon.skewReal(cs)) * m;
                rotor = nuga.validations.DDMatrix.exp(gen);
                normals = DM([1.0, 0.3; 0.2, 1.0; 0.5, -0.4]);
                reflections = nuga.validations.OracleCommon.versor(m, normals, nuga.validations.DDMatrix.identity(x.n));
                p = nuga.validations.ProblemRecord(struct('Rotor', 'map', 'Reflections', 'map'), ...
                    struct('Rotor', rotor, 'Reflections', reflections), frame, e.Tol);
                eigRotor = nuga.validations.EigenOracle.analyze(rotor);
                eigRefl = nuga.validations.EigenOracle.analyze(reflections);
                tc.ddNear(feval([S '.scaleSquared'], p, DM(2.0 * a)), x.scale_squared, [label ' scaleSquared']);
                tc.ddNear(feval([S '.scaleSquared'], p, rotor.scale(3.0)), x.scale_squared_rotor, [label ' scaleSquared rotor']);
                [ex, amb] = feval([S '.realLogarithmExists'], eigRotor);
                tc.verifyEqual([ex, amb], logical(x.real_log_rotor(:).'), [label ' realLogarithmExists rotor']);
                [ex, amb] = feval([S '.realLogarithmExists'], eigRefl);
                tc.verifyEqual([ex, amb], logical(x.real_log_reflections(:).'), [label ' realLogarithmExists reflections']);
                tc.compareTruth(feval([S '.rotorLogTruth'], p, true), x.log_coefficients, '', [label ' rotorLogTruth coefficients']);
                tc.compareTruth(feval([S '.rotorLogTruth'], p, false), x.log_generator, '', [label ' rotorLogTruth generator']);
                p2 = nuga.validations.ProblemRecord(struct('Rotor', 'map'), struct('Rotor', reflections), frame, e.Tol);
                tc.compareTruth(feval([S '.rotorLogTruth'], p2, true), x.log_reflections, '', [label ' rotorLogTruth reflections']);
                tc.compareTruth(feval([S '.standardSet'], eigRefl, reflections), x.standard_set, '', [label ' standardSet']);
                tc.compareTruth(feval([S '.generalizedSet'], eigRefl, reflections), x.generalized_set, '', ...
                    [label ' generalizedSet']);
                unresolvedFlags = [cellfun(@(t) feval([S '.unresolved'], t, 1e12), eigRefl), ...
                    cellfun(@(t) feval([S '.unresolved'], t, 1.0), eigRefl)];
                tc.verifyEqual(unresolvedFlags, logical(x.unresolved(:).'), [label ' unresolved']);

                frameA = DM(a);
                frameB = rotor * frameA;
                good = nuga.validations.MatrixValue(DM(rotor.toReal()));
                bad = nuga.validations.MatrixValue(DM(reflections.toReal()));
                subA = DM(b);
                subB = rotor * subA;
                tc.score(feval([S '.mapResidual'], p, good, frameA, frameB, true, false), x.map_good, [label ' map good']);
                tc.score(feval([S '.mapResidual'], p, bad, frameA, frameB, true, false), x.map_improper, [label ' map improper']);
                tc.score(feval([S '.mapResidual'], p, bad, frameA, frameB, false, false), x.map_bad, [label ' map bad']);
                tc.score(feval([S '.mapResidual'], p, good, subA, subB, true, true), x.map_span, [label ' map span']);
                tc.score(feval([S '.mapResidual'], p, nuga.validations.MatrixValue(nuga.validations.DDMatrix(x.n, 2)), ...
                    frameA, frameB, false, false), x.map_shape, [label ' map shape']);
                tc.score(feval([S '.mapResidual'], p, nuga.validations.ScalarValue(1.0), frameA, frameB, false, false), ...
                    x.map_type, [label ' map type']);

                fullRank = {DM(a), DM(b), nuga.validations.DDMatrix(x.n, 0), DM(b(:, 1)), ...
                    DM([b(:, 1), b(:, 1) * (1 + 1e-13)]), DM([b(:, 1), b(:, 1) + 1e-9 * b(:, 2)]), DM(zeros(x.n, 1)), ...
                    DM(1e-11 * b(:, 1))};
                got = cellfun(@(c) feval([S '.fullRankByLibraryRule'], p, c), fullRank);
                tc.verifyEqual(got, logical(x.full_rank(:).'), [label ' fullRankByLibraryRule']);

                if strcmp(x.frame, 'Witt')
                    nullish = [1.0; 1.0; 0.0];
                else
                    nullish = [1.0; 0.0; 1.0];
                end
                pNull = nuga.validations.ProblemRecord(struct(), struct(), frame, e.Tol);
                vectors = {nullish, nullish + 1e-9 * [0.3; -0.2; 0.1], [0.5; -0.25; 1.0], [1e-15; 0; 0], [5e-12; 0; 0]};
                decisions = asCell(x.null_decision);
                for t = 1:numel(vectors)
                    tc.compareTruth(e.nullDecision(pNull, nuga.validations.DDMatrix.fromVector(vectors{t})), decisions{t}, ...
                        '', sprintf('%s nullDecision %d', label, t));
                end
                ratios = cellfun(@(v) feval([S '.normRatio'], frame, v), {[0.5; -0.25; 1.0], nullish, zeros(3, 1)});
                tc.verifyEqual(ratios, nums(x.norm_ratio).', 'RelTol', 1e-14, [label ' normRatio']);
                mu = frame.MetricEntryScale;
                tuned = feval([S '.tune'], reflections, DM(nuga.validations.OracleCommon.skewReal(cs) + eye(3) * 0.1), ...
                    @(z) nuga.validations.SpacesAccuracyEvaluator.gramQuantity(m, mu, z, +1.0), 3e-10);
                tc.ddNear(tuned, x.tune, [label ' tune']);
                tuned = feval([S '.tune'], gen, DM(a), @(z) nuga.validations.SpacesAccuracyEvaluator.skewQuantity(m, z), 1e-12);
                tc.ddNear(tuned, x.tune_skew, [label ' tune skew']);
            end

            hyper = asCell(F.hyperplane);
            normals = {[0.3; -1.2; 0.7], [0.6; -0.8; 0.0], [0.0; 0.0; 2.0]};
            weights = [2.5, -1.0, 1.0];
            for t = 1:3
                v = feval([S '.euclideanHyperplane'], nuga.validations.DDMatrix.fromVector(normals{t}), ...
                    nuga.validations.DD.dd(weights(t)));
                tc.compareBlade(v, hyper{t}, sprintf('euclideanHyperplane %d', t));
            end
            simple = mat(F.simple);
            tc.compareBlade(feval([S '.bladeOfSimpleBivector'], DM(simple)), F.blade_of_simple, 'bladeOfSimpleBivector');
            counts = [];
            for n = 2:5
                for k = 0:n
                    counts(end + 1) = feval([S '.kVectorCount'], n, k); %#ok<AGROW>
                end
            end
            tc.verifyEqual(counts, nums(F.k_vector_count).', 'kVectorCount');
            tc.verifyEqual(feval([S '.orthonormal'], [1.0, 1.0, 0.2; 0.0, 1.0, 0.3; 1.0, 0.5, -2.0]), mat(F.orthonormal), ...
                'AbsTol', 1e-15, 'orthonormal');
            e = evaluatorFor(configs, 'Euclidean', 4, 1);
            terms = e.pluckerTerms([0.5; -1.0; 0.25; 2.0; 1.5; -0.75], 2);
            expected = asCell(F.plucker_terms);
            tc.verifyEqual(numel(terms), numel(expected), 'pluckerTerms count');
            for t = 1:min(numel(terms), numel(expected))
                tc.verifyEqual(terms(t).Indices, nums(expected{t}.indices).', 'pluckerTerms indices');
                tc.verifyEqual(terms(t).Value, num(expected{t}.value), 'pluckerTerms value');
            end
            terms = e.pluckerTerms(3.0, 0);
            expected = asCell(F.plucker_terms0);
            tc.verifyEqual(numel(terms), 1, 'pluckerTerms grade 0');
            tc.verifyEmpty(terms(1).Indices, 'pluckerTerms grade 0 indices');
            tc.verifyEqual(terms(1).Value, num(expected{1}.value), 'pluckerTerms grade 0 value');
        end
    end

    % =============================================================================================
    %  The catalog on Python's trial inputs
    % =============================================================================================
    methods (Test)
        function fixedProblems(tc)
            configs = nuga.validations.OracleCommon.getWittConfigurations(2, 4);
            worstTruth = 0;
            skipped = {};
            undetermined = {};
            better = {};
            ratios = [];
            outcomes = 0;
            truths = 0;
            tStart = tic;
            trialCount = 0;
            for ci = 1:numel(tc.J.fixed)
                fx = tc.J.fixed(ci);
                trialsList = asCell(fx.trials);
                e = evaluatorFor(configs, fx.name, fx.n, max(cellfun(@(t) t.trial, trialsList)) + 1);
                e.PerturbationCount = 0;
                tc.verifyEqual(e.ConfigurationName, fx.configuration, 'configuration name');
                catalog = e.Catalog;
                contestants = e.Contestants;
                for ti = 1:numel(trialsList)
                    tr = trialsList{ti};
                    trialCount = trialCount + 1;
                    [stratum, home, homeFrame] = e.trialLayout(tr.trial);
                    tc.verifyEqual([stratum, home], double([tr.stratum, tr.home]), 'trial layout');
                    inp = problemOf(tr.home_input);
                    homeProblem = e.toProblem(inp, homeFrame);
                    frames = {e.WittFrame, e.CanonicalFrame};
                    frameTrials = cell(1, 2);
                    for fi = 1:2
                        frame = frames{fi};
                        fr = tr.frames(fi);
                        label = sprintf('%s trial %d frame %s', fx.configuration, tr.trial, frame.Name);
                        endToEnd = e.transport(homeProblem, homeFrame, frame);
                        rounded = e.round(endToEnd);
                        tc.compareInput(rounded, fr.input, label);
                        % The Hadamard transport creates values within 1e-32 of a rounding tie, which
                        % 106-bit mpmath and 34-digit vpa may round to neighbouring doubles: the
                        % contestants get Python's rounded input, so that both sides score the same data.
                        rounded = problemOf(fr.input);
                        algorithmic = e.toProblem(rounded, frame);
                        frameTrials{fi} = nuga.validations.AccuracyEvaluatorBase.frameTrial(frame, rounded, algorithmic, ...
                            endToEnd, {});
                    end
                    for fi = 1:2
                        frame = frames{fi};
                        fr = tr.frames(fi);
                        ft = frameTrials{fi};
                        label = sprintf('%s trial %d frame %s', fx.configuration, tr.trial, frame.Name);
                        ops = asCell(fr.ops);
                        tc.verifyEqual(numel(ops), numel(catalog), [label ' operation count']);
                        for o = 1:min(numel(catalog), numel(ops))
                            op = catalog{o};
                            x = ops{o};
                            opLabel = [label ' / ' op.Name];
                            tc.verifyEqual(op.Name, x.name, [opLabel ' name']);
                            tc.verifyEqual(op.Kind.Value, x.kind, [opLabel ' kind']);
                            recs = asCell(x.records);
                            if op.Kind == nuga.validations.OperationKind.CONSENSUS
                                consensus = e.scoreConsensus(op, frameTrials, tr.trial, stratum, home);
                                r = 0;
                                for c = 1:numel(contestants)
                                    if contestants{c}.Frame ~= frame
                                        continue;
                                    end
                                    r = r + 1;
                                    if isempty(consensus{c})
                                        got = 'NotApplicable';
                                    else
                                        got = consensus{c}.Outcome.Value;
                                    end
                                    tc.verifyEqual(got, recs{r}.outcome, sprintf('%s / %s consensus', opLabel, recs{r}.contestant));
                                    outcomes = outcomes + 1;
                                end
                                continue;
                            end
                            truth = e.computeTruth(op, ft);
                            tc.verifyEqual(truth.Failed, logical(x.failed), [opLabel ' oracle failed: ' txt(truth.FailureMessage)]);
                            if strcmp(op.Group, 'Eigenspaces')
                                % EigenOracle is seeded by LAPACK eig of the rounded matrix. For a matrix whose
                                % eigenvalues are undetermined in doubles (numerically nilpotent, entries 1e16 in
                                % the near-threshold stratum) numpy and MATLAB return different seeds and the DD
                                % refinement ends elsewhere (PORTING_CONVENTIONS section 6): skip the truth and
                                % the outcomes of such an operation.
                                if contains(op.Name, '(reflection product)')
                                    analysed = ft.Algorithmic.Reflections;
                                    pySeeds = fr.seeds.Reflections;
                                else
                                    analysed = ft.Algorithmic.Dense;
                                    pySeeds = fr.seeds.Dense;
                                end
                                if analysed.Norm * eps >= 1.0
                                    % The rounding errors of the entries are larger than 1, so the eigenvalues
                                    % near 1 have no correct digits, also if the seeds agree by chance.
                                    undetermined{end + 1} = opLabel; %#ok<AGROW>
                                    continue;
                                end
                                if ~seedsAgree(analysed.toReal(), pySeeds)
                                    skipped{end + 1} = opLabel; %#ok<AGROW>   % its outcomes as well
                                    continue;
                                end
                                scaleHint = max(1.0, analysed.Norm);
                            else
                                scaleHint = termScale(op.Name, ft.Algorithmic);
                            end
                            worstTruth = max(worstTruth, tc.compareTruth(truth.Algorithmic, x.truth, op.Name, opLabel, scaleHint));
                            truths = truths + 1;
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
                                if strcmp(record.Outcome.Value, 'Accurate') ...
                                        && any(strcmp(xr.outcome, {'UnexpectedThrow', 'Structural'}))
                                    % Python fails on this input and MATLAB agrees with the reference value. Which
                                    % near-null input fails depends on rounding errors.
                                    better{end + 1} = sprintf('%s / %s (Python: %s)', opLabel, xr.contestant, txt(xr.detail)); %#ok<AGROW>
                                    continue;
                                end
                                tc.verifyEqual(record.Outcome.Value, xr.outcome, sprintf('%s / %s outcome (%s; Python: %s)', ...
                                    opLabel, xr.contestant, txt(record.Detail), txt(xr.detail)));
                                if strcmp(xr.outcome, 'Accurate') && strcmp(record.Outcome.Value, 'Accurate') ...
                                        && ~strcmp(op.Group, 'Random draws')
                                    am = max(record.Algorithmic, tc.ROUNDING);
                                    ap = max(num(xr.algorithmic), tc.ROUNDING);
                                    ratio = log10(am / ap);
                                    ratios(end + 1) = ratio; %#ok<AGROW>
                                    tc.verifyLessThanOrEqual(abs(ratio), tc.FIXED_DECADES, sprintf( ...
                                        '%s / %s algorithmic error %g vs %g', opLabel, xr.contestant, record.Algorithmic, ...
                                        num(xr.algorithmic)));
                                end
                            end
                        end
                    end
                end
            end
            seconds = toc(tStart);
            fprintf(['\nfixedProblems: %d trials, %d truths, %d outcomes; worst truth difference %.2e (relative); ', ...
                'algorithmic error log10(MATLAB/Python) over %d records: max |.| %.2f, mean |.| %.3f; %.1f s (%.1f s/trial)\n'], ...
                trialCount, truths, outcomes, worstTruth, numel(ratios), max(abs([ratios, 0])), mean(abs([ratios, 0])), ...
                seconds, seconds / trialCount);
            for k = 1:numel(skipped)
                fprintf('  skipped (LAPACK seeds of the eigen oracle differ): %s\n', skipped{k});
            end
            for k = 1:numel(undetermined)
                fprintf('  skipped (eigenvalues undetermined in double precision): %s\n', undetermined{k});
            end
            for k = 1:numel(better)
                fprintf('  accurate in MATLAB only: %s\n', better{k});
            end
            tc.verifyLessThanOrEqual(numel(skipped), 3, 'eigen operations skipped for different LAPACK seeds');
        end
    end

    % =============================================================================================
    %  The problem generator (MATLAB's random streams: properties, not values)
    % =============================================================================================
    methods (Test)
        function generation(tc)
            % generate for every stratum and home frame (trials 0-5) of three configurations: the
            % field shapes and ranges, the exact skew and metric relations, the round trip through
            % the other frame, and the near-threshold quantities of stratum 1 within 10^(+-1.6) of
            % their thresholds (nearTarget draws threshold*10^(+-1.5); tune converges to 1e-3).
            S = 'nuga.validations.SpacesAccuracyEvaluator';
            DM = @nuga.validations.DDMatrix.fromReal;
            configs = nuga.validations.OracleCommon.getWittConfigurations(2, 4);
            t0 = tic;
            count = 0;
            for spec = {{'Euclidean', 2}, {'Minkowski', 2}, {'Lorentzian Witt(1,2)', 3}}
                e = evaluatorFor(configs, spec{1}{1}, spec{1}{2}, 6);
                n = e.Dimensions;
                tol = e.Tol;
                for trial = 0:5
                    [stratum, ~, homeFrame] = e.trialLayout(trial);
                    label = sprintf('%s trial %d (stratum %d, home %s)', e.ConfigurationName, trial, stratum, homeFrame.Name);
                    x = e.generate(nuga.validations.CsRandom(e.trialSeed(trial)), homeFrame, stratum);
                    count = count + 1;
                    m = homeFrame.Metric;
                    mu = homeFrame.MetricEntryScale;
                    names = fieldnames(nuga.validations.SpacesAccuracyEvaluator.KINDS);
                    tc.verifyTrue(all(cellfun(@(f) isprop(x, f), names)), [label ' fields']);
                    for f = {'U', 'V', 'Nullish', 'EuclideanNormal', 'PlaneU', 'PlaneV', 'FrameWeights'}
                        tc.verifySize(x.(f{1}), [n, 1], [label ' ' f{1}]);
                    end
                    for f = {'FrameA', 'FrameB', 'Coefficients', 'Generator', 'Rotor', 'Reflections', 'Dense', ...
                            'TestIsometry', 'TestSkew', 'Similarity', 'Orthogonal', 'SimpleBivector'}
                        tc.verifySize(x.(f{1}), [n, n], [label ' ' f{1}]);
                    end
                    tc.verifySize(x.Columns, [n, min(n, 3)], [label ' Columns']);
                    k = size(x.SubA, 2);
                    tc.verifyTrue(k >= 1 && k <= max(1, n - 1) && isequal(size(x.SubB), [n, k]) ...
                        && isequal(size(x.SubWeights), [k, 1]), [label ' sub frames']);
                    tc.verifyTrue(all(x.FrameWeights >= 0.5 & x.FrameWeights < 2.0), [label ' weights']);
                    tc.verifyTrue(size(x.TestBasis, 2) >= 1 && size(x.TestBasis, 2) <= n ...
                        && size(x.TestEuclideanBasis, 2) >= 1 && size(x.TestEuclideanBasis, 2) <= n, [label ' bases']);
                    tc.verifyEqual(numel(x.Plucker), nchoosek(n, x.PluckerGrade), [label ' Plucker count']);
                    tc.verifyTrue(x.Index >= 1 && x.Index <= n && x.Index2 >= 1 && x.Index2 <= n && x.Index ~= x.Index2, ...
                        [label ' indices']);
                    tc.verifyTrue(x.RandomGrade >= 0 && x.RandomGrade <= n && x.RandomReflections >= 1 ...
                        && x.RandomReflections <= n && x.ReflectionCount >= 1 && x.ReflectionCount <= n + 1 ...
                        && x.Seed >= 0 && x.Seed < 2 ^ 31 && x.Stratum == stratum, [label ' counts']);
                    tc.verifyEqual(x.Coefficients, -x.Coefficients.', [label ' skew coefficients']);
                    tc.verifyEqual(x.SimpleBivector, -x.SimpleBivector.', [label ' skew simple bivector']);
                    tc.verifyEqual(x.Orthogonal.' * x.Orthogonal, eye(n), 'AbsTol', 1e-14, [label ' orthogonal']);
                    tc.verifyEqual(x.Generator, x.Coefficients * m.toReal(), 'AbsTol', 1e-15, [label ' generator']);
                    tc.verifyLessThan(feval([S '.gramQuantity'], m, mu, DM(x.Rotor), +1.0), 1e-13, [label ' rotor isometry']);
                    if stratum ~= 1
                        tc.verifyLessThan(feval([S '.gramQuantity'], m, mu, DM(x.Reflections), +1.0), 1e-12, ...
                            [label ' reflection product isometry']);
                    end
                    % round trip through the other frame (identity in DD up to 1e-32)
                    if homeFrame == e.WittFrame
                        other = e.CanonicalFrame;
                    else
                        other = e.WittFrame;
                    end
                    p = e.toProblem(x, homeFrame);
                    back = e.round(e.transport(e.transport(p, homeFrame, other), other, homeFrame));
                    for f = names.'
                        a = double(x.(f{1}));
                        b = double(back.(f{1}));
                        tc.verifyLessThanOrEqual(max(abs(a(:) - b(:))), 4 * eps(max(abs(a(:)))) + realmin, ...
                            [label ' round trip ' f{1}]);
                    end
                    if stratum == 1
                        window = @(q, t, what) tc.verifyTrue(q >= t * 10 ^ -1.6 && q <= t * 10 ^ 1.6, ...
                            sprintf('%s near-threshold %s: %.3g vs threshold %.3g', label, what, q, t));
                        window(feval([S '.gramQuantity'], m, mu, DM(x.TestIsometry), +1.0), tol.MetricCheck, 'isometry');
                        window(feval([S '.skewQuantity'], m, DM(x.TestSkew)), tol.Zero, 'skew');
                        window(feval([S '.columnGramQuantity'], m, mu, DM(x.TestBasis), ~x.TestBasisStrict), ...
                            tol.MetricCheck, 'basis');
                        window(feval([S '.columnGramQuantity'], nuga.validations.DDMatrix.identity(n), 1.0, ...
                            DM(x.TestEuclideanBasis), false), tol.MetricCheck, 'Euclidean basis');
                        window(feval([S '.similarityQuantity'], m, mu, DM(x.Similarity)), tol.MetricCheck, 'similarity');
                        v = nuga.validations.DDMatrix.fromVector(x.Nullish);
                        if e.IsIndefinite
                            ratio = abs(double(nuga.validations.OracleCommon.normSq(m, v))) / (mu * v.Norm ^ 2);
                            window(ratio, tol.Equivalence, 'null ratio');
                        else
                            window(v.Norm, tol.Zero, 'null size');
                        end
                    end
                end
            end
            fprintf('\ngeneration: %d trials generated and checked in %.1f s\n', count, toc(t0));
        end
    end

    % =============================================================================================
    %  Row names and random runs
    % =============================================================================================
    methods (Test)
        function rowNames(tc)
            configs = nuga.validations.OracleCommon.getWittConfigurations(tc.J.run_settings.min, tc.J.run_settings.max);
            runs = asCell(tc.J.runs);
            tc.verifyEqual(numel(configs), numel(runs), 'configuration count');
            for k = 1:min(numel(configs), numel(runs))
                e = nuga.validations.SpacesAccuracyEvaluator(configs(k).Space, configs(k).Name, 1, 42);
                x = runs{k};
                tc.verifyEqual(e.ConfigurationName, x.configuration, 'configuration');
                tc.verifyEqual(cellfun(@(c) c.Name, e.Contestants, 'UniformOutput', false), reshape(x.contestants, 1, []), ...
                    [x.configuration ' contestants']);
                tc.verifyEqual(cellfun(@(o) o.Name, e.Catalog, 'UniformOutput', false), reshape(x.operations, 1, []), ...
                    [x.configuration ' operations']);
                tc.verifyEqual(cellfun(@(o) o.Group, e.Catalog, 'UniformOutput', false), reshape(x.groups, 1, []), ...
                    [x.configuration ' groups']);
                tc.verifyEqual(cellfun(@(o) o.Kind.Value, e.Catalog, 'UniformOutput', false), reshape(x.kinds, 1, []), ...
                    [x.configuration ' kinds']);
                tc.verifyEqual(reshape(e.StartupNotes, 1, []), reshape(asCellText(x.startup_notes), 1, []), ...
                    [x.configuration ' startup notes']);
                if x.ran
                    rows = asCell(x.rows);
                    names = cellfun(@(r) [r.operation ' / ' r.contestant], rows, 'UniformOutput', false);
                    mine = {};
                    for o = 1:numel(e.Catalog)
                        for c = 1:numel(e.Contestants)
                            mine{end + 1} = [e.Catalog{o}.Name ' / ' e.Contestants{c}.Name]; %#ok<AGROW>
                        end
                    end
                    tc.verifyEqual(mine, reshape(names, 1, []), [x.configuration ' row names']);
                end
            end
        end

        function oracleRuns(tc)
            % The CLI path: runFullBenchmarks over getWittConfigurations(2, 2) with a CSV file.
            csv = [tempname, '.csv'];
            cleanup = onCleanup(@() deleteIfExists(csv));
            t0 = tic;
            evaluators = nuga.validations.SpacesAccuracyEvaluator.runFullBenchmarks(tc.RUN_TRIALS, 42, 2, 2, csv, ...
                @(s) []);
            seconds = toc(t0);
            fprintf('\nrunFullBenchmarks n = 2: %d configurations x %d trials in %.1f s (%.2f s/trial)\n', ...
                numel(evaluators), tc.RUN_TRIALS, seconds, seconds / (numel(evaluators) * tc.RUN_TRIALS));

            % CSV: header + one row per operation, contestant and stratum ('all' first) for each configuration
            csvLines = splitlines(strtrim(fileread(csv)));
            expectedRows = 1;
            for k = 1:numel(evaluators)
                expectedRows = expectedRows + numel(evaluators{k}.Catalog) * numel(evaluators{k}.Contestants) * 4;
            end
            tc.verifyEqual(numel(csvLines), expectedRows, 'CSV rows');
            tc.verifyTrue(startsWith(csvLines{1}, 'evaluator,configuration,dimensions,operation'), 'CSV header');
            tc.verifyTrue(startsWith(csvLines{2}, 'Spaces,"Euclidean (2,0)",2,GetMetricMatrix'), 'CSV first row');
            % report, startup notes, coverage and the CLI line
            evaluators{1}.Out = @(s) fprintf('%s\n', s);
            report = evalc('evaluators{1}.printReport()');
            tc.verifyTrue(contains(report, sprintf('=== Spaces accuracy [Euclidean (2,0)] n=2, %d trial', tc.RUN_TRIALS)), ...
                'report header');
            tc.verifyTrue(contains(report, 'Summary of significant paired results'), 'report summary');
            minkowski = evaluators{3};
            minkowski.Out = @(s) [];
            tc.verifyEqual(numel(minkowski.StartupNotes), 1, 'Minkowski startup note');
            coverage = evalc('evaluators{1}.printCoverage()');
            tc.verifyTrue(contains(coverage, '--- API coverage of Spaces:') && contains(coverage, 'by 125 operations'), ...
                'coverage');
            fprintf('%s', coverage);
            bad = -1;
            cliText = evalc('bad = nuga.validations.SpacesAccuracyEvaluator.cli(''Min'', 3, ''Max'', 2, ''Trials'', 1);');
            tc.verifyEqual(strtrim(cliText), 'spaces-oracle: 0 unexpected failures', 'cli line');
            tc.verifyEqual(bad, 0, 'cli count');

            runs = asCell(tc.J.runs);
            ratios = [];
            labels = {};
            for k = 1:numel(evaluators)
                e = evaluators{k};
                x = runs{cellfun(@(r) strcmp(r.configuration, e.ConfigurationName) && r.ran, runs)};
                tc.verifyEqual(e.GenerationFailures, double(x.generation_failures), [x.configuration ' generation failures']);
                rows = asCell(x.rows);
                r = 0;
                for o = 1:numel(e.Catalog)
                    for c = 1:numel(e.Contestants)
                        r = r + 1;
                        xr = rows{r};
                        label = sprintf('%s: %s / %s', x.configuration, xr.operation, xr.contestant);
                        s = nuga.validations.AccuracyEvaluatorBase.summarize(e.Records{o, c});
                        if xr.passed
                            tc.verifyEqual(s.Failures, 0, sprintf('%s passes in Python, fails in MATLAB: %s', label, ...
                                txt(s.WorstDetail)));
                        end
                        if double(xr.oracle_failure) == 0
                            tc.verifyEqual(s.OracleFailure, 0, sprintf('%s oracle failures: %s', label, ...
                                txt(firstDetail(e.Records{o, c}))));
                        end
                        if s.Count > 0
                            tc.verifyGreaterThan(double(xr.count), 0, [label ' applies in MATLAB only']);
                        end
                        % One-sided: Python's maximum covers 12 trials of every stratum and home frame,
                        % MATLAB's RUN_TRIALS trials of other random inputs.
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
            if ~isempty(ratios)
                [~, worst] = max(ratios);
                fprintf(['\noracleRuns: %d rows above the noise level; log10(MATLAB/Python) of the maximum normalised ', ...
                    'error (floored at 1): median %.2f, largest %.2f (%s)\n'], numel(ratios), median(ratios), ...
                    ratios(worst), labels{worst});
            end
        end
    end

    % =============================================================================================
    %  Helpers
    % =============================================================================================
    methods (Access = private)
        function near(tc, actual, expected, label)
            % A double computed from DD values: equal to rounding (zero stays zero).
            e = num(expected);
            if isfinite(e) && e ~= 0
                tc.verifyEqual(actual, e, 'RelTol', 1e-12, label);
            elseif isfinite(e)
                tc.verifyLessThanOrEqual(abs(actual), 1e-25, label);
            else
                tc.verifyEqual(actual, e, label);
            end
        end

        function worst = ddNear(tc, actual, expected, label, tol, scaleFloor)
            % actual: sym or DDMatrix; expected: decimal string or {rows, cols, data}; relative to max(|expected|, scaleFloor).
            if nargin < 5 || isempty(tol)
                tol = tc.DD_TOL;
            end
            if nargin < 6
                scaleFloor = 0;
            end
            worst = 0;
            if isa(actual, 'nuga.validations.DDMatrix')
                actual = actual.A;
            end
            if isstruct(expected)
                e = ddmat(expected);
            else
                e = parseDD(expected);
            end
            tc.verifyEqual(size(actual), size(e), [label ' (size)']);
            if ~isequal(size(actual), size(e)) || isempty(e)
                return;
            end
            ed = double(e);
            if ~all(isfinite(ed(:)))
                tc.verifyEqual(double(actual), ed, label);
                return;
            end
            scale = max([abs(ed(:)); scaleFloor; 1e-300]);
            worst = double(max(abs(actual(:) - e(:)))) / scale;
            tc.verifyLessThanOrEqual(worst, tol, sprintf('%s: relative difference %.3e', label, worst));
        end

        function score(tc, s, expected, label)
            pe = num(expected.error);
            if isfinite(pe) && abs(pe) > 1e-25
                tc.verifyEqual(s.Error, pe, 'RelTol', 1e-10, [label ' error']);
            elseif isfinite(pe)
                tc.verifyLessThanOrEqual(abs(s.Error), 1e-25, [label ' error']);
            else
                tc.verifyEqual(s.Error, pe, [label ' error']);
            end
            if isempty(expected.structural)
                tc.verifyEmpty(s.Structural, [label ' structural']);
            else
                tc.verifyEqual(s.Structural, expected.structural, [label ' structural']);
            end
            tc.verifyEqual(s.Ambiguous, logical(expected.ambiguous), [label ' ambiguous']);
        end

        function compareInput(tc, rounded, expected, label)
            names = fieldnames(expected);
            for k = 1:numel(names)
                v = expected.(names{k});
                got = rounded.(names{k});
                if isstruct(v)
                    want = mat(v);
                else
                    want = num(v);
                end
                if any(strcmp(names{k}, {'Index', 'Index2'}))
                    want = want + 1;   % 1-based in MATLAB
                end
                tc.verifyEqual(size(got), size(want), sprintf('%s input %s size', label, names{k}));
                if isequal(size(got), size(want)) && ~isempty(want)
                    % one ulp: rounding ties of the Hadamard transport (see fixedProblems)
                    tc.verifyLessThanOrEqual(abs(double(got) - want), eps(abs(want)) + realmin, ...
                        sprintf('%s input %s', label, names{k}));
                end
            end
        end

        function compareBlade(tc, b, x, label)
            tc.verifyEqual(nuga.validations.Harness.shortName(b), 'BladeValue', [label ' type']);
            tc.verifyEqual([b.Dimensions, b.Grade], double([x.dimensions, x.grade]), [label ' dimensions and grade']);
            tc.verifyEqual(b.Unoriented, logical(x.unoriented), [label ' unoriented']);
            tc.ddNear(b.Plucker, struct('rows', numel(x.plucker), 'cols', 1, 'data', {x.plucker}), [label ' plucker']);
        end

        function worst = compareTruth(tc, truth, x, opName, label, scaleHint) %#ok<INUSL>
            % A truth value against Python's (worst relative difference of its DD numbers).
            %   scaleHint: the magnitude of the terms the oracle formula sums (DD rounding is relative to
            %   it, not to a cancelled result); for eigenvalues max(1, |A|_F), since the refined DD
            %   eigenvalues carry kappa*|A|*1e-32 (precision 106 bits in Python, 34 digits here).
            if nargin < 6 || isempty(scaleHint)
                scaleHint = 0;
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
            switch x.type
                case 'MatrixValue'
                    floorScale = max([truth.NaturalScale, scaleHint, 0]);
                    worst = tc.ddNear(truth.Matrix, x.matrix, [label ' truth matrix'], tc.TRUTH_TOL, floorScale);
                    tc.verifyEqual(truth.NaturalScale, num(x.scale), 'RelTol', 1e-12, [label ' natural scale']);
                case 'ScalarValue'
                    e = parseDD(x.value{1}) + 1i * parseDD(x.value{2});
                    ed = double(e);
                    if all(isfinite([real(ed), imag(ed)]))
                        scale = max([abs(ed), truth.NaturalScale, scaleHint, 1e-300]);
                        worst = double(abs(truth.Value - e)) / scale;
                        if scale < 1e-200
                            worst = double(abs(truth.Value - e));
                        end
                        tc.verifyLessThanOrEqual(worst, tc.TRUTH_TOL, sprintf('%s truth scalar (%.3e)', label, worst));
                    else
                        tc.verifyEqual(double(truth.Value), ed, [label ' truth scalar']);
                    end
                    tc.verifyEqual(truth.NaturalScale, num(x.scale), 'RelTol', 1e-12, [label ' natural scale']);
                case 'DecisionValue'
                    tc.verifyEqual(truth.Value, logical(x.value), [label ' decision']);
                    tc.verifyEqual(truth.Quantity, num(x.quantity), 'RelTol', 1e-10, 'AbsTol', 1e-25, [label ' quantity']);
                    tc.verifyEqual(truth.Threshold, num(x.threshold), [label ' threshold']);
                    tc.verifyEqual(truth.Ambiguous, logical(x.ambiguous), [label ' ambiguous']);
                case 'StorageValue'
                    tc.verifyEqual(truth.Data, nums(x.data), [label ' storage']);
                case 'UndefinedValue'
                    tc.verifyEqual(truth.Reason, x.reason, [label ' reason']);
                    tc.verifyEqual(truth.Ambiguous, logical(x.ambiguous), [label ' ambiguous']);
                case 'BladeValue'
                    tc.compareBlade(truth, x, label);
                    worst = tc.ddNear(truth.Plucker, struct('rows', numel(x.plucker), 'cols', 1, 'data', {x.plucker}), ...
                        [label ' plucker'], tc.TRUTH_TOL);
                case 'BladeListValue'
                    items = asCell(x.items);
                    tc.verifyEqual(numel(truth.Items), numel(items), [label ' blade count']);
                    for t = 1:min(numel(items), numel(truth.Items))
                        tc.compareBlade(truth.Items{t}, items{t}, sprintf('%s blade %d', label, t));
                    end
                case 'SpanValue'
                    tc.verifyEqual(truth.IsZeroBlade, logical(x.is_zero), [label ' zero blade']);
                    worst = tc.ddNear(truth.Basis, x.basis, [label ' span basis'], tc.TRUTH_TOL, 1.0);
                case 'EigenSetValue'
                    entries = asCell(x.entries);
                    tc.verifyEqual(numel(truth.Entries), numel(entries), [label ' eigenvalue count']);
                    for t = 1:min(numel(entries), numel(truth.Entries))
                        mine = truth.Entries{t};
                        xe = entries{t};
                        lam = parseDD(xe.lam{1}) + 1i * parseDD(xe.lam{2});
                        d = double(abs(mine.Lam - lam)) / max([1.0, double(abs(lam)), scaleHint]);
                        worst = max(worst, d);
                        tc.verifyLessThanOrEqual(d, tc.TRUTH_TOL, sprintf('%s eigenvalue %d (%.3e)', label, t, d));
                        tc.verifyEqual(mine.Ambiguous, logical(xe.ambiguous), sprintf('%s eigenvalue %d ambiguous', label, t));
                        basis = nuga.validations.DDMatrix(ddmat(xe.basis));
                        tc.verifyEqual(mine.Basis.Columns, basis.Columns, sprintf('%s eigenspace %d dimension', label, t));
                        if mine.Basis.Columns == basis.Columns && basis.Columns > 0
                            sd = nuga.validations.DDMatrix.spanDistance(mine.Basis, basis);
                            tc.verifyLessThanOrEqual(sd, 1e-25 * max(1.0, scaleHint), sprintf('%s eigenspace %d span (%.3e)', ...
                                label, t, sd));
                        end
                    end
                case 'LogarithmValue'
                    if isempty(x.target)
                        tc.verifyEmpty(truth.Target, [label ' logarithm target None']);
                    else
                        tc.verifyNotEmpty(truth.Target, [label ' logarithm target']);
                        if ~isempty(truth.Target)
                            worst = tc.ddNear(truth.Target, x.target, [label ' logarithm target'], tc.TRUTH_TOL);
                        end
                    end
                    tc.verifyEqual(~isempty(truth.ToGenerator), logical(x.to_generator), [label ' logarithm to generator']);
                case 'ResidualValue'
                    tc.verifyEqual(truth.Description, x.description, [label ' description']);
                    tc.verifyEqual(truth.Kappa, num(x.kappa), 'RelTol', 1e-10, [label ' kappa']);
                case 'TextValue'
                    tc.verifyEqual(truth.Text, x.text, [label ' text']);
            end
        end
    end
end

% =================================================================================================
function tf = seedsAgree(a, pySeeds)
% False only when the eigen oracle may legitimately start elsewhere than Python's: MATLAB's eig of a
% and numpy's eigvals (both sorted by real, then imaginary part) differ by more than
% EigenOracle.CLUSTER_TOLERANCE*max(1, |z|) + 10*kappa*eps*|A|_F (LAPACK's backward error) AND some
% eigenvalue is undetermined in doubles (kappa*eps > 1e-8; kappa = 1/|w'v| of unit eigenvectors).
[v, d, w] = eig(a);
mine = diag(d);
kappa = zeros(size(mine));
for k = 1:numel(mine)
    kappa(k) = norm(w(:, k)) * norm(v(:, k)) / abs(w(:, k)' * v(:, k));
end
[~, order] = sortrows([real(mine), imag(mine)]);
mine = mine(order);
kappa = kappa(order);
if isnumeric(pySeeds)     % jsondecode: a k x 2 matrix of [re, im] rows
    py = complex(double(pySeeds(:, 1)), double(pySeeds(:, 2)));
else                        % a cell of [re, im] pairs (non-finite parts are strings)
    py = cellfun(@(z) num(pairItem(z, 1)) + 1i * num(pairItem(z, 2)), asCell(pySeeds));
end
py = py(:);
undetermined = ~isfinite(kappa) | kappa * eps > 1e-8;
backward = 10 * eps * kappa * norm(a, 'fro');
backward(undetermined) = 0;
same = numel(mine) == numel(py) && all(abs(mine - py) <= ...
    nuga.validations.EigenOracle.CLUSTER_TOLERANCE * max(1.0, abs(py)) + backward);
tf = same || ~any(undetermined);
end

function v = pairItem(z, k)
if iscell(z)
    v = z{k};
else
    v = z(k);
end
end

function s = termScale(name, p)
% The magnitude of the terms an oracle formula sums, for the truths that cancel them (0 elsewhere):
% sigma = <A'MA, M> / |M|^2 and tr(M^-1 A'MA) / n sum products of size mu*|A|_F^2.
s = 0;
if startsWith(name, {'GetSimilarityMapRatio (σ)', 'GetEuclideanSimilarityMapRatio (σ)', 'EstimateSimilarityScaleSquared'})
    a = similarityInput(name, p);
    s = p.Mu * a.Norm ^ 2;
elseif startsWith(name, 'EstimateSimilarityScale ')
    a = similarityInput(name, p);
    s = sqrt(p.Mu) * a.Norm;
end
end

function a = similarityInput(name, p)
if contains(name, 'dense map')
    a = p.Dense;
else
    a = p.Similarity;
end
end

function e = evaluatorFor(configs, name, n, trials)
k = find(arrayfun(@(c) strcmp(c.Name, name) && c.Space.Dimensions == n, configs), 1);
e = nuga.validations.SpacesAccuracyEvaluator(configs(k).Space, name, trials, 42);
end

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
% A JSON array of strings as a cell array of char (empty: 1 x 0).
if isempty(x)
    c = cell(1, 0);
elseif ischar(x)
    c = {x};
else
    c = reshape(cellstr(x), 1, []);
end
end

function p = problemOf(values)
% The input ProblemRecord of a spaces trial from Python's values (doubles); Index and Index2 become 1-based.
names = fieldnames(values);
s = struct();
for k = 1:numel(names)
    v = values.(names{k});
    if isstruct(v)
        s.(names{k}) = mat(v);
    else
        s.(names{k}) = num(v);
    end
end
s.Index = s.Index + 1;
s.Index2 = s.Index2 + 1;
s.TestBasisStrict = logical(s.TestBasisStrict);
p = nuga.validations.ProblemRecord(nuga.validations.SpacesAccuracyEvaluator.KINDS, s, [], [], ...
    nuga.validations.SpacesAccuracyEvaluator.VECTORS);
end

function s = txt(x)
% Text of a value that may be [] (Python None).
if isempty(x)
    s = '';
else
    s = char(string(x));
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
