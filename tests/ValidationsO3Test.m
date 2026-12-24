classdef ValidationsO3Test < matlab.unittest.TestCase
    %VALIDATIONSO3TEST The subspace oracle against NuGApy (tools/reference/gen_validations_o3.py).
    %   Covers nuga.validations.SubspacesAccuracyEvaluator, KVector and SubspaceTolerances
    %   (validations/subspaces_oracle.py). Needs the Symbolic Math Toolbox.
    %
    %   Module functions on explicit inputs: DD values to 1e-28 relative (Python: 106-bit mpmath,
    %   MATLAB: 34-digit vpa); singular vectors, join, meet and the Karcher mean by their spans.
    %   The catalog on trial inputs drawn by Python (no perturbations): every truth in both
    %   frames (DD values to TRUTH_TOL relative, blades by their Plucker coordinates, spans by
    %   the span distance) and every contestant's outcome and algorithmic error.
    %   Random runs: MATLAB's random streams differ from NumPy's, so the oracle runs are compared
    %   row by row: the same (operation, contestant) rows in the same order for every
    %   configuration of getWittConfigurations(2, 4), and, for the n = 2 configurations run
    %   through runFullBenchmarks (the CLI path, with a CSV file) with RUN_TRIALS trials plus
    %   RUN_EXTRA with RUN_EXTRA_TRIALS trials, every row that passes in Python (RUN_TRIALS = 12
    %   in gen_validations_o3.py) passes in MATLAB. A failure Python shows for the same operation
    %   in another configuration (a library failure mode that depends on the random draw, e.g.
    %   GaExp overflowing a wide-range weight) is reported, not counted.
    %
    %   Time. A trial costs 13 to 23 s of vpa arithmetic (n = 2..3), mostly the harness's
    %   Plucker comparisons; the fixed problems check FIXED_TRIALS (set the environment variable
    %   NUGA_O3_ALL=1 to check every trial of the data file, about 170 s more).

    properties
        J       % decoded reference data
        OldDigits
    end

    properties (Constant)
        FIXED_TRIALS = {'Euclidean (3,0)', 8; 'Minkowski (2,1)', [11, 13]; 'Split Witt(1,1) (1,1)', [12, 16]}
        RUN_TRIALS = 1
        RUN_EXTRA = {'Minkowski (1,1)'}     % run besides runFullBenchmarks, with RUN_EXTRA_TRIALS trials
        RUN_EXTRA_TRIALS = 3
        DD_TOL = 1e-28          % explicit DD inputs
        TRUTH_TOL = 1e-26       % catalog truths
        DECADES = 1.5           % allowed |log10(MATLAB / Python)| of a contestant's algorithmic error
        ERROR_FLOOR = 1e-16     % algorithmic errors below this are rounding level on both sides
        RUN_DECADES = 3         % allowed log10(MATLAB / Python) of the maximum normalised errors
        NOISE = 1.0             % normalised maxima below this on both sides are rounding level
    end

    methods (TestClassSetup)
        function setup(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.J = jsondecode(fileread(fullfile(here, 'data_validations_o3.json')));
            tc.OldDigits = digits;
            digits(nuga.validations.DD.DIGITS);
            tc.addTeardown(@() digits(tc.OldDigits));
        end
    end

    % =============================================================================================
    %  Module functions and KVector
    % =============================================================================================
    methods (Test)
        function kvectorAlgebra(tc)
            m = tc.J.module;
            E = @(name) str2func(['nuga.validations.SubspacesAccuracyEvaluator.' name]);
            layout = E('layout');
            for k = 1:numel(m.layout)
                x = m.layout(k);
                [masks, index] = layout(x.n, x.k);
                tc.verifyEqual(masks, reshape(double(x.masks), 1, []), sprintf('layout(%d, %d)', x.n, x.k));
                tc.verifyEqual(index(masks + 1), 1:numel(masks), sprintf('layout(%d, %d) index', x.n, x.k));
                [masks2, index2] = nuga.validations.KVector.layout(x.n, x.k);
                tc.verifyEqual({masks2, index2}, {masks, index}, 'KVector.layout');
            end
            rs = E('reverseSign');
            tc.verifyEqual(arrayfun(rs, 0:6), reshape(double(m.reverse_sign), 1, []), 'reverseSign');
            tc.verifyEqual({nuga.validations.SubspacesAccuracyEvaluator.FULL, nuga.validations.SubspacesAccuracyEvaluator.EXACT_LOSS, ...
                nuga.validations.SubspacesAccuracyEvaluator.UNDECIDED}, reshape(m.constants, 1, []), 'constants');
            D = @nuga.validations.DDMatrix.fromReal;
            dd = @nuga.validations.DD.dd;
            KV = 'nuga.validations.KVector'; %#ok<NASGU>
            db = D(mat(m.basis));
            db3 = D(mat(m.basis3));
            dc = D(mat(m.covector));
            dm = D(mat(m.metric));
            basis = mat(m.basis);
            basis3 = mat(m.basis3);
            kv = m.kvector;
            a = nuga.validations.KVector.of(db, 1.5);
            b = nuga.validations.KVector.of(D(basis3(:, 1:2)), dd(-0.75));
            tc.kvNear(a, kv.of, 'of');
            tc.kvNear(nuga.validations.KVector.of(db3, -2.0), kv.of3, 'of (grade 3)');
            tc.kvNear(nuga.validations.KVector.scalar(4, 0.3), kv.scalar, 'scalar');
            tc.kvNear(nuga.validations.KVector.zero(4, 2), kv.zero, 'zero');
            tc.kvNear(a.scale(dd(1) / 3), kv.scale, 'scale');
            tc.kvNear(a.add(b), kv.add, 'add');
            tc.kvNear(a.add(b, -1), kv.subtract, 'add (subtract)');
            tc.verifyEqual(a.Norm, num(kv.norm), 'RelTol', 1e-15, 'Norm');
            tc.kvNear(a.contract(dc), kv.contract, 'contract');
            tc.kvNear(nuga.validations.KVector.of(db3, 0.5).contract(dm * dc), kv.contract3, 'contract (grade 3)');
            tc.kvNear(nuga.validations.KVector.of(dc, 2.0).contract(dc), kv.contract1, 'contract (grade 1)');
            tc.kvNear(nuga.validations.KVector.scalar(4, 2.0).contract(dc), kv.contract0, 'contract (grade 0)');
            tc.kvNear(nuga.validations.KVector.of(nuga.validations.DDMatrix(4, 0), 0.5), kv.of_empty, 'of (no column)');
            tc.kvNear(nuga.validations.KVector.of(D([basis3, basis]), 1.0), kv.of_wide, 'of (more columns than rows)');
            % mpmath's det: 0 for a minor its pivoted LU declares numerically singular
            cov = mat(m.covector);
            tc.kvNear(nuga.validations.KVector.of(D(mat(m.badly_scaled)), 1.0), kv.of_badly_scaled, 'of (badly scaled)');
            tc.kvNear(nuga.validations.KVector.of(D([basis3(:, 1:2), 1e56 * cov]), 0.5), kv.of_badly_scaled3, ...
                'of (badly scaled, grade 3)');
            tc.kvNear(nuga.validations.KVector.of(D([basis3, 1e56 * cov]), 0.5), kv.of_badly_scaled4, ...
                'of (badly scaled, full grade)');
            % the fast Plucker coordinates against OracleKernels.pluckerCoordinates
            for k = 0:4
                q = D([basis3, basis(:, 1)]);
                q = q.subColumns(1, k);
                fast = nuga.validations.KVector.pluckerOf(q, dd(0.75));
                slow = nuga.validations.OracleKernels.pluckerCoordinates(q, dd(0.75));
                tc.verifyLessThanOrEqual(double(max(abs(fast(:) - slow(:)))), 1e-30, sprintf('pluckerOf grade %d', k));
            end

            lc = E('leftContraction');
            rc = E('rightContraction');
            lce = asCell(m.left_contraction);
            rce = asCell(m.right_contraction);
            tc.kvNear(lc(dm, D(basis(:, 1)), dd(0.5), nuga.validations.KVector.of(db3, 1.25)), lce{1}, 'leftContraction 1');
            tc.kvNear(lc(dm, db, dd(-1.5), nuga.validations.KVector.of(db3, 1.25)), lce{2}, 'leftContraction 2');
            tc.kvNear(lc(dm, db3, dd(2.0), nuga.validations.KVector.of(db, 1.0)), lce{3}, 'leftContraction (grade too high)');
            tc.kvNear(rc(dm, db3, dd(1.25), db, dd(0.5)), rce{1}, 'rightContraction 1');
            tc.kvNear(rc(dm, db3, dd(1.25), D(basis(:, 1)), dd(-2.0)), rce{2}, 'rightContraction 2');
            tc.kvNear(rc(dm, db, dd(1.0), db3, dd(1.0)), rce{3}, 'rightContraction (grade too high)');
            cop = E('contractOntoPseudoscalar');
            tc.kvNear(cop(dm, db, dd(1.5)), m.contract_onto_pseudoscalar, 'contractOntoPseudoscalar');
            hd = E('hodgeDual');
            hde = asCell(m.hodge_dual);
            tc.kvNear(hd(db, dd(1.5)), hde{1}, 'hodgeDual 1');
            tc.kvNear(hd(db3, dd(-0.5)), hde{2}, 'hodgeDual 2');
            tc.kvNear(hd(nuga.validations.DDMatrix(4, 0), dd(2.0)), hde{3}, 'hodgeDual (scalar)');
        end

        function scalarAndLinearAlgebra(tc)
            m = tc.J.module;
            E = @(name) str2func(['nuga.validations.SubspacesAccuracyEvaluator.' name]);
            D = @nuga.validations.DDMatrix.fromReal;
            ir = E('imageRank');
            for k = 1:numel(m.image_rank)
                x = m.image_rank(k);
                tc.verifyEqual(ir(D(mat(x.m)), x.tol), x.kind, sprintf('imageRank #%d', k));
            end
            at = E('ddAtan2');
            for k = 1:numel(m.atan2)
                x = m.atan2(k);
                tc.ddNear(at(parseDD(x.y), parseDD(x.x)), x.value, sprintf('ddAtan2 #%d', k));
            end
            x = parseDD(m.exp_log.x);
            tc.ddNear(feval(E('ddExp'), x), m.exp_log.exp, 'ddExp');
            tc.ddNear(feval(E('ddLog'), x), m.exp_log.log, 'ddLog');
            [c, s] = feval(E('cosSin'), parseDD(m.cos_sin.x));
            tc.ddNear(c, m.cos_sin.cos, 'cosSin cos');
            tc.ddNear(s, m.cos_sin.sin, 'cosSin sin');

            svdOf = E('jacobiSvd');
            for k = 1:numel(m.svd)
                x = m.svd(k);
                a = D(mat(x.m));
                [u, sigma, v] = svdOf(a);
                label = sprintf('jacobiSvd #%d (%d x %d)', k, a.Rows, a.Columns);
                tc.ddNear(sigma, x.sigma, [label ' sigma'], 1e-28, 1);
                tc.verifyEqual([u.Rows, u.Columns, v.Rows, v.Columns, numel(sigma)], ...
                    [a.Rows, a.Columns, a.Columns, a.Columns, a.Columns], [label ' shapes']);
                % reconstruction A = U*diag(sigma)*V' and orthonormal V
                us = nuga.validations.DDMatrix.wrap(u.A * diag(sigma), a.Rows, a.Columns);
                r = us * v.transpose() - a;
                tc.verifyLessThanOrEqual(r.Norm, 1e-30, [label ' reconstruction']);
                vv = v.transpose() * v - nuga.validations.DDMatrix.identity(a.Columns);
                tc.verifyLessThanOrEqual(vv.Norm, 1e-30, [label ' V orthonormal']);
                sv = feval(E('jacobiSingularValues'), a);
                tc.ddNear(sv, x.sigma, [label ' jacobiSingularValues'], 1e-28, 1);
            end
            qa = nuga.validations.DDMatrix(ddmat(m.qa));
            qb = nuga.validations.DDMatrix(ddmat(m.qb));
            pa = E('principalAngles');
            tc.ddNear(pa(qa, qb), m.principal_angles, 'principalAngles');
            tc.ddNear(pa(qa, qa), m.principal_angles_same, 'principalAngles (same span)', 1e-28, 1);

            dets = asCell(m.determinant);
            for k = 1:numel(dets)
                tc.ddNear(feval(E('determinantOf'), D(mat(dets{k}.m))), dets{k}.value, sprintf('determinantOf #%d', k), ...
                    1e-28, 1e-300);
            end
            t = m.tol;
            tol = nuga.validations.SubspaceTolerances(num(t{1}), num(t{2}), num(t{3}), num(t{4}), num(t{5}), num(t{6}));
            tc.verifyEqual([tol.Definite, tol.Euclidean], [t{7}, t{8}], 'SubspaceTolerances flags');
            t2 = nuga.validations.SubspaceTolerances(0, 0, 0, 0, 2, 0);
            tc.verifyEqual([t2.Definite, t2.Euclidean], [true, true], 'flags of a positive definite signature');
            p = problemWithMetric(mat(m.metric), tol);
            for k = 1:numel(m.gram)
                x = m.gram(k);
                q = nuga.validations.DDMatrix(ddmat(x.q));
                label = ['gram ' x.name];
                ev = feval(E('gramEigenvalues'), p.M, q);
                tc.verifyEqual(ev, nums(x.eigenvalues), 'AbsTol', 1e-14, [label ' eigenvalues']);
                [rank, ambiguous, smallest, tau] = feval(E('gramRank'), p, q);
                tc.verifyEqual([rank, ambiguous], [double(x.rank), x.ambiguous], [label ' rank']);
                tc.verifyEqual([smallest, tau], [num(x.smallest), num(x.tau)], 'RelTol', 1e-12, 'AbsTol', 1e-15, ...
                    [label ' smallest, tau']);
                pr = feval(E('projector'), p, q);
                if isempty(x.projector)
                    tc.verifyEmpty(pr, [label ' projector']);
                else
                    tc.ddNear(pr.A, x.projector, [label ' projector']);
                end
                tc.ddNear(feval(E('gramDeterminant'), p, q), x.determinant, [label ' determinant']);
            end
        end

        function factorJoinMeetKarcher(tc)
            m = tc.J.module;
            E = @(name) str2func(['nuga.validations.SubspacesAccuracyEvaluator.' name]);
            dd = @nuga.validations.DD.dd;
            qa = nuga.validations.DDMatrix(ddmat(m.qa));
            qb = nuga.validations.DDMatrix(ddmat(m.qb));
            qa3 = nuga.validations.DDMatrix(ddmat(m.qa3));
            qc = nuga.validations.DDMatrix(ddmat(m.qc));
            ft = E('factorTruth');
            got = {ft(qa3, dd(1.5), qc, dd(0.5)), ft(qa3, dd(1.5), nuga.validations.DDMatrix(4, 0), dd(2.0)), ...
                ft(qa, dd(1.0), qa3, dd(1.0)), ft(qa3, dd(-2.0), qa3.subColumns(1, 2), nuga.validations.DD.ONE)};
            expected = asCell(m.factor);
            for k = 1:4
                if isempty(expected{k})
                    tc.verifyEmpty(got{k}, sprintf('factorTruth #%d None', k));
                else
                    tc.kvNear(got{k}, expected{k}, sprintf('factorTruth #%d', k));
                end
            end
            pairs = {qa, qb; qa3, qc; nuga.validations.DDMatrix(4, 0), nuga.validations.DDMatrix(4, 0); qa, qa};
            for k = 1:numel(m.join_meet)
                x = m.join_meet(k);
                j = feval(E('joinBasis'), pairs{k, 1}, pairs{k, 2});
                tc.spanNear(j, x.join, ['joinBasis ' x.name]);
                mm = feval(E('meetBasis'), pairs{k, 1}, pairs{k, 2});
                tc.spanNear(mm, x.meet, ['meetBasis ' x.name]);
            end
            near = nuga.validations.DDMatrix(ddmat(m.near));
            tc.spanNear(feval(E('meetBasis'), qa, near), m.meet_near, 'meetBasis (near span: ambiguous)');
            tc.spanNear(feval(E('karcherSpan'), {qa, qb, qa}), m.karcher, 'karcherSpan', 1e-26);
            tc.spanNear(feval(E('karcherSpan'), {qa.subColumns(1, 1), qb.subColumns(1, 1), qa.subColumns(1, 1)}), ...
                m.karcher_lines, 'karcherSpan (lines)', 1e-26);

            z = m.zero_blade;
            truth = feval(E('zeroBladeTruth'), 0.5);
            tc.verifyEqual(truth.Description, z.description, 'zeroBladeTruth description');
            blade = nuga.validations.BladeValue.fromBasis(nuga.validations.DDMatrix.fromReal(mat(m.basis)), dd(1e-3));
            tc.verifyEqual(truth.compare(blade).Error, num(z.error), 'RelTol', 1e-14, 'zeroBladeTruth residual');
            tc.verifyEqual(truth.compare(nuga.validations.ScalarValue(nuga.validations.DD.ONE)).Structural, z.other, ...
                'zeroBladeTruth structural');
            bt = E('bladeTruth');
            db = nuga.validations.DDMatrix.fromReal(mat(m.basis));
            got = {bt(nuga.validations.KVector.of(db, 1.5), 1.0, false), bt(nuga.validations.KVector.of(db, 1e-25), 1.0, false), ...
                bt(nuga.validations.KVector.of(db, 0.5), 1.0, true)};
            expected = asCell(m.blade_truth);
            for k = 1:3
                tc.compareTruth(got{k}, expected{k}, 'bladeTruth', sprintf('bladeTruth #%d', k));
            end
            de = E('decide');
            got = {de(true), de(false, [1e-12, 1e-10]), de(true, [0.5, 1e-10], [2e-10, 1e-10]), ...
                de(false, [Inf, 0.0], [3e-9, 1e-10]), de(true, [0.0, 1e-10])};
            expected = asCell(m.decide);
            for k = 1:numel(got)
                tc.compareTruth(got{k}, expected{k}, 'decide', sprintf('decide #%d', k));
            end
        end
    end

    % =============================================================================================
    %  The catalog on Python's trial inputs
    % =============================================================================================
    methods (Test)
        function fixedProblems(tc)
            configs = nuga.validations.OracleCommon.getWittConfigurations(2, 4);
            worstTruth = 0;
            worstLabel = '';
            ratios = [];
            outcomes = 0;
            trials = 0;
            tStart = tic;
            for ci = 1:numel(tc.J.fixed)
                fx = tc.J.fixed(ci);
                k = find(arrayfun(@(c) strcmp(c.Name, fx.name) && c.Space.Dimensions == fx.n, configs), 1);
                tConfig = tic;
                e = nuga.validations.SubspacesAccuracyEvaluator(configs(k).Space, fx.name, max([fx.trials.trial]) + 1, 42);
                e.PerturbationCount = 0;
                tc.verifyEqual(e.ConfigurationName, fx.configuration, 'configuration name');
                catalog = e.Catalog;
                contestants = e.Contestants;
                selected = tc.FIXED_TRIALS{strcmp(tc.FIXED_TRIALS(:, 1), fx.configuration), 2};
                checked = 0;
                for ti = 1:numel(fx.trials)
                    tr = fx.trials(ti);
                    if ~strcmp(getenv('NUGA_O3_ALL'), '1') && ~any(tr.trial == selected)
                        continue;
                    end
                    trials = trials + 1;
                    checked = checked + 1;
                    [stratum, home, homeFrame] = e.trialLayout(tr.trial);
                    tc.verifyEqual([stratum, home], double([tr.stratum, tr.home]), 'trial layout');
                    inp = problemOf(tr.home_input);
                    homeProblem = e.toProblem(inp, homeFrame);
                    frames = {e.WittFrame, e.CanonicalFrame};
                    for fi = 1:2
                        frame = frames{fi};
                        fr = tr.frames(fi);
                        label = sprintf('%s trial %d frame %s', fx.configuration, tr.trial, frame.Name);
                        endToEnd = e.transport(homeProblem, homeFrame, frame);
                        rounded = e.round(endToEnd);
                        tc.compareInput(rounded, fr.input, label);
                        % the contestants get Python's rounded input (ties of the Hadamard transport)
                        rounded = problemOf(fr.input);
                        algorithmic = e.toProblem(rounded, frame);
                        ft = nuga.validations.AccuracyEvaluatorBase.frameTrial(frame, rounded, algorithmic, endToEnd, {});
                        ops = asCell(fr.ops);
                        tc.verifyEqual(numel(ops), numel(catalog), [label ' operation count']);
                        for o = 1:min(numel(catalog), numel(ops))
                            op = catalog{o};
                            x = ops{o};
                            opLabel = [label ' / ' op.Name];
                            tc.verifyEqual(op.Name, x.name, [opLabel ' name']);
                            truth = e.computeTruth(op, ft);
                            tc.verifyEqual(truth.Failed, logical(x.failed), [opLabel ' oracle failed: ' txt(truth.FailureMessage)]);
                            w = tc.compareTruth(truth.Algorithmic, x.truth, op.Name, opLabel);
                            if w > worstTruth
                                worstTruth = w;
                                worstLabel = opLabel;
                            end
                            recs = asCell(x.records);
                            r = 0;
                            for c = 1:numel(contestants)
                                if isempty(recs) || contestants{c}.Frame ~= frame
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
                                tc.verifyEqual(record.Outcome.Value, xr.outcome, sprintf('%s / %s outcome (%s)', ...
                                    opLabel, xr.contestant, txt(record.Detail)));
                                if strcmp(xr.outcome, 'Accurate') && strcmp(record.Outcome.Value, 'Accurate')
                                    am = max(record.Algorithmic, tc.ERROR_FLOOR);
                                    ap = max(num(xr.algorithmic), tc.ERROR_FLOOR);
                                    ratio = log10(am / ap);
                                    ratios(end + 1) = ratio; %#ok<AGROW>
                                    tc.verifyLessThanOrEqual(abs(ratio), tc.DECADES, sprintf( ...
                                        '%s / %s algorithmic error %g vs %g', opLabel, xr.contestant, record.Algorithmic, ...
                                        num(xr.algorithmic)));
                                end
                            end
                        end
                    end
                end
                fprintf('\n  %s: %d trials in %.1f s', fx.configuration, checked, toc(tConfig));
            end
            seconds = toc(tStart);
            fprintf(['\nfixedProblems: %d trials x 2 frames, %d contestant outcomes; worst truth difference %.2e ', ...
                '(relative, %s); algorithmic error log10(MATLAB/Python) over %d accurate outcomes: worst |.| %.2f, ', ...
                'mean |.| %.2f; %.1f s (%.1f s per trial without perturbations)\n'], trials, outcomes, worstTruth, ...
                worstLabel, numel(ratios), max([abs(ratios), 0]), mean(abs(ratios)), seconds, seconds / trials);
        end
    end

    % =============================================================================================
    %  Rows and random runs
    % =============================================================================================
    methods (Test)
        function rowNames(tc)
            configs = nuga.validations.OracleCommon.getWittConfigurations(tc.J.settings.rows_min, tc.J.settings.rows_max);
            rows = tc.J.rows;
            tc.verifyEqual(numel(configs), numel(rows), 'configuration count');
            for k = 1:min(numel(configs), numel(rows))
                e = nuga.validations.SubspacesAccuracyEvaluator(configs(k).Space, configs(k).Name, 1, 42);
                x = rows(k);
                tc.verifyEqual(e.ConfigurationName, x.configuration, 'configuration');
                tc.verifyEqual(cellfun(@(c) c.Name, e.Contestants, 'UniformOutput', false), reshape(x.contestants, 1, []), ...
                    [x.configuration ' contestants']);
                catalog = e.Catalog;
                tc.verifyEqual(cellfun(@(o) o.Name, catalog, 'UniformOutput', false), reshape(x.operations, 1, []), ...
                    [x.configuration ' operations']);
                tc.verifyEqual(cellfun(@(o) o.Group, catalog, 'UniformOutput', false), reshape(x.groups, 1, []), ...
                    [x.configuration ' groups']);
                tc.verifyEqual(cellfun(@(o) o.Kind.Value, catalog, 'UniformOutput', false), reshape(x.kinds, 1, []), ...
                    [x.configuration ' kinds']);
                tc.verifyEqual(numel(e.StartupNotes), numel(x.startup_notes), [x.configuration ' startup notes']);
            end
        end

        function oracleRuns(tc)
            % The CLI path: runFullBenchmarks over getWittConfigurations(2, 2) with a CSV file.
            csv = [tempname, '.csv'];
            cleanup = onCleanup(@() deleteIfExists(csv));
            t0 = tic;
            evaluators = nuga.validations.SubspacesAccuracyEvaluator.runFullBenchmarks(tc.RUN_TRIALS, 42, 2, 2, csv, @(s) []);
            seconds = toc(t0);
            fprintf('\nrunFullBenchmarks n = 2: %d configurations x %d trials in %.1f s (%.1f s per trial)\n', ...
                numel(evaluators), tc.RUN_TRIALS, seconds, seconds / (numel(evaluators) * tc.RUN_TRIALS));
            runEvaluators = evaluators;
            configs = nuga.validations.OracleCommon.getWittConfigurations(2, 4);
            for k = 1:numel(configs)
                if any(strcmp(nuga.validations.OracleCommon.configurationNameOf(configs(k).Space, configs(k).Name), tc.RUN_EXTRA))
                    e = nuga.validations.SubspacesAccuracyEvaluator(configs(k).Space, configs(k).Name, tc.RUN_EXTRA_TRIALS, 42);
                    e.Out = @(s) [];
                    t0 = tic;
                    e.run();
                    seconds = toc(t0);
                    fprintf('%s: %d trials in %.1f s (%.1f s per trial)\n', e.ConfigurationName, tc.RUN_EXTRA_TRIALS, ...
                        seconds, seconds / tc.RUN_EXTRA_TRIALS);
                    runEvaluators{end + 1} = e; %#ok<AGROW>
                end
            end

            % CSV: header + one row per operation, contestant and stratum ('all' first) for each configuration
            lines = splitlines(strtrim(fileread(csv)));
            expectedRows = 1;
            for k = 1:numel(evaluators)
                expectedRows = expectedRows + numel(evaluators{k}.Catalog) * numel(evaluators{k}.Contestants) * 4;
            end
            tc.verifyEqual(numel(lines), expectedRows, 'CSV rows');
            tc.verifyTrue(startsWith(lines{2}, 'Subspaces,"Euclidean (2,0)",2,Shape and counts,Data,Consistency,Witt,all'), ...
                ['CSV first row: ' lines{2}]);
            evaluators{1}.Out = @(s) fprintf('%s\n', s);
            report = evalc('evaluators{1}.printReport()');
            tc.verifyTrue(contains(report, sprintf('=== Subspaces accuracy [Euclidean (2,0)] n=2, %d trials', tc.RUN_TRIALS)), ...
                'report header');
            coverage = evalc('evaluators{1}.printCoverage()');
            tc.verifyTrue(contains(coverage, '--- API coverage of Subspaces:') && contains(coverage, 'by 181 operations'), ...
                'coverage');
            fprintf('%s', coverage);
            bad = -1;
            cliText = evalc('bad = nuga.validations.SubspacesAccuracyEvaluator.cli(''Min'', 3, ''Max'', 2, ''Trials'', 1);');
            tc.verifyEqual(strtrim(cliText), 'subspaces-oracle: 0 unexpected failures', 'cli line');
            tc.verifyEqual(bad, 0, 'cli count');

            % Python's failure modes by operation (over every configuration it ran)
            known = containers.Map('KeyType', 'char', 'ValueType', 'any');
            oracleKnown = containers.Map('KeyType', 'char', 'ValueType', 'logical');
            for k = 1:numel(tc.J.runs)
                rows = asCell(tc.J.runs(k).rows);
                for r = 1:numel(rows)
                    if ~rows{r}.passed
                        details = {};
                        if isKey(known, rows{r}.operation)
                            details = known(rows{r}.operation);
                        end
                        known(rows{r}.operation) = [details, {failureKind(rows{r}.worst_detail)}];
                    end
                    if double(rows{r}.oracle_failure) > 0
                        oracleKnown(rows{r}.operation) = true;
                    end
                end
            end

            ratios = [];
            labels = {};
            tolerated = {};
            for k = 1:numel(runEvaluators)
                e = runEvaluators{k};
                x = tc.J.runs(strcmp(arrayfun(@(r) r.configuration, tc.J.runs, 'UniformOutput', false), e.ConfigurationName));
                tc.assertNumElements(x, 1, ['Python run of ' e.ConfigurationName]);
                fprintf('%s: %d generation failures in %d trials (Python: %d in %d)\n', e.ConfigurationName, ...
                    e.GenerationFailures, e.Trials, double(x.generation_failures), double(x.trials));
                rows = asCell(x.rows);
                r = 0;
                for o = 1:numel(e.Catalog)
                    for c = 1:numel(e.Contestants)
                        r = r + 1;
                        xr = rows{r};
                        label = sprintf('%s: %s / %s', x.configuration, xr.operation, xr.contestant);
                        tc.verifyEqual(sprintf('%s / %s', e.Catalog{o}.Name, e.Contestants{c}.Name), ...
                            sprintf('%s / %s', xr.operation, xr.contestant), [label ' row']);
                        s = nuga.validations.AccuracyEvaluatorBase.summarize(e.Records{o, c});
                        if xr.passed && s.Failures > 0
                            kind = failureKind(s.WorstDetail);
                            if isKey(known, xr.operation) && any(strcmp(known(xr.operation), kind))
                                tolerated{end + 1} = sprintf('%s (%s; Python fails the same way elsewhere)', label, ...
                                    s.WorstDetail); %#ok<AGROW>
                            else
                                tc.verifyEqual(s.Failures, 0, sprintf('%s passes in Python, fails in MATLAB: %s', label, ...
                                    txt(s.WorstDetail)));
                            end
                        end
                        if ~isKey(oracleKnown, xr.operation)
                            tc.verifyEqual(s.OracleFailure, 0, sprintf('%s oracle failures: %s', label, ...
                                txt(firstDetail(e.Records{o, c}))));
                        end
                        pm = num(xr.normalized_max);
                        mm = s.NormalizedMax;
                        if isfinite(pm) && isfinite(mm) && (pm > tc.NOISE || mm > tc.NOISE)
                            q = log10(max(mm, tc.NOISE) / max(pm, tc.NOISE));
                            ratios(end + 1) = q; %#ok<AGROW>
                            labels{end + 1} = label; %#ok<AGROW>
                            % one-sided: the samples differ, and Python's 12 trials can hold an outlier
                            % (Complement of a full-grade blade: sign flip, normalised error 9e15) that
                            % MATLAB's few trials do not draw
                            tc.verifyLessThanOrEqual(q, tc.RUN_DECADES, sprintf('%s normalised max %g vs %g', ...
                                label, mm, pm));
                        end
                    end
                end
            end
            for k = 1:numel(tolerated)
                fprintf('tolerated: %s\n', tolerated{k});
            end
            if ~isempty(ratios)
                [~, worst] = max(abs(ratios));
                [~, highest] = max(ratios);
                fprintf(['oracleRuns: %d rows above the noise level; log10(MATLAB/Python) of the maximum normalised ', ...
                    'error (floored at 1): median %.2f, mean |.| %.2f, largest |.| %.2f (%s), largest %.2f (%s)\n'], ...
                    numel(ratios), median(ratios), mean(abs(ratios)), ratios(worst), labels{worst}, ratios(highest), ...
                    labels{highest});
            end
        end
    end

    % =============================================================================================
    %  Helpers
    % =============================================================================================
    methods (Access = private)
        function ddNear(tc, actual, expected, label, tol, floor)
            % actual: sym or DDMatrix; expected: decimal string, cell of strings or {rows, cols, data};
            % |actual - expected| <= tol * max(max |expected|, floor).
            if nargin < 5
                tol = tc.DD_TOL;
            end
            if nargin < 6
                floor = 1e-300;
            end
            if isa(actual, 'nuga.validations.DDMatrix')
                actual = actual.A;
            end
            if isstruct(expected)
                e = ddmat(expected);
            else
                e = parseDD(expected);
                if ~isscalar(e)
                    e = reshape(e, size(actual));
                end
            end
            tc.verifyEqual(size(actual), size(e), [label ' (size)']);
            if ~isequal(size(actual), size(e)) || isempty(e)
                return;
            end
            ed = double(e);
            scale = max([abs(ed(:)); floor]);
            diff = double(max(abs(actual(:) - e(:))));
            tc.verifyLessThanOrEqual(diff, tol * scale, sprintf('%s: |diff| %.3e, scale %.3e', label, diff, scale));
        end

        function kvNear(tc, actual, expected, label)
            % A KVector against {dimensions, grade, coefficients}.
            tc.verifyEqual([actual.Dimensions, actual.Grade, actual.Count], ...
                [double(expected.dimensions), double(expected.grade), numel(expected.coefficients)], [label ' shape']);
            if actual.Count == numel(expected.coefficients) && actual.Count > 0
                tc.ddNear(actual.Coefficients, expected.coefficients, label, tc.DD_TOL, 1e-300);
            end
        end

        function spanNear(tc, actual, expected, label, tol)
            % A DDMatrix basis against {rows, cols, data} or [] by its span (spanDistance).
            if nargin < 5
                tol = 1e-28;
            end
            if isempty(expected)
                tc.verifyEmpty(actual, [label ' None']);
                return;
            end
            tc.verifyNotEmpty(actual, [label ' not None']);
            if isempty(actual)
                return;
            end
            e = nuga.validations.DDMatrix(ddmat(expected));
            tc.verifyEqual(actual.Shape, e.Shape, [label ' shape']);
            if isequal(actual.Shape, e.Shape) && e.Columns > 0
                tc.verifyLessThanOrEqual(nuga.validations.DDMatrix.spanDistance(actual, e), tol, [label ' span']);
            end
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
                tc.verifyEqual(size(got), size(want), sprintf('%s input %s size', label, names{k}));
                if isequal(size(got), size(want)) && ~isempty(want)
                    % one ulp: rounding ties of the Hadamard transport
                    tc.verifyLessThanOrEqual(abs(got - want), eps(abs(want)) + realmin, ...
                        sprintf('%s input %s', label, names{k}));
                end
            end
        end

        function worst = compareTruth(tc, truth, x, ~, label)
            % Compare an oracle value with Python's truth_data; returns the relative difference of DD values.
            worst = 0;
            if strcmp(x.type, 'None')
                tc.verifyEmpty(truth, [label ' truth None']);
                return;
            end
            tc.verifyEqual(nuga.validations.Harness.shortName(truth), x.type, [label ' truth type']);
            if ~strcmp(nuga.validations.Harness.shortName(truth), x.type)
                return;
            end
            switch x.type
                case 'MatrixValue'
                    e = ddmat(x.matrix);
                    a = truth.Matrix.A;
                    tc.verifyEqual(size(a), size(e), [label ' truth size']);
                    if isequal(size(a), size(e)) && ~isempty(e)
                        ed = double(e);
                        if all(isfinite(ed(:)))
                            scale = max([abs(ed(:)); truth.NaturalScale; 1e-300]);
                            worst = double(max(abs(a(:) - e(:)))) / scale;
                            tc.verifyLessThanOrEqual(worst, tc.TRUTH_TOL, [label ' truth matrix']);
                        else
                            tc.verifyEqual(isnan(double(a)), isnan(ed), [label ' truth NaN pattern']);
                        end
                    end
                    tc.verifyEqual(truth.NaturalScale, num(x.scale), 'RelTol', 1e-12, [label ' natural scale']);
                case 'ScalarValue'
                    e = parseDD(x.value);
                    ed = double(e);
                    if isfinite(ed)
                        scale = max([abs(ed), truth.NaturalScale, 1e-300]);
                        worst = double(abs(truth.Value - e)) / scale;
                        tc.verifyLessThanOrEqual(worst, tc.TRUTH_TOL, [label ' truth scalar']);
                    else
                        tc.verifyEqual(double(truth.Value), ed, [label ' truth scalar']);
                    end
                    tc.verifyEqual(truth.NaturalScale, num(x.scale), 'RelTol', 1e-12, [label ' natural scale']);
                case 'DecisionValue'
                    tc.verifyEqual(truth.Value, logical(x.value), [label ' decision']);
                    % 2.5e-16: Python sorts the Jacobi singular values by their doubles (stable sort), so two
                    % cosines within an ulp keep the sweep order and IsIsoclinicTo's quantity can be -8e-17
                    tc.verifyEqual(truth.Quantity, num(x.quantity), 'RelTol', 1e-10, 'AbsTol', 2.5e-16, [label ' quantity']);
                    tc.verifyEqual(truth.Threshold, num(x.threshold), 'RelTol', 1e-15, [label ' threshold']);
                    tc.verifyEqual(truth.Ambiguous, logical(x.ambiguous), [label ' ambiguous']);
                case 'StorageValue'
                    tc.verifyEqual(truth.Data, nums(x.data), [label ' storage']);
                case 'UndefinedValue'
                    tc.verifyEqual(truth.Reason, x.reason, [label ' reason']);
                    tc.verifyEqual(truth.Ambiguous, logical(x.ambiguous), [label ' reason ambiguous']);
                case 'BladeValue'
                    worst = tc.compareBlade(truth, x, label);
                case 'BladeListValue'
                    items = asCell(x.items);
                    tc.verifyEqual(numel(truth.Items), numel(items), [label ' blade count']);
                    for k = 1:min(numel(items), numel(truth.Items))
                        worst = max(worst, tc.compareBlade(truth.Items{k}, items{k}, sprintf('%s item %d', label, k)));
                    end
                case 'SpanValue'
                    tc.verifyEqual(truth.IsZeroBlade, logical(x.zero), [label ' zero span']);
                    e = nuga.validations.DDMatrix(ddmat(x.basis));
                    tc.verifyEqual(truth.Basis.Columns, e.Columns, [label ' span grade']);
                    if truth.Basis.Columns == e.Columns && e.Columns > 0
                        worst = nuga.validations.DDMatrix.spanDistance(truth.Basis, e);
                        tc.verifyLessThanOrEqual(worst, tc.TRUTH_TOL, [label ' span']);
                    end
                case 'ResidualValue'
                    tc.verifyEqual(truth.Description, x.description, [label ' residual description']);
                    tc.verifyEqual(truth.Kappa, num(x.kappa), [label ' residual kappa']);
                case 'TextValue'
                    tc.verifyEqual(truth.Text, x.text, [label ' text']);
            end
        end

        function worst = compareBlade(tc, truth, x, label)
            % Plucker coordinates relative to their norm (up to sign when unoriented).
            worst = 0;
            tc.verifyEqual([truth.Dimensions, truth.Grade, truth.Unoriented], ...
                [double(x.dimensions), double(x.grade), logical(x.unoriented)], [label ' blade shape']);
            e = parseDD(x.plucker);
            a = truth.Plucker;
            tc.verifyEqual(numel(a), numel(e), [label ' Plucker count']);
            if numel(a) ~= numel(e) || isempty(e)
                return;
            end
            scale = max([double(norm(e)); 1e-300]);
            worst = double(norm(a(:) - e(:))) / scale;
            if truth.Unoriented
                worst = min(worst, double(norm(a(:) + e(:))) / scale);
            end
            tc.verifyLessThanOrEqual(worst, tc.TRUTH_TOL, [label ' Plucker coordinates']);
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
if isempty(text)
    v = sym(zeros(0, 1));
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

function p = problemOf(values)
% The input ProblemRecord of a subspace trial from Python's values (doubles).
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
p = nuga.validations.ProblemRecord(nuga.validations.SubspacesAccuracyEvaluator.KINDS, s, [], [], ...
    nuga.validations.SubspacesAccuracyEvaluator.VECTORS);
end

function p = problemWithMetric(metric, tol)
% A problem record with only a frame (metric, identity map) and tolerances (Python _Problem).
frame = nuga.validations.OracleFrame('test', nuga.validations.DDMatrix.fromReal(metric), ...
    nuga.validations.DDMatrix.identity(size(metric, 1)));
p = nuga.validations.ProblemRecord(struct(), struct(), frame, tol, {});
end

function s = txt(x)
% Text of a value that may be [] (Python None).
if isempty(x)
    s = '';
else
    s = char(string(x));
end
end

function k = failureKind(detail)
% The kind of a failure detail: the outcome and exception type ('UnexpectedThrow: ValueError'), or the text.
detail = txt(detail);
parts = regexp(detail, '^([A-Za-z]+: [A-Za-z:]+?)(:|$)', 'tokens', 'once');
if isempty(parts)
    k = detail;
else
    k = parts{1};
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
