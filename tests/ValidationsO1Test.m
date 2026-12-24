classdef ValidationsO1Test < matlab.unittest.TestCase
    %VALIDATIONSO1TEST The double-double oracle layer against NuGApy (tools/reference/gen_validations_o1.py).
    %   Covers nuga.validations.DD / DDMatrix (dd.py), the harness classes (harness.py),
    %   AccuracyEvaluatorBase (evaluator_base.py), OracleCommon / ProblemRecord (oracle_common.py)
    %   and BivectorsAccuracyEvaluator (bivectors_oracle.py). Needs the Symbolic Math Toolbox.
    %
    %   Deterministic parts (explicit inputs): DD values to 1e-28 relative (Python: 106-bit
    %   mpmath, MATLAB: 34-digit vpa); value-class scores, texts, seeds and report cells exactly
    %   or to rounding; the bivector catalog on trial inputs drawn by Python (no perturbations):
    %   every truth in both frames to 1e-20 relative (the truths of near-singular solves carry
    %   kappa*1e-32) and every contestant's outcome.
    %   Random runs: MATLAB's random streams differ from NumPy's, so the oracle runs are compared
    %   row by row: the same (operation, contestant) rows in the same order for every
    %   configuration of getWittConfigurations(2, 4), and, for the n = 2 configurations (run
    %   through runFullBenchmarks, the CLI path, with a CSV file) and RUN_EXTRA, with RUN_TRIALS
    %   trials, every row that passes in Python passes in MATLAB, no oracle failure where Python
    %   has none, and maximum normalised errors of the same order (the log10 ratios are printed).

    properties
        J       % decoded reference data
        OldDigits
    end

    properties (Constant)
        RUN_EXTRA = {'Split Witt(2,2) (2,2)'}   % run besides the n = 2 configurations
        RUN_TRIALS = 4
        DD_TOL = 1e-28          % explicit DD inputs
        TRUTH_TOL = 1e-20       % catalog truths (kappa * 1e-32 for near-singular solves)
        DECADES = 3             % allowed |log10(MATLAB / Python)| of the maximum normalised errors
        NOISE = 1.0             % normalised maxima below this on both sides are rounding level
    end

    methods (TestClassSetup)
        function setup(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.J = jsondecode(fileread(fullfile(here, 'data_validations_o1.json')));
            tc.OldDigits = digits;
            digits(nuga.validations.DD.DIGITS);
            tc.addTeardown(@() digits(tc.OldDigits));
        end
    end

    % =============================================================================================
    %  dd.py
    % =============================================================================================
    methods (Test)
        function ddScalars(tc)
            DD = 'nuga.validations.DD'; %#ok<NASGU>
            for k = 1:numel(tc.J.dd.scalars)
                e = tc.J.dd.scalars(k);
                x = num(e.x);
                tc.ddNear(nuga.validations.DD.dd(x), e.dd, sprintf('dd(%g)', x));
                tc.ddNear(nuga.validations.DD.ddSqrt(nuga.validations.DD.dd(abs(x))), e.sqrt, sprintf('sqrt(%g)', x));
                if x ~= 0
                    tc.ddNear(nuga.validations.DD.invSqrt(nuga.validations.DD.dd(abs(x))), e.inv_sqrt, sprintf('invSqrt(%g)', x));
                end
                tc.verifyEqual(nuga.validations.DD.sign(nuga.validations.DD.dd(x)), double(e.sign), sprintf('sign(%g)', x));
                h = nuga.validations.DD.hi(nuga.validations.DD.dd(x) / 3);
                tc.verifyLessThanOrEqual(abs(h - num(e.hi)), eps(num(e.hi)), sprintf('hi(%g/3)', x));
            end
            tc.ddNear(nuga.validations.DD.PI, tc.J.dd.pi, 'PI');
            tc.ddNear(nuga.validations.OracleCommon.INV_SQRT2_DD, tc.J.dd.inv_sqrt2, 'INV_SQRT2_DD');
            tc.verifyTrue(logical(nuga.validations.DD.ZERO == 0) && logical(nuga.validations.DD.ONE == 1), 'ZERO/ONE');
            a = tc.J.dd.abs_squared;
            z = parseDD(a.re) + 1i * parseDD(a.im);
            tc.ddNear(nuga.validations.DD.absSquared(z), a.value, 'absSquared');
        end

        function ddText(tc)
            for k = 1:numel(tc.J.dd.describe)
                e = tc.J.dd.describe(k);
                z = parseDD(e.re) + 1i * parseDD(e.im);
                tc.verifyEqual(nuga.validations.DD.describe(z, e.complex), e.text, sprintf('describe #%d', k));
            end
            for k = 1:numel(tc.J.dd.nstr)
                e = tc.J.dd.nstr(k);
                tc.verifyEqual(nuga.validations.DD.nstr(parseDD(e.x), e.n), e.text, sprintf('nstr(%s, %d)', e.x, e.n));
            end
        end

        function ddMatrix(tc)
            m = tc.J.dd.matrix;
            D = @nuga.validations.DDMatrix.fromReal;
            a = D(mat(m.a));
            b = D(mat(m.b));
            dep = mat(m.dep);
            tc.ddNear(a.determinant(), m.det, 'determinant');
            tc.ddNear(a.inverse().A, m.inverse, 'inverse');
            tc.ddNear(a.solve(b).A, m.solve, 'solve');
            tc.ddNear(a * b, m.product, 'product');
            tc.ddNear(b.transpose() * a, m.transpose_product, 'transpose product');
            tc.ddNear(a.frobeniusNorm(), m.fro, 'frobeniusNorm');
            tc.verifyEqual(a.Norm, num(m.norm), 'RelTol', 1e-15, 'Norm');
            tc.verifyEqual(a.maxAbs(), num(m.max_abs), 'maxAbs');
            tc.ddNear(D(dep).orthonormalize().A, m.orthonormalize, 'orthonormalize');
            lgen = D(mat(m.c)) * D(mat(m.metric));
            tc.ddNear(nuga.validations.DDMatrix.exp(lgen).A, m.exp, 'exp');
            small = D(mat(m.c) * 0.05) * D(mat(m.metric));
            rot = nuga.validations.DDMatrix.exp(small);
            tc.ddNear(rot.A, m.rotor, 'rotor');
            tc.ddNear(nuga.validations.DDMatrix.principalLog(rot).A, m.log, 'principalLog');
            tc.verifyEqual(nuga.validations.DDMatrix.relativeDistance(D(mat(m.a) + 1e-9), a), num(m.relative_distance), ...
                'RelTol', 1e-9, 'relativeDistance');
            tc.verifyEqual(nuga.validations.DDMatrix.spanDistance(D(dep(:, 1:2)), D(dep(:, 1:2) + 1e-7 * dep(:, 3))), ...
                num(m.span_distance), 'RelTol', 1e-6, 'spanDistance');
            tc.verifyEqual(nuga.validations.DDMatrix.spanDistance(D(dep(:, 1:2)), D(dep)), Inf, 'spanDistance dims');
            tc.verifyEqual(nuga.validations.DDMatrix.containmentResidual(D(dep(:, 1:2)), D(dep(:, 3))), ...
                num(m.containment), 'RelTol', 1e-12, 'containmentResidual');
            % 0 x 0 and n x 0 conventions
            tc.verifyTrue(logical(nuga.validations.DDMatrix(0, 0).determinant() == 1), 'det of 0 x 0');
            tc.verifyEqual(nuga.validations.DDMatrix(3, 0).orthonormalize().Shape, [3, 0], 'orthonormalize n x 0');
            tc.verifyError(@() a.matmul(b.transpose()), 'nuga:ValueError', 'matmul shape');
            s = nuga.validations.DDMatrix.fromReal([1 2; 2 4]);
            tc.verifyError(@() s.solve(nuga.validations.DDMatrix.fromReal([1; 2])), 'nuga:ZeroDivisionError', 'singular solve');
            tc.verifyError(@() s.inverse(), 'nuga:ZeroDivisionError', 'singular inverse');
        end
    end

    % =============================================================================================
    %  harness.py
    % =============================================================================================
    methods (Test)
        function complexAlgebra(tc)
            for k = 1:numel(tc.J.harness.rank)
                e = tc.J.harness.rank(k);
                a = nuga.validations.DDMatrix.fromReal(mat(e.a));
                [rank, null, amb] = nuga.validations.ComplexDDAlgebra.rankAndNullspace(a.A);
                tc.verifyEqual(rank, double(e.rank), sprintf('rank #%d', k));
                tc.verifyEqual(amb, logical(e.ambiguous), sprintf('ambiguous #%d', k));
                tc.ddNear(real(null), e.nullspace, sprintf('nullspace #%d', k), 1e-25);
            end
            t = tc.J.harness.trace_of_inverse;
            a = nuga.validations.DDMatrix.fromReal(mat(t.a));
            shift = nuga.validations.DD.mpc(t.shift(1), t.shift(2));
            [singular, tr] = nuga.validations.ComplexDDAlgebra.traceOfInverse(nuga.validations.ComplexDDAlgebra.shifted(a, shift));
            tc.verifyEqual(singular, logical(t.singular), 'traceOfInverse singular');
            tc.ddNear(real(tr), t.trace{1}, 'traceOfInverse re');
            tc.ddNear(imag(tr), t.trace{2}, 'traceOfInverse im');
            singular0 = nuga.validations.ComplexDDAlgebra.traceOfInverse( ...
                nuga.validations.ComplexDDAlgebra.shifted(nuga.validations.DDMatrix(2, 2), sym(0)));
            tc.verifyEqual(singular0, logical(tc.J.harness.trace_of_inverse_singular), 'traceOfInverse of 0');
        end

        function eigenOracle(tc)
            for k = 1:numel(tc.J.harness.eigen)
                e = tc.J.harness.eigen(k);
                truths = nuga.validations.EigenOracle.analyze(nuga.validations.DDMatrix.fromReal(mat(e.a)));
                expected = asCell(e.truths);
                tc.verifyEqual(numel(truths), numel(expected), sprintf('eigen #%d count', k));
                for j = 1:min(numel(truths), numel(expected))
                    t = truths{j};
                    x = expected{j};
                    label = sprintf('eigen #%d.%d', k, j);
                    tc.ddNear(real(t.Lam), x.lam{1}, [label ' re'], 1e-25);
                    tc.ddNear(imag(t.Lam), x.lam{2}, [label ' im'], 1e-25);
                    tc.verifyEqual([t.IsReal, t.Algebraic, t.Geometric, t.Ambiguous], ...
                        [x.is_real, x.algebraic, x.geometric, x.ambiguous], [label ' flags']);
                    tc.verifyLessThan(nuga.validations.DDMatrix.spanDistance(t.Standard, ...
                        nuga.validations.DDMatrix(ddmat(x.standard))), 1e-20, [label ' standard']);
                    tc.verifyLessThan(nuga.validations.DDMatrix.spanDistance(t.Generalized, ...
                        nuga.validations.DDMatrix(ddmat(x.generalized))), 1e-20, [label ' generalized']);
                end
            end
        end

        function kernels(tc)
            h = tc.J.harness;
            tc.verifyEqual(nuga.validations.OracleKernels.subsets(4, 2), reshape(double(h.subsets), 1, []), 'subsets');
            tc.verifyEqual(nuga.validations.OracleKernels.maskIndices(13), reshape(double(h.mask_indices), 1, []) + 1, ...
                'maskIndices (1-based)');
            p = nuga.validations.OracleKernels.pluckerCoordinates(nuga.validations.DDMatrix.fromReal(mat(h.plucker.basis)), ...
                nuga.validations.DD.dd(h.plucker.weight));
            tc.ddNear(p, h.plucker.value, 'pluckerCoordinates');
            c = nuga.validations.OracleKernels.compound(nuga.validations.DDMatrix.fromReal(mat(h.compound.t)), 2);
            tc.ddNear(c.A, h.compound.value, 'compound');
        end

        function valueClasses(tc)
            v = tc.J.harness.values;
            D = @nuga.validations.DDMatrix.fromReal;
            dd = @nuga.validations.DD.dd;
            T = D([1 2; 3 4]);
            A = D([1 2 + 1e-12; 3 4]);
            MV = @nuga.validations.MatrixValue;
            SV = @nuga.validations.ScalarValue;
            tc.score(MV(T).compare(MV(A)), v.matrix, 'matrix');
            tc.score(MV(T, 10).compare(MV(A)), v.matrix_scale, 'matrix scale');
            tc.score(MV(T).compare(MV(D(ones(2, 3)))), v.matrix_shape, 'matrix shape');
            tc.score(MV(T).compare(MV(D([1 NaN; 0 1]))), v.matrix_nonfinite, 'matrix non-finite');
            tc.score(MV(T).compare(SV(dd(1))), v.matrix_type, 'matrix type');
            tc.score(MV(T).compare([]), v.matrix_none, 'matrix None');
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            tc.score(SV(dd(1) / 3).compare(SV(dd(1 / 3))), v.scalar, 'scalar');
            tc.score(SV(dd(1) / 3, 5).compare(SV(dd(0.3))), v.scalar_scale, 'scalar scale');
            tc.score(SV(nuga.validations.DD.ZERO).compare(SV(dd(1e-20))), v.scalar_zero, 'scalar zero');
            tc.score(SV(dd(1)).compare(SV(dd(Inf))), v.scalar_nonfinite, 'scalar non-finite');
            tc.score(SV(dd(Inf)).compare(SV(dd(NaN))), v.scalar_both_nonfinite, 'scalar both non-finite');
            TV = @nuga.validations.TextValue;
            tc.score(TV('abc').compare(TV('abc')), v.text_same, 'text same');
            tc.score(TV('abc').compare(TV('abd')), v.text_diff, 'text diff');
            tc.score(nuga.validations.UndefinedValue('why').compare(MV(T)), v.undefined, 'undefined');
            basis = mat(tc.J.harness.plucker.basis);
            BV = @nuga.validations.BladeValue.fromBasis;
            b1 = BV(D(basis), 1.5);
            b2 = BV(D(basis(:, [2 1])), 1.5);
            b3 = BV(D(basis(:, 1)), 1.0);
            tc.score(b1.compare(BV(D(basis + 1e-10), 1.5)), v.blade_same, 'blade same');
            tc.score(b1.compare(b2), v.blade_oriented, 'blade oriented');
            tc.score(BV(D(basis), 1.5, true).compare(b2), v.blade_unoriented, 'blade unoriented');
            tc.score(b1.compare(b3), v.blade_grade, 'blade grade');
            BL = @nuga.validations.BladeListValue;
            tc.score(BL({b1, b3}).compare(BL({b3, b1})), v.blade_list, 'blade list');
            tc.score(BL({b1, b3}).compare(BL({b3})), v.blade_list_count, 'blade list count');
            SM = @nuga.validations.SimilitudeValue;
            tc.score(SM(D(basis), dd(2)).compare(SM(D(basis * (1 + 1e-9)), dd(2 + 1e-12))), v.similitude, 'similitude');
            tc.score(SM(D(basis), dd(2)).compare(SM(D(basis(:, 1)), dd(2))), v.similitude_count, 'similitude count');
            tc.score(SM(nuga.validations.DDMatrix(4, 0), nuga.validations.DD.ZERO).compare( ...
                SM(nuga.validations.DDMatrix(4, 0), dd(-0.5))), v.similitude_zero_scale, 'similitude zero scale');
            dep = [1 0.3; 0.5 -0.2; 0.25 0.7; 1 / 3 0.1];
            SP = @nuga.validations.SpanValue;
            sp1 = SP(D(dep), false);
            sp2 = SP(D(dep + 1e-8 * [0 1; 1 0; 0 0; 1 1]), false);
            zero = SP(nuga.validations.DDMatrix(4, 0), true);
            tc.score(sp1.compare(sp2), v.span, 'span', 1e-6);
            tc.score(zero.compare(sp1), v.span_zero, 'span zero');
            tc.score(sp1.compare(zero), v.span_zero_actual, 'span zero actual');
            tc.score(sp1.compare(SP(D(dep(:, 1)), false)), v.span_grade, 'span grade');
            listScore = nuga.validations.SpanListValue({sp1, sp1}).compare(nuga.validations.SpanListValue({sp2, zero}));
            expected = v.span_list;
            expected.structural = regexprep(expected.structural, '^item (\d+)', '${num2str(str2double($1) + 1)}');
            expected.structural = ['item ', expected.structural];
            tc.score(listScore, expected, 'span list (1-based item index)');
            DV = @nuga.validations.DecisionValue;
            d1 = DV(true, 0.5, 0.25);
            actual = @nuga.validations.DecisionValue.actual;
            tc.score(d1.compare(actual(true)), v.decision_same, 'decision same');
            tc.score(d1.compare(actual(false)), v.decision_diff, 'decision diff');
            tc.verifyEqual(d1.distance(DV(true, 0.75, 0.25)), num(v.decision_distance), 'RelTol', 1e-15, 'decision distance');
            tc.verifyTrue(isnan(d1.distance(actual(true))), 'decision distance NaN');
            tc.verifyEqual(DV(false, 1.5e-7, 1e-10, true).describe(), v.decision_describe, 'decision describe');
            tc.verifyEqual(actual(true).describe(), v.decision_describe_nan, 'decision describe NaN');
            ST = @nuga.validations.StorageValue;
            st = ST([1 0 2.5]);
            tc.score(st.compare(ST([1 0 2.5])), v.storage_same, 'storage same');
            tc.score(st.compare(ST([1 -0 2.5000000000000004])), v.storage_bits, 'storage bits');
            tc.score(st.compare(ST(1)), v.storage_count, 'storage count');
            tc.verifyEqual(nuga.validations.UndefinedValue('dimension mismatch', true).describe(), v.undefined_describe, ...
                'undefined describe');
            res = @(a) nuga.validations.Score(0);
            tc.verifyEqual(nuga.validations.ResidualValue(res, 'residual', 12345.678).describe(), v.residual_describe, ...
                'residual describe');
            tc.verifyEqual(nuga.validations.ResidualValue(res, 'residual', Inf).describe(), v.residual_describe_1, ...
                'residual describe (kappa 1)');
            tc.verifyEqual(TV(repmat('x', 1, 70)).describe(), v.text_describe, 'text describe');
            tc.verifyEqual(b1.describe(), v.blade_describe, 'blade describe');
            tc.verifyEqual([sp1.describe(), ' / ', zero.describe()], v.span_describe, 'span describe');
            tc.verifyEqual(SV(dd(1) / 3).describe(), v.scalar_describe, 'scalar describe');
            tc.verifyEqual(SM(D(basis), dd(2)).describe(), v.similitude_describe, 'similitude describe');

            % eigen-based values
            EE = @nuga.validations.EigenEntry;
            mpc = @nuga.validations.DD.mpc;
            eTruth = nuga.validations.EigenSetValue({EE(mpc(1), D([1; 0; 0]), false), ...
                EE(mpc(0.5, 0.75), D([0 0; 1 0; 0 1]), true)});
            eAct = nuga.validations.EigenSetValue({EE(mpc(1 + 1e-12), D([1; 1e-9; 0]), false), ...
                EE(mpc(0.5, -0.75), D([0; 1; 0]), false)});
            eSpur = nuga.validations.EigenSetValue({EE(mpc(3), D([1; 0; 0]), false)});
            tc.score(eTruth.compare(eAct), v.eigen_set, 'eigen set', 1e-6);
            tc.score(eTruth.compare(eSpur), v.eigen_set_spurious, 'eigen set spurious');
            tc.verifyEqual(nuga.validations.EigenSetValue.eigenvalueDistance(mpc(0.5, -0.75), mpc(0.5, 0.75 + 1e-9)), ...
                num(v.eigen_distance), 'RelTol', 1e-12, 'eigenvalueDistance');
            [mt, dt] = eTruth.match(mpc(0.5, -0.75 + 1e-8));
            em = nums(v.eigen_match);
            tc.verifyEqual(mt, em(1) + 1, 'match (1-based)');
            tc.verifyEqual(dt, em(2), 'RelTol', 1e-12, 'match distance');
            inv = nuga.validations.InvariantListValue(eTruth, {D([0 0; 1 0; 0 1])}, 2, 1, false);
            tc.score(inv.compare(nuga.validations.SubspaceListValue({D([1e-9 0; 1 1; 0 1])})), v.invariant, 'invariant', 1e-9);
            tc.score(inv.compare(nuga.validations.SubspaceListValue({})), v.invariant_count, 'invariant count');
            rot = D([0 -1 0; 1 0 0; 0 0 2]);
            truths = nuga.validations.EigenOracle.analyze(rot);
            src = nuga.validations.EigenSetValue(cellfun(@(t) EE(t.Lam, t.Standard, t.Ambiguous), truths, ...
                'UniformOutput', false));
            pairTruth = nuga.validations.EigenpairTruthValue(rot, src, truths);
            P = @nuga.validations.EigenpairListValue.pair;
            pairs = [P(mpc(0, 1), D([1; 0; 0])), P(mpc(0, -1), D([0; -1; 0])), P(mpc(2 + 1e-13), D([0; 0; 1]))];
            tc.score(pairTruth.compare(nuga.validations.EigenpairListValue(pairs)), v.eigenpairs, 'eigenpairs', 1e-3);
            tc.score(pairTruth.compare(nuga.validations.EigenpairListValue([])), v.eigenpairs_count, 'eigenpairs count');
            gen = D([0 0.3; -0.3 0]);
            rotor = nuga.validations.DDMatrix.exp(gen);
            lv = nuga.validations.LogarithmValue(rotor, nuga.validations.DDMatrix.principalLog(rotor), []);
            act = MV(D([0 0.3 + 1e-12; -0.3 0]));
            tc.score(lv.compare(act), v.log_target, 'log target', 1e-9);
            tc.score(nuga.validations.LogarithmValue(rotor, [], []).compare(act), v.log_residual, 'log residual', 1e-9);
            tc.verifyEqual(lv.distance(nuga.validations.LogarithmValue(rotor, gen, [])), num(v.log_distance), ...
                'AbsTol', 1e-25, 'log distance');
        end
    end

    % =============================================================================================
    %  evaluator_base.py and oracle_common.py
    % =============================================================================================
    methods (Test)
        function baseFunctions(tc)
            B = 'nuga.validations.AccuracyEvaluatorBase'; %#ok<NASGU>
            b = tc.J.base;
            for k = 1:numel(b.mix_seed)
                e = b.mix_seed(k);
                vals = num2cell(reshape(double(e.values), 1, []));
                tc.verifyEqual(nuga.validations.AccuracyEvaluatorBase.mixSeed(vals{:}), double(e.seed), ...
                    sprintf('mixSeed #%d', k));
            end
            for k = 1:numel(b.string_hash)
                e = b.string_hash(k);
                tc.verifyEqual(nuga.validations.AccuracyEvaluatorBase.stringHash(e.text), double(e.hash), ['stringHash ' e.text]);
            end
            for k = 1:numel(b.fmt)
                e = b.fmt(k);
                tc.verifyEqual(nuga.validations.AccuracyEvaluatorBase.fmt(num(e.x)), e.text, sprintf('fmt(%g)', num(e.x)));
            end
            tc.verifyError(@() nuga.validations.AccuracyEvaluatorBase.fmt(-Inf), 'nuga:ValueError', 'fmt(-inf) raises');
            for k = 1:numel(b.quantile)
                e = b.quantile(k);
                tc.verifyEqual(nuga.validations.AccuracyEvaluatorBase.quantile(reshape(double(e.values), 1, []), e.q), ...
                    num(e.value), sprintf('quantile #%d', k));
            end
            for k = 1:numel(b.sign_test)
                e = b.sign_test(k);
                tc.verifyEqual(nuga.validations.AccuracyEvaluatorBase.signTestP(e.a, e.b), num(e.p), 'RelTol', 1e-13, ...
                    sprintf('signTestP(%d, %d)', e.a, e.b));
            end
            for k = 1:numel(b.snake)
                e = b.snake(k);
                tc.verifyEqual(nuga.validations.AccuracyEvaluatorBase.snake(e.name), e.snake, ['snake ' e.name]);
            end
            for k = 1:numel(b.repr)
                e = b.repr(k);
                tc.verifyEqual(nuga.validations.AccuracyEvaluatorBase.floatRepr(num(e.x)), e.text, ['repr ' e.text]);
            end
            recs = nuga.validations.TrialRecord.empty(1, 0);
            for k = 1:numel(b.records)
                r = b.records(k);
                recs(end + 1) = nuga.validations.TrialRecord(r.trial, r.stratum, r.home, outcomeOf(r.outcome), ...
                    num(r.algorithmic), num(r.end_to_end), num(r.floor), num(r.kappa), num(r.normalized), r.detail); %#ok<AGROW>
            end
            s = nuga.validations.AccuracyEvaluatorBase.summarize(recs);
            x = b.summary;
            tc.verifyEqual([s.Count, s.Accurate, s.Ambiguous, s.Wrong, s.Structural, s.MissingThrow, s.UnexpectedThrow, ...
                s.CorrectThrow, s.OracleFailure, s.Failures, s.WorstTrial], double([x.count, x.accurate, x.ambiguous, ...
                x.wrong, x.structural, x.missing_throw, x.unexpected_throw, x.correct_throw, x.oracle_failure, ...
                x.failures, x.worst_trial]), 'summary counts');
            tc.verifyEqual([s.NormalizedMedian, s.NormalizedP95, s.NormalizedMax, s.AlgorithmicMedian, ...
                s.EndToEndMedian, s.FloorMedian, s.KappaMedian], [num(x.normalized_median), num(x.normalized_p95), ...
                num(x.normalized_max), num(x.algorithmic_median), num(x.end_to_end_median), num(x.floor_median), ...
                num(x.kappa_median)], 'summary statistics');
            tc.verifyEqual(s.WorstDetail, x.worst_detail, 'summary worst detail');
            sOk = nuga.validations.AccuracyEvaluatorBase.summarize(recs([recs.Outcome] ~= nuga.validations.Outcome.STRUCTURAL));
            tc.verifyEqual(sOk.WorstTrial, double(b.summary_ok.worst_trial), 'summary worst trial (accurate)');
            tc.verifyEqual(sOk.WorstDetail, b.summary_ok.worst_detail, 'summary worst detail (accurate)');
            kinds = enumeration('nuga.validations.OperationKind');
            for k = 1:numel(kinds)
                op = nuga.validations.Operation('x', 'g', {}, [], [], kinds(k));
                tc.verifyEqual(nuga.validations.AccuracyEvaluatorBase.contestantCell(op, s), b.cells.(kinds(k).Value), ...
                    ['contestantCell ' kinds(k).Value]);
            end
            e = nuga.validations.BivectorsAccuracyEvaluator(nuga.WittQuadraticSpace.euclidean(2), 'Euclidean', 4, 42);
            tc.verifyEqual(arrayfun(@(t) e.trialSeed(t), 0:3), reshape(double(b.trial_seeds), 1, []), 'trialSeed');
            tc.verifyEqual(e.PerturbationSize, num(b.perturbation_size), 'PerturbationSize');
            p = b.paired;
            OK = nuga.validations.Outcome.ACCURATE;
            ra = nuga.validations.TrialRecord.empty(1, 0);
            rb = nuga.validations.TrialRecord.empty(1, 0);
            pb = nums(p.b);
            for t = 1:numel(p.a)
                ra(end + 1) = nuga.validations.TrialRecord(t - 1, 0, 0, OK, 0, 0, 0, 1, p.a(t), []); %#ok<AGROW>
                rb(end + 1) = nuga.validations.TrialRecord(t - 1, 0, 0, outcomeOf(p.b_outcomes{t}), 0, 0, 0, 1, pb(t), []); %#ok<AGROW>
            end
            [wa, wb, pp] = e.paired(ra, rb);
            tc.verifyEqual([wa, wb], double([p.wins_a, p.wins_b]), 'paired wins');
            tc.verifyEqual(pp, num(p.p), 'RelTol', 1e-13, 'paired p');
        end

        function commonHelpers(tc)
            c = tc.J.common;
            configs = nuga.validations.OracleCommon.getWittConfigurations(2, 7);
            tc.verifyEqual(numel(configs), numel(c.configurations), 'configuration count');
            for k = 1:min(numel(configs), numel(c.configurations))
                x = c.configurations(k);
                tc.verifyEqual({configs(k).Name, configs(k).Space.PositiveDimensions, configs(k).Space.NegativeDimensions, ...
                    nuga.validations.OracleCommon.configurationNameOf(configs(k).Space, configs(k).Name)}, ...
                    {x.name, double(x.p), double(x.q), x.configuration}, sprintf('configuration #%d', k));
            end
            tc.verifyEqual(nuga.validations.OracleCommon.configurationNameOf(nuga.WittQuadraticSpace.witt(2, 1), '  '), ...
                c.configuration_empty, 'configurationNameOf empty');
            tc.verifyEqual(nuga.validations.OracleCommon.skewReal(mat(c.skew_real.m)), mat(c.skew_real.value), 'skewReal');
            z = nuga.validations.OracleCommon.skewReal(zeros(2));
            tc.verifyEqual(1 / z(2, 1) < 0, logical(c.skew_real.neg_zero_lower), 'skewReal -0 below the diagonal');
            tc.ddNear(nuga.validations.OracleCommon.exactHadamard(mat(c.hadamard.h)).A, c.hadamard.value, 'exactHadamard');
            k = c.kernels;
            D = @nuga.validations.DDMatrix.fromReal;
            metric = D(mat(k.metric));
            normals = D(mat(k.normals));
            x = D(mat(k.x));
            OC = 'nuga.validations.OracleCommon'; %#ok<NASGU>
            tc.ddNear(nuga.validations.OracleCommon.normSq(metric, normals.column(1)), k.norm_sq, 'normSq');
            tc.ddNear(nuga.validations.OracleCommon.dot(normals.column(1), normals.column(2)), k.dot, 'dot');
            tc.ddNear(nuga.validations.OracleCommon.outerProduct(normals.column(1), normals.column(2)).A, k.outer, 'outerProduct');
            tc.ddNear(nuga.validations.OracleCommon.reflect(metric, normals.column(1), x).A, k.reflect, 'reflect');
            tc.ddNear(nuga.validations.OracleCommon.versor(metric, normals, x).A, k.versor, 'versor');
            tc.ddNear(nuga.validations.OracleCommon.unitColumns(4, 3, 1).A, k.unit_columns, 'unitColumns (1-based)');
            tc.verifyEqual(nuga.validations.OracleCommon.conditionNumber(normals), num(k.condition), 'RelTol', 1e-12, 'conditionNumber');
            % sigma_min of a singular matrix is LAPACK rounding noise: both are huge (or Inf), not equal
            tc.verifyGreaterThan(nuga.validations.OracleCommon.conditionNumber(D([1 2; 2 4])), 1e15, ...
                sprintf('conditionNumber deficient (Python %g)', num(k.condition_deficient)));
            tc.verifyEqual(nuga.validations.OracleCommon.flags(true, 2, 0.5, false).Data, double(k.flags(:)), 'flags');
        end

        function bivectorFunctions(tc)
            b = tc.J.bivector;
            E = 'nuga.validations.BivectorsAccuracyEvaluator'; %#ok<NASGU>
            D = @nuga.validations.DDMatrix.fromReal;
            d4 = D(mat(b.c4));
            d6 = D(mat(b.c6));
            d3 = D(mat(b.c3));
            dm = D(mat(b.m4));
            b4 = D(mat(b.b4));
            BE = @(name) str2func(['nuga.validations.BivectorsAccuracyEvaluator.' name]);
            pf = BE('pfaffian');
            tc.ddNear(pf(d4), b.pfaffian4, 'pfaffian 4x4');
            tc.ddNear(pf(d6), b.pfaffian6, 'pfaffian 6x6');
            tc.ddNear(pf(d3), b.pfaffian3, 'pfaffian 3x3');
            inner = BE('inner');
            tc.ddNear(inner(d4 * dm, b4 * dm), b.inner, 'inner');
            bracket = BE('bracket');
            tc.ddNear(bracket(dm, d4, b4).A, b.bracket, 'bracket');
            bch = BE('bch');
            tc.ddNear(bch(dm, d4.scale(0.1), b4.scale(0.1)).A, b.bch, 'bch');
            v = D(mat(b.v));
            arnoldi = BE('arnoldi');
            arn = asCell(b.arnoldi);
            for m = 1:4
                tc.ddNear(arnoldi(d4 * dm, v, nuga.validations.DD.dd(0.7), m).A, arn{m}, sprintf('arnoldi m=%d', m));
            end
            rh = BE('reflectHyperplane');
            tc.ddNear(rh(dm, d4, v).A, b.reflect_hyperplane, 'reflectHyperplane');
            lus = BE('logUnitScale');
            tc.verifyEqual([lus(mat(b.c4)), lus(zeros(3))], nums(b.log_unit_scale).', 'RelTol', 1e-15, 'logUnitScale');
            si = BE('scaledInvariant');
            got = {si([1, 0.5], 0.25), si([-1, -2], 0), si([0, -Inf], 1), si([1, 0.5], -Inf)};
            for k = 1:4
                tc.ddNear(got{k}.Value, b.scaled_invariant{k}, sprintf('scaledInvariant #%d', k));
            end
            st = feval(BE('scaledTruth'), nuga.validations.DD.dd(3), 0.5);
            tc.ddNear(st.Value, b.scaled_truth{1}, 'scaledTruth');
            tc.verifyEqual(st.NaturalScale, num(b.scaled_truth{2}), 'scaledTruth scale');
            on = BE('orthonormal');
            tc.verifyEqual(on([1 1; 0 1; 1 0.5]), mat(b.orthonormal), 'AbsTol', 1e-15, 'orthonormal');
            for k = 1:numel(b.supports)
                x = b.supports(k);
                s = nuga.validations.NumericalSupport.of(D(mat(x.c)), D(mat(x.m)));
                tc.verifyEqual([s.Rank, s.Ambiguous, s.Q.Columns], [double(x.rank), x.ambiguous, double(x.q_columns)], ...
                    ['support ' x.name]);
                if isempty(x.projector)
                    tc.verifyEmpty(s.Projector, ['support projector ' x.name]);
                else
                    tc.ddNear(s.Projector.A, x.projector, ['support projector ' x.name], 1e-25);
                end
            end
        end
    end

    % =============================================================================================
    %  The bivector catalog on Python's trial inputs
    % =============================================================================================
    methods (Test)
        function fixedProblems(tc)
            configs = nuga.validations.OracleCommon.getWittConfigurations(2, 4);
            worstTruth = 0;
            worstRatio = 0;
            tStart = tic;
            for ci = 1:numel(tc.J.fixed)
                fx = tc.J.fixed(ci);
                k = find(arrayfun(@(c) strcmp(c.Name, fx.name) && c.Space.Dimensions == fx.n, configs), 1);
                e = nuga.validations.BivectorsAccuracyEvaluator(configs(k).Space, fx.name, numel(fx.trials), 42);
                e.PerturbationCount = 0;
                tc.verifyEqual(e.ConfigurationName, fx.configuration, 'configuration name');
                catalog = e.Catalog;
                contestants = e.Contestants;
                for ti = 1:numel(fx.trials)
                    tr = fx.trials(ti);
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
                        % The Hadamard transport creates values within 1e-32 of a rounding tie, which
                        % 106-bit mpmath and 34-digit vpa may round to neighbouring doubles: the
                        % contestants get Python's rounded input, so that both sides score the same data.
                        rounded = problemOf(fr.input);
                        algorithmic = e.toProblem(rounded, frame);
                        ft = nuga.validations.AccuracyEvaluatorBase.frameTrial(frame, rounded, algorithmic, endToEnd, {});
                        tc.verifyEqual(numel(fr.ops), numel(catalog), [label ' operation count']);
                        for o = 1:min(numel(catalog), numel(fr.ops))
                            op = catalog{o};
                            x = fr.ops(o);
                            opLabel = [label ' / ' op.Name];
                            tc.verifyEqual(op.Name, x.name, [opLabel ' name']);
                            truth = e.computeTruth(op, ft);
                            tc.verifyEqual(truth.Failed, logical(x.failed), [opLabel ' oracle failed: ' txt(truth.FailureMessage)]);
                            worstTruth = max(worstTruth, tc.compareTruth(truth.Algorithmic, x.truth, op.Name, opLabel));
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
                                tc.verifyEqual(record.Outcome.Value, xr.outcome, sprintf('%s / %s outcome (%s)', ...
                                    opLabel, xr.contestant, txt(record.Detail)));
                                if strcmp(xr.outcome, 'Accurate')
                                    am = max(record.Algorithmic, 1e-17);
                                    ap = max(num(xr.algorithmic), 1e-17);
                                    ratio = abs(log10(am / ap));
                                    worstRatio = max(worstRatio, ratio);
                                    tc.verifyLessThanOrEqual(ratio, 2.5, sprintf('%s / %s algorithmic error %g vs %g', ...
                                        opLabel, xr.contestant, record.Algorithmic, num(xr.algorithmic)));
                                end
                            end
                        end
                    end
                end
            end
            fprintf('\nfixedProblems: worst truth difference %.2e (relative), worst |log10| algorithmic error ratio %.2f, %.1f s\n', ...
                worstTruth, worstRatio, toc(tStart));
        end
    end

    % =============================================================================================
    %  Random runs
    % =============================================================================================
    methods (Test)
        function rowNames(tc)
            configs = nuga.validations.OracleCommon.getWittConfigurations(tc.J.run_settings.min, tc.J.run_settings.max);
            runs = tc.J.runs;
            tc.verifyEqual(numel(configs), numel(runs), 'configuration count');
            for k = 1:min(numel(configs), numel(runs))
                e = nuga.validations.BivectorsAccuracyEvaluator(configs(k).Space, configs(k).Name, 1, 42);
                x = runs(k);
                tc.verifyEqual(e.ConfigurationName, x.configuration, 'configuration');
                tc.verifyEqual(cellfun(@(c) c.Name, e.Contestants, 'UniformOutput', false), reshape(x.contestants, 1, []), ...
                    [x.configuration ' contestants']);
                tc.verifyEqual(cellfun(@(o) o.Name, e.Catalog, 'UniformOutput', false), reshape(x.operations, 1, []), ...
                    [x.configuration ' operations']);
                tc.verifyEqual(numel(e.StartupNotes), numel(x.startup_notes), [x.configuration ' startup notes']);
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

        function oracleRuns(tc)
            % The CLI path (runFullBenchmarks over getWittConfigurations(2, 2), with a CSV file)
            % plus the extra configurations of RUN_EXTRA, RUN_TRIALS trials each.
            csv = [tempname, '.csv'];
            cleanup = onCleanup(@() deleteIfExists(csv));
            t0 = tic;
            evaluators = nuga.validations.BivectorsAccuracyEvaluator.runFullBenchmarks(tc.RUN_TRIALS, 42, 2, 2, csv, @(s) []);
            seconds = toc(t0);
            fprintf('\nrunFullBenchmarks n = 2: %d configurations x %d trials in %.1f s (%.2f s/trial)\n', ...
                numel(evaluators), tc.RUN_TRIALS, seconds, seconds / (numel(evaluators) * tc.RUN_TRIALS));
            configs = nuga.validations.OracleCommon.getWittConfigurations(tc.J.run_settings.min, tc.J.run_settings.max);
            for k = 1:numel(configs)
                if any(strcmp(nuga.validations.OracleCommon.configurationNameOf(configs(k).Space, configs(k).Name), tc.RUN_EXTRA))
                    e = nuga.validations.BivectorsAccuracyEvaluator(configs(k).Space, configs(k).Name, tc.RUN_TRIALS, 42);
                    e.Out = @(s) [];
                    t0 = tic;
                    e.run();
                    seconds = toc(t0);
                    fprintf('%s: %d trials in %.1f s (%.2f s/trial)\n', e.ConfigurationName, tc.RUN_TRIALS, seconds, ...
                        seconds / tc.RUN_TRIALS);
                    evaluators{end + 1} = e; %#ok<AGROW>
                end
            end

            % CSV: header + one row per operation, contestant and stratum ('all' first) for each configuration
            lines = splitlines(strtrim(fileread(csv)));
            expectedRows = 1;
            for k = 1:4
                expectedRows = expectedRows + numel(evaluators{k}.Catalog) * numel(evaluators{k}.Contestants) * 4;
            end
            tc.verifyEqual(numel(lines), expectedRows, 'CSV rows');
            tc.verifyTrue(startsWith(lines{1}, 'evaluator,configuration,dimensions,operation'), 'CSV header');
            tc.verifyTrue(startsWith(lines{2}, 'Bivectors,"Euclidean (2,0)",2,"Dimensions, grade, base space and tolerances"'), ...
                'CSV quoting');
            % report, coverage and the CLI line
            evaluators{1}.Out = @(s) fprintf('%s\n', s);
            report = evalc('evaluators{1}.printReport()');
            tc.verifyTrue(contains(report, '=== Bivectors accuracy [Euclidean (2,0)] n=2, 4 trials'), 'report header');
            tc.verifyTrue(contains(report, 'Summary of significant paired results'), 'report summary');
            coverage = evalc('evaluators{1}.printCoverage()');
            tc.verifyTrue(contains(coverage, '--- API coverage of Bivectors:') && contains(coverage, 'by 70 operations'), ...
                'coverage');
            fprintf('%s', coverage);
            bad = -1;
            cliText = evalc('bad = nuga.validations.BivectorsAccuracyEvaluator.cli(''Min'', 3, ''Max'', 2, ''Trials'', 1);');
            tc.verifyEqual(strtrim(cliText), 'bivectors-oracle: 0 unexpected failures', 'cli line');
            tc.verifyEqual(bad, 0, 'cli count');

            ratios = [];
            labels = {};
            for k = 1:numel(evaluators)
                e = evaluators{k};
                x = tc.J.runs(strcmp(arrayfun(@(r) r.configuration, tc.J.runs, 'UniformOutput', false), e.ConfigurationName));
                tc.assertNumElements(x, 1, ['Python run of ' e.ConfigurationName]);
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
                        tc.verifyEqual(s.Count > 0, double(xr.count) > 0, [label ' applies']);
                        pm = num(xr.normalized_max);
                        mm = s.NormalizedMax;
                        if isfinite(pm) && isfinite(mm) && (pm > tc.NOISE || mm > tc.NOISE)
                            q = log10(max(mm, tc.NOISE) / max(pm, tc.NOISE));
                            ratios(end + 1) = q; %#ok<AGROW>
                            labels{end + 1} = label; %#ok<AGROW>
                            tc.verifyLessThanOrEqual(abs(q), tc.DECADES, sprintf('%s normalised max %g vs %g', label, mm, pm));
                        end
                    end
                end
            end
            if ~isempty(ratios)
                [~, worst] = max(abs(ratios));
                fprintf(['\noracleRuns: %d rows above the noise level; log10(MATLAB/Python) of the maximum normalised ', ...
                    'error (floored at 1): median %.2f, mean |.| %.2f, worst %.2f (%s)\n'], numel(ratios), median(ratios), ...
                    mean(abs(ratios)), ratios(worst), labels{worst});
            end
        end
    end

    % =============================================================================================
    %  Helpers
    % =============================================================================================
    methods (Access = private)
        function ddNear(tc, actual, expected, label, tol)
            % actual: sym or DDMatrix; expected: decimal string, cell of strings or {rows, cols, data}.
            if nargin < 5
                tol = tc.DD_TOL;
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
            scale = max([abs(ed(:)); 1e-300]);
            diff = double(max(abs(actual(:) - e(:))));
            if all(isfinite(ed(:)))
                tc.verifyLessThanOrEqual(diff, tol * scale, sprintf('%s: |diff| %.3e, scale %.3e', label, diff, scale));
            else
                tc.verifyEqual(double(actual), ed, label);
            end
        end

        function score(tc, s, expected, label, relTol)
            if nargin < 5
                relTol = 1e-12;
            end
            pe = num(expected.error);
            if isfinite(pe) && abs(pe) > 1e-25
                tc.verifyEqual(s.Error, pe, 'RelTol', relTol, [label ' error']);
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
                tc.verifyEqual(size(got), size(want), sprintf('%s input %s size', label, names{k}));
                if isequal(size(got), size(want)) && ~isempty(want)
                    % one ulp: rounding ties of the Hadamard transport (see fixedProblems)
                    tc.verifyLessThanOrEqual(abs(got - want), eps(abs(want)) + realmin, ...
                        sprintf('%s input %s', label, names{k}));
                end
            end
        end

        function worst = compareTruth(tc, truth, x, opName, label)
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
                            % relative to the truth, or to its natural scale (truths near 0 by construction)
                            scale = max([abs(ed(:)); truth.NaturalScale; 1e-300]);
                            worst = double(max(abs(a(:) - e(:)))) / scale;
                            tc.verifyLessThanOrEqual(worst, tc.TRUTH_TOL, [label ' truth matrix']);
                        else
                            tc.verifyEqual(isnan(double(a)), isnan(ed), [label ' truth NaN pattern']);
                        end
                    end
                    tc.verifyEqual(truth.NaturalScale, num(x.scale), 'RelTol', 1e-12, [label ' natural scale']);
                case 'ScalarValue'
                    e = parseDD(x.value{1});
                    ed = double(e);
                    tol = tc.TRUTH_TOL;
                    if startsWith(opName, {'Pfaffian', 'Determinant'})
                        % scaled by exp(-logScale) computed in doubles (libm exp/log, BLAS norm): 1e-16
                        tol = 1e-14;
                    end
                    if isfinite(ed)
                        scale = max([abs(ed), truth.NaturalScale, 1e-300]);
                        worst = double(abs(truth.Value - e)) / scale;
                        if scale < 1e-200
                            worst = double(abs(truth.Value - e));
                        end
                        tc.verifyLessThanOrEqual(worst, tol, [label ' truth scalar']);
                        if tol > tc.TRUTH_TOL
                            worst = 0;   % reported separately from the DD truths
                        end
                    else
                        tc.verifyEqual(double(truth.Value), ed, [label ' truth scalar']);
                    end
                    tc.verifyEqual(truth.NaturalScale, num(x.scale), 'RelTol', 1e-12, [label ' natural scale']);
                case 'DecisionValue'
                    tc.verifyEqual(truth.Value, logical(x.value), [label ' decision']);
                    % a relative residual: rounding level (1e-33 / 1e-45) for exactly simple blades
                    tc.verifyEqual(truth.Quantity, num(x.quantity), 'RelTol', 1e-10, 'AbsTol', 1e-25, [label ' quantity']);
                    tc.verifyEqual(truth.Threshold, num(x.threshold), [label ' threshold']);
                case 'StorageValue'
                    want = nums(x.data);
                    got = truth.Data;
                    if strcmp(opName, 'EnumerateIndexed') && ~isempty(want)
                        want(1:3:end) = want(1:3:end) + 1;   % 1-based indices in MATLAB
                        want(2:3:end) = want(2:3:end) + 1;
                    end
                    tc.verifyEqual(got, want(:), [label ' storage']);
                case 'UndefinedValue'
                    tc.verifyEqual(truth.Reason, x.reason, [label ' reason']);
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

function o = outcomeOf(value)
% nuga.validations.Outcome member of a Python Outcome value ('Accurate', ...).
members = enumeration('nuga.validations.Outcome');
o = members(arrayfun(@(m) strcmp(m.Value, value), members));
end

function p = problemOf(values)
% The input ProblemRecord of a bivector trial from Python's values (doubles).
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
p = nuga.validations.ProblemRecord(nuga.validations.BivectorsAccuracyEvaluator.KINDS, s, [], [], ...
    nuga.validations.BivectorsAccuracyEvaluator.VECTORS);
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
