classdef ValidationsV5Test < matlab.unittest.TestCase
    %VALIDATIONSV5TEST The V5 validation ports against NuGApy.
    %   Covers PseudoEuclideanAccuracyEvaluator, CrossRepCommon (+ CheckRecorder, CoordinateFrame,
    %   CrossRepresentationEvaluatorBase, PerSpaceStatistics), WittMetricConverterValidations,
    %   WittSpaceRobustnessEvaluator, RotorPipelineTracer, EuclideanValidations and
    %   QuadraticSpaceValidations. The data (tests/data_validations_v5.json) comes from
    %   tools/reference/gen_validations_v5.py.
    %
    %   The random streams of NumPy and MATLAB differ, so the suite values are not compared one to
    %   one. For each suite (benchmark rows, robustness and tracer residuals, converter statistics,
    %   pass/fail checks) the test verifies:
    %   - the same row names in the same order;
    %   - every row that passes in Python passes in MATLAB (the quadratic-space checks may also
    %     fail in MATLAB when the failure is one of the documented C# check defects,
    %     KNOWN_CSHARP_DEFECTS: those defects depend on rounding noise);
    %   - the maximum errors of rows passing in both are of the same order: both are floored at
    %     ERROR_FLOOR and log10(MATLAB / Python) must not exceed MAX_LOG10_RATIO decades (the
    %     ratios are printed per suite; a MATLAB error far below Python's is printed, not failed:
    %     it is a random outlier of the NumPy draw, e.g. the converter's Minkowski(3,1) bivector
    %     exponential, 8e-8 in Python). The ill-conditioned benchmarks (ILL_CONDITIONED: the
    %     Hyperplane Reflection normal is only required to have |<n, n>| > 10*Zero, so a nearly
    %     light-like draw gives errors up to 1e-5..1e+1 in Python itself at 2000 trials) are
    %     printed above the bound, not failed.
    %   The deterministic helpers are compared to ~1e-12 (relative, absolute below 1), the
    %   printed lines exactly.
    %
    %   Run time: about 2 minutes (pseudo-Euclidean: five signatures, 50 trials, ~70 s).

    properties
        D       % decoded JSON
    end

    properties (Constant)
        Tol = 1e-12               % helpers: relative tolerance (absolute below 1)
        ERROR_FLOOR = 1e-15       % both maximum errors are floored here before the ratio
        MAX_LOG10_RATIO = 4       % "same order" bound (MATLAB above Python) for rows passing in both
        % Benchmarks whose maximum error depends on a nearly singular random draw (in NumPy too):
        % the ratio is printed, not checked (the pass implication still holds).
        ILL_CONDITIONED = {'Hyperplane Reflection ('}
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.D = jsondecode(fileread(fullfile(here, 'data_validations_v5.json')));
        end
    end

    % ================================================================== suites
    methods (Test)
        function pseudoEuclidean(tc)
            runs = tc.D.pseudo;
            allPy = {};
            allMl = {};
            for s = 1:numel(runs)
                ref = runs(s);
                e = nuga.validations.PseudoEuclideanAccuracyEvaluator(ref.p, ref.q, ref.trials, ref.seed);
                e.Out = @(line) [];
                t0 = tic;
                e.runFullBenchmark();
                fprintf('  pseudo (%d,%d): %d rows, %d failures, %d unexpected, %.1f s (Python: %d rows, %d unexpected)\n', ...
                    ref.p, ref.q, numel(e.Results), numel(e.failures()), numel(e.unexpectedFailures()), toc(t0), ...
                    numel(ref.rows), ref.unexpected);
                ml = ValidationsV5Test.resultRows(e.Results);
                py = ValidationsV5Test.pyRows(ref.rows);
                tag = sprintf('pseudo (%d,%d)', ref.p, ref.q);
                tc.compareRows(tag, py, ml);
                tc.verifyEmpty(e.unexpectedFailures(), sprintf('%s: unexpected (non-BCH) failures in MATLAB.', tag));
                tc.verifyEqual(double(e.Exceptions.Count), 0, sprintf('%s: exceptions in MATLAB.', tag));
                allPy = [allPy; py]; %#ok<AGROW>
                allMl = [allMl; ml]; %#ok<AGROW>
            end
            ValidationsV5Test.printRatios('pseudo (all signatures)', allPy, allMl);
        end

        function robustness(tc)
            ref = tc.D.robustness;
            tests = nuga.validations.WittSpaceRobustnessEvaluator.TESTS;
            tc.verifyEqual(tests(:, 1), ref.full.titles, 'TESTS titles');
            e = nuga.validations.WittSpaceRobustnessEvaluator(ref.p, ref.q, ref.seed);
            rows = ValidationsV5Test.pyRows(ref.rows);
            ml = rows;
            for k = 1:2:numel(ref.rows)
                tc.verifyEqual(tests{(k + 1) / 2, 2}, ref.rows(k).method, 'TESTS method name');
                [d, w] = e.(ref.rows(k).method)(ref.rows(k).iterations);
                ml(k, :) = {rows{k, 1}, d, 1e-7, d <= 1e-7};
                ml(k + 1, :) = {rows{k + 1, 1}, w, 1e-7, w <= 1e-7};
            end
            tc.compareRows('robustness', rows, ml);
            % the full driver on Witt(1, 1): the report layout (numbers masked)
            full = nuga.validations.WittSpaceRobustnessEvaluator(ref.full.p, ref.full.q, ref.seed);
            report = full.runFullEvaluation();
            lines = regexp(report, '\n', 'split')';
            mask = @(c) regexprep(c, '-?\d\.\d{4}E[+-]\d{2}', '#');
            tc.verifyEqual(mask(lines), mask(ref.full.lines), 'runFullEvaluation report layout');
            tc.verifyEqual(double(full.Errors.Count), ref.full.errors, 'runFullEvaluation errors');
        end

        function tracer(tc)
            T = 'nuga.validations.RotorPipelineTracer';
            for r = 1:numel(tc.D.tracer)
                ref = tc.D.tracer(r);
                [out, sink] = ValidationsV5Test.collector();
                errors = feval([T '.trace'], ref.p, ref.q, ref.iterations, out);
                tc.verifyEqual(fieldnames(errors), ref.keys, 'trace fields');
                py = ValidationsV5Test.pyRows(ref.rows);
                ml = py;
                for k = 1:numel(ref.keys)
                    value = errors.(ref.keys{k});
                    ml(k, :) = {py{k, 1}, value, 1e-10, value < 1e-10};
                end
                tc.compareRows(sprintf('tracer (%d,%d)', ref.p, ref.q), py, ml);
                lines = ValidationsV5Test.linesOf(sink);
                mask = @(c) regexprep(c, '-?\d\.\d{3}E[+-]\d{2}', '#');
                tc.verifyEqual(mask(lines(1:4)), mask(ref.lines), 'trace lines');
            end
        end

        function converter(tc)
            ref = tc.D.converter;
            V = 'nuga.validations.WittMetricConverterValidations';
            t0 = tic;
            results = feval([V '.validateAll'], ref.max_dim, 'all', @(s) []);
            fprintf('  converter validateAll(%d, all): %.1f s\n', ref.max_dim, toc(t0));
            labels = ValidationsV5Test.converterLabels();
            tc.verifyEqual(numel(results), numel(ref.spaces), 'converter spaces');
            ml = cell(0, 4);
            for s = 1:min(numel(results), numel(ref.spaces))
                rs = ref.spaces(s);
                tc.verifyEqual({results(s).Name, results(s).P, results(s).Q}, {rs.name, rs.p, rs.q}, 'converter space');
                tc.verifyEqual(fieldnames(results(s).Checks), rs.checks, 'converter checks');
                checks = fieldnames(results(s).Checks);
                prefix = sprintf('%s(%d,%d) ', results(s).Name, results(s).P, results(s).Q);
                for c = 1:numel(checks)
                    value = results(s).Checks.(checks{c});
                    if isempty(value)
                        continue;
                    end
                    if isnumeric(value)
                        ml(end + 1, :) = {[prefix checks{c}], value, 1e-7, value <= 1e-7}; %#ok<AGROW>
                        continue;
                    end
                    names = labels.(checks{c});
                    for k = 1:numel(value)
                        m = value{k}.getMax();
                        ml(end + 1, :) = {[prefix names{k}], m, 1e-7, isfinite(m) && m <= 1e-7}; %#ok<AGROW>
                    end
                end
            end
            tc.compareRows('converter', ValidationsV5Test.pyRows(ref.rows), ml);
        end

        function euclidean(tc)
            ref = tc.D.euclidean;
            EV = 'nuga.validations.EuclideanValidations';
            feval([EV '.resetRandom'], 10);
            validations = feval([EV '.ALL_VALIDATIONS']);
            ml = cell(0, 4);
            messages = {};
            for n = ref.dims(1):ref.dims(2)
                space = feval([EV '.getSpace'], n);
                for k = 1:numel(validations)
                    name = func2str(validations{k});
                    name = name(find(name == '.', 1, 'last') + 1:end);
                    try
                        validations{k}(space);
                        ok = true;
                    catch ME
                        ok = false;
                        messages{end + 1} = sprintf('n=%d %s: %s', n, name, ME.message); %#ok<AGROW>
                    end
                    ml(end + 1, :) = {sprintf('n=%d %s', n, name), NaN, NaN, ok}; %#ok<AGROW>
                end
            end
            tc.compareRows('euclidean', ValidationsV5Test.pyRows(ref.rows), ml);
            tc.verifyEmpty(messages, strjoin(messages, newline));
        end

        function quadratic(tc)
            ref = tc.D.quadratic;
            Q = 'nuga.validations.QuadraticSpaceValidations';
            short = @(f) feval([Q '.shortName'], f);
            tc.verifyEqual(cellfun(short, feval([Q '.ALL_VALIDATIONS']), 'UniformOutput', false)', ref.all_names);
            tc.verifyEqual(cellfun(short, feval([Q '.CORRECTED_VALIDATIONS']), 'UniformOutput', false)', ...
                ref.corrected_names);
            tc.verifyEqual(cellfun(short, feval([Q '.EXTRA_VALIDATIONS']), 'UniformOutput', false)', ref.extra_names);
            known = feval([Q '.KNOWN_CSHARP_DEFECTS']);
            tc.verifyEqual({known.Check}', {ref.known.check}', 'KNOWN_CSHARP_DEFECTS checks');
            tc.verifyEqual({known.Reason}', {ref.known.reason}', 'KNOWN_CSHARP_DEFECTS reasons');
            spaces = feval([Q '.getSpaces'], ref.max_dim, 0);
            tc.verifyEqual({spaces.Name}', {ref.spaces.name}', 'getSpaces names');
            tc.verifyEqual(arrayfun(@(s) s.Space.Dimensions, spaces)', [ref.spaces.dim]', 'getSpaces dimensions');

            sets = {'ALL_VALIDATIONS', 'rows'; 'CORRECTED_VALIDATIONS', 'corrected'; 'EXTRA_VALIDATIONS', 'extra'};
            for k = 1:size(sets, 1)
                validations = feval([Q '.' sets{k, 1}]);
                t0 = tic;
                failures = feval([Q '.validateAll'], ref.max_dim, 0, @(s) [], false, validations);
                ml = cell(0, 4);
                knownFail = false(0, 1);
                for s = 1:numel(spaces)
                    dim = spaces(s).Space.Dimensions;
                    for v = 1:numel(validations)
                        check = short(validations{v});
                        f = failures(strcmp({failures.Space}, spaces(s).Name) & [failures.Dim] == dim ...
                            & strcmp({failures.Check}, check));
                        ml(end + 1, :) = {sprintf('%s (dim=%d) %s', spaces(s).Name, dim, check), NaN, NaN, ...
                            isempty(f)}; %#ok<AGROW>
                        knownFail(end + 1, 1) = ~isempty(f) && ~isempty(f(1).KnownReason); %#ok<AGROW>
                    end
                end
                nUnexpected = sum(arrayfun(@(f) isempty(f.KnownReason), failures));
                fprintf('  quadratic %s: %d failures (%d unexpected) in %.1f s; Python: %d failures\n', sets{k, 1}, ...
                    numel(failures), nUnexpected, toc(t0), sum(~[ref.(sets{k, 2}).passed]));
                tc.verifyEqual(nUnexpected, 0, sprintf('quadratic %s: unexpected failures', sets{k, 1}));
                py = ValidationsV5Test.pyRows(ref.(sets{k, 2}));
                % a documented C# check defect may fail in MATLAB only (rounding noise)
                extraKnown = find(knownFail & cell2mat(py(:, 4)) & ~cell2mat(ml(:, 4)));
                for j = extraKnown'
                    fprintf('    known C# defect failing in MATLAB only: %s\n', ml{j, 1});
                    ml{j, 4} = true;
                end
                tc.compareRows(['quadratic ' sets{k, 1}], py, ml);
            end
        end
    end

    % ================================================================== helpers
    methods (Test)
        function crossRepHelpers(tc)
            C = 'nuga.validations.CrossRepCommon.';
            f = @(name, varargin) feval([C name], varargin{:});
            h = tc.D.helpers;
            a = h.a;
            b = h.b;
            c = ValidationsV5Test.arr(h.c);
            basis = h.basis;
            other = h.other;
            tc.near(nuga.validations.PseudoEuclideanAccuracyEvaluator.relativeFrobeniusError(b, a), h.rel_fro, 'rel_fro');
            tc.near(nuga.validations.PseudoEuclideanAccuracyEvaluator.relativeFrobeniusError(b, zeros(3)), ...
                h.rel_fro_zero, 'rel_fro_zero');
            tc.near(f('relativeDeviation', b, a), h.rel_dev_matrix, 'rel_dev_matrix');
            tc.near(f('relativeDeviation', b(:, 1), a(:, 1)), h.rel_dev_vector, 'rel_dev_vector');
            tc.near(f('relativeDeviation', 3.5, -2.0), h.rel_dev_scalar, 'rel_dev_scalar');
            tc.near(f('relativeDeviation', a, a(:, 1:2)), h.rel_dev_shape, 'rel_dev_shape');
            tc.near(f('bitMismatches', a, b), h.bits_ab, 'bits_ab');
            tc.near(f('bitMismatches', a, c), h.bits_ac, 'bits_ac');
            tc.near(f('bitMismatches', c, c), h.bits_cc, 'bits_cc');
            tc.near(f('bitMismatches', a, a(1:2, :)), h.bits_shape, 'bits_shape');
            tc.near(f('minor', basis, [1 3]), h.minor_13, 'minor');
            tc.near(f('minor', basis, []), h.minor_empty, 'minor_empty');
            tc.near(f('pluckerCoordinates', basis, 1.7), h.plucker, 'plucker');
            tc.near(f('pluckerCoordinates', zeros(4, 0), 2.5), h.plucker_grade0, 'plucker_grade0');
            terms = f('pluckerTerms', basis, 2, -0.5, 4);
            tc.verifyEqual(numel(terms), numel(h.plucker_terms), 'plucker_terms count');
            for k = 1:min(numel(terms), numel(h.plucker_terms))
                tc.verifyEqual(double(terms(k).Indices(:)), h.plucker_terms(k).indices(:), 'plucker_terms indices');
                tc.near(terms(k).Value, h.plucker_terms(k).value, 'plucker_terms value');
            end
            tc.near(f('orientedWeight', h.ref, fliplr(basis), 3.0), h.oriented_weight, 'oriented_weight');
            tc.near(f('orientedWeight', h.ref, basis, 3.0), h.oriented_weight_pos, 'oriented_weight_pos');
            tc.near(f('orientedWeight', zeros(4, 0), zeros(4, 0), 3.0), h.oriented_weight_grade0, 'oriented_weight_grade0');
            tc.near(f('spanMismatch', basis, other), h.span_mismatch, 'span_mismatch');
            tc.near(f('spanMismatch', basis, other(:, 1)), h.span_mismatch_dims, 'span_mismatch_dims');
            tc.near(f('spanMismatch', zeros(4, 0), zeros(4, 0)), h.span_mismatch_empty, 'span_mismatch_empty');

            % frames, subspaces and eigenspaces through the Witt(2, 2) Hadamard frame
            ws = nuga.WittQuadraticSpace.witt(2, 2);
            cs = ws.toCanonicalSpace();
            hm = ws.getHadamardMatrix();
            tc.near(hm, h.hadamard, 'hadamard');
            frame = nuga.validations.CoordinateFrame(hm);
            v = h.v;
            tc.near(frame.Orientation, h.frame_orientation, 'frame_orientation');
            tc.near(frame.toWitt(v), h.frame_to_witt, 'frame_to_witt');
            tc.near(frame.fromWitt(v), h.frame_from_witt, 'frame_from_witt');
            tc.near(frame.toWitt(v'), h.frame_to_witt, 'frame_to_witt (row)');
            tc.near(frame.operatorToWitt(h.frame_op_input), h.frame_operator_to_witt, 'frame_operator_to_witt');
            tc.near(frame.operatorFromWitt(h.frame_op_input), h.frame_operator_from_witt, 'frame_operator_from_witt');
            identity = nuga.validations.CrossRepCommon.IDENTITY_FRAME;
            tc.verifyTrue(identity.IsIdentity && ~frame.IsIdentity, 'IsIdentity');
            tc.near(identity.operatorToWitt(a), a, 'identity frame');
            expected = ws.subspace(basis, 1.7);
            actual = cs.subspace(hm' * basis, 1.7);
            actualOff = cs.subspace(hm' * other, 1.7);
            tc.near(f('subspaceMismatch', actual, expected, frame), h.subspace_mismatch_same, 'subspace_mismatch_same');
            tc.near(f('subspaceMismatch', actualOff, expected, frame), h.subspace_mismatch_off, 'subspace_mismatch_off');
            tc.near(f('subspaceMismatch', actual, expected, frame, -1.0), h.subspace_mismatch_neg, 'subspace_mismatch_neg');
            tc.near(f('subspaceMismatch', actual, expected, frame, -1.0, true), h.subspace_mismatch_unoriented, ...
                'subspace_mismatch_unoriented');
            tc.near(f('subspaceMismatch', cs.subspace(hm' * basis(:, 1)), expected, frame), h.subspace_mismatch_dims, ...
                'subspace_mismatch_dims');
            tc.near(f('rawSubspaceBitMismatches', expected, ws.subspace(basis, 1.7)), h.raw_bits_same, 'raw_bits_same');
            tc.near(f('rawSubspaceBitMismatches', expected, ws.subspace(basis, 1.8)), h.raw_bits_weight, 'raw_bits_weight');
            lin = h.linear_map;
            esW = ws.getGeneralizedEigenspaces(lin);
            esC = cs.getGeneralizedEigenspaces(hm' * lin * hm);
            tc.verifyEqual(numel(esW), h.eigenspace_count, 'eigenspace_count');
            tc.near(f('eigenspaceMismatch', esW, esC, frame), h.eigenspace_mismatch, 'eigenspace_mismatch');
            PE = 'nuga.validations.PseudoEuclideanAccuracyEvaluator.';
            tc.near(feval([PE 'invarianceError'], esW, @(q) lin * q), h.invariance_error, 'invariance_error');
            tc.near(feval([PE 'invarianceError'], struct('Eigenvalue', {}, 'Subspace', {}), @(q) q), ...
                h.invariance_error_empty, 'invariance_error_empty');
            tc.verifyEqual([f('hasEigenvalueOnNegativeAxis', [0 -1; 1 0]), ...
                f('hasEigenvalueOnNegativeAxis', diag([1 -2 3])), f('hasEigenvalueOnNegativeAxis', diag([1 2]))], ...
                [h.neg_axis_rot, h.neg_axis_diag, h.neg_axis_pos], 'hasEigenvalueOnNegativeAxis');
            tc.near(f('fitResidual', a, b, a * a), h.fit_residual, 'fit_residual');
            u = f('euclideanOrthonormalBasis', basis);
            tc.near(u * u', h.eob_projector, 'euclidean_orthonormal_basis');

            % compensated kernels
            m = h.m;
            x = h.x;
            y = h.y;
            [hi, lo] = f('compensatedBilinear', m, x, y);
            tc.verifyEqual([hi, lo], [h.cb_hi, h.cb_lo], 'compensated_bilinear (bit for bit)');
            tc.near(f('compensatedGram', m, h.xy), h.cgram, 'compensated_gram');
            tc.near(f('compensatedProduct', m, h.xy), h.cprod, 'compensated_product');
            tc.verifyEqual(f('doubleDoubleSum', [1.0 1e-17], [1e-16 -3e-33], [-1.0 0.0]), h.dd_sum, 'double_double_sum');
            [s, lo2] = f('accumulateTwoSum', 1.0, 0.0, 1e-16, 1e-33);
            tc.verifyEqual([s; lo2], h.two_sum, 'accumulate_two_sum');
            tc.near(f('referenceExp', h.big), h.ref_exp, 'reference_exp');
            tc.near(f('referenceExp', 0.1 * h.big), h.ref_exp_small, 'reference_exp_small');
            tc.verifyEqual(f('combinations', 4, 2), h.combinations, 'combinations');
            tc.verifyEqual(arrayfun(@(t) f('signCode', t), [-2.0; 0.0; 3.0; NaN]), h.sign_codes, 'sign_code');
            tc.verifyEqual([f('mismatch', true); f('mismatch', false)], h.mismatch, 'mismatch');
        end

        function checkRecorder(tc)
            h = tc.D.helpers;
            ws = nuga.WittQuadraticSpace.witt(2, 2);
            cs = ws.toCanonicalSpace();
            hm = ws.getHadamardMatrix();
            data = struct('a', h.a, 'b', h.b, 'c', ValidationsV5Test.arr(h.c), 'v', h.v, 'basis', h.basis, ...
                'lin', h.linear_map, 'frame', nuga.validations.CoordinateFrame(hm), 'ws', ws, ...
                'expected', ws.subspace(h.basis, 1.7), 'actualOff', cs.subspace(hm' * h.other, 1.7));
            k = nuga.validations.CheckRecorder();
            worst = nuga.validations.CrossRepCommon.worstTable();
            total = k.runRepresentation(@(inp) ValidationsV5Test.recorderErrors(k, inp, data), 2.0, worst, 1e-7);
            tc.near(total, h.recorder_total, 'recorder total');
            total = k.runRepresentation(@(inp) ValidationsV5Test.raise('nuga:KeyError'), struct(), worst);
            tc.near(total, h.recorder_total_unguarded, 'recorder total (unguarded)');
            tc.verifyEmpty(k.Worst, 'Worst is reset');
            tc.verifyEqual(worst.keys()', {h.recorder_worst.check}', 'recorder worst keys');
            values = cell2mat(worst.values());
            for j = 1:min(numel(values), numel(h.recorder_worst))
                tc.near(values(j), h.recorder_worst(j).value, ['recorder worst ' h.recorder_worst(j).check]);
            end
        end

        function formatting(tc)
            h = tc.D.helpers;
            % cross-representation base
            [out, sink] = ValidationsV5Test.collector();
            base = nuga.validations.CrossRepresentationEvaluatorBase('Witt(2,1)', 3, 10, 42);
            base.Out = out;
            stats = nuga.validations.PerSpaceStatistics({'Canonical', 'Sylvester'});
            for value = [1e-16, 3e-15, 2e-14]
                stats.item('Canonical').add(value);
            end
            for value = [1e-9, 0.5, NaN]
                stats.item('Sylvester').add(value);
            end
            base.printResults('Test Section (deviations)', stats);
            refStats = nuga.validations.DataStatistics();
            for value = [0.0, 1.0, 2.0, 100.0]
                refStats.add(value);
            end
            base.printReferenceLine('Witt ref', refStats, 'Reference Section');
            base.recordSingle('Single', 'Canonical', 1e-3);
            base.printBreakdown('Canonical', {'w.Magnitude()', 1e-17; 'w.Exp()', 2.5e-8});
            base.printWorstPerCheck('Sylvester', containers.Map({'a check', 'b check'}, {1e-12, 3e-7}));
            worst = struct('Canonical', containers.Map({'x', 'y', 'z', 'w'}, {1e-6, 2e-6, 1e-9, 2e-6}), ...
                'Sylvester', containers.Map({'q'}, {1e-10}));
            nuga.validations.CrossRepCommon.printFlaggedChecks(base.Out, worst, 1e-7);
            tc.verifyEqual(ValidationsV5Test.linesOf(sink), h.base_lines, 'cross-representation base lines');
            ml = ValidationsV5Test.resultRows(base.Results);
            py = ValidationsV5Test.pyRows(h.base_results);
            tc.verifyEqual(ml(:, [1 3 4]), py(:, [1 3 4]), 'base results');
            tc.near(cell2mat(ml(:, 2)), cell2mat(py(:, 2)), 'base results max');
            tc.verifyEqual(cellfun(@(r) r.Note, base.Results, 'UniformOutput', false)', {h.base_results.note}', ...
                'base results notes');
            tc.verifyEqual(numel(base.failures()), h.base_failures, 'base failures');
            tc.verifyError(@() base.ComparedNames, 'nuga:NotImplementedError');
            tc.verifyError(@() stats.item('Witt'), 'nuga:KeyError');

            % pseudo-Euclidean table
            [out, sink] = ValidationsV5Test.collector();
            pe = nuga.validations.PseudoEuclideanAccuracyEvaluator(2, 0, 3, 42, true);
            pe.Out = out;
            values = {[1e-15, 2e-15], [3e-12, 1.5e-16, 2.5e-13], [0.0, 0.0], [NaN, 1.0]};
            st = cell(1, 4);
            for j = 1:4
                st{j} = nuga.validations.DataStatistics();
                for value = values{j}
                    st{j}.add(value);
                end
            end
            pe.printResults('Table Test (||x||)', {'Witt', 'Diagonal', 'Quadratic', 'Euclidean'}, st);
            tc.verifyEqual(ValidationsV5Test.linesOf(sink), h.pseudo_lines, 'pseudo-Euclidean table lines');
            tc.verifyEqual([pe.Dim; double(pe.IsEuclidean); numel(pe.Reps)], h.pseudo_dims, 'pseudo dims');

            % Witt converter validations
            W = 'nuga.validations.WittMetricConverterValidations.';
            st = nuga.validations.DataStatistics();
            for value = [1e-16, 2e-15, 0.0, 7e-14]
                st.add(value);
            end
            tc.verifyEqual(feval([W 'headerString'], 'Validation'), h.header_string, 'header_string');
            tc.verifyEqual(feval([W 'statsString'], st, 'Witt-Diag-Witt Vectors'), h.stats_string, 'stats_string');
            [out, sink] = ValidationsV5Test.collector();
            d = feval([W 'validateQuadraticSpaceMatrices'], nuga.converters.WittMetricConverter.witt(3, 2), out);
            tc.near(d, h.quadratic_space_matrices, 'validate_quadratic_space_matrices');
            lines = ValidationsV5Test.linesOf(sink);
            tc.verifyEqual(lines{1}, h.quadratic_space_matrices_line, 'validate_quadratic_space_matrices line');
            configs = feval([W 'getSpaces'], 6);
            tc.verifyEqual({configs.Name}', {h.converter_spaces.name}', 'converter getSpaces names');
            tc.verifyEqual([arrayfun(@(s) s.Converter.BaseWittSpace.PositiveDimensions, configs)', ...
                arrayfun(@(s) s.Converter.BaseWittSpace.NegativeDimensions, configs)'], ...
                [[h.converter_spaces.p]', [h.converter_spaces.q]'], 'converter getSpaces signatures');
            for j = 1:numel(h.known_defect)
                kd = h.known_defect(j);
                tc.verifyEqual(~isempty(nuga.validations.QuadraticSpaceValidations.knownDefect(kd.space, kd.check)), ...
                    kd.known, sprintf('knownDefect(%s, %s)', kd.space, kd.check));
            end
        end
    end

    % ================================================================== comparison
    methods (Access = private)
        function compareRows(tc, tag, py, ml)
            % py, ml: n x 4 cells {name, max, tol, passed}. Names, order, pass implication, ratios.
            tc.verifyEqual(size(ml, 1), size(py, 1), sprintf('%s: %d rows in MATLAB, %d in Python.', ...
                tag, size(ml, 1), size(py, 1)));
            n = min(size(ml, 1), size(py, 1));
            tc.verifyEqual(ml(1:n, 1), py(1:n, 1), sprintf('%s: row names', tag));
            lost = {};
            for k = 1:n
                if py{k, 4} && ~ml{k, 4}
                    lost{end + 1} = sprintf('%s: Python %.3g, MATLAB %.3g', ml{k, 1}, py{k, 2}, ml{k, 2}); %#ok<AGROW>
                end
            end
            tc.verifyEmpty(lost, sprintf('%s: rows passing in Python and failing in MATLAB:\n%s', tag, ...
                strjoin(lost, newline)));
            ratios = ValidationsV5Test.printRatios(tag, py(1:n, :), ml(1:n, :));
            illConditioned = startsWith(ml(1:n, 1), ValidationsV5Test.ILL_CONDITIONED);
            for k = find(ratios > ValidationsV5Test.MAX_LOG10_RATIO & illConditioned)'
                fprintf('    (ill-conditioned benchmark, ratio not checked: %s: MATLAB %.3g, Python %.3g)\n', ...
                    ml{k, 1}, ml{k, 2}, py{k, 2});
            end
            far = find(ratios > ValidationsV5Test.MAX_LOG10_RATIO & ~illConditioned);
            tc.verifyEmpty(far, sprintf('%s: MATLAB maximum errors more than %d decades above Python: %s', tag, ...
                ValidationsV5Test.MAX_LOG10_RATIO, strjoin(ml(far, 1), '; ')));
            for k = find(ratios < -ValidationsV5Test.MAX_LOG10_RATIO)'
                fprintf('    (MATLAB much smaller than Python: %s: MATLAB %.3g, Python %.3g)\n', ml{k, 1}, ...
                    ml{k, 2}, py{k, 2});
            end
        end

        function near(tc, actual, expected, label)
            actual = double(actual);
            expected = ValidationsV5Test.arr(expected);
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
            tc.verifyLessThanOrEqual(max([err(:); 0]), ValidationsV5Test.Tol, label);
        end
    end

    methods (Static, Access = private)
        function ratios = printRatios(tag, py, ml)
            % log10(MATLAB / Python) of the maximum errors (floored) of the rows passing in both with
            % finite maxima (0 for the other rows); a summary line is printed.
            ratios = zeros(size(py, 1), 1);
            used = false(size(py, 1), 1);
            fl = ValidationsV5Test.ERROR_FLOOR;
            for k = 1:size(py, 1)
                p = py{k, 2};
                m = ml{k, 2};
                if py{k, 4} && ml{k, 4} && isfinite(p) && isfinite(m)
                    used(k) = true;
                    ratios(k) = log10(max(abs(m), fl) / max(abs(p), fl));
                end
            end
            if any(used)
                [~, worst] = max(abs(ratios));
                fprintf(['  %s: %d rows, log10(MATLAB/Python max error): median %+.2f, mean |.| %.2f, ' ...
                    'max |.| %.2f (%s: MATLAB %.3g, Python %.3g)\n'], tag, nnz(used), median(ratios(used)), ...
                    mean(abs(ratios(used))), abs(ratios(worst)), py{worst, 1}, ml{worst, 2}, py{worst, 2});
            end
        end

        function rows = pyRows(s)
            % JSON rows (struct array name/max/tol/passed) as an n x 4 cell.
            rows = cell(numel(s), 4);
            for k = 1:numel(s)
                rows(k, :) = {s(k).name, ValidationsV5Test.arr(s(k).max), ValidationsV5Test.arr(s(k).tol), ...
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

        function v = arr(x)
            % JSON value -> double: "NaN"/"Infinity"/"-Infinity" strings, nested cells of rows.
            if isnumeric(x) || islogical(x)
                v = double(x);
            elseif ischar(x)
                switch x
                    case 'NaN', v = NaN;
                    case 'Infinity', v = Inf;
                    case '-Infinity', v = -Inf;
                    otherwise, error('ValidationsV5Test:json', 'Unexpected JSON string %s', x);
                end
            elseif iscell(x)
                parts = cellfun(@ValidationsV5Test.arr, x, 'UniformOutput', false);
                if all(cellfun(@isscalar, parts))
                    v = reshape(cell2mat(parts), [], 1);
                else
                    v = cell2mat(cellfun(@(p) reshape(p, 1, []), parts(:), 'UniformOutput', false));
                end
            else
                error('ValidationsV5Test:json', 'Unexpected JSON value of class %s', class(x));
            end
        end

        function [out, sink] = collector()
            % out(line) appends line to sink (a containers.Map index -> line).
            sink = containers.Map('KeyType', 'double', 'ValueType', 'any');
            out = @(line) ValidationsV5Test.appendLine(sink, line);
        end

        function appendLine(sink, line)
            sink(sink.Count + 1) = line; %#ok<NASGU> (a handle: containers.Map)
        end

        function lines = linesOf(sink)
            lines = sink.values()';
        end

        function v = raise(identifier)
            % A callable that throws (Python 1 / 0, [][1], d["missing"]).
            v = [];
            error(identifier, 'raised for the test');
        end

        function labels = converterLabels()
            labels = struct( ...
                'validateVectors', {{'Witt-Diag-Witt Vectors', 'Diag-Witt-Diag Vectors'}}, ...
                'validateColumnVectors', {{'Witt-Diag-Witt Column Vectors', 'Diag-Witt-Diag Column Vectors'}}, ...
                'validateSubspaces', {{'Witt-Diag-Witt Subspace', 'Diag-Witt-Diag Subspace'}}, ...
                'validateBivectors', {{'Witt-Diag-Witt Bivector', 'Diag-Witt-Diag Bivector'}}, ...
                'validateSimilitudes', {{'Witt-Diag-Witt Similitude', 'Diag-Witt-Diag Similitude'}}, ...
                'validateSimilitudeMatrices', {{'Witt Mat-Sim-Mat Similitude', 'Diag Mat-Sim-Mat Similitude'}}, ...
                'validateEuclideanSimilitudeMatrices', {{'Witt Similitude Matrix', 'Diag Similitude Matrix', ...
                'Eucl Similitude Matrix'}}, ...
                'validateBivectorExp', {{'Witt Bivector Exp', 'Diag Bivector Exp'}});
        end

        function e = recorderErrors(k, inp, d)
            % The CheckRecorder scenario of gen_validations_v5.py (errors(inp)).
            R = @ValidationsV5Test.raise;
            frame = d.frame;
            e = 0.0;
            e = e + k.scalar('scalar', @() inp, @() inp * (1 + 1e-9));
            e = e + k.scalar('scalar nan', @() NaN, @() 1.0);
            e = e + k.array('array', @() d.a, @() d.b);
            e = e + k.array('array exact', @() d.a, @() d.b, true);
            e = e + k.array('array size', @() d.a, @() d.a(:, 1:2));
            e = e + k.bits('bits', @() d.a, @() d.c);
            e = e + k.same('same false', @() 1 > 2);
            e = e + k.same('same throws', @() R('nuga:ZeroDivisionError'));
            e = e + k.throwAgreement('throw agree', @() R('nuga:ZeroDivisionError'), @() R('nuga:IndexError'));
            e = e + k.throwAgreement('throw disagree', @() R('nuga:ZeroDivisionError'), @() 1.0);
            e = e + k.decision('decision eq', @() 'e1^e2', @() 'e1^e2');
            e = e + k.decision('decision ne', @() true, @() false);
            e = e + k.vector('vector', @() frame.toWitt(d.v), @() d.v * (1 + 1e-6), frame);
            e = e + k.vector('vector signless', @() frame.toWitt(d.v), @() -d.v, frame, 1.0, true);
            e = e + k.matrix('matrix', @() frame.operatorToWitt(d.lin), @() d.lin, frame, true);
            e = e + k.matrix('matrix cols', @() frame.toWitt(d.basis), @() d.basis, frame, false);
            e = e + k.plain('plain', @() d.a, @() d.b);
            e = e + k.subspace('subspace', @() d.expected, @() d.actualOff, frame);
            e = e + k.rawSubspace('raw subspace', @() d.expected, @() d.ws.subspace(d.basis, 1.8));
            e = e + k.dictionaryBits('dict', @() struct('Indices', {[1 2], [2 3]}, 'Value', {1.0, 2.0}), ...
                @() struct('Indices', {[1 2], [1 3]}, 'Value', {1.0, 3.0}));
            e = e + 0.25;
        end
    end
end
