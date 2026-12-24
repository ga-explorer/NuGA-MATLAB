classdef ValidationsGV1Test < matlab.unittest.TestCase
    %VALIDATIONSGV1TEST The GV1 part of nuga.validations against NuGApy (tools/reference/gen_validations_gv1.py).
    %   CanonicalCGaAccuracyEvaluator: the MATLAB random streams differ from NumPy's, so the
    %   "canonical-cga-accuracy" suite (runCanonicalCgaAccuracy) is compared by structure for
    %   n = 2..4, 10 trials, seed 42: benchmark names, notes and tolerances in the same order,
    %   every benchmark that passes in Python passes in MATLAB, the suite's failure count, and max
    %   errors of the same order: max(MATLAB, NOISE) / max(Python, NOISE) within DECADES decades
    %   (rows at the noise floor on both sides are skipped; the raw ratios are printed).
    %   Deterministic parts, compared to ~1e-12: the cga_common functions (CgaCommon) on explicit
    %   inputs and their AssertionError texts, and the helper methods of the evaluator.
    %   CgaRandom: distribution properties only (ranges, orthogonality, det +1, symmetry).

    properties
        J           % reference data (data_validations_gv1.json)
        Evaluators  % cell of CanonicalCGaAccuracyEvaluator from runCanonicalCgaAccuracy
        SuiteBad    % failure count returned by runCanonicalCgaAccuracy
        SuiteText   % its printed line
    end

    properties (Constant)
        NOISE = 1e-12   % rounding-noise floor: both max errors are raised to it before the ratio
        DECADES = 2     % allowed |log10(max(MATLAB, NOISE) / max(Python, NOISE))|
        TOL = 1e-12     % deterministic helpers
    end

    methods (TestClassSetup)
        function loadAndRun(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.J = jsondecode(fileread(fullfile(here, 'data_validations_gv1.json')));
            ev = tc.J.evaluator;
            dims = ev.dims;
            bad = [];
            evs = {};
            tc.SuiteText = evalc(['[bad, evs] = nuga.validations.CanonicalCGaAccuracyEvaluator.' ...
                'runCanonicalCgaAccuracy(dims(1), dims(end), ev.trials, ev.seed);']);
            tc.SuiteBad = bad;
            tc.Evaluators = evs;
        end
    end

    % =============================================================================================
    %  Helpers
    % =============================================================================================
    methods (Access = private)
        function near(tc, actual, expected, msg, tol)
            % Same number of entries (vectors compared as columns) and |a - e| <= tol * max(1, max|e|).
            if nargin < 5, tol = tc.TOL; end
            actual = double(actual);
            expected = double(expected);
            if isvector(actual) && isvector(expected)
                actual = actual(:);
                expected = expected(:);
            end
            tc.verifyEqual(size(actual), size(expected), [msg ' (size)']);
            if isequal(size(actual), size(expected))
                scale = max([1; abs(expected(:))]);
                tc.verifyEqual(actual, expected, 'AbsTol', tol * scale, msg);
            end
        end

        function m = message(~, f)
            % The nuga:AssertionError text raised by f ([] when f does not raise).
            m = [];
            try
                f();
            catch me
                if ~strcmp(me.identifier, 'nuga:AssertionError')
                    rethrow(me);
                end
                m = me.message;
            end
        end
    end

    % =============================================================================================
    %  Evaluator (structure)
    % =============================================================================================
    methods (Test)
        function suiteEntryPoint(tc)
            ev = tc.J.evaluator;
            tc.verifyEqual(numel(tc.Evaluators), numel(ev.dims), 'one evaluator per dimension');
            tc.verifyEqual(tc.SuiteBad, double(ev.suite_bad), 'suite failure count');
            tc.verifyEqual(strtrim(tc.SuiteText), sprintf('canonical-cga-accuracy: %d unexpected failures', ...
                double(ev.suite_bad)), 'suite output line');
            for k = 1:numel(tc.Evaluators)
                e = tc.Evaluators{k};
                tc.verifyEqual(e.EuclideanDimensions, double(ev.per_n(k).n));
                tc.verifyEqual(e.SpaceName, ev.per_n(k).space_name);
                tc.verifyEqual(e.Trials, double(ev.trials));
            end
            tc.verifyEqual(nuga.validations.CanonicalCGaAccuracyEvaluator.FAILURE_SCORE, ev.failure_score);
        end

        function namesOrderAndTolerances(tc)
            ev = tc.J.evaluator;
            for k = 1:numel(tc.Evaluators)
                e = tc.Evaluators{k};
                rows = ev.per_n(k).rows;
                label = sprintf('n=%d', ev.per_n(k).n);
                tc.verifyEqual(numel(e.Results), numel(rows), [label ' row count']);
                if numel(e.Results) ~= numel(rows)
                    continue;
                end
                names = cellfun(@(r) r.Name, e.Results, 'UniformOutput', false);
                tc.verifyEqual(names(:), {rows.name}', [label ' names / order']);
                notes = cellfun(@(r) r.Note, e.Results, 'UniformOutput', false);
                tc.verifyEqual(notes(:), {rows.note}', [label ' notes']);
                tols = cellfun(@(r) r.DisplayTolerance, e.Results);
                tc.verifyEqual(tols(:), [rows.tolerance]', [label ' tolerances']);
                dims = cellfun(@(r) r.Dimensions, e.Results);
                tc.verifyEqual(dims(:), repmat(double(ev.per_n(k).n), numel(rows), 1), [label ' dimensions']);
            end
        end

        function passFlags(tc)
            ev = tc.J.evaluator;
            for k = 1:numel(tc.Evaluators)
                e = tc.Evaluators{k};
                rows = ev.per_n(k).rows;
                for i = 1:min(numel(rows), numel(e.Results))
                    r = e.Results{i};
                    if rows(i).passed
                        tc.verifyTrue(r.Passed, sprintf('n=%d %s: passes in Python, MATLAB max = %.3g', ...
                            ev.per_n(k).n, rows(i).name, r.MaxError));
                    end
                end
                tc.verifyEqual(numel(e.failures()), double(ev.per_n(k).failures), ...
                    sprintf('n=%d failure count', ev.per_n(k).n));
                tc.verifyEmpty(e.LastGuardError, sprintf('n=%d: a trial threw', ev.per_n(k).n));
            end
        end

        function maxErrorsSameOrder(tc)
            ev = tc.J.evaluator;
            worst = 0;
            compared = 0;
            fprintf('\n  GV1 max-error ratios MATLAB / Python (rows above %.0e on either side):\n', tc.NOISE);
            for k = 1:numel(tc.Evaluators)
                e = tc.Evaluators{k};
                rows = ev.per_n(k).rows;
                for i = 1:min(numel(rows), numel(e.Results))
                    m = e.Results{i}.MaxError;
                    p = rows(i).max_error;
                    if m <= tc.NOISE && p <= tc.NOISE
                        continue;
                    end
                    compared = compared + 1;
                    raw = max(m, eps) / max(p, eps);
                    floored = max(m, tc.NOISE) / max(p, tc.NOISE);
                    worst = max(worst, abs(log10(floored)));
                    fprintf('    n=%d  py=%9.3e  ml=%9.3e  raw=%8.3g  floored=%8.3g  %s\n', ev.per_n(k).n, p, m, raw, ...
                        floored, rows(i).name);
                    tc.verifyLessThanOrEqual(abs(log10(floored)), tc.DECADES, sprintf( ...
                        'n=%d %s: max error %.3g (MATLAB) vs %.3g (Python)', ev.per_n(k).n, rows(i).name, m, p));
                end
            end
            fprintf('  %d rows compared, worst |log10 floored ratio| = %.2f\n', compared, worst);
        end
    end

    % =============================================================================================
    %  CgaCommon (deterministic)
    % =============================================================================================
    methods (Test)
        function vectorMaps(tc)
            C = nuga.validations.CgaCommon;
            h = tc.J.helpers;
            in = h.inputs;
            tc.verifyEqual(C.DEFAULT_TOLERANCE, h.DEFAULT_TOLERANCE);
            tc.near(C.applyTranslation(in.p, in.t), h.apply_translation, 'applyTranslation');
            tc.near(C.applyTranslation(in.p', in.t), h.apply_translation, 'applyTranslation row/column');
            tc.near(C.applyUniformScaling(in.p, in.s, in.c), h.apply_uniform_scaling, 'applyUniformScaling');
            tc.near(C.applyLinearMap(in.p, in.m), h.apply_linear_map, 'applyLinearMap');
            tc.near(C.applyHyperPlaneReflection(in.p, in.distance, in.normal), h.apply_hyper_plane_reflection, ...
                'applyHyperPlaneReflection');
            tc.near(C.applyPointReflection(in.p, in.c), h.apply_point_reflection, 'applyPointReflection');
            tc.near(C.applyConformalTransversion(in.p, in.t), h.apply_conformal_transversion, ...
                'applyConformalTransversion');
            tc.verifyError(@() C.applyTranslation([1 2 3], [1 2]), 'nuga:ValueError');
        end

        function numerics(tc)
            C = nuga.validations.CgaCommon;
            h = tc.J.helpers;
            in = h.inputs;
            tc.near(C.l2(in.p), h.l2, 'l2');
            tc.near(C.dot(in.p, in.t'), h.dot, 'dot');
            tc.near(C.fro(in.m), h.fro, 'fro');
            tc.near(C.fro(in.p), h.fro_vector, 'fro vector');
            tc.near(C.det(in.m), h.det, 'det');
            tc.verifyEqual(C.det(zeros(0, 0)), h.det_empty, 'det empty');
            tc.near(C.linf(in.p), h.linf, 'linf');
            tc.verifyEqual(C.linf(zeros(0, 1)), h.linf_empty, 'linf empty');
            tc.verifyTrue(isnan(C.linf([1 NaN])), 'linf propagates NaN');
            got = [C.isNearZero(1e-13), C.isNearZero([1e-13, -2e-13]), C.isNearZero(1e-3, 1e-2), ...
                C.isNearZero([1e-3, 1.0], 1e-2), C.isNearZero(2e-12)];
            tc.verifyEqual(got(:), logical(h.is_near_zero), 'isNearZero');
            got = [C.isNearEqual(1.0, 1.0 + 1e-13), C.isNearEqual(Inf, Inf), C.isNearEqual(in.p, in.p + 1e-14), ...
                C.isNearEqual(in.p, in.t), C.isNearEqual(1.0, 1.1, 0.2), C.isNearEqual(1.0, 1.0 + 1e-11)];
            tc.verifyEqual(got(:), logical(h.is_near_equal), 'isNearEqual');
            tc.verifyError(@() C.dot([1 2 3], [1 2]), 'nuga:ValueError');
        end

        function denseBuilders(tc)
            C = nuga.validations.CgaCommon;
            h = tc.J.helpers;
            tc.near(C.dense(3), h.dense_n, 'dense(n)');
            tc.near(C.dense([1.0, 2.0]), h.dense_copy, 'dense(array)');
            tc.near(C.dense(2, 3), h.dense_rc, 'dense(r, c)');
            tc.near(C.dense(3, @(i) (i - 1)^2), h.dense_rf, 'dense(r, f)');
            tc.near(C.dense(2, 3, @(i, j) 10 * (i - 1) + (j - 1)), h.dense_rcf, 'dense(r, c, f)');
            tc.near(C.dense(2, 2, 7.0), h.dense_rcv, 'dense(r, c, value)');
            tc.near(C.vdense(3), h.vdense_n, 'vdense(n)');
            tc.near(C.vdense(3, 2.5), h.vdense_value, 'vdense(n, value)');
            tc.near(C.vdense(3, @(i) (i - 1) + 0.5), h.vdense_f, 'vdense(n, f)');
            tc.near(C.vdense([1.0, 2.0, 3.0]), h.vdense_copy, 'vdense(vector)');
            tc.near(C.mdense(2, 3), h.mdense_zero, 'mdense(r, c)');
            tc.near(C.mdense(2, 3, 1.25), h.mdense_value, 'mdense(r, c, value)');
            tc.near(C.mdense(2, 3, @(i, j) 10 * (i - 1) + (j - 1)), h.mdense_f, 'mdense(r, c, f)');
            counter = containers.Map({'k'}, {-1});
            tc.near(C.mdense(2, 3, @(varargin) gv1Bump(counter)), h.mdense_order, 'mdense evaluation order');
            tc.verifySize(C.dense(3), [3 1]);
        end

        function shapingHelpers(tc)
            C = nuga.validations.CgaCommon;
            h = tc.J.helpers;
            tc.near(C.columns([1 2 3], [4; 5; 6]), h.columns_args, 'columns(v1, v2)');
            tc.near(C.columns({[1 2], [3 4], [5 6]}), h.columns_list, 'columns({...})');
            tc.near(C.columns([1 2 3; 4 5 6]), h.columns_matrix, 'columns(matrix): rows become columns');
            tc.verifySize(C.columns(), h.columns_none_shape(:)', 'columns()');
            tc.near(C.vecOf(1, 2.5, -3), h.vec_of, 'vecOf');
            sv = h.sub_vector;
            tc.near(C.subVector(sv.v, sv.start_matlab, sv.count), sv.value, 'subVector');
            svc = h.sub_vector_clip;
            tc.near(C.subVector(sv.v, svc.start_matlab, svc.count), svc.value, 'subVector clipped');
            for i = 1:numel(h.trim_end)
                te = h.trim_end(i);
                got = C.trimEnd([1 2 3 4], te.k);
                tc.verifyEqual(reshape(got, 1, []), reshape(double(te.value), 1, []), sprintf('trimEnd k=%d', te.k));
            end
            tc.near(C.quat(1, 2, 3, 4), h.quat, 'quat');
            tc.near(C.quaternion([0.5, -0.5, 0.25, 1.0]), h.quaternion, 'quaternion');
            tc.near(C.normalized([3, 4]), h.normalized_vector, 'normalized vector');
            tc.near(C.normalized(h.inputs.m), h.normalized_matrix, 'normalized matrix');
            [s, c] = C.sincos(0.7);
            tc.near([s; c], h.sincos, 'sincos');
            tc.near([C.sign(-2.5); C.sign(0.0); C.sign(3.0)], h.sign, 'sign');
            tc.near([C.clamp(5.0, 0.0, 3.0); C.clamp(-1.0, 0.0, 3.0); C.clamp(2.0, 0.0, 3.0)], h.clamp, 'clamp');
            got = [C.isBlank([]), C.isBlank(''), C.isBlank(sprintf('  \t')), C.isBlank('a'), C.isBlank(0)];
            tc.verifyEqual(got(:), logical(h.is_blank), 'isBlank');
            a = C.rad(0.3);
            tc.verifyClass(a, 'nuga.geometry.PolarAngle');
            tc.near([a.RadiansValue; a.CosValue; a.SinValue], h.rad, 'rad');
        end

        function assertionMessages(tc)
            C = nuga.validations.CgaCommon;
            m = tc.J.messages;
            tc.verifyEqual(tc.message(@() C.check(false)), m.check_default);
            tc.verifyEqual(tc.message(@() C.check(0, 'custom text')), m.check_text);
            tc.verifyEmpty(tc.message(@() C.check(true)));
            tc.verifyEqual(tc.message(@() C.checkApprox(1.0, 2.0, 0.5, 'approx')), m.check_approx);
            tc.verifyEqual(tc.message(@() C.checkApprox(0.25, 0.5, 1e-3, 'approx2')), m.check_approx_tol);
            tc.verifyEmpty(tc.message(@() C.checkApprox(1.0, 1.2, 0.5, 'x')));
            tc.verifyEqual(tc.message(@() C.checkEqual(3, 4, 'equal')), m.check_equal);
            tc.verifyEqual(tc.message(@() C.checkEqual('ab', 'cd', 'text')), m.check_equal_text);
            tc.verifyEmpty(tc.message(@() C.checkEqual(4, 4, 'x')));
            tc.verifyEqual(tc.message(@() C.checkBeOneOf(3, 1, 2, 'Message', 'one of')), m.check_be_one_of);
            tc.verifyEqual(tc.message(@() C.checkBeOneOf(3, 1, 'Message', 'single')), m.check_be_one_of_single);
            tc.verifyEmpty(tc.message(@() C.checkBeOneOf(2, 1, 2, 'Message', 'x')));
            k = nuga.geometry.CGaBladeKind.FLAT;
            tc.verifyEmpty(tc.message(@() C.checkEqual(k, nuga.geometry.CGaBladeKind.FLAT)));
            tc.verifyNotEmpty(tc.message(@() C.checkEqual(k, nuga.geometry.CGaBladeKind.ROUND)));
            tc.verifyNotEmpty(tc.message(@() C.checkApprox(NaN, 0, 1)), 'NaN fails checkApprox');
        end
    end

    % =============================================================================================
    %  CgaRandom (distribution properties) and evaluator helpers (deterministic)
    % =============================================================================================
    methods (Test)
        function cgaRandom(tc)
            r = nuga.validations.CgaRandom(7);
            r2 = nuga.validations.CgaRandom(7);
            tc.verifyTrue(isa(r, 'nuga.validations.CsRandom'));
            tc.verifyEqual(r.getMathNetRealVector(6, 2.0), r2.getMathNetRealVector(6, 2.0), 'same seed, same stream');
            x = arrayfun(@(~) r.getFloat64(-10, 10), 1:500);
            tc.verifyTrue(all(x >= -10 & x < 10), 'getFloat64(lo, hi) range');
            x = arrayfun(@(~) r.getFloat64(), 1:200);
            tc.verifyTrue(all(x >= 0 & x < 1), 'getFloat64() range');
            v = r.getMathNetRealVector(5, 3.0);
            tc.verifySize(v, [5 1]);
            tc.verifyTrue(all(abs(v) <= 3.0));
            tc.verifySize(r.getMathNetRealVector(4), [4 1]);
            for i = 1:20
                q = r.getMathNetRotationMatrix(4);
                tc.verifyEqual(q' * q, eye(4), 'AbsTol', 1e-13, 'rotation orthogonal');
                tc.verifyEqual(det(q), 1.0, 'AbsTol', 1e-12, 'rotation det +1');
            end
            q = r.getMathNetOrthogonalMatrix(5);
            tc.verifyEqual(q' * q, eye(5), 'AbsTol', 1e-13, 'orthogonal');
            s = r.getMathNetRealSymmetricDenseMatrix(4);
            tc.verifyEqual(s, s', 'symmetric');
            tc.verifyTrue(all(abs(s(:)) <= 1));
            tc.verifyClass(nuga.validations.CgaRandom().Generator, 'RandStream');
        end

        function evaluatorHelpers(tc)
            d = tc.J.evaluator_helpers;
            e = nuga.validations.CanonicalCGaAccuracyEvaluator(3, 1);
            sp = e.Space;
            eu = sp.EuclideanSpaceBase;
            aSub = eu.subspace(d.ma, 2.0);
            bSub = eu.subspace(d.mb, -1.5);
            att = eu.subspace(d.att_basis, d.att_weight);
            att2 = eu.subspace(d.att2_basis, d.att2_weight);
            comps = sp.decodeOpnsBlade(sp.opnsRound(d.c, att, d.rsq));
            tc.near(e.rotateInPlane(d.x, d.u, d.v, 0.9), d.rotate_in_plane, 'rotateInPlane');
            tc.near(e.toEuclidean(d.conformal), d.to_euclidean, 'toEuclidean');
            tc.near(e.mapPoint(sp.translation(d.t), d.x), d.map_point, 'mapPoint');
            tc.near(e.relativeError(d.x, d.c), d.relative_error, 'relativeError');
            tc.near([e.scalarError(2.5, 2.0); e.scalarError(0.3, 0.1)], d.scalar_error, 'scalarError');
            tc.near(e.projectOnto(d.q, d.x), d.project_onto, 'projectOnto');
            tc.near(e.footPoint(d.q, d.c), d.foot_point, 'footPoint');
            tc.near(e.distanceToRound(d.q, d.c, 1.5, d.x), d.distance_to_round, 'distanceToRound');
            got = [e.subspaceError(aSub, d.mb ./ vecnorm(d.mb)), e.subspaceError(att2, d.q), ...
                e.subspaceError(aSub, zeros(3, 0))];
            tc.near(got, d.subspace_error, 'subspaceError');
            got = [e.attitudeError(aSub, bSub), e.attitudeError(aSub, aSub.times(-1.0)), e.attitudeError(aSub, att2), ...
                e.attitudeError(eu.subspace(zeros(3, 0), 2.0), eu.subspace(zeros(3, 0), -3.0))];
            tc.near(got, d.attitude_error, 'attitudeError');
            kRound = nuga.geometry.CGaBladeKind.ROUND;
            kFlat = nuga.geometry.CGaBladeKind.FLAT;
            got = [e.componentsError(comps, kRound, att, d.c, d.rsq), e.componentsError(comps, kFlat, att2, d.x, 3.0), ...
                e.componentsError(comps, kRound, att, [], -1.0)];
            tc.near(got, d.components_error, 'componentsError');
            rotated = e.rotateAttitude(att, d.u, d.v, 0.4);
            b = rotated.BasisMatrix;
            tc.near(b * b', d.rotate_attitude_basis_projector, 'rotateAttitude span');
            tc.near(rotated.Weight, d.rotate_attitude_weight, 'rotateAttitude weight');
            tc.near(e.coordinates([4 5 6 7]), d.coordinates, 'coordinates');
            tc.near(e.unitBasisVector(2), d.unit_basis_vector_1, 'unitBasisVector (1-based)');
            tc.near([e.flag(true); e.flag(false)], d.flag, 'flag');
            % guard / pyMin / runFullBenchmarks
            tc.verifyEqual(e.guard(@gv1Throw), e.FAILURE_SCORE, 'guard score');
            tc.verifyEqual(e.LastGuardError.identifier, 'nuga:ValueError');
            tc.verifyEqual(e.guard(@() 0.25), 0.25);
            E = 'nuga.validations.CanonicalCGaAccuracyEvaluator';
            tc.verifyTrue(isnan(feval([E '.pyMin'], NaN, 1.0)), 'Python min keeps a NaN first argument');
            tc.verifyEqual(feval([E '.pyMin'], 1.0, NaN), 1.0);
            tc.verifyEqual(feval([E '.pyMin'], 3.0, 2.0), 2.0);
            evs = nuga.validations.CanonicalCGaAccuracyEvaluator.runFullBenchmarks(1, 42, 1, 2);
            tc.verifyEqual(numel(evs), 1, 'runFullBenchmarks starts at n = 2');
            tc.verifyEqual(evs{1}.EuclideanDimensions, 2);
            tc.verifyEmpty(evs{1}.failures());
        end
    end
end

function v = gv1Bump(counter)
% Increment and return the counter held in a containers.Map handle (mdense evaluation order).
v = counter('k') + 1;
counter('k') = v;
end

function v = gv1Throw()
% A trial that raises nuga:ValueError (guard test).
v = 0;
error('nuga:ValueError', 'boom');
end
