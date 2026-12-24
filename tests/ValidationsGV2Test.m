classdef ValidationsGV2Test < matlab.unittest.TestCase
    %VALIDATIONSGV2TEST nuga.validations.WittCGaAccuracyEvaluator against NuGApy (validations/witt_cga_accuracy.py).
    %   The data (tests/data_validations_gv2.json) comes from tools/reference/gen_validations_gv2.py:
    %   the result lines of WittCGaAccuracyEvaluator.run_full_benchmarks for Euclidean dimensions
    %   2..4, seed 42 and 15 trials, the failure count of the "witt-cga-accuracy" suite at the same
    %   settings, and reference values of the deterministic evaluator helpers on explicit inputs.
    %
    %   The random streams of NumPy and MATLAB differ, so the evaluator values are not compared.
    %   The checks are:
    %   - the suite entry point (runWittCgaAccuracy) at the same settings gives the same failure
    %     count as Python;
    %   - the same benchmark lines (dimension, note, name) in the same order;
    %   - every line that passes in Python passes in MATLAB;
    %   - the maximum errors are of the same order: with both floored at ERROR_FLOOR, the median
    %     |log10(MATLAB/Python)| is at most MAX_MEDIAN_DECADES, its 95th percentile at most
    %     MAX_P95_DECADES and its maximum at most MAX_DECADES. The ratios are logged;
    %   - the helpers to ~1e-12 (blade results through orientation-invariant errors and projectors).
    %
    %   Run time: about 1 minute (the evaluator at the generator settings).

    properties
        D               % decoded JSON
        Bad             % failure count returned by runWittCgaAccuracy
        Results         % cell of nuga.validations.BenchmarkResult over all dimensions
    end

    properties (Constant)
        Tol = 1e-12                 % helpers: relative tolerance (absolute below 1)
        ERROR_FLOOR = 1e-15         % both maximum errors are floored here before the ratio
        MAX_MEDIAN_DECADES = 0.5    % bound of the median |log10(MATLAB/Python)|
        MAX_P95_DECADES = 1.5       % bound of its 95th percentile
        MAX_DECADES = 3.5           % bound of its maximum (few trials: one ill-conditioned draw)
    end

    methods (TestClassSetup)
        function runEvaluator(tc)
            file = fullfile(fileparts(mfilename('fullpath')), 'data_validations_gv2.json');
            tc.D = jsondecode(fileread(file));
            d = tc.D;
            [tc.Bad, evaluators] = nuga.validations.WittCGaAccuracyEvaluator.runWittCgaAccuracy( ...
                d.dims(1), d.dims(end), d.trials, d.seed);
            res = {};
            for k = 1:numel(evaluators)
                res = [res, evaluators{k}.Results]; %#ok<AGROW>
            end
            tc.Results = res;
        end
    end

    methods (Static)
        function x = num(v)
            %NUM JSON number or the strings "nan" / "inf" / "-inf".
            if ischar(v) || isstring(v)
                x = str2double(strrep(char(v), 'inf', 'Inf'));
            else
                x = double(v);
            end
        end
    end

    methods (Test)
        function suiteFailureCount(tc)
            tc.verifyEqual(tc.Bad, tc.D.suite_failures);
        end

        function sameLinesInSameOrder(tc)
            rows = tc.D.rows;
            tc.assertEqual(numel(tc.Results), numel(rows), 'number of result lines');
            for i = 1:numel(rows)
                r = tc.Results{i};
                tc.verifyEqual(r.Dimensions, rows(i).dims, sprintf('line %d dimension', i));
                tc.verifyEqual(r.Note, rows(i).note, sprintf('line %d note', i));
                tc.verifyEqual(r.Name, rows(i).name, sprintf('line %d name', i));
                tc.verifyEqual(r.DisplayTolerance, ValidationsGV2Test.num(rows(i).tolerance), sprintf('line %d tolerance', i));
            end
        end

        function pythonPassImpliesMatlabPass(tc)
            rows = tc.D.rows;
            n = min(numel(rows), numel(tc.Results));
            for i = 1:n
                r = tc.Results{i};
                if rows(i).passed
                    tc.verifyTrue(r.Passed, sprintf('n=%d %s: MATLAB max %.3e (Python %.3e)', rows(i).dims, ...
                        rows(i).name, r.MaxError, ValidationsGV2Test.num(rows(i).max_error)));
                end
            end
        end

        function maxErrorsOfSameOrder(tc)
            rows = tc.D.rows;
            n = min(numel(rows), numel(tc.Results));
            fl = ValidationsGV2Test.ERROR_FLOOR;
            lr = nan(n, 1);
            for i = 1:n
                m = tc.Results{i}.MaxError;
                p = ValidationsGV2Test.num(rows(i).max_error);
                if rows(i).passed && tc.Results{i}.Passed
                    lr(i) = log10(max(m, fl) / max(p, fl));
                end
            end
            ok = ~isnan(lr);
            a = abs(lr(ok));
            medianDecades = median(a);
            p95Decades = prctile(a, 95);
            maxDecades = max(a);
            lines = {sprintf('max-error ratios over %d lines: median |log10| %.2f, p95 %.2f, max %.2f', ...
                numel(a), medianDecades, p95Decades, maxDecades)};
            [~, order] = sort(abs(lr), 'descend', 'MissingPlacement', 'last');
            for j = order(1:min(5, sum(ok))).'
                lines{end + 1} = sprintf('  n=%d %+5.2f decades (MATLAB %.2e, Python %.2e) %s', rows(j).dims, lr(j), ...
                    tc.Results{j}.MaxError, ValidationsGV2Test.num(rows(j).max_error), rows(j).name); %#ok<AGROW>
            end
            tc.log(1, strjoin(lines, newline));
            tc.verifyLessThanOrEqual(medianDecades, ValidationsGV2Test.MAX_MEDIAN_DECADES);
            tc.verifyLessThanOrEqual(p95Decades, ValidationsGV2Test.MAX_P95_DECADES);
            tc.verifyLessThanOrEqual(maxDecades, ValidationsGV2Test.MAX_DECADES);
        end

        function constantsAndGuard(tc)
            h = tc.D.helpers;
            ev = nuga.validations.WittCGaAccuracyEvaluator(3, 1, 42);
            tc.verifyEqual(ev.SpaceName, h.space_name);
            tc.verifyEqual(ev.DisplayTolerance, h.display_tolerance);
            tc.verifyEqual(nuga.validations.WittCGaAccuracyEvaluator.FAILURE_SCORE, 10.0);
            tc.verifyEqual(nuga.validations.WittCGaAccuracyEvaluator.KIND_ROUND, nuga.geometry.CGaBladeKind.ROUND);
            tc.verifyClass(ev.Space, 'nuga.geometry.WittCGaGeometricSpace');
            tc.verifyClass(ev.CanonicalSpace, 'nuga.geometry.CanonicalCGaGeometricSpace');
            tc.verifyEqual(ev.guard(@() 2.5), 2.5);
            tc.verifyEqual(ev.guard(@() error('nuga:ValueError', 'x')), 10.0);
            tc.verifyEqual(ev.flag(true), 0.0);
            tc.verifyEqual(ev.flag(false), 1.0);
            tc.verifyEmpty(ev.failures());
        end

        function helpers(tc)
            h = tc.D.helpers;
            t = ValidationsGV2Test.Tol;
            near = @(a, b, msg) tc.verifyEqual(double(a), double(b), 'AbsTol', t, 'RelTol', t, msg);
            ev = nuga.validations.WittCGaAccuracyEvaluator(3, 1, 42);
            sp = ev.Space;
            euclid = sp.EuclideanSpaceBase;

            near(ev.wittToCanonicalVector(h.witt_v), h.witt_to_canonical_vector, 'wittToCanonicalVector');
            near(ev.wittToCanonicalColumns(h.witt_cols), h.witt_to_canonical_columns, 'wittToCanonicalColumns');
            tc.verifyEqual(ev.wittBasisSubscripts(false), reshape(h.subscripts_text, 1, []), 'subscripts (text)');
            tc.verifyEqual(ev.wittBasisSubscripts(true), reshape(h.subscripts_latex, 1, []), 'subscripts (LaTeX)');

            near(ev.rotateInPlane(h.x, h.u, h.v, h.angle), h.rotate_in_plane, 'rotateInPlane');
            near(ev.relativeError([1.0; 2.0; 3.1], [1.0; 2.0; 3.0]), h.relative_error_1, 'relativeError 1');
            near(ev.relativeError([0.1; 0.2; 0.0], [0.1; 0.1; 0.1]), h.relative_error_2, 'relativeError 2');
            near(ev.toEuclidean(h.conformal), h.to_euclidean, 'toEuclidean');
            near(ev.projectOnto(h.q, h.p), h.project_onto, 'projectOnto');
            near(ev.footPoint(h.q, h.p), h.foot_point, 'footPoint');
            near(ev.distanceToRound(h.q, h.c, 1.5, h.p), h.distance_to_round, 'distanceToRound');
            near(ev.scalarError(3.5, 3.0), h.scalar_error_1, 'scalarError 1');
            near(ev.scalarError(0.2, 0.1), h.scalar_error_2, 'scalarError 2');
            near(ev.coordinates([4.0; 5.0; 6.0; 7.0]), h.coordinates, 'coordinates');
            near(ev.unitBasisVector(2), h.unit_basis_vector_py1, 'unitBasisVector (Python index 1)');

            s1 = euclid.subspace(h.b1, 2.0);
            s2 = euclid.subspace(h.b2, -1.5);
            s3 = euclid.subspace(h.b3, 0.7);
            [q1, ~] = qr(h.b1, 'econ');
            tc.verifyLessThan(ev.subspaceError(s1, q1), 1e-14, 'subspaceError (same span)');
            tc.verifyLessThan(h.subspace_error_same, 1e-14, 'Python subspaceError (same span)');
            near(ev.subspaceError(s1, h.q), h.subspace_error_other, 'subspaceError (other span)');
            near(ev.subspaceError(s1, h.q(:, 1)), h.subspace_error_dims, 'subspaceError (dimensions)');
            near(ev.subspaceError(euclid.scalar(1.0), zeros(3, 0)), h.subspace_error_empty, 'subspaceError (empty)');
            near(ev.attitudeError(s1, s2), h.attitude_error_same_span, 'attitudeError (same span, opposite orientation)');
            near(ev.attitudeError(s1, s3), h.attitude_error_other_span, 'attitudeError (other span)');
            near(ev.attitudeError(euclid.scalar(2.5), euclid.scalar(-1.0)), h.attitude_error_scalars, 'attitudeError (scalars)');
            near(ev.attitudeError(s1, euclid.vector(h.u)), h.attitude_error_dims, 'attitudeError (grades)');

            mk = sp.MinkowskiSpaceBase;
            near(ev.bladeError(mk.subspace(h.w1, 1.25), mk.subspace(h.w2, 3.0)), h.blade_error_same_span, 'bladeError (same span)');
            near(ev.bladeError(mk.subspace(h.w1, 1.25), mk.subspace(h.w1(:, [2 1]) + 0.1, 0.5)), h.blade_error_other_span, ...
                'bladeError (other span)');

            attitude = euclid.subspace(h.b1, 1.7);
            comps = sp.decodeOpnsBlade(sp.opnsRound(h.center, attitude, h.r_sq));
            near(ev.componentsError(comps, nuga.geometry.CGaBladeKind.ROUND, euclid.subspace(h.b1, 1.3), ...
                h.center + [1e-3; 0; 0], h.r_sq + 0.05), h.components_error_close, 'componentsError (close)');
            near(ev.componentsError(comps, nuga.geometry.CGaBladeKind.FLAT, euclid.subspace(h.b3, 1.7), [], -h.r_sq), ...
                h.components_error_none, 'componentsError (no centre)');

            rotated = ev.rotateAttitude(attitude, h.u, h.v, h.angle);
            pyRotated = euclid.subspace(h.rotate_attitude_basis, h.rotate_attitude_weight, true);
            tc.verifyLessThan(ev.attitudeError(rotated, pyRotated), 1e-12, 'rotateAttitude (oriented blade)');
            near(rotated.BasisMatrix * rotated.BasisMatrix.', h.rotate_attitude_basis * h.rotate_attitude_basis.', ...
                'rotateAttitude (projector)');
            near(abs(rotated.Weight), abs(h.rotate_attitude_weight), 'rotateAttitude (|weight|)');

            near(ev.mapPoint(sp.translation(h.t), h.x), h.map_point_translation, 'mapPoint (translation)');
            near(ev.mapPoint(sp.euclideanRotationFromPlaneAngle(h.u, h.v, nuga.geometry.PolarAngle(0.7)), h.x), ...
                h.map_point_rotation, 'mapPoint (rotation)');
            near(ev.mapPoint(sp.sphericalInversion(h.center, h.r_sq), h.x), h.map_point_inversion, 'mapPoint (inversion)');
        end

        function randomHelpersContracts(tc)
            % The random helpers cannot be compared with Python; check their contracts.
            ev = nuga.validations.WittCGaAccuracyEvaluator(4, 1, 7);
            u = ev.randomUnitVector();
            tc.verifyEqual(norm(u), 1.0, 'AbsTol', 1e-14);
            [a, b] = ev.randomOrthonormalPair();
            tc.verifyEqual([a b].' * [a b], eye(2), 'AbsTol', 1e-14);
            q = ev.randomOrthonormalBasis(3);
            tc.verifyEqual(q.' * q, eye(3), 'AbsTol', 1e-14);
            tc.verifyEqual(norm(ev.randomUnitVectorK(2)), 1.0, 'AbsTol', 1e-14);
            for k = 1:20
                g = ev.randomFlatGrade();
                tc.verifyTrue(g >= 1 && g <= 3);
                g = ev.randomRoundGrade();
                tc.verifyTrue(g >= 1 && g <= 4);
            end
            pts = ev.affinelyIndependentPoints([1; 2; 3; 4], q);
            tc.verifySize(pts, [4 4]);
            tc.verifyEqual(rank(pts(:, 2:end) - pts(:, 1)), 3);
            r = ev.randomSquaredRadius();
            tc.verifyTrue(r >= 0.1 && r < 10.1);
        end
    end
end
