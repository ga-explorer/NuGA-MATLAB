classdef QuadraticSpaceTest < matlab.unittest.TestCase
    %QUADRATICSPACETEST nuga.QuadraticSpaceBase / QuadraticSpace / EuclideanQuadraticSpace against NuGApy.
    %   Reference data: tools/reference/gen_quadratic_space.py (Euclidean spaces, n = 2..6).
    %   Lane-order kernels agree bit for bit, LAPACK-based results to ~1e-12 relative.
    %   Non-unique results are compared through invariants: the image of a frame under a
    %   Procrustes map of k < n columns, projectors of eigenspaces and fitted blades,
    %   weighted Plucker coordinates up to the orientation of the basis. The generic
    %   (non-Euclidean) code of QuadraticSpaceBase runs here through its Hidden helpers,
    %   which also work for M = I. Tests that need EuclideanSubspace / EuclideanBivector /
    %   EuclideanSimilitude are skipped (assumption failure) while those files do not exist.

    properties
        R       % reference data
        Root    % NuGA-MATLAB folder
    end

    properties (Constant)
        DIMS = 2:6
        TOL = 1e-12
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            tc.Root = fileparts(here);
            addpath(tc.Root);
            tc.R = load(fullfile(here, 'data_quadratic_space.mat'));
        end
    end

    methods (Access = private)
        function [s, r] = space(tc, n)
            r = tc.R.(sprintf('e%d', n));
            s = nuga.EuclideanQuadraticSpace.euclidean(n);
        end

        function near(tc, actual, expected, rel, msg)
            e = expected(:);
            scale = max([1; abs(e(isfinite(e)))]);
            tc.verifyEqual(size(actual), size(expected), [msg ' (size)']);
            if isequal(size(actual), size(expected))
                tc.verifyEqual(isnan(actual), isnan(expected), [msg ' (NaN pattern)']);
                ok = ~isnan(expected);
                tc.verifyEqual(actual(ok), expected(ok), 'AbsTol', rel * scale, msg);
            end
        end

        function needs(tc, varargin)
            for k = 1:numel(varargin)
                f = fullfile(tc.Root, '+nuga', [varargin{k} '.m']);
                tc.assumeTrue(exist(f, 'file') == 2, sprintf('nuga.%s not written yet', varargin{k}));
            end
        end

        function names = cellNames(tc, value) %#ok<INUSL>
            if iscell(value)
                names = cellfun(@strtrim, value(:).', 'UniformOutput', false);
            else
                names = cellstr(value).';
            end
        end

        function verifyPythonError(tc, fn, pythonType, msg)
            tc.verifyError(fn, ['nuga:' strtrim(pythonType)], msg);
        end

        function verifyPluckerUpToSign(tc, sub, expected, msg)
            p = QuadraticSpaceTest.plucker(sub);
            tc.verifyEqual(size(p), size(expected), [msg ' (size)']);
            if isequal(size(p), size(expected))
                sgn = sign(p.' * expected);
                if sgn == 0
                    sgn = 1;
                end
                tc.near(sgn * p, expected, 1e-11, msg);
            end
        end
    end

    methods (Static, Access = private)
        function P = projector(B)
            P = B * B.';
        end

        function p = plucker(sub)
            B = sub.BasisMatrix;
            [n, k] = size(B);
            if k == 0
                p = sub.Weight;
                return;
            end
            rows = nchoosek(1:n, k);
            p = zeros(size(rows, 1), 1);
            for r = 1:size(rows, 1)
                p(r) = sub.Weight * det(B(rows(r, :), :));
            end
        end

        function [vals, P, dims] = eigData(result, n)
            vals = [result.Eigenvalue].';
            [~, order] = sortrows([real(vals), imag(vals)]);
            vals = vals(order);
            P = zeros(n, n, max(1, numel(result)));
            dims = zeros(numel(result), 1);
            for i = 1:numel(order)
                B = result(order(i)).Subspace.BasisMatrix;
                P(:, :, i) = B * B.';
                dims(i) = size(B, 2);
            end
        end
    end

    methods (Test)
        % ------------------------------------------------ no sibling class needed

        function constructionAndFlags(tc)
            for n = tc.DIMS
                [s, r] = tc.space(n);
                msg = sprintf('n=%d', n);
                tc.verifyClass(s, 'nuga.EuclideanQuadraticSpace');
                tc.verifyTrue(isa(s, 'nuga.QuadraticSpace') && isa(s, 'nuga.QuadraticSpaceBase') ...
                    && isa(s, 'nuga.BladeFactoryMixin') && isa(s, 'nuga.EigenspaceMixin'), msg);
                tc.verifyEqual(s.Dimensions, n, msg);
                tc.verifyEqual(s.Tolerances.Dimensions, n, msg);
                tc.verifyClass(s.BaseGrassmannSpace, 'nuga.GrassmannSpace');
                tc.verifyEqual(s.BaseGrassmannSpace.Dimensions, n, msg);
                tc.verifyEqual(s.toString(), r.repr, msg);
                flags = double([s.IsDegenerate, s.IsPositiveDefinite, s.IsNegativeDefinite, s.IsDefinite, ...
                    s.IsEuclidean, s.IsGalilean, s.IsMinkowski, s.IsPseudoEuclidean, s.IsCanonical, ...
                    s.IsDiagonal, s.IsNonEuclidean, s.IsNonEuclideanDiagonal, s.IsNonDiagonal, s.isValid()]);
                tc.verifyEqual(flags, r.flags(:).', msg);
                tc.verifyEqual(double(s.MetricMatrixKind), r.kind, msg);
                tc.verifyEqual(s.MetricMatrixKind, nuga.QuadraticSpaceMetricMatrixKind.EUCLIDEAN, msg);
                tc.verifyEqual(s.MetricMatrixDeterminant, r.det(:).', msg);
                tc.verifyEqual(s.MetricRank, r.rank, msg);
                tc.verifyEqual(s.MetricEntryScale, r.mes, msg);
                tc.verifyEqual(s.MetricCheckTolerance, r.mct, msg);
                tc.verifyEqual(s.MetricMatrix, eye(n), msg);
                tc.verifyEqual(s.MetricMatrixInverse, eye(n), msg);
                tc.verifyEqual(s.getMetricMatrix(), eye(n), msg);
                tc.verifyEqual(s.getMetricMatrixInverse(), eye(n), msg);
                tc.verifyTrue(s.isSameMetric(nuga.EuclideanQuadraticSpace.euclidean(n)), msg);
                tc.verifyFalse(s.isSameMetric(nuga.EuclideanQuadraticSpace.euclidean(n + 1)), msg);
                tc.verifyFalse(s.isSameMetric(nuga.GrassmannSpace.grassmann(n)), msg);
                tc.verifyEqual(s.toEuclideanSpace().Dimensions, n, msg);
            end
            t = nuga.NumericalLinearAlgebraTolerances.fromDimensions(7);
            tc.verifyEqual(nuga.EuclideanQuadraticSpace.euclidean(3, t).Tolerances.Dimensions, 3);
            tc.verifyEqual(nuga.EuclideanQuadraticSpace.euclidean(3, 1e-11).Tolerances.Zero, 1e-11);
            tc.verifyError(@() nuga.EuclideanQuadraticSpace(0, t), 'nuga:ValueError');
            tc.verifyError(@() nuga.EuclideanQuadraticSpace(-1, t), 'nuga:ValueError');
            tc.verifyError(@() nuga.EuclideanQuadraticSpace(2, nuga.NumericalLinearAlgebraTolerances('Zero', -1)), ...
                'nuga:ValueError');
        end

        function classStructure(tc)
            % the Abstract / hook layout the family spaces build on
            mc = ?nuga.QuadraticSpaceBase;
            props = mc.PropertyList;
            abstractNames = {props([props.Abstract]).Name};
            tc.verifyEqual(sort(abstractNames), sort({'MetricMatrixKind', 'MetricMatrix', 'MetricMatrixInverse', ...
                'MetricMatrixDeterminant', 'IsPositiveDefinite', 'IsNegativeDefinite', 'IsDefinite', 'IsEuclidean', ...
                'IsGalilean', 'IsMinkowski', 'IsPseudoEuclidean', 'IsCanonical', 'IsDiagonal'}));
            dep = props(strcmp({props.Name}, 'IsDegenerate'));
            tc.verifyTrue(dep.Dependent);
            hook = mc.MethodList(strcmp({mc.MethodList.Name}, 'isDegenerateImpl'));
            tc.verifyTrue(hook.Hidden);
            mq = ?nuga.QuadraticSpace;
            create = mq.MethodList(strcmp({mq.MethodList.Name}, 'createSubspace'));
            tc.verifyTrue(create.Abstract && create.Hidden);
            tc.verifyTrue(mq.Abstract);
        end

        function metricQueries(tc)
            for n = tc.DIMS
                [s, r] = tc.space(n);
                msg = sprintf('n=%d', n);
                tc.verifyEqual(s.innerProduct(r.u, r.v), r.inner, msg);         % lane order: bitwise
                tc.verifyEqual(s.normSquared(r.u), r.normsq, msg);
                tc.verifyEqual(s.distanceSquared(r.u, r.v), r.dist2, msg);
                tc.verifyEqual(s.distance(r.u, r.v), r.dist, msg);
                tc.verifyEqual(s.norm(r.u), r.norm, msg);
                tc.verifyEqual(double(s.isNullVector(r.u)), r.null_u, msg);
                tc.verifyEqual(double(s.isNullVector(r.tiny)), r.null_tiny, msg);
                tc.verifyEqual(s.inversePseudoscalarWeight(), r.ipw, msg);
                items = zeros(n);
                for i = 1:n
                    for j = 1:n
                        items(i, j) = s.metricMatrixItem(i, j);
                    end
                end
                tc.verifyEqual(items, r.items, msg);
                ditems = arrayfun(@(i) s.metricMatrixDiagonalItem(i), (1:n).');
                tc.verifyEqual(ditems, r.ditems, msg);
                tc.verifyEqual(s.getMetricMatrixDiagonal(), r.mdiag, msg);
                tc.verifyEqual(s.basisVector(n), r.bv_last, msg);
                tc.verifyEqual(s.basisColumnVectors(n, 1), r.bcv, msg);
                tc.verifyEqual(s.basisColumnVectors([n, 1]), r.bcv, msg);
                tc.verifyEqual(s.getMetricCoordinateTransform(), r.mct_transform, msg);
                tc.verifyEqual(s.getMetricWeightedVector(r.u.'), r.wv, msg);
                tc.verifyPythonError(@() s.basisVector(n + 1), r.err_basis_vector, msg);
                tc.verifyPythonError(@() s.basisVector(0), r.err_basis_vector, msg);
                tc.verifyPythonError(@() s.basisColumnVectors(1, n + 1), r.err_bcv, msg);
                tc.verifyPythonError(@() s.metricMatrixItem(n + 1, 1), r.err_item, msg);
                tc.verifyPythonError(@() s.metricMatrixDiagonalItem(0), r.err_ditem, msg);
                tc.verifyPythonError(@() s.getMetricGramMatrix(ones(n + 1, 2)), r.err_gram_rows, msg);
            end
        end

        function gramTests(tc)
            for n = tc.DIMS
                [s, r] = tc.space(n);
                msg = sprintf('n=%d', n);
                tc.verifyEqual(s.getMetricGramMatrix(r.g_B), r.gram_B, msg);     % lane order: bitwise
                tc.verifyEqual(size(s.getMetricGramMatrix(zeros(n, 0))), [0 0], msg);
                tc.near(s.getReciprocalFrame(r.g_B), r.recip_B, tc.TOL, [msg ' reciprocal']);
                tc.near(s.getReciprocalFrame(r.g_Bdef), r.recip_Bdef, 1e-9, [msg ' reciprocal (rank deficient)']);
                tc.verifyEqual(s.getMetricWeightedColumnVectors(r.g_B), r.wcv_B, msg);
                names = tc.cellNames(r.g_names);
                for i = 1:numel(names)
                    m = r.(['g_' names{i}]);
                    if isempty(m)
                        m = zeros(n, 0);
                    end
                    row = double([s.isMetricOrthonormal(m), s.isMetricPseudoOrthonormal(m), ...
                        s.checkColumnEuclideanGram(m, false), s.checkColumnEuclideanGram(m, true), ...
                        s.checkColumnGram(m, false), s.checkColumnGram(m, true)]);
                    tc.verifyEqual(row, r.g_table(i, :), sprintf('%s %s', msg, names{i}));
                end
                tc.verifyEqual(double(s.isMetricOrthonormal(eye(n + 1))), r.g_wrong_rows, msg);
            end
        end

        function isometryAndSimilarityTests(tc)
            for n = tc.DIMS
                [s, r] = tc.space(n);
                names = tc.cellNames(r.i_names);
                for i = 1:numel(names)
                    msg = sprintf('n=%d %s', n, names{i});
                    m = r.(['i_' names{i}]);
                    [isSim, sig] = s.isSimilarityMap(m);
                    [isSim2, sig4] = s.isSimilarity(m);
                    [res, sig2] = s.getSimilarityMapRatio(m);
                    [res3, sig3] = s.getEuclideanSimilarityMapRatio(m);
                    row = [s.isMetricIsometry(m), s.isIsometryMap(m), s.isAntiIsometryMap(m), ...
                        s.gramMatchesEuclidean(m, 1.0), s.gramMatchesEuclidean(m, -1.0), ...
                        s.gramMatchesMetric(m, 1.0), s.gramMatchesMetric(m, -1.0), ...
                        isSim, sig, res, sig2, res3, sig3, ...
                        s.estimateSimilarityScaleSquared(m), s.estimateSimilarityScale(m), ...
                        s.isBivectorExp(m), s.isIsometryInExpImage(m), ...
                        s.isIsometryInExpImageCore(m, true), s.isIsometryInExpImageCore(m, false), ...
                        s.isMetricSkewSymmetric(m)];
                    expected = r.i_table(i, :);
                    logicalCols = [1:8, 16:20];
                    tc.verifyEqual(double(row(logicalCols)), expected(logicalCols), msg);
                    tc.near(row(9:15), expected(9:15), tc.TOL, msg);
                    tc.verifyEqual(isSim2, isSim, msg);
                    tc.verifyEqual(sig4, sig, msg);
                    tc.verifyEqual(s.isIsometry(m), s.isMetricIsometry(m), msg);
                    tc.verifyEqual(s.isAntiIsometry(m), s.isAntiIsometryMap(m), msg);
                    tc.verifyEqual(s.isSkewSymmetric(m), s.isMetricSkewSymmetric(m), msg);
                end
                tc.verifyEqual(double(s.isMetricIsometry(eye(n + 1))), r.i_wrong_shape);
                tc.verifyPythonError(@() s.getSimilarityMapRatio(eye(n + 1)), r.err_ratio_shape, sprintf('n=%d', n));
                tc.verifyPythonError(@() s.estimateSimilarityScaleSquared(eye(n + 1)), r.err_ratio_shape, sprintf('n=%d', n));
            end
        end

        function expImageAndSkew(tc)
            for n = tc.DIMS
                [s, r] = tc.space(n);
                names = tc.cellNames(r.x_names);
                for i = 1:numel(names)
                    m = r.(['x_' names{i}]);
                    row = double([s.isIsometryInExpImageCore(m, false), s.isIsometryInExpImageCore(m, true), ...
                        s.isIsometryInExpImage(m)]);
                    tc.verifyEqual(row, r.x_table(i, :), sprintf('n=%d %s', n, names{i}));
                end
                row = double([s.isMetricSkewSymmetric(r.Ksk), s.isMetricSkewSymmetric(r.Kbad), ...
                    s.isMetricSkewSymmetric(zeros(n + 1))]);
                tc.verifyEqual(row, r.skew(:).', sprintf('n=%d', n));
            end
        end

        function frameMaps(tc)
            for n = tc.DIMS
                [s, r] = tc.space(n);
                for k = 1:n
                    msg = sprintf('n=%d k=%d', n, k);
                    fa = reshape(r.(sprintf('fa%d', k)), n, k);
                    fb = reshape(r.(sprintf('fb%d', k)), n, k);
                    fc = reshape(r.(sprintf('fc%d', k)), n, k);
                    ex = @(name) reshape(r.(sprintf('%s%d', name, k)), n, []);
                    tc.near(s.getOptimalFrameRotationMatrix(fa, fb) * fa, ex('fr_rot_a'), tc.TOL, [msg ' rotation']);
                    tc.near(s.getOptimalFrameIsometryMatrix(fa, fb) * fa, ex('fr_iso_a'), tc.TOL, [msg ' isometry']);
                    tc.near(s.getOptimalFrameRotationMatrix(fa, fb, linspace(0.5, 1.5, k)) * fa, ex('fr_wrot_a'), ...
                        tc.TOL, [msg ' weighted rotation']);
                    tc.near(s.getOptimalFrameRotationMatrixViaNewton(fa, fb) * fa, ex('fr_nrot_a'), tc.TOL, [msg ' newton rotation']);
                    tc.near(s.getOptimalFrameIsometryMatrixViaNewton(fa, fb) * fa, ex('fr_niso_a'), tc.TOL, [msg ' newton isometry']);
                    tc.near(s.getOptimalSubspaceRotationMatrix(fa, fb), ex('fr_sub'), 1e-10, [msg ' subspace rotation']);
                    [al, M] = s.alignBases(fa, fb);
                    tc.near(al, ex('fr_align'), tc.TOL, [msg ' align']);
                    tc.near(M * fa, ex('fr_align_m_a'), tc.TOL, [msg ' align map']);
                    if k >= n - 1
                        tc.near(s.getOptimalFrameRotationMatrix(fa, fb), ex('fr_rot_full'), 1e-11, [msg ' full rotation']);
                        R = s.getOptimalFrameIsometryViaNewtonCore(fa, fb, @nuga.kernels.Linalg.optimalEuclideanFrameRotation, true);
                        tc.near(R, ex('core_rot'), 1e-10, [msg ' newton core rotation']);
                    end
                    if k == n
                        tc.near(s.getOptimalFrameIsometryMatrix(fa, fb), ex('fr_iso_full'), 1e-11, [msg ' full isometry']);
                        R = s.getOptimalFrameIsometryViaNewtonCore(fa, fb, @nuga.kernels.Linalg.optimalEuclideanFrameIsometry, false);
                        tc.near(R, ex('core_iso'), 1e-10, [msg ' newton core isometry']);
                    end
                    R = s.getOptimalFrameIsometryViaNewtonCore(fa, fc, @nuga.kernels.Linalg.optimalEuclideanFrameRotation, true);
                    tc.near(R * fa, ex('core_rot_iso_a'), 1e-10, [msg ' newton core rotation (isometric frames)']);
                    tc.verifyLessThan(norm(R.' * R - eye(n), 'fro'), 1e-12, msg);
                    tc.verifyGreaterThan(det(R), 0, msg);
                    R = s.getOptimalFrameIsometryViaNewtonCore(fa, fc, @nuga.kernels.Linalg.optimalEuclideanFrameIsometry, false);
                    tc.near(R * fa, ex('core_iso_iso_a'), 1e-10, [msg ' newton core isometry (isometric frames)']);
                    tc.verifyLessThan(norm(R.' * R - eye(n), 'fro'), 1e-12, msg);
                end
                fa = reshape(r.fa1, n, 1);
                tc.verifyEqual(s.getOptimalFrameRotationMatrixViaNewton(fa, fa + 1e-12), r.fr_agree);
                tc.verifyEqual(s.getOptimalFrameIsometryViaNewtonCore(fa, fa + 1e-12, ...
                    @nuga.kernels.Linalg.optimalEuclideanFrameRotation, true), r.core_agree);
                msg = sprintf('n=%d', n);
                tc.verifyPythonError(@() s.validateFramePair(ones(n + 1, 1), ones(n + 1, 1)), r.err_frame_rows, msg);
                tc.verifyPythonError(@() s.validateFramePair(ones(n, 1), ones(n, 2)), r.err_frame_cols, msg);
                tc.verifyPythonError(@() s.getOptimalFrameRotationMatrixViaNewton(ones(n, 1), ones(n, 2)), r.err_newton_cols, msg);
            end
        end

        function newtonHelpers(tc)
            for n = tc.DIMS
                [s, r] = tc.space(n);
                msg = sprintf('n=%d', n);
                tc.near(s.nearestMetricIsometryByNewton(r.X), r.newton_X, 1e-11, [msg ' newton polar']);
                tc.verifyEqual(double(isempty(s.nearestMetricIsometryByNewton(diag([0, ones(1, n - 1)])))), r.newton_sing, msg);
                tc.verifyEqual(double(isempty(s.nearestMetricIsometryByNewton(nan(n)))), r.newton_nan, msg);
                tc.near(s.nearestDefiniteRotation(r.X), r.defrot_X, 1e-11, [msg ' definite rotation']);
                tc.near(nuga.QuadraticSpaceBase.nearestOrthogonalMatrix(r.X), r.nearorth_X, 1e-12, [msg ' nearest orthogonal']);
                tc.verifyEqual(nuga.QuadraticSpaceBase.l1Norm(r.X), r.l1_X, 'RelTol', 1e-15, msg);
                tc.verifyEqual(nuga.QuadraticSpaceBase.l1Norm(zeros(0, 0)), 0.0, msg);
                tc.verifyTrue(isnan(nuga.QuadraticSpaceBase.l1Norm([1 NaN; 2 3])), msg);
                tc.near(s.metricReflectionMatrix(r.w), r.refl_w, 1e-14, [msg ' reflection']);
                tc.verifyPythonError(@() s.metricReflectionMatrix(zeros(n, 1)), r.err_refl_zero, msg);
                for k = 0:n
                    if k == 0
                        fa = zeros(n, 0);
                    else
                        fa = reshape(r.(sprintf('fa%d', k)), n, k);
                    end
                    parts = s.metricOrthonormalComplement(fa);
                    tc.verifyEqual(double(isempty(parts)), r.(sprintf('moc_none%d', k)), sprintf('%s k=%d', msg, k));
                    if ~isempty(parts)
                        tc.near(QuadraticSpaceTest.projector(parts{1}), r.(sprintf('moc_P%d', k)), 1e-12, ...
                            sprintf('%s k=%d complement projector', msg, k));
                        tc.verifyEqual([size(parts{1}, 2), size(parts{2}, 2)], ...
                            [r.(sprintf('moc_np%d', k)), r.(sprintf('moc_nn%d', k))], msg);
                    end
                end
                if isfield(r, 'fdef')
                    tc.verifyEqual(double(isempty(s.metricOrthonormalComplement(r.fdef))), r.moc_def_none, msg);
                end
                if isfield(r, 'tmc')
                    fa = reshape(r.fa2, n, 2);
                    fb = reshape(r.fb2, n, 2);
                    [completion, flip] = s.tryMetricComplementCompletion(fa, fb, eye(n));
                    tc.near(completion, r.tmc, 1e-12, [msg ' complement completion']);
                    tc.verifyEqual(norm(flip), r.tmc_flip_norm, 'AbsTol', 1e-12, msg);
                    tc.verifyLessThan(norm(fa.' * flip), 1e-12, msg);
                end
                tc.verifyEqual(nuga.QuadraticSpaceBase.roundHalfEven(2.5), 2);
                tc.verifyEqual(nuga.QuadraticSpaceBase.roundHalfEven(3.5), 4);
                tc.verifyEqual(nuga.QuadraticSpaceBase.roundHalfEven(2.9999999), 3);
            end
        end

        function bivectorConversionMatrices(tc)
            for n = tc.DIMS
                [s, r] = tc.space(n);
                msg = sprintf('n=%d', n);
                tc.verifyEqual(s.bivectorIsometryGeneratorFromCoefficientsMatrix(r.C), r.bc_gen_from_c, msg);
                tc.verifyEqual(s.bivectorCoefficientsFromIsometryGeneratorMatrix(r.L), r.bc_c_from_gen, msg);
                tc.near(s.bivectorIsometryGeneratorMatrixFromRotorMatrix(r.Rr), r.bc_gen_from_rotor, 1e-11, [msg ' log']);
                tc.near(s.bivectorCoefficientsMatrixFromRotorMatrix(r.Rr), r.bc_c_from_rotor, 1e-11, [msg ' log coefficients']);
                tc.near(s.expOfIsometryGeneratorCore(r.Kr), r.bc_exp, 1e-12, [msg ' exp']);
                tc.near(s.expOfIsometryGeneratorCore(r.L), r.bc_exp_A, 1e-12, [msg ' exp of a non-skew generator']);
                tc.verifyPythonError(@() s.bivectorIsometryGeneratorFromCoefficientsMatrix(r.L), r.err_gen_from_c, msg);
                tc.verifyPythonError(@() s.bivectorCoefficientsFromIsometryGeneratorMatrix(eye(n + 1)), r.err_c_from_gen, msg);
            end
        end

        % ------------------------------------------- tests that need sibling classes

        function similitudes(tc)
            tc.needs('EuclideanSubspace', 'EuclideanBivector', 'EuclideanSimilitude', 'QuadraticSubspace', ...
                'QuadraticBivector', 'QuadraticSimilitude');
            for n = tc.DIMS
                [s, r] = tc.space(n);
                msg = sprintf('n=%d', n);
                plane = s.subspace(r.P1, 1.3, true);
                plane2 = s.subspace(r.P2, -0.4, true);
                blade = s.subspace(r.B2, 0.8);
                sim = @(x) x.getSimilarityMatrix();
                tc.near(sim(s.similitudeFromBivectorCoefficientsMatrix(r.C)), r.sim_fbc, 1e-12, [msg ' fbc']);
                tc.near(sim(s.similitudeFromBivectorIsometryGeneratorMatrix(r.Kr)), r.sim_fbg, 1e-12, [msg ' fbg']);
                tc.near(sim(s.similitudeFromBivectorMatrix(r.Kr)), r.sim_fbm, 1e-12, [msg ' fbm']);
                tc.near(sim(s.similitudeFromIsometryMatrix(r.i_F, 1.7)), r.sim_fim, 1e-12, [msg ' fim']);
                tc.near(sim(s.identitySimilitude(2.0)), r.sim_id, 1e-15, [msg ' identity']);
                tc.near(sim(s.similitudeFromBivector(blade, 1.3)), r.sim_fb_blade, 1e-12, [msg ' fb blade']);
                tc.near(sim(s.similitudeFromBivector(plane)), r.sim_fb_plane, 1e-12, [msg ' fb plane']);
                tc.near(sim(s.similitudeFromBivector(s.bivector(r.C), 2.0)), r.sim_fb_biv, 1e-12, [msg ' fb bivector']);
                tc.near(sim(s.rotation(plane, 0.8)), r.sim_rot, 1e-12, [msg ' rotation']);
                tc.near(sim(s.compositeRotation({{plane, 0.8}, {plane2, -1.1}})), r.sim_crot, 1e-12, [msg ' composite rotation']);
                tc.near(sim(s.compositeRotation(plane, 0.8, plane2, -1.1)), r.sim_crot, 1e-12, [msg ' composite rotation (pairs)']);
                tc.near(sim(s.reflection(plane)), r.sim_refl, 1e-12, [msg ' reflection']);
                tc.near(sim(s.compositeReflection(s.vector(r.u), plane)), r.sim_crefl, 1e-12, [msg ' composite reflection']);
                tc.near(sim(s.compositeReflection({s.vector(r.u), plane})), r.sim_crefl, 1e-12, [msg ' composite reflection (cell)']);
                sm = s.similitudeFromSimilarityMatrix(1.7 * r.i_R);
                tc.near(sim(sm), r.sim_fsm, 1e-12, [msg ' fsm']);
                tc.verifyEqual(sm.ScalingFactor, r.sim_fsm_scale, 'RelTol', 1e-14, msg);
                tc.verifyClass(sm, 'nuga.EuclideanSimilitude');
                tc.verifyPythonError(@() s.similitudeFromSimilarityMatrix(zeros(n)), r.err_fsm, msg);
                tc.verifyPythonError(@() s.similitudeFromSimilarityMatrix(eye(n + 1)), r.err_fsm_shape, msg);
                tc.verifyPythonError(@() s.similitudeFromBivector(s.vector(r.u)), r.err_fb_grade, msg);
            end
        end

        function bivectors(tc)
            tc.needs('EuclideanSubspace', 'EuclideanBivector', 'EuclideanSimilitude', 'QuadraticSubspace', ...
                'QuadraticBivector', 'QuadraticSimilitude');
            for n = tc.DIMS
                [s, r] = tc.space(n);
                msg = sprintf('n=%d', n);
                plane = s.subspace(r.P1, 1.3, true);
                plane2 = s.subspace(r.P2, -0.4, true);
                blade = s.subspace(r.B2, 0.8);
                b = s.bivector(r.C);
                tc.verifyClass(b, 'nuga.EuclideanBivector');
                tc.near(b.CoefficientsMatrix, r.bv, 1e-15, [msg ' bivector']);
                tc.verifyEqual(s.zeroBivector().CoefficientsMatrix, r.bv_zero, msg);
                tc.near(s.bivectorFromIsometryGeneratorMatrix(r.L).CoefficientsMatrix, r.bv_from_gen, 1e-15, [msg ' from generator']);
                tc.near(s.bivectorFromRotorMatrix(r.Rr).CoefficientsMatrix, r.bv_from_rotor, 1e-11, [msg ' from rotor']);
                tc.near(s.bivectorFromOuterProduct(r.u, r.v).CoefficientsMatrix, r.bv_from_outer, 1e-15, [msg ' outer']);
                tc.near(s.bivectorFromSubspace(blade).CoefficientsMatrix, r.bv_from_sub, 1e-12, [msg ' from blade']);
                tc.near(s.bivectorFromSubspaceSum({plane, plane2}).CoefficientsMatrix, r.bv_from_subsum, 1e-12, [msg ' blade sum']);
                rotsim = s.similitudeFromBivectorMatrix(r.Kr);
                tc.near(s.bivectorFromRotorSimilitude(rotsim).CoefficientsMatrix, r.bv_from_rotsim, 1e-10, [msg ' from rotor similitude']);
                tc.verifyPythonError(@() s.bivectorFromOuterProduct(ones(n + 1, 1), ones(n + 1, 1)), r.err_outer, msg);
                tc.verifyPythonError(@() s.bivectorFromSubspace(s.vector(r.u)), r.err_from_sub, msg);
            end
        end

        function bladesAndText(tc)
            tc.needs('EuclideanSubspace', 'QuadraticSubspace');
            for n = tc.DIMS
                [s, r] = tc.space(n);
                msg = sprintf('n=%d', n);
                sub = s.subspace(r.B2, 0.8);
                tc.verifyClass(sub, ['nuga.' strtrim(r.sub_class)]);
                tc.verifyEqual(nuga.EuclideanQuadraticSpace.subspaceType(), 'nuga.EuclideanSubspace');
                tc.verifyPluckerUpToSign(sub, r.sub_plucker, [msg ' subspace']);
                tc.verifyEqual(char(s.toGaText(r.u)), r.text_u, msg);
                tc.verifyEqual(char(s.toGaLatex(r.u)), r.latex_u, msg);
                plane = s.subspace(r.P1, 1.3, true);
                cat = s.concatenateBases(plane, s.vector(r.u), s.scalar());
                tc.near(QuadraticSpaceTest.projector(cat(:, 1:2)), QuadraticSpaceTest.projector(r.cat(:, 1:2)), 1e-14, msg);
                tc.near(abs(cat(:, 3)), abs(r.cat(:, 3)), 1e-14, msg);
                tc.verifyEqual(size(s.concatenateBases({s.scalar()})), [n, 0], msg);
                tc.verifyPythonError(@() s.concatenateBases({}), r.err_cat, msg);
                tc.verifyEqual(s.scalar(2.5).Weight, 2.5, msg);
                tc.verifyEqual(s.pseudoscalar(-1.5).SubspaceDimensions, n, msg);
                tc.verifyEqual(s.scalarZero().Weight, 0.0, msg);
            end
        end

        function eigenspaces(tc)
            tc.needs('EuclideanSubspace', 'QuadraticSubspace');
            for n = tc.DIMS
                [s, r] = tc.space(n);
                names = tc.cellNames(r.e_names);
                for i = 1:numel(names)
                    tag = names{i};
                    m = r.(['e_' tag]);
                    if any(strcmp(tag, {'jordan'}))
                        tol = 1e-6;
                    else
                        tol = 1e-10;
                    end
                    kinds = {'inv', 'gen', 'std'};
                    results = {s.getInvariantEigenspaces(m), s.getGeneralizedEigenspaces(m), s.getStandardEigenspaces(m)};
                    for j = 1:3
                        msg = sprintf('n=%d %s %s', n, tag, kinds{j});
                        [vals, P, dims] = QuadraticSpaceTest.eigData(results{j}, n);
                        ev = r.(sprintf('e_%s_%s_vals', tag, kinds{j}));
                        tc.verifyEqual(numel(vals), numel(ev), msg);
                        if numel(vals) ~= numel(ev)
                            continue;
                        end
                        tc.verifyEqual(vals, ev(:), 'AbsTol', tol * max(1, max(abs(ev))), msg);
                        tc.verifyEqual(dims, reshape(r.(sprintf('e_%s_%s_dims', tag, kinds{j})), [], 1), msg);
                        tc.near(P, reshape(r.(sprintf('e_%s_%s_P', tag, kinds{j})), size(P)), max(tol, 1e-10), [msg ' projectors']);
                        for e = 1:numel(results{j})
                            tc.verifyClass(results{j}(e).Subspace, 'nuga.EuclideanSubspace');
                        end
                    end
                end
            end
        end

        function pointFitting(tc)
            tc.needs('EuclideanSubspace', 'QuadraticSubspace');
            for n = tc.DIMS
                [s, r] = tc.space(n);
                msg = sprintf('n=%d', n);
                pts = r.pts;
                cols = num2cell(pts, 1);
                sub = s.subspaceFromPoints(cols, min(2, n - 1), 1.4);
                tc.verifyClass(sub, 'nuga.EuclideanSubspace');
                tc.near(QuadraticSpaceTest.projector(sub.BasisMatrix), r.pf_sfp_P, 1e-12, [msg ' fitted subspace']);
                tc.verifyPluckerUpToSign(sub, r.pf_sfp_plucker, [msg ' fitted subspace']);
                tc.near(QuadraticSpaceTest.projector(s.subspaceFromPoints(pts, min(2, n - 1), 1.4).BasisMatrix), ...
                    r.pf_sfp_P, 1e-12, [msg ' fitted subspace (matrix)']);
                [sub, center] = s.getAffineFlatAttitudeCenter(cols(1:min(3, n)));
                tc.verifyEqual(sub.SubspaceDimensions, r.pf_att_k, msg);
                tc.near(QuadraticSpaceTest.projector(sub.BasisMatrix), r.pf_att_P, 1e-12, [msg ' attitude']);
                tc.near(center, r.pf_att_c, 1e-14, [msg ' center']);
                [normal, dist] = s.getAffineFlatNormalDistance(cols(1:n));
                tc.near(QuadraticSpaceTest.projector(normal.BasisMatrix), r.pf_nd_P, 1e-12, [msg ' normal']);
                tc.verifyEqual(abs(dist), r.pf_nd_absdist, 'AbsTol', 1e-12, msg);
                tc.near(dist * normal.basisVector(1), r.pf_nd_signed, 1e-12, [msg ' signed distance']);
                [ssub, scenter, srad] = s.getSubspaceSphere(cols(1:n));
                tc.near(QuadraticSpaceTest.projector(ssub.BasisMatrix), r.pf_sph_P, 1e-12, [msg ' sphere']);
                tc.near(scenter, r.pf_sph_c, 1e-11, [msg ' sphere center']);
                tc.verifyEqual(srad, r.pf_sph_r, 'RelTol', 1e-11, msg);
            end
        end

        function randomGenerators(tc)
            tc.needs('EuclideanSubspace', 'EuclideanBivector', 'EuclideanSimilitude', 'QuadraticSubspace', ...
                'QuadraticBivector', 'QuadraticSimilitude');
            rs = RandStream('mt19937ar', 'Seed', 7);
            for n = tc.DIMS
                s = nuga.EuclideanQuadraticSpace.euclidean(n);
                msg = sprintf('n=%d', n);
                for k = 1:n
                    g = s.randomSimilitude(rs, k, 1.5);
                    N = g.ReflectionVectorsMatrix;
                    tc.verifyEqual(size(N), [n, k], msg);
                    tc.verifyLessThan(norm(N.' * N - eye(k), 'fro'), 1e-12, msg);
                    tc.verifyEqual(g.ScalingFactor, 1.5, msg);
                end
                tc.verifyError(@() s.randomSimilitude(rs, n + 1), 'nuga:ValueError');
                tc.verifyError(@() s.randomSimilitude(rs, 0), 'nuga:ValueError');
                w = s.randomScalar(rs, 2, 3).Weight;
                tc.verifyTrue(w >= 2 && w <= 3, msg);
                tc.verifyEqual(s.randomVector(rs).SubspaceDimensions, 1, msg);
                tc.verifyEqual(s.randomBivectorSubspace(rs).SubspaceDimensions, 2, msg);
                tc.verifyEqual(s.randomHyperplane(rs).SubspaceDimensions, n - 1, msg);
                for grade = 0:n
                    tc.verifyEqual(s.randomSubspace(grade, rs).SubspaceDimensions, grade, msg);
                end
                tc.verifyError(@() s.randomSubspace(n + 1, rs), 'nuga:ValueError');
                c = s.randomBivector(rs).CoefficientsMatrix;
                tc.verifyEqual(c, -c.', msg);
                m = s.randomBivectorIsometryGeneratorMatrix(rs);
                tc.verifyEqual(m, -m.', msg);
                m = s.randomBivectorMatrix(rs, -2, 2);
                tc.verifyEqual(m, -m.', msg);
                tc.verifyLessThanOrEqual(max(abs(m(:))), 2, msg);
                g = s.randomSimilitudeWithLog(rs, 2, 1.2);
                tc.verifyClass(g, 'nuga.EuclideanSimilitude');
            end
        end
    end
end
