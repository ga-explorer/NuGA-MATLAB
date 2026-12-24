classdef WittSpaceConvertersTest < matlab.unittest.TestCase
    %WITTSPACECONVERTERSTEST nuga.WittQuadraticSpace and nuga.converters.* against NuGApy.
    %   Reference data: tools/reference/gen_witt_space_converters.py -> data_witt_space_converters.mat.
    %   Witt signatures (p, q): euc (3,0), neg (0,2), mink (3,1), w22 (2,2), w32 (3,2), w14 (1,4).
    %   The Witt coordinate transforms, the metric application kernels and the lane-order inner
    %   products are compared bit for bit; LAPACK-based results (exp, log, factorizations,
    %   eigenspaces) to ~1e-10 relative. Non-unique results (eigenspace bases, eigenvectors of
    %   a repeated metric eigenvalue, reflection normals) are compared through projectors,
    %   Plucker coordinates, similarity matrices, absolute values and round trips.

    properties
        R       % reference data
        Root    % NuGA-MATLAB folder
    end

    properties (TestParameter)
        tag = {'euc', 'neg', 'mink', 'w22', 'w32', 'w14'}
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            tc.Root = fileparts(here);
            addpath(tc.Root);
            tc.R = load(fullfile(here, 'data_witt_space_converters.mat'));
        end
    end

    % ================================================================== helpers
    methods (Access = private)
        function v = d(tc, tag, name)
            v = tc.R.([tag '_' name]);
            if isinteger(v) || islogical(v)
                v = double(v);
            end
        end

        function S = space(tc, tag)
            S = nuga.WittQuadraticSpace.witt(tc.d(tag, 'p'), tc.d(tag, 'q'));
        end

        function near(tc, actual, expected, rel, msg)
            scale = max([1; abs(expected(:))]);
            tc.verifyEqual(size(actual), size(expected), [msg ' (size)']);
            if isequal(size(actual), size(expected))
                tc.verifyEqual(actual, expected, 'AbsTol', rel * scale, msg);
            end
        end

        function exact(tc, actual, expected, msg)
            tc.verifyEqual(size(actual), size(expected), [msg ' (size)']);
            if isequal(size(actual), size(expected))
                tc.verifyTrue(isequal(actual, expected), sprintf('%s: max diff %g', msg, ...
                    max(abs(actual(:) - expected(:)), [], 'includenan')));
            end
        end

        function needs(tc, varargin)
            for k = 1:numel(varargin)
                f = fullfile(tc.Root, '+nuga', [varargin{k} '.m']);
                tc.assumeTrue(exist(f, 'file') == 2, sprintf('nuga.%s not written yet', varargin{k}));
            end
        end

        function compareEigenspaces(tc, S, linearMap, tag, prefix)
            e = S.getInvariantEigenspaces(linearMap);
            vals = tc.d(tag, [prefix '_vals']);
            dims = tc.d(tag, [prefix '_dims']);
            projs = tc.d(tag, [prefix '_proj']);
            tc.verifyEqual(numel(e), numel(vals), [tag ' ' prefix ': eigenspace count']);
            if numel(e) ~= numel(vals)
                return;
            end
            z = [e.Eigenvalue];
            [~, order] = sortrows([round(real(z(:)) * 1e8) / 1e8, round(imag(z(:)) * 1e8) / 1e8]);
            e = e(order);
            n = S.Dimensions;
            for i = 1:numel(e)
                tc.near(e(i).Eigenvalue, vals(i), 1e-8, sprintf('%s %s: eigenvalue %d', tag, prefix, i));
                tc.verifyEqual(e(i).Subspace.SubspaceDimensions, dims(i), sprintf('%s %s: dim %d', tag, prefix, i));
                Q = orth(e(i).Subspace.BasisMatrix);
                P = reshape(projs(:, :, i), n, n);
                tc.near(Q * Q.', P, 1e-8, sprintf('%s %s: projector %d', tag, prefix, i));
            end
        end
    end

    methods (Static, Access = private)
        function p = plucker(sub)
            B = sub.BasisMatrix;
            [n, k] = size(B);
            if k == 0
                p = sub.Weight;
                return;
            end
            rows = nchoosek(1:n, k);
            p = zeros(size(rows, 1), 1);
            for i = 1:size(rows, 1)
                p(i) = sub.Weight * det(B(rows(i, :), :));
            end
        end
    end

    % ================================================================ Witt space
    methods (Test)
        function constants(tc)
            tc.verifyEqual(num2hex(nuga.WittQuadraticSpace.INV_SQRT2), num2hex(tc.R.inv_sqrt2_space));
            tc.verifyEqual(num2hex(nuga.converters.WittMetricConverter.INV_SQRT2), num2hex(tc.R.inv_sqrt2_converter));
            tc.verifyEqual(nuga.WittQuadraticSpace.euclidean(4).toString(), 'WittQuadraticSpace(p=4, q=0)');
            tc.verifyEqual(nuga.WittQuadraticSpace.minkowski(4).toString(), 'WittQuadraticSpace(p=3, q=1)');
            S = nuga.WittQuadraticSpace.witt(2, 3, 1e-11);
            tc.verifyEqual(S.Tolerances.Zero, 1e-11);
            tc.verifyEqual(S.Tolerances.Dimensions, 5);
            tc.verifyEqual(S.MetricMatrixKind, nuga.QuadraticSpaceMetricMatrixKind.WITT);
        end

        function metricData(tc, tag)
            S = tc.space(tag);
            n = S.Dimensions;
            tc.verifyEqual(S.toString(), strtrim(tc.R.([tag '_repr'])));
            tc.exact(S.MetricMatrix, tc.d(tag, 'metric'), [tag ' metric']);
            tc.exact(S.MetricMatrixInverse, tc.d(tag, 'metric_inv'), [tag ' metric inverse']);
            tc.exact(S.MetricMatrixDeterminant, tc.d(tag, 'det').', [tag ' determinant']);
            names = cellfun(@strtrim, cellstr(tc.R.flag_names), 'UniformOutput', false);
            f = tc.d(tag, 'flags');
            for k = 1:numel(names)
                tc.verifyEqual(logical(S.(names{k})), logical(f(k)), [tag ' ' names{k}]);
            end
            ints = tc.d(tag, 'ints');
            tc.verifyEqual([S.NullPairCount, S.TailDimensions, S.EuclideanDimensions, S.TailSign, ...
                S.MetricRank, S.MetricEntryScale, S.PositiveDimensions, S.NegativeDimensions], ints.', [tag ' ints']);
            items = zeros(n);
            for i = 1:n
                for j = 1:n
                    items(i, j) = S.metricMatrixItem(i, j);
                end
            end
            tc.exact(items, tc.d(tag, 'items'), [tag ' metricMatrixItem']);
            tc.exact(arrayfun(@(i) S.metricMatrixDiagonalItem(i), (1:n).'), tc.d(tag, 'diag_items'), [tag ' diag items']);
            tc.exact(S.getMetricMatrixDiagonal(), tc.d(tag, 'diag'), [tag ' diagonal']);
            tc.verifyEqual(S.inversePseudoscalarWeight(), tc.d(tag, 'ipw'), [tag ' inversePseudoscalarWeight']);
            tc.exact(S.getHadamardMatrix(), tc.d(tag, 'H'), [tag ' Hadamard']);
            tc.exact(S.getHadamardMatrixInverse(), tc.d(tag, 'Hinv'), [tag ' Hadamard inverse']);
            tc.exact(S.getMetricMatrix(), tc.d(tag, 'metric'), [tag ' getMetricMatrix']);
            tc.verifyTrue(S.isValid());
            t = S.getMetricCoordinateTransform();
            tc.verifyEqual(isempty(t), logical(tc.d(tag, 'mct_is_none')), [tag ' coordinate transform']);
            if ~isempty(t)
                tc.exact(t, tc.d(tag, 'mct'), [tag ' coordinate transform']);
            end
        end

        function conversions(tc, tag)
            tc.needs('CanonicalQuadraticSpace', 'SylvesterQuadraticSpace');
            S = tc.space(tag);
            tc.verifyClass(S.toCanonicalSpace(), 'nuga.CanonicalQuadraticSpace');
            tc.exact(S.toCanonicalSpace().MetricMatrix, tc.d(tag, 'canonical_metric'), [tag ' canonical']);
            tc.exact(S.CanonicalSpace.MetricMatrix, tc.d(tag, 'canonical_space_metric'), [tag ' CanonicalSpace']);
            tc.verifyTrue(S.CanonicalSpace == S.CanonicalSpace, [tag ' CanonicalSpace is cached']);
            sy = S.toSylvesterSpace();
            tc.verifyClass(sy, 'nuga.SylvesterQuadraticSpace');
            tc.near(sy.MetricMatrix, tc.d(tag, 'sylvester_metric'), 1e-14, [tag ' Sylvester']);
            tc.near(S.toSylvesterSpace(tc.d(tag, 'U')).MetricMatrix, tc.d(tag, 'sylvester_u_metric'), 1e-13, ...
                [tag ' Sylvester(U)']);
        end

        function metricApplication(tc, tag)
            S = tc.space(tag);
            u = tc.d(tag, 'u'); v = tc.d(tag, 'v'); A = tc.d(tag, 'A'); X = tc.d(tag, 'X');
            tc.exact(S.innerProduct(u, v), tc.d(tag, 'inner'), [tag ' innerProduct']);
            tc.exact(S.innerProduct(u.', v.'), tc.d(tag, 'inner'), [tag ' innerProduct (rows)']);
            tc.exact(S.normSquared(u), tc.d(tag, 'normsq'), [tag ' normSquared']);
            tc.exact(S.distanceSquared(u, v), tc.d(tag, 'dist2'), [tag ' distanceSquared']);
            tc.exact(S.distance(u, v), tc.d(tag, 'dist'), [tag ' distance']);
            tc.exact(S.norm(u), tc.d(tag, 'norm'), [tag ' norm']);
            tc.exact(S.getMetricWeightedVector(u), tc.d(tag, 'weighted_u'), [tag ' weighted vector']);
            tc.exact(S.getMetricWeightedColumnVectors(X), tc.d(tag, 'weighted_X'), [tag ' weighted columns']);
            tc.near(S.getMetricGramMatrix(X), tc.d(tag, 'gram_X'), 1e-15, [tag ' Gram']);
            tc.exact(S.rightMultiplyByMetric(A), tc.d(tag, 'rmm'), [tag ' A*M']);
            tc.exact(S.transposeMetricMultiply(A, X), tc.d(tag, 'tmm'), [tag ' A''*M*X']);
            tc.exact(S.transposeMetricMultiply(u, v), tc.d(tag, 'tmm_vv'), [tag ' u''*M*v']);
            tc.exact(S.transposeMetricMultiply(X, u), tc.d(tag, 'tmm_xv'), [tag ' X''*M*u']);
            tc.exact(S.transposeMultiplyMetric(X), tc.d(tag, 'tmulm'), [tag ' X''*M']);
            tc.exact(S.applyMetricInPlaceToColumns(X), tc.d(tag, 'inplace_cols'), [tag ' in place columns']);
            tc.exact(S.rightMultiplyByMetricInPlace(A), tc.d(tag, 'inplace_right'), [tag ' in place right']);
            tc.exact(S.applyMetricInPlace(u), tc.d(tag, 'inplace_vec'), [tag ' in place vector']);
            tc.exact(S.applyMetricInPlace(u.'), tc.d(tag, 'inplace_vec').', [tag ' in place row vector']);
            tc.exact(S.enforceWittMetricSkewSymmetry(A), tc.d(tag, 'enforce'), [tag ' skew projection']);
        end

        function coordinateMaps(tc, tag)
            S = tc.space(tag);
            u = tc.d(tag, 'u'); A = tc.d(tag, 'A'); X = tc.d(tag, 'X');
            tc.exact(S.mapVectorToCanonical(u), tc.d(tag, 'to_can_v'), [tag ' H''*u']);
            tc.exact(S.mapVectorFromCanonical(u), tc.d(tag, 'from_can_v'), [tag ' H*u']);
            tc.exact(S.mapColumnVectorsToCanonical(X), tc.d(tag, 'to_can_X'), [tag ' H''*X']);
            tc.exact(S.mapColumnVectorsFromCanonical(X), tc.d(tag, 'from_can_X'), [tag ' H*X']);
            tc.exact(S.mapMatrixToCanonical(A), tc.d(tag, 'to_can_A'), [tag ' H''*A*H']);
            tc.exact(S.mapMatrixFromCanonical(A), tc.d(tag, 'from_can_A'), [tag ' H*A*H''']);
            tc.exact(S.mapToDiagonal(u), tc.d(tag, 'to_diag_v'), [tag ' mapToDiagonal(v)']);
            tc.exact(S.mapToDiagonal(X), tc.d(tag, 'to_diag_X'), [tag ' mapToDiagonal(X)']);
            tc.exact(S.mapFromDiagonal(u), tc.d(tag, 'from_diag_v'), [tag ' mapFromDiagonal(v)']);
            tc.exact(S.mapFromDiagonal(X), tc.d(tag, 'from_diag_X'), [tag ' mapFromDiagonal(X)']);
            % the transforms are H' and H
            H = S.getHadamardMatrix();
            tc.near(S.mapVectorToCanonical(u), H.' * u, 1e-15, [tag ' H''*u (matrix)']);
            tc.near(S.mapMatrixFromCanonical(S.mapMatrixToCanonical(A)), A, 1e-15, [tag ' map round trip']);
            tc.near(H * S.CanonicalSpace.MetricMatrix * H.', S.MetricMatrix, 1e-15, [tag ' H*Mc*H'' = Mw']);
        end

        function generatorsExpLog(tc, tag)
            tc.needs('CanonicalQuadraticSpace');
            S = tc.space(tag);
            A = tc.d(tag, 'A'); C = tc.d(tag, 'C');
            gen = S.bivectorIsometryGeneratorFromCoefficientsMatrix(C);
            tc.exact(gen, tc.d(tag, 'gen'), [tag ' generator']);
            tc.exact(S.bivectorCoefficientsFromIsometryGeneratorMatrix(gen), tc.d(tag, 'coeff_back'), [tag ' coefficients']);
            tc.exact(S.bivectorCoefficientsFromIsometryGeneratorMatrix(A), tc.d(tag, 'coeff_from_A'), [tag ' coefficients of A']);
            tc.verifyEqual(S.isMetricSkewSymmetric(gen), logical(tc.d(tag, 'skew_gen')));
            tc.verifyEqual(S.isSkewSymmetric(gen), logical(tc.d(tag, 'skew_alias_gen')));
            tc.verifyEqual(S.isSkewSymmetric(A), logical(tc.d(tag, 'skew_A')));
            rotor = S.expOfIsometryGeneratorCore(tc.d(tag, 'gen_s'));
            tc.near(rotor, tc.d(tag, 'rotor'), 1e-13, [tag ' exp']);
            tc.near(S.bivectorIsometryGeneratorMatrixFromRotorMatrix(tc.d(tag, 'rotor')), tc.d(tag, 'log_rotor'), ...
                1e-11, [tag ' log']);
            tc.near(S.bivectorCoefficientsMatrixFromRotorMatrix(tc.d(tag, 'rotor')), tc.d(tag, 'coeff_rotor'), ...
                1e-11, [tag ' coefficients of log']);
        end

        function isometryTests(tc, tag)
            tc.needs('CanonicalQuadraticSpace');
            S = tc.space(tag);
            iso = tc.d(tag, 'iso'); A = tc.d(tag, 'A'); rotor = tc.d(tag, 'rotor');
            got = [S.isMetricIsometry(iso), S.isIsometry(iso), S.isIsometryMap(iso), ...
                S.isAntiIsometry(iso), S.isAntiIsometryMap(A), S.isIsometry(A), ...
                S.isIsometryInExpImage(iso), S.isIsometryInExpImage(rotor), ...
                S.isBivectorExp(rotor), S.isBivectorExp(iso)];
            tc.verifyEqual(got, logical(tc.d(tag, 'iso_tests').'), [tag ' isometry predicates']);
            ref = tc.d(tag, 'simil');
            [ok, sigma] = S.isSimilarity(1.7 * iso);
            tc.verifyEqual(ok, logical(ref(1)), [tag ' isSimilarity']);
            tc.near(sigma, ref(2), 1e-14, [tag ' sigma']);
            ref = tc.d(tag, 'simil_A');
            [ok, sigma] = S.isSimilarity(A);
            tc.verifyEqual(ok, logical(ref(1)), [tag ' isSimilarity(A)']);
            tc.near(sigma, ref(2), 1e-14, [tag ' sigma(A)']);
            orthM = tc.d(tag, 'orth_m');
            got = [S.isOrthonormal(orthM), S.isOrthonormal(tc.d(tag, 'X')), S.isMetricIsometry(orthM)];
            tc.verifyEqual(got, logical(tc.d(tag, 'orth_tests').'), [tag ' orthonormal predicates']);
        end

        function similitudes(tc, tag)
            tc.needs('CanonicalQuadraticSpace', 'WittSimilitude');
            S = tc.space(tag);
            iso = tc.d(tag, 'iso');
            s = S.similitudeFromIsometryMatrix(iso, 1.3);
            tc.verifyClass(s, 'nuga.WittSimilitude');
            tc.near(s.getSimilarityMatrix(), tc.d(tag, 'sim_iso'), 1e-12, [tag ' from isometry']);
            tc.near(S.similitudeFromBivectorCoefficientsMatrix(tc.d(tag, 'Cs')).getSimilarityMatrix(), ...
                tc.d(tag, 'sim_coef'), 1e-12, [tag ' from coefficients']);
            tc.near(S.similitudeFromBivectorIsometryGeneratorMatrix(tc.d(tag, 'gen_s')).getSimilarityMatrix(), ...
                tc.d(tag, 'sim_gen'), 1e-12, [tag ' from generator']);
            s = S.similitudeFromSimilarityMatrix(1.7 * iso);
            tc.near(s.getSimilarityMatrix(), tc.d(tag, 'sim_simm'), 1e-12, [tag ' from similarity']);
            tc.near(s.ScalingFactor, tc.d(tag, 'sim_simm_scale'), 1e-14, [tag ' from similarity: scale']);
            s0 = S.similitudeFromBivectorCoefficientsMatrix(zeros(S.Dimensions));
            tc.verifyEqual(size(s0.ReflectionVectorsMatrix, 2), tc.d(tag, 'sim_zero_count'), [tag ' identity count']);
            tc.near(s0.getSimilarityMatrix(), tc.d(tag, 'sim_zero'), 0, [tag ' identity']);
            tc.near(S.similitude(tc.d(tag, 'sim_normals'), 1.3).getSimilarityMatrix(), ...
                tc.d(tag, 'sim_normals_matrix'), 1e-13, [tag ' similitude(normals)']);
        end

        function elements(tc, tag)
            tc.needs('WittSubspace', 'WittBivector');
            S = tc.space(tag);
            X = tc.d(tag, 'X');
            tc.verifyClass(S.scalar(2.5), 'nuga.WittSubspace');
            tc.near(tc.plucker(S.scalar(2.5)), tc.d(tag, 'scalar_plk'), 1e-15, [tag ' scalar']);
            tc.near(tc.plucker(S.pseudoscalar(1.5)), tc.d(tag, 'pseudo_plk'), 1e-14, [tag ' pseudoscalar']);
            tc.near(tc.plucker(S.subspace(X(:, 1:2), 1.2)), tc.d(tag, 'sub_plk'), 1e-12, [tag ' subspace']);
            b = S.bivectorFromIsometryGeneratorMatrix(tc.d(tag, 'gen'));
            tc.verifyClass(b, 'nuga.WittBivector');
            tc.near(b.CoefficientsMatrix, tc.d(tag, 'biv_gen_coeffs'), 1e-15, [tag ' bivector from generator']);
            tc.near(S.bivectorFromRotorMatrix(tc.d(tag, 'rotor')).CoefficientsMatrix, tc.d(tag, 'biv_rotor_coeffs'), ...
                1e-11, [tag ' bivector from rotor']);
        end

        function eigenspaces(tc, tag)
            tc.needs('WittSubspace');
            S = tc.space(tag);
            tc.compareEigenspaces(S, tc.d(tag, 'iso'), tag, 'eig');
            tc.compareEigenspaces(S, tc.d(tag, 'rotor'), tag, 'eig2');
        end

        function sameMetricAndNullPairs(tc, tag)
            tc.needs('CanonicalQuadraticSpace');
            S = tc.space(tag);
            p = tc.d(tag, 'p'); q = tc.d(tag, 'q');
            if p ~= q
                other = nuga.WittQuadraticSpace.witt(q, p);
            else
                other = nuga.WittQuadraticSpace.witt(p + 1, q);
            end
            got = [S.isSameMetric(S), S.isSameMetric(nuga.WittQuadraticSpace.witt(p, q)), ...
                S.isSameMetric(other), S.isSameMetric(S.toCanonicalSpace())];
            tc.verifyEqual(got, logical(tc.d(tag, 'same').'), [tag ' isSameMetric']);
            tc.verifyFalse(S.isSameMetric(3), [tag ' isSameMetric(number)']);
            if isfield(tc.R, [tag '_null'])
                ref = tc.d(tag, 'null');
                e = eye(S.Dimensions);
                got = [S.isNullVector(e(:, 1)), S.isNullVector(e(:, 2)), S.innerProduct(e(:, 1), e(:, 2)), ...
                    S.isNullVector(e(:, 1) + e(:, 2))];
                tc.verifyEqual(got, ref.', [tag ' null pairs']);
            end
        end

        function randomGenerators(tc, tag)
            tc.needs('CanonicalQuadraticSpace');
            S = tc.space(tag);
            rs = RandStream('mt19937ar', 'Seed', 7);
            Q = S.randomOrthonormalMatrix(rs);
            tc.verifyTrue(S.isMetricIsometry(Q), [tag ' random orthonormal is an isometry']);
            L = S.randomBivectorIsometryGeneratorMatrix(rs);
            tc.verifyTrue(S.isMetricSkewSymmetric(L), [tag ' random generator is metric-skew']);
            L = S.randomBivectorMatrix(rs, -2, 2);
            tc.verifyTrue(S.isMetricSkewSymmetric(L), [tag ' random bivector matrix is metric-skew']);
            tc.verifyTrue(S.isMetricSkewSymmetric(S.randomBivectorIsometryGeneratorMatrix()), [tag ' global stream']);
        end

        function errors(tc)
            tc.verifyError(@() nuga.WittQuadraticSpace(2, -1), 'nuga:ValueError');
            tc.verifyError(@() nuga.WittQuadraticSpace(-1, 2), 'nuga:ValueError');
            tc.verifyError(@() nuga.WittQuadraticSpace.witt(0, 0), 'nuga:ValueError');
            S = nuga.WittQuadraticSpace.witt(3, 2);
            n = 5;
            tc.verifyError(@() S.metricMatrixItem(0, 1), 'nuga:IndexError');
            tc.verifyError(@() S.metricMatrixItem(1, n + 1), 'nuga:IndexError');
            tc.verifyError(@() S.metricMatrixDiagonalItem(n + 1), 'nuga:IndexError');
            tc.verifyError(@() S.mapColumnVectorsToCanonical(ones(n + 1, 2)), 'nuga:ValueError');
            tc.verifyError(@() S.mapColumnVectorsFromCanonical(ones(n - 1, 2)), 'nuga:ValueError');
            tc.verifyError(@() S.mapVectorToCanonical(ones(n + 1, 1)), 'nuga:ValueError');
            tc.verifyError(@() S.transposeMultiplyMetric(ones(n + 1, 2)), 'nuga:ValueError');
            tc.verifyError(@() S.transposeMetricMultiply(ones(n, 2), ones(n + 1, 1)), 'nuga:ValueError');
            tc.verifyError(@() S.innerProduct(ones(n + 1, 1), ones(n + 1, 1)), 'nuga:ValueError');
            tc.verifyError(@() S.innerProduct([], ones(n, 1)), 'nuga:ValueError');
            tc.verifyError(@() S.getMetricWeightedVector([]), 'nuga:ValueError');
            tc.verifyError(@() S.getMetricWeightedColumnVectors([]), 'nuga:ValueError');
            tc.verifyError(@() S.expOfIsometryGeneratorCore([]), 'nuga:ValueError');
            tc.verifyError(@() S.bivectorCoefficientsFromIsometryGeneratorMatrix(ones(n, n + 1)), 'nuga:ValueError');
            tc.verifyError(@() S.bivectorIsometryGeneratorMatrixFromRotorMatrix(ones(n, n + 1)), 'nuga:ValueError');
            tc.verifyError(@() S.toSylvesterSpace(eye(n + 1)), 'nuga:ValueError');
            A = reshape(1:n * n, n, n) / 10;
            try
                S.similitudeFromIsometryMatrix(A, 1.0);
                tc.verifyFail('similitudeFromIsometryMatrix(non-isometry) did not raise');
            catch ME
                tc.verifyEqual(ME.identifier, 'nuga:ValueError');
                tc.verifyEqual(ME.message, 'Matrix is not a metric isometry of this space.');
            end
            try
                S.similitudeFromIsometryMatrix(eye(n), Inf);
                tc.verifyFail('similitudeFromIsometryMatrix(Inf) did not raise');
            catch ME
                tc.verifyEqual(ME.message, 'Scaling factor must be finite.');
            end
            try
                S.similitudeFromBivectorCoefficientsMatrix(A);
                tc.verifyFail('similitudeFromBivectorCoefficientsMatrix(non-skew) did not raise');
            catch ME
                tc.verifyEqual(ME.message, 'Not skew-symmetric.');
            end
            try
                S.similitudeFromBivectorIsometryGeneratorMatrix(A);
                tc.verifyFail('similitudeFromBivectorIsometryGeneratorMatrix(non-generator) did not raise');
            catch ME
                tc.verifyEqual(ME.message, ...
                    'Matrix is not a bivector isometry generator (metric skew-symmetric) of this space.');
            end
        end
    end

    % ================================================== WittMetricConverter
    methods (Test)
        function wittMetricConverterArrays(tc, tag)
            tc.needs('CanonicalQuadraticSpace', 'SylvesterQuadraticSpace');
            c = nuga.converters.WittMetricConverter.witt(tc.d(tag, 'p'), tc.d(tag, 'q'));
            u = tc.d(tag, 'u'); X = tc.d(tag, 'X'); A = tc.d(tag, 'A'); C = tc.d(tag, 'C');
            tc.verifyEqual([c.Dimensions, c.PositiveDimensions, c.NegativeDimensions], tc.d(tag, 'c_dims').');
            tc.exact(c.BaseMetricSpace.MetricMatrix, tc.d(tag, 'c_metric_metric'), [tag ' metric space']);
            tc.near(c.BaseQuadraticSpace.MetricMatrix, tc.d(tag, 'c_quadratic_metric'), 1e-14, [tag ' quadratic space']);
            tc.exact(c.wittToMetricVector(u), tc.d(tag, 'c_w2m_v'), [tag ' w2m vector']);
            tc.exact(c.wittToMetricVector(u.'), tc.d(tag, 'c_w2m_v'), [tag ' w2m row vector']);
            tc.exact(c.metricToWittVector(u), tc.d(tag, 'c_m2w_v'), [tag ' m2w vector']);
            tc.exact(c.wittToQuadraticVector(u), tc.d(tag, 'c_w2q_v'), [tag ' w2q vector']);
            tc.exact(c.quadraticToWittVector(u), u, [tag ' q2w vector']);
            tc.exact(c.metricToQuadraticVector(u), tc.d(tag, 'c_m2q_v'), [tag ' m2q vector']);
            tc.exact(c.quadraticToMetricVector(u), tc.d(tag, 'c_q2m_v'), [tag ' q2m vector']);
            tc.exact(c.wittToMetricColumnVectors(X), tc.d(tag, 'c_w2m_X'), [tag ' w2m columns']);
            tc.exact(c.metricToWittColumnVectors(X), tc.d(tag, 'c_m2w_X'), [tag ' m2w columns']);
            tc.exact(c.metricToQuadraticColumnVectors(X), tc.d(tag, 'c_m2q_X'), [tag ' m2q columns']);
            tc.exact(c.quadraticToMetricColumnVectors(X), tc.d(tag, 'c_q2m_X'), [tag ' q2m columns']);
            tc.exact(c.wittToQuadraticColumnVectors(X), X, [tag ' w2q columns']);
            tc.exact(c.quadraticToWittColumnVectors(X), X, [tag ' q2w columns']);
            tc.exact(c.wittToMetricMatrix(A), tc.d(tag, 'c_w2m_A'), [tag ' w2m matrix']);
            tc.exact(c.metricToWittMatrix(A), tc.d(tag, 'c_m2w_A'), [tag ' m2w matrix']);
            tc.exact(c.metricToQuadraticMatrix(A), tc.d(tag, 'c_m2q_A'), [tag ' m2q matrix']);
            tc.exact(c.quadraticToMetricMatrix(A), tc.d(tag, 'c_q2m_A'), [tag ' q2m matrix']);
            tc.exact(c.wittToQuadraticMatrix(A), A, [tag ' w2q matrix']);
            tc.exact(c.quadraticToWittMatrix(A), A, [tag ' q2w matrix']);
            tc.exact(c.wittToMetricBivectorCoefficients(C), tc.d(tag, 'c_w2m_C'), [tag ' w2m coefficients']);
            tc.exact(c.metricToWittBivectorCoefficients(C), tc.d(tag, 'c_m2w_C'), [tag ' m2w coefficients']);
            % round trips (S is orthogonal)
            tc.near(c.metricToWittVector(c.wittToMetricVector(u)), u, 1e-15, [tag ' vector round trip']);
            tc.near(c.metricToWittColumnVectors(c.wittToMetricColumnVectors(X)), X, 1e-15, [tag ' columns round trip']);
            tc.near(c.metricToWittMatrix(c.wittToMetricMatrix(A)), A, 1e-15, [tag ' matrix round trip']);
            tc.near(c.metricToWittBivectorCoefficients(c.wittToMetricBivectorCoefficients(C)), C, 1e-15, ...
                [tag ' coefficients round trip']);
            % the metric maps to the canonical metric
            tc.near(c.wittToMetricMatrix(c.BaseWittSpace.MetricMatrix), c.BaseMetricSpace.MetricMatrix, 1e-15, ...
                [tag ' S*Mw*S'' = Mc']);
        end

        function wittMetricConverterObjects(tc, tag)
            tc.needs('CanonicalQuadraticSpace', 'SylvesterQuadraticSpace', 'WittSubspace', 'WittBivector', ...
                'WittSimilitude', 'CanonicalSubspace', 'CanonicalBivector', 'CanonicalSimilitude', 'SylvesterBivector');
            c = nuga.converters.WittMetricConverter.witt(tc.d(tag, 'p'), tc.d(tag, 'q'));
            X = tc.d(tag, 'X'); C = tc.d(tag, 'C');
            s = c.wittToMetricSubspace(c.BaseWittSpace.subspace(X(:, 1:2), 1.2));
            tc.verifyClass(s, 'nuga.CanonicalSubspace');
            tc.near(tc.plucker(s), tc.d(tag, 'c_w2m_sub'), 1e-12, [tag ' w2m subspace']);
            s = c.metricToWittSubspace(c.BaseMetricSpace.subspace(X(:, 1:2), 0.8));
            tc.verifyClass(s, 'nuga.WittSubspace');
            tc.near(tc.plucker(s), tc.d(tag, 'c_m2w_sub'), 1e-12, [tag ' m2w subspace']);
            b = c.wittToMetricBivector(c.BaseWittSpace.bivector(C));
            tc.verifyClass(b, 'nuga.CanonicalBivector');
            tc.near(b.CoefficientsMatrix, tc.d(tag, 'c_w2m_biv'), 1e-15, [tag ' w2m bivector']);
            tc.near(c.metricToWittBivector(c.BaseMetricSpace.bivector(C)).CoefficientsMatrix, ...
                tc.d(tag, 'c_m2w_biv'), 1e-15, [tag ' m2w bivector']);
            b = c.wittToQuadraticBivector(c.BaseWittSpace.bivector(C));
            tc.verifyClass(b, 'nuga.SylvesterBivector');
            tc.near(b.CoefficientsMatrix, tc.d(tag, 'c_w2q_biv'), 1e-15, [tag ' w2q bivector']);
            tc.near(c.quadraticToWittBivector(c.BaseQuadraticSpace.bivector(C)).CoefficientsMatrix, ...
                tc.d(tag, 'c_q2w_biv'), 1e-15, [tag ' q2w bivector']);
            sw = c.wittToMetricSimilitude(c.BaseWittSpace.similitude(tc.d(tag, 'c_nw'), 1.3));
            tc.verifyClass(sw, 'nuga.CanonicalSimilitude');
            tc.near(sw.ReflectionVectorsMatrix, tc.d(tag, 'c_w2m_sim_normals'), 1e-14, [tag ' w2m similitude normals']);
            tc.near(sw.getSimilarityMatrix(), tc.d(tag, 'c_w2m_sim'), 1e-12, [tag ' w2m similitude']);
            sm = c.metricToWittSimilitude(c.BaseMetricSpace.similitude(tc.d(tag, 'c_nm'), 0.7));
            tc.verifyClass(sm, 'nuga.WittSimilitude');
            tc.near(sm.ReflectionVectorsMatrix, tc.d(tag, 'c_m2w_sim_normals'), 1e-14, [tag ' m2w similitude normals']);
            tc.near(sm.getSimilarityMatrix(), tc.d(tag, 'c_m2w_sim'), 1e-12, [tag ' m2w similitude']);
            % objects of another space are rejected
            other = nuga.WittQuadraticSpace.witt(tc.d(tag, 'p'), tc.d(tag, 'q'));
            tc.verifyError(@() c.wittToMetricSubspace(other.subspace(X(:, 1:2))), 'nuga:ValueError');
            tc.verifyError(@() c.metricToWittSubspace(c.BaseWittSpace.subspace(X(:, 1:2))), 'nuga:ValueError');
            tc.verifyError(@() c.wittToMetricBivector(other.bivector(C)), 'nuga:ValueError');
            tc.verifyError(@() c.metricToWittBivector(c.BaseWittSpace.bivector(C)), 'nuga:ValueError');
            tc.verifyError(@() c.wittToMetricSimilitude(other.identitySimilitude()), 'nuga:ValueError');
            tc.verifyError(@() c.metricToWittSimilitude(c.BaseWittSpace.identitySimilitude()), 'nuga:ValueError');
        end

        function wittMetricConverterFactoriesAndErrors(tc)
            tc.needs('CanonicalQuadraticSpace', 'SylvesterQuadraticSpace');
            c = nuga.converters.WittMetricConverter.euclidean(3);
            tc.verifyEqual([c.PositiveDimensions, c.NegativeDimensions], [3, 0]);
            c = nuga.converters.WittMetricConverter.antiEuclidean(2);
            tc.verifyEqual([c.PositiveDimensions, c.NegativeDimensions], [0, 2]);
            c = nuga.converters.WittMetricConverter.minkowski(4, 1e-11);
            tc.verifyEqual([c.PositiveDimensions, c.NegativeDimensions], [3, 1]);
            tc.verifyEqual(c.BaseWittSpace.Tolerances.Zero, 1e-11);
            tc.verifyEqual(c.BaseWittSpace.Tolerances.Dimensions, 4);
            t = nuga.NumericalLinearAlgebraTolerances('Geometric', 1e-8);
            c = nuga.converters.WittMetricConverter.witt(2, 2, t);
            tc.verifyEqual(c.BaseWittSpace.Tolerances.Geometric, 1e-8);
            tc.verifyEqual(c.BaseWittSpace.Tolerances.Dimensions, 4);
            tc.verifyError(@() nuga.converters.WittMetricConverter.minkowski(1), 'nuga:ValueError');
            tc.verifyError(@() nuga.converters.WittMetricConverter.witt(0, 0), 'nuga:ValueError');
            tc.verifyError(@() nuga.converters.WittMetricConverter(-1, 2), 'nuga:ValueError');
            c = nuga.converters.WittMetricConverter.witt(3, 2);
            try
                c.wittToMetricVector(ones(6, 1));
                tc.verifyFail('wittToMetricVector did not raise');
            catch ME
                tc.verifyEqual(ME.identifier, 'nuga:ValueError');
                tc.verifyEqual(ME.message, 'Vector dimension (6) must match space dimension (5).');
            end
            try
                c.metricToWittColumnVectors(ones(4, 2));
                tc.verifyFail('metricToWittColumnVectors did not raise');
            catch ME
                tc.verifyEqual(ME.message, 'Column-vector matrix must have 5 rows.');
            end
            try
                c.wittToMetricBivectorCoefficients(ones(5, 4));
                tc.verifyFail('wittToMetricBivectorCoefficients did not raise');
            catch ME
                tc.verifyEqual(ME.message, 'Matrix must be square (5x5).');
            end
        end
    end

    % ============================================ symmetric and bilinear converters
    methods (Test)
        function symmetricToEuclidean(tc)
            tc.needs('SylvesterQuadraticSpace', 'SylvesterSubspace', 'SylvesterSimilitude', ...
                'EuclideanQuadraticSpace', 'EuclideanSubspace', 'EuclideanSimilitude');
            D = tc.R;
            Se = nuga.SylvesterQuadraticSpace.sylvester(D.cv_M_e);
            tc.near(Se.MetricMatrix, D.cv_S_e_metric, 1e-14, 'Sylvester(M_e)');
            c = nuga.converters.SymmetricToEuclideanConverter(Se);
            tc.verifyClass(c.EuclideanSpaceBase, 'nuga.EuclideanQuadraticSpace');
            tc.verifyEqual(c.EuclideanSpaceBase.Dimensions, double(D.cv_e_dims));
            ue = c.toEuclidean(D.cv_u);
            tc.near(norm(ue), D.cv_e_norm, 1e-14, 'Euclidean norm');
            tc.near(c.toSymmetric(ue), D.cv_e_round, 1e-14, 'round trip');
            tc.near(c.toSymmetric(ue), D.cv_u, 1e-14, 'round trip = u');
            tc.near(c.EuclideanSpaceBase.innerProduct(ue, c.toEuclidean(D.cv_v)), D.cv_e_inner, 1e-14, 'inner product');
            sub = Se.subspace(D.cv_B, 1.3);
            se = c.toEuclidean(sub);
            tc.verifyClass(se, 'nuga.EuclideanSubspace');
            back = c.toSymmetric(se);
            tc.verifyClass(back, 'nuga.SylvesterSubspace');
            tc.near(tc.plucker(back), tc.plucker(sub), 1e-12, 'subspace round trip');
            sim = Se.similitude(orth(D.cv_B), 1.2);
            simE = c.toEuclidean(sim);
            tc.verifyClass(simE, 'nuga.EuclideanSimilitude');
            tc.near(c.toSymmetric(simE).getSimilarityMatrix(), sim.getSimilarityMatrix(), 1e-12, 'similitude round trip');
            tc.verifyEqual(logical(D.cv_e_raises), true);
            tc.verifyError(@() nuga.converters.SymmetricToEuclideanConverter( ...
                nuga.SylvesterQuadraticSpace.sylvester(D.cv_M_i)), 'nuga:RuntimeError');
        end

        function symmetricToInertia(tc)
            tc.needs('SylvesterQuadraticSpace', 'SylvesterSubspace', 'SylvesterSimilitude', ...
                'CanonicalQuadraticSpace', 'CanonicalSubspace', 'CanonicalSimilitude');
            D = tc.R;
            for tg = {'i', 'z'}
                t = tg{1};
                sp = nuga.SylvesterQuadraticSpace.sylvester(D.(['cv_M_' t]));
                tc.near(sp.MetricMatrix, D.(['cv_S_' t '_metric']), 1e-13, ['Sylvester(M_' t ')']);
                c = nuga.converters.SymmetricToInertiaConverter(sp);
                tc.verifyClass(c.InertiaSpaceBase, 'nuga.CanonicalQuadraticSpace');
                tc.exact(c.InertiaSpaceBase.getMetricMatrixDiagonal(), D.(['cv_' t '_eta']), [t ' inertia signs']);
                ui = c.toInertia(D.cv_u);
                tc.near(abs(ui), D.(['cv_' t '_abs_u']), 1e-12, [t ' |forward*u|']);
                tc.near(c.InertiaSpaceBase.innerProduct(ui, c.toInertia(D.cv_v)), D.(['cv_' t '_inner_mapped']), ...
                    1e-12, [t ' mapped inner product']);
                tc.near(sp.innerProduct(D.cv_u, D.cv_v), D.(['cv_' t '_inner']), 1e-13, [t ' inner product']);
                tc.near(c.toSymmetric(ui), D.(['cv_' t '_round']), 1e-12, [t ' round trip']);
                tc.near(abs(c.Forward), D.(['cv_' t '_abs_forward']), 1e-12, [t ' |forward|']);
                tc.near(abs(c.Reverse), D.(['cv_' t '_abs_reverse']), 1e-12, [t ' |reverse|']);
                sub = sp.subspace(D.cv_B, 1.4);
                si = c.toInertia(sub);
                tc.verifyClass(si, 'nuga.CanonicalSubspace');
                tc.near(tc.plucker(c.toSymmetric(si)), D.(['cv_' t '_sub_round']), 1e-11, [t ' subspace round trip']);
                tc.near(tc.plucker(sub), D.(['cv_' t '_sub']), 1e-12, [t ' subspace']);
            end
            sp = nuga.SylvesterQuadraticSpace.sylvester(D.cv_M_i);
            c = nuga.converters.SymmetricToInertiaConverter(sp, 1e-12);
            sim = sp.similitude(D.cv_i_sim_normals, 1.2);
            tc.near(sim.getSimilarityMatrix(), D.cv_i_sim_src, 1e-12, 'source similitude');
            si = c.toInertia(sim);
            tc.verifyClass(si, 'nuga.CanonicalSimilitude');
            tc.near(abs(si.getSimilarityMatrix()), D.cv_i_sim_abs, 1e-11, '|inertia similitude|');
            tc.near(c.toSymmetric(si).getSimilarityMatrix(), D.cv_i_sim_round, 1e-11, 'similitude round trip');
        end

        function symmetricToDiagonal(tc)
            tc.needs('SylvesterQuadraticSpace', 'SylvesterSubspace', 'SylvesterSimilitude', ...
                'CanonicalQuadraticSpace', 'CanonicalSubspace', 'CanonicalSimilitude');
            D = tc.R;
            sp = nuga.SylvesterQuadraticSpace.sylvester(D.cv_M_d);
            tc.near(sp.MetricMatrix, D.cv_S_d_metric, 1e-14, 'Sylvester(M_d)');
            c = nuga.converters.SymmetricToDiagonalConverter(sp);
            tc.exact(c.DiagonalSpaceBase.getMetricMatrixDiagonal(), D.cv_d_eta, 'diagonal signs');
            ud = c.toDiagonal(D.cv_u);
            tc.near(c.DiagonalSpaceBase.innerProduct(ud, c.toDiagonal(D.cv_v)), D.cv_d_inner_mapped, 1e-13, ...
                'mapped inner product');
            tc.near(sp.innerProduct(D.cv_u, D.cv_v), D.cv_d_inner, 1e-13, 'inner product');
            tc.near(c.toSymmetric(ud), D.cv_d_round, 1e-14, 'round trip');
            sub = sp.subspace(D.cv_B, 0.9);
            sd = c.toDiagonal(sub);
            tc.verifyClass(sd, 'nuga.CanonicalSubspace');
            tc.near(tc.plucker(sub), D.cv_d_sub, 1e-12, 'subspace');
            tc.near(tc.plucker(c.toSymmetric(sd)), D.cv_d_sub_round, 1e-12, 'subspace round trip');
            sim = sp.similitude(D.cv_d_sim_normals, 0.8);
            tc.near(sim.getSimilarityMatrix(), D.cv_d_sim_src, 1e-12, 'source similitude');
            simD = c.toDiagonal(sim);
            tc.verifyClass(simD, 'nuga.CanonicalSimilitude');
            tc.near(c.toSymmetric(simD).getSimilarityMatrix(), D.cv_d_sim_round, 1e-12, 'similitude round trip');
            tc.verifyEqual(logical(D.cv_d_raises), true);
            try
                nuga.converters.SymmetricToDiagonalConverter(nuga.SylvesterQuadraticSpace.sylvester(D.cv_M_i));
                tc.verifyFail('SymmetricToDiagonalConverter(non-unit metric) did not raise');
            catch ME
                tc.verifyEqual(ME.identifier, 'nuga:RuntimeError');
                tc.verifyEqual(ME.message, ...
                    'The metric eigenvalues must be -1, 0 or +1; use SymmetricToInertiaConverter for other metrics.');
            end
        end

        function bilinear(tc)
            tc.needs('SylvesterQuadraticSpace', 'SylvesterSubspace', 'SylvesterSimilitude');
            D = tc.R;
            target = nuga.SylvesterQuadraticSpace.sylvester(D.cv_M_i);
            source = nuga.SylvesterQuadraticSpace.sylvester(D.cv_M_src);
            tc.near(source.MetricMatrix, D.cv_S_src_metric, 1e-13, 'Sylvester(A''*M*A)');
            c = nuga.converters.BilinearSpaceConverter(source, target, D.cv_Amap);
            tc.verifyEqual(c.IsIsometry, logical(D.cv_b_is_isometry), 'IsIsometry');
            tc.exact(c.ForwardMap, D.cv_b_forward, 'forward map');
            tc.near(c.ReverseMap, D.cv_b_reverse, 1e-13, 'reverse map');
            tc.near(c.toTarget(D.cv_u), D.cv_b_to_target, 1e-14, 'toTarget(u)');
            tc.near(c.toSource(D.cv_u), D.cv_b_to_source, 1e-13, 'toSource(u)');
            tc.near(c.toTarget(D.cv_B), D.cv_b_to_target_X, 1e-14, 'toTarget(X)');
            tc.near(c.mapTransformationToTarget(D.cv_T), D.cv_b_map_to_target, 1e-13, 'map to target');
            tc.near(c.mapTransformationToSource(D.cv_T), D.cv_b_map_to_source, 1e-13, 'map to source');
            tc.near(tc.plucker(c.toTarget(source.subspace(D.cv_B, 1.1))), D.cv_b_sub, 1e-12, 'toTarget(subspace)');
            tc.near(tc.plucker(c.toSource(target.subspace(D.cv_B, 0.6))), D.cv_b_sub_src, 1e-12, 'toSource(subspace)');
            s = c.toTargetSymmetricSimilarity(source.similitude(D.cv_b_sim_normals, 1.5));
            tc.near(s.getSimilarityMatrix(), D.cv_b_sim, 1e-11, 'target similarity');
            tc.near(s.ScalingFactor, D.cv_b_sim_scale, 1e-12, 'target similarity scale');
            c2 = nuga.converters.BilinearSpaceConverter(nuga.SylvesterQuadraticSpace.sylvester(D.cv_M_d), target, D.cv_Amap);
            tc.verifyEqual(c2.IsIsometry, logical(D.cv_b2_is_isometry), 'IsIsometry (not)');
            singular = D.cv_Amap;
            singular(:, 4) = singular(:, 1) + singular(:, 2);
            tc.verifyError(@() nuga.converters.BilinearSpaceConverter(source, target, singular), 'nuga:ValueError');
            tc.verifyError(@() nuga.converters.BilinearSpaceConverter(source, target, ones(4, 3)), 'nuga:ValueError');
            tc.verifyTrue(nuga.converters.BilinearSpaceConverter.isNumericallyDegenerate(zeros(0, 0), 1e-10));
            tc.verifyTrue(nuga.converters.BilinearSpaceConverter.isNumericallyDegenerate(ones(2, 3), 1e-10));
        end
    end
end
