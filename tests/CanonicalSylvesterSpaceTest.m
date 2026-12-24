classdef CanonicalSylvesterSpaceTest < matlab.unittest.TestCase
    %CANONICALSYLVESTERSPACETEST nuga.CanonicalQuadraticSpace / nuga.SylvesterQuadraticSpace against NuGApy.
    %   Reference data: tools/reference/gen_canonical_sylvester_space.py. Canonical spaces with
    %   eta in {+1, -1, 0} (Euclidean, anti-Euclidean, Minkowski, Lorentzian, Galilean,
    %   degenerate, all-radical, Witt layouts); Sylvester spaces from their factories, from
    %   sylvester(base, [s,] Q) and from sylvester(M) with rotated and scaled metrics (kappa up
    %   to 1e3, a zero and repeated eigenvalues).
    %   Bit for bit: the lane-order and DiagonalDot2 products, the metric weighting, the
    %   generator conversions of the canonical space, projectGeneratorInPlace, the reflection
    %   factorization of a given isometry, the Sylvester metric of an explicit frame
    %   (SymmetricCongruence) and its lane-order products. BLAS/LAPACK results to ~1e-12
    %   relative (expm/logm and kappa-amplified Sylvester results looser). Sylvester spaces
    %   from sylvester(M) take Q from an eigen-decomposition whose signs and repeated-eigenvalue
    %   bases are not unique: only basis-independent results are compared for them.

    properties
        R       % reference data
    end

    properties (Constant)
        % errors whose message is produced by the ported code (compared verbatim)
        MESSAGE_KEYS = {'ip_bad', 'wX_bad', 'simBad', 'simInf', 'logBad', 'c2lBad', 'simCbad', 'simLbad', ...
            'log_radBad', 'm_bad', 'm_bad_v', 'mgs_null', 'frame_shape', 'frame_orth', 's_len', 's_neg', ...
            's_inf', 'm_nonfinite', 'm_rect', 'semi_neg', 'semi_zero', 'diag_inf', 'semi01', 'signeg', ...
            'wittneg', 'dim0', 'base_only'}
        FLAGS = {'IsPositiveDefinite', 'IsNegativeDefinite', 'IsDefinite', 'IsEuclidean', 'IsGalilean', ...
            'IsMinkowski', 'IsDiagonal', 'IsPseudoEuclidean', 'IsCanonical', 'IsDegenerate', ...
            'IsNonEuclidean', 'IsNonDiagonal', 'IsNonEuclideanDiagonal'}
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.R = load(fullfile(here, 'data_canonical_sylvester_space.mat'));
        end
    end

    % ================================================================ helpers
    methods (Access = private)
        function near(tc, actual, expected, rel, msg)
            expected = double(expected);
            tc.verifySize(actual, size(expected), [msg ' (size)']);
            if isequal(size(actual), size(expected))
                a = actual(:);
                e = expected(:);
                fin = isfinite(e);
                tc.verifyEqual(a(~fin), e(~fin), [msg ' (non-finite entries)']);
                scale = max([1; abs(e(fin))]);
                tc.verifyEqual(a(fin), e(fin), 'AbsTol', rel * scale, msg);
            end
        end

        function bit(tc, actual, expected, msg)
            tc.verifySize(actual, size(double(expected)), [msg ' (size)']);
            tc.verifyEqual(actual, double(expected), msg);
        end

        function sameReflections(tc, normals, expected, isometry, metric, msg)
            %SAMEREFLECTIONS The normals have the number of Python's normals, and their product is the isometry.
            %   The normals themselves are not unique, and in indefinite metrics they depend on LAPACK.
            tc.verifySize(normals, size(double(expected)), [msg ' (size)']);
            product = eye(size(metric, 1));
            for k = 1:size(normals, 2)
                v = normals(:, k);
                covector = metric * v;
                product = product - (product * v) * ((2.0 / (covector.' * v)) * covector.');
            end
            scale = max(1.0, norm(isometry)) ^ 2;
            tc.verifyEqual(product, isometry, 'AbsTol', 1e-12 * scale, [msg ' (product)']);
        end

        function tf = expectError(tc, d, key, fn, msg)
            %EXPECTERROR When Python raised for key, verify the same nuga error (and message).
            tf = isfield(d, [key '_err']);
            if ~tf
                return;
            end
            id = ['nuga:' d.([key '_err'])];
            try
                fn();
                tc.verifyFail(sprintf('%s: expected %s', msg, id));
            catch ME
                tc.verifyEqual(ME.identifier, id, [msg ': ' ME.message]);
                if any(strcmp(key, tc.MESSAGE_KEYS))
                    expected = strrep(d.([key '_msg']), 'anti_euclidean', 'antiEuclidean');
                    tc.verifyEqual(ME.message, expected, msg);
                end
            end
        end

        function check(tc, d, key, fn, rel, msg)
            %CHECK Compare fn() with d.(key) (rel = 0: bit for bit), or the recorded error / None.
            if tc.expectError(d, key, fn, msg)
                return;
            end
            value = fn();
            if isfield(d, [key '_none'])
                tc.verifyEmpty(value, [msg ' (None)']);
            elseif rel == 0
                tc.bit(value, d.(key), msg);
            else
                tc.near(value, d.(key), rel, msg);
            end
        end

        function sp = canonicalSpace(~, d)
            args = {};
            for i = 1:d.nargs
                args{end + 1} = d.(sprintf('arg%d', i - 1)); %#ok<AGROW>
            end
            switch d.factory
                case 'euclidean', sp = nuga.CanonicalQuadraticSpace.euclidean(args{:});
                case 'anti_euclidean', sp = nuga.CanonicalQuadraticSpace.antiEuclidean(args{:});
                case 'minkowski', sp = nuga.CanonicalQuadraticSpace.minkowski(args{:});
                case 'lorentzian', sp = nuga.CanonicalQuadraticSpace.lorentzian(args{:});
                case 'semi_euclidean', sp = nuga.CanonicalQuadraticSpace.semiEuclidean(args{:});
                case 'canonical', sp = nuga.CanonicalQuadraticSpace.canonical(args{:});
                case 'galilean', sp = nuga.CanonicalQuadraticSpace.galilean(args{:});
                case 'from_signature', sp = nuga.CanonicalQuadraticSpace.fromSignature(args{:});
                case 'witt', sp = nuga.CanonicalQuadraticSpace.witt(args{:});
                case 'witt_minkowski', sp = nuga.CanonicalQuadraticSpace.wittMinkowski(args{:});
                case 'witt_lorentzian', sp = nuga.CanonicalQuadraticSpace.wittLorentzian(args{:});
            end
        end

        function sp = sylvesterSpace(~, d)
            switch d.factory
                case 'euclidean', sp = nuga.SylvesterQuadraticSpace.euclidean(d.arg0);
                case 'semi_euclidean', sp = nuga.SylvesterQuadraticSpace.semiEuclidean(d.arg0, d.arg1);
                case 'minkowski', sp = nuga.SylvesterQuadraticSpace.minkowski(d.arg0);
                case 'lorentzian', sp = nuga.SylvesterQuadraticSpace.lorentzian(d.arg0);
                case 'galilean', sp = nuga.SylvesterQuadraticSpace.galilean(d.arg0);
                case 'diagonal', sp = nuga.SylvesterQuadraticSpace.diagonal(d.arg0);
                case 'sylvester_bsq'
                    sp = nuga.SylvesterQuadraticSpace.sylvester(nuga.CanonicalQuadraticSpace.canonical(d.eta0), d.s0, d.Q0);
                case 'sylvester_bq'
                    sp = nuga.SylvesterQuadraticSpace.sylvester(nuga.CanonicalQuadraticSpace.canonical(d.eta0), d.Q0);
                case 'to_sylvester'
                    sp = nuga.CanonicalQuadraticSpace.canonical(d.eta0).toSylvesterSpace(d.Q0);
                case 'sylvester_m'
                    sp = nuga.SylvesterQuadraticSpace.sylvester(d.M0);
            end
        end

        function names = caseNames(tc, field)
            v = tc.R.(field);
            if iscell(v)
                names = cellfun(@strtrim, v(:).', 'UniformOutput', false);
            else
                names = cellstr(v).';
            end
        end

        function commonQueries(tc, sp, d, tag, exact)
            %COMMONQUERIES Metric data, flags, products and errors shared by both space kinds.
            n = d.n;
            if exact, relM = 0; else, relM = 1e-12; end
            tc.verifyEqual(sp.Dimensions, n, tag);
            flags = cellfun(@(f) double(sp.(f)), tc.FLAGS);
            tc.verifyEqual(flags(:), d.flags(:), [tag ' flags']);
            tc.verifyEqual(double(sp.isValid()), d.valid, [tag ' isValid']);
            tc.verifyEqual(sp.toString(), d.repr, [tag ' toString']);
            tc.verifyEqual(char(sp.MetricMatrixKind), d.kind, [tag ' kind']);
            tc.near(sp.MetricMatrixDeterminant, d.det(:).', 1e-12, [tag ' determinant']);
            tc.verifyEqual(sp.MetricRank, d.rank, [tag ' rank']);
            tc.check(d, 'M', @() sp.MetricMatrix, relM, [tag ' M']);
            tc.check(d, 'Minv', @() sp.MetricMatrixInverse, relM, [tag ' Minv']);
            tc.near(sp.MetricEntryScale, d.entry_scale, 1e-12, [tag ' entry scale']);
            tc.check(d, 'Mdiag', @() sp.getMetricMatrixDiagonal(), relM, [tag ' diagonal']);
            tc.check(d, 'item01', @() sp.metricMatrixItem(1, min(2, n)), relM, [tag ' item']);
            tc.check(d, 'item00', @() sp.metricMatrixItem(1, 1), relM, [tag ' item']);
            tc.check(d, 'ditem', @() sp.metricMatrixDiagonalItem(n), relM, [tag ' diagonal item']);
            tc.near(sp.inversePseudoscalarWeight(), d.ipw, 1e-12, [tag ' ipw']);
            tc.check(d, 'mct', @() sp.getMetricCoordinateTransform(), 1e-13, [tag ' coordinate transform']);

            % products: lane order and DiagonalDot2 are bit for bit when M is
            tc.check(d, 'ip', @() sp.innerProduct(d.u, d.v), relM, [tag ' innerProduct']);
            tc.check(d, 'ip_big', @() sp.innerProduct(d.ub, d.vb), relM * 1e3, [tag ' innerProduct (cancellation)']);
            tc.check(d, 'ns', @() sp.normSquared(d.u), relM, [tag ' normSquared']);
            tc.check(d, 'ds', @() sp.distanceSquared(d.u, d.v), relM, [tag ' distanceSquared']);
            tc.check(d, 'ds_big', @() sp.distanceSquared(d.ub, d.vb), relM * 1e3, [tag ' distanceSquared (cancellation)']);
            tc.check(d, 'dist', @() sp.distance(d.u, d.v), relM, [tag ' distance']);
            tc.check(d, 'nrm', @() sp.norm(d.u), relM, [tag ' norm']);
            tc.check(d, 'wv', @() sp.getMetricWeightedVector(d.u), relM, [tag ' weighted vector']);
            tc.check(d, 'wX', @() sp.getMetricWeightedColumnVectors(d.X), relM, [tag ' weighted columns']);
            tc.verifyEqual(size(sp.getMetricWeightedColumnVectors(zeros(n, 0)), 2), d.wX0, tag);
            tc.check(d, 'gram', @() sp.getMetricGramMatrix(d.X), 1e-12, [tag ' Gram']);
            tc.verifyEqual(double(sp.isNullVector(d.u)), d.null_u, [tag ' null vector']);
            tc.expectError(d, 'ip_bad', @() sp.innerProduct(d.u(1:end - 1), d.v), [tag ' ip_bad']);
            tc.expectError(d, 'wX_bad', @() sp.getMetricWeightedColumnVectors(zeros(n + 1, 2)), [tag ' wX_bad']);
            tc.expectError(d, 'item_bad', @() sp.metricMatrixItem(n + 1, 1), [tag ' item_bad']);
            % canonical: SymmetricCongruence of Q (bit for bit); Sylvester: of the BLAS product Q2*Q
            if isa(sp, 'nuga.CanonicalQuadraticSpace'), relT = 0; else, relT = 1e-13; end
            tc.check(d, 'toSylM', @() sp.toSylvesterSpace(d.Q).MetricMatrix, relT, [tag ' toSylvesterSpace']);
            tc.verifyEqual(double(sp.isSameMetric(sp)), d.sameSelf, tag);
            tc.verifyEqual(double(sp.isOrthonormal(eye(n))), d.orthoI, tag);
        end

        function generators(tc, sp, d, tag, rel)
            %GENERATORS Bivector/rotor conversions, isometry tests and similitudes (Python R as input).
            n = d.n;
            tc.check(d, 'L', @() sp.bivectorIsometryGeneratorFromCoefficientsMatrix(d.C), rel(1), [tag ' L']);
            tc.check(d, 'C_from_L', @() sp.bivectorCoefficientsFromIsometryGeneratorMatrix(d.L), rel(1), [tag ' C from L']);
            tc.check(d, 'R', @() sp.expOfIsometryGeneratorCore(d.L), rel(2), [tag ' exp']);
            if ~isfield(d, 'R')
                return;
            end
            r = d.R;
            tc.check(d, 'logR', @() sp.bivectorIsometryGeneratorMatrixFromRotorMatrix(r), rel(3), [tag ' log']);
            tc.check(d, 'C_from_R', @() sp.bivectorCoefficientsMatrixFromRotorMatrix(r), rel(3), [tag ' C from R']);
            tc.verifyEqual(double(sp.isIsometry(r)), d.iso_R, [tag ' isIsometry']);
            tc.verifyEqual(double(sp.isAntiIsometry(r)), d.anti_R, [tag ' isAntiIsometry']);
            [ok, sig] = sp.isSimilarity(2.0 * r);
            tc.verifyEqual(double(ok), d.sim_2R(1), [tag ' isSimilarity']);
            tc.near(sig, d.sim_2R(2), 1e-12, [tag ' similarity sigma']);
            tc.verifyEqual(double(sp.isIsometryInExpImage(r)), d.exp_R, [tag ' exp image']);
            tc.verifyEqual(double(sp.isBivectorExp(r)), d.bexp_R, [tag ' isBivectorExp']);
            tc.verifyEqual(double(sp.isSkewSymmetric(d.L)), d.skew_L, [tag ' skew L']);
            tc.verifyEqual(double(sp.isSkewSymmetric(d.C)), d.skew_C, [tag ' skew C']);
            tc.check(d, 'simI', @() sp.similitudeFromIsometryMatrix(r, 1.5).getSimilarityMatrix(), rel(4), [tag ' simI']);
            tc.check(d, 'simC', @() sp.similitudeFromBivectorCoefficientsMatrix(d.C).getSimilarityMatrix(), rel(4), [tag ' simC']);
            tc.check(d, 'simL', @() sp.similitudeFromBivectorIsometryGeneratorMatrix(d.L).getSimilarityMatrix(), rel(4), [tag ' simL']);
            tc.check(d, 'simSim', @() sp.similitudeFromSimilarityMatrix(2.0 * r).getSimilarityMatrix(), rel(4), [tag ' simSim']);
            if isfield(d, 'eigR_val')
                eig = sp.getInvariantEigenspaces(r);
                vals = [eig.Eigenvalue];
                [~, order] = sortrows([round(real(vals(:)), 8), round(imag(vals(:)), 8)]);
                eig = eig(order);
                tc.verifyEqual(numel(eig), numel(d.eigR_val), [tag ' eigenspace count']);
                if numel(eig) == numel(d.eigR_val)
                    for k = 1:numel(eig)
                        tc.near(eig(k).Eigenvalue, d.eigR_val(k), 1e-8, [tag ' eigenvalue']);
                        b = eig(k).Subspace.BasisMatrix;
                        tc.near(b * pinv(b), d.eigR_proj(:, :, k), 1e-7, [tag ' eigenspace projector']);
                    end
                end
            end
            tc.expectError(d, 'simBad', @() sp.similitudeFromIsometryMatrix(eye(n) + 0.1 * d.C, 1.0), [tag ' simBad']);
            tc.expectError(d, 'simInf', @() sp.similitudeFromIsometryMatrix(eye(n), Inf), [tag ' simInf']);
            tc.expectError(d, 'logBad', @() sp.bivectorIsometryGeneratorMatrixFromRotorMatrix(eye(n + 1)), [tag ' logBad']);
            tc.expectError(d, 'c2lBad', @() sp.bivectorCoefficientsFromIsometryGeneratorMatrix(eye(n + 1)), [tag ' c2lBad']);
            tc.expectError(d, 'simCbad', @() sp.similitudeFromBivectorCoefficientsMatrix(eye(n)), [tag ' simCbad']);
            tc.expectError(d, 'simLbad', @() sp.similitudeFromBivectorIsometryGeneratorMatrix(eye(n)), [tag ' simLbad']);
        end
    end

    % ================================================================= tests
    methods (Test)
        function canonicalSpaces(tc)
            for name = tc.caseNames('canon_names')
                d = tc.R.C.(name{1});
                tag = ['canonical ' name{1}];
                sp = tc.canonicalSpace(d);
                tc.bit(sp.Eta, d.eta, [tag ' eta']);
                tc.bit(sp.MetricMatrixDiagonal, d.eta, [tag ' MetricMatrixDiagonal']);
                tc.verifySameHandle(sp.toCanonicalSpace(), sp);
                tc.commonQueries(sp, d, tag, true);
            end
        end

        function canonicalGenerators(tc)
            for name = tc.caseNames('canon_names')
                d = tc.R.C.(name{1});
                tag = ['canonical ' name{1}];
                sp = tc.canonicalSpace(d);
                % [conversions, exp, log, similitudes]
                tc.generators(sp, d, tag, [0, 1e-12, 1e-10, 1e-10]);
                tc.verifyEqual(double(sp.isIsometryInExpImage(d.flip)), d.exp_flip, [tag ' exp image of a flip']);
                tc.expectError(d, 'log_flip', @() sp.bivectorIsometryGeneratorMatrixFromRotorMatrix(d.flip), [tag ' log flip']);
                tc.verifyEqual(double(sp.isIsometryInExpImage(eye(d.n + 1))), d.exp_bad_shape, tag);
                if isfield(d, 'radBad')
                    tc.expectError(d, 'log_radBad', @() sp.bivectorIsometryGeneratorMatrixFromRotorMatrix(d.radBad), [tag ' radical']);
                    tc.verifyEqual(double(sp.isIsometryInExpImage(d.radBad)), d.exp_radBad, [tag ' exp image radBad']);
                end
                r = nuga.CanonicalQuadraticSpace.randomMetricOrthogonalMatrix(RandStream('mt19937ar', 'Seed', 5), d.eta, 1e-12);
                tc.verifyEqual(double(sp.isIsometry(r)), d.rand_iso, [tag ' random isometry']);
                tc.verifyTrue(sp.isIsometry(sp.randomOrthonormalMatrix(RandStream('mt19937ar', 'Seed', 6))) || d.rand_iso == 0, tag);
            end
        end

        function canonicalModuleHelpers(tc)
            for name = tc.caseNames('canon_names')
                d = tc.R.C.(name{1});
                tag = ['canonical ' name{1}];
                sp = tc.canonicalSpace(d);
                n = d.n;
                eta = d.eta;
                tc.bit(nuga.CanonicalQuadraticSpace.projectGeneratorInPlace(d.A, eta, n), d.projA, [tag ' projectGeneratorInPlace']);
                definite = all(eta > 0) || all(eta < 0);
                tc.near(nuga.CanonicalQuadraticSpace.expOfProjectedGenerator(d.projA, definite, 1e-12), d.expProj, 1e-12, ...
                    [tag ' expOfProjectedGenerator']);
                tc.verifyEmpty(nuga.CanonicalQuadraticSpace.factorizeIsometryToNormals(eye(n), eta, n), tag);
                tc.verifyEqual(nuga.CanonicalQuadraticSpace.submatrixDeterminant(eye(n), []), d.subdet0, tag);
                if isfield(d, 'R')
                    normals = nuga.CanonicalQuadraticSpace.factorizeIsometryToNormals(d.R, eta, n);
                    if isfield(d, 'normalsR_none')
                        tc.verifyEmpty(normals, tag);
                    else
                        tc.sameReflections(normals, d.normalsR, d.R, diag(eta), [tag ' factorizeIsometryToNormals']);
                    end
                    core = sp.similitudeFromIsometryCore(d.R, 2.0);
                    if isempty(d.coreNormals)
                        tc.verifyEqual(size(core.ReflectionVectorsMatrix, 2), 0, tag);
                    else
                        tc.sameReflections(core.ReflectionVectorsMatrix, d.coreNormals, d.R, diag(eta), ...
                            [tag ' similitudeFromIsometryCore']);
                    end
                    tc.verifyEqual(core.ScalingFactor, d.coreScale, tag);
                    tc.near(nuga.CanonicalQuadraticSpace.submatrixDeterminant(d.R, [1, n]), d.subdet, 1e-12, tag);
                    if isfield(d, 'logMO')
                        tc.near(nuga.CanonicalQuadraticSpace.logOfMetricOrthogonal(d.R), d.logMO, 1e-10, [tag ' logOfMetricOrthogonal']);
                    end
                end
            end
        end

        function canonicalFactoriesTolerancesErrors(tc)
            c = tc.R.C;
            tc.verifyEqual(nuga.CanonicalQuadraticSpace.canonical([1, -1], 1e-11).Tolerances.Zero, c.tol.zero_num);
            t7 = nuga.NumericalLinearAlgebraTolerances.fromDimensions(7);
            tc.verifyEqual(nuga.CanonicalQuadraticSpace.canonical([1, -1, 1], t7).Tolerances.Dimensions, c.tol.dims_set);
            tc.verifyEqual(nuga.CanonicalQuadraticSpace.euclidean(2, 1e-9).Tolerances.Zero, c.tol.eu_zero);
            e = c.errs;
            tc.expectError(e, 'semi01', @() nuga.CanonicalQuadraticSpace.semiEuclidean(0, 1), 'semiEuclidean(0, 1)');
            tc.expectError(e, 'signeg', @() nuga.CanonicalQuadraticSpace.fromSignature(-1, 1), 'fromSignature(-1, 1)');
            tc.expectError(e, 'wittneg', @() nuga.CanonicalQuadraticSpace.witt(1, -1), 'witt(1, -1)');
            tc.expectError(e, 'dim0', @() nuga.CanonicalQuadraticSpace.canonical([]), 'canonical([])');
            tc.bit(nuga.CanonicalQuadraticSpace.canonical([1, -1; 0, 1]).Eta, c.ravel, 'row-major ravel');
            m3 = nuga.CanonicalQuadraticSpace.minkowski(3);
            same = [m3.isSameMetric(nuga.CanonicalQuadraticSpace.minkowski(3)), ...
                m3.isSameMetric(nuga.CanonicalQuadraticSpace.lorentzian(3)), ...
                m3.isSameMetric(nuga.CanonicalQuadraticSpace.minkowski(4)), ...
                m3.isSameMetric(nuga.SylvesterQuadraticSpace.minkowski(3))];
            tc.verifyEqual(double(same(:)), c.same(:));
            tc.verifyError(@() nuga.CanonicalQuadraticSpace.canonical([1, 2]), 'nuga:ValueError');
            tc.near(nuga.SylvesterQuadraticSpace.diagonal([1, -2, 0.5]).MetricMatrixDeterminant, c.det_bad(:).', 1e-15, 'det');
            tc.verifyError(@() m3.metricMatrixDiagonalItem(4), 'nuga:IndexError');
            tc.verifyError(@() nuga.CanonicalQuadraticSpace.projectGeneratorInPlace(zeros(2), [1 1 1], 3), 'nuga:IndexError');
            tc.verifyError(@() m3.getMetricWeightedVector([1 2]), 'nuga:ValueError');
        end

        function sylvesterSpaces(tc)
            for name = tc.caseNames('syl_names')
                d = tc.R.S.(name{1});
                tag = ['sylvester ' name{1}];
                exact = logical(d.exact);
                sp = tc.sylvesterSpace(d);
                tc.bit(sp.BaseMetricSpace.Eta, d.eta, [tag ' eta']);
                if exact
                    tc.bit(sp.SquaredScalingVector, d.s, [tag ' s']);
                    tc.bit(sp.OrthogonalFrame, d.Qf, [tag ' Q']);
                else
                    tc.near(sp.SquaredScalingVector, d.s, 1e-12, [tag ' s']);
                    q = sp.OrthogonalFrame;
                    tc.verifyLessThan(norm(q.' * q - eye(d.n), 'fro'), 1e-13, [tag ' Q orthogonal']);
                end
                tc.verifyEqual(double(sp.IsUnitScaling), d.unit, [tag ' unit scaling']);
                tc.commonQueries(sp, d, tag, exact);
                tc.verifySameHandle(sp.toSylvesterSpace(), sp);
                tc.verifyEqual(double(~isempty(sp.getMetricCoordinateTransform())), d.mct_mapped, tag);
            end
        end

        function sylvesterMaps(tc)
            for name = tc.caseNames('syl_names')
                d = tc.R.S.(name{1});
                tag = ['sylvester ' name{1}];
                sp = tc.sylvesterSpace(d);
                if d.exact
                    tc.near(sp.mapVectorToBaseSpace(d.u), d.m_v_to, 1e-13, [tag ' mapVectorToBaseSpace']);
                    tc.near(sp.mapVectorFromBaseSpace(d.u), d.m_v_from, 1e-13, [tag ' mapVectorFromBaseSpace']);
                    tc.near(sp.mapColumnVectorsToBaseSpace(d.X), d.m_c_to, 1e-13, tag);
                    tc.near(sp.mapColumnVectorsFromBaseSpace(d.X), d.m_c_from, 1e-13, tag);
                    tc.near(sp.mapOperatorToBaseSpace(d.A), d.m_o_to, 1e-13, tag);
                    tc.near(sp.mapOperatorFromBaseSpace(d.A), d.m_o_from, 1e-13, tag);
                    tc.near(sp.mapBilinearFormToBaseSpace(d.A), d.m_b_to, 1e-13, tag);
                    tc.near(sp.mapBilinearFormFromBaseSpace(d.A), d.m_b_from, 1e-13, tag);
                    tc.near(sp.mapBivectorToBaseSpace(d.C), d.m_bv_to, 1e-13, tag);
                    tc.near(sp.mapBivectorFromBaseSpace(d.C), d.m_bv_from, 1e-13, tag);
                    tc.near(sp.mapToDiagonal(d.u), d.m_td_v, 1e-13, tag);
                    tc.near(sp.mapToDiagonal(d.X), d.m_td_X, 1e-13, tag);
                    tc.near(sp.mapFromDiagonal(d.u), d.m_fd_v, 1e-13, tag);
                    tc.near(sp.mapFromDiagonal(d.X), d.m_fd_X, 1e-13, tag);
                end
                tc.expectError(d, 'm_bad', @() sp.mapOperatorToBaseSpace(zeros(d.n, 2)), [tag ' m_bad']);
                tc.expectError(d, 'm_bad_v', @() sp.mapBivectorToBaseSpace(zeros(d.n, 1)), [tag ' m_bad_v']);
            end
        end

        function sylvesterGenerators(tc)
            for name = tc.caseNames('syl_names')
                d = tc.R.S.(name{1});
                tag = ['sylvester ' name{1}];
                sp = tc.sylvesterSpace(d);
                kappa = max(d.s) / min(d.s);
                if d.exact
                    rel = [1e-13, 1e-12, 1e-10, 1e-10] * max(1, kappa / 10);
                else
                    rel = [1e-12, 1e-11, 1e-9, 1e-9] * max(1, kappa / 10);
                end
                tc.generators(sp, d, tag, rel);
                if d.exact && isfield(d, 'R')
                    fn = @() sp.similitudeFromIsometryMatrix(d.R, 1.5).ReflectionVectorsMatrix;
                    if ~tc.expectError(d, 'simI_normals', fn, [tag ' normals'])
                        tc.sameReflections(fn(), d.simI_normals, d.R, sp.MetricMatrix, [tag ' normals']);
                    end
                end
            end
        end

        function sylvesterOrthogonalBases(tc)
            for name = tc.caseNames('syl_names')
                d = tc.R.S.(name{1});
                tag = ['sylvester ' name{1}];
                sp = tc.sylvesterSpace(d);
                if ~tc.expectError(d, 'orthoB', @() sp.getMetricOrthogonalBasis(d.X), [tag ' orthoB'])
                    b = sp.getMetricOrthogonalBasis(d.X);
                    g = b.' * sp.MetricMatrix * b;
                    tc.verifyLessThan(max(abs(g - diag(diag(g))), [], 'all') / max(1, max(abs(g(:)))), 1e-10, [tag ' orthoB diagonal']);
                    tc.near(b * pinv(b), d.orthoB_proj, 1e-10, [tag ' orthoB span']);
                    tc.near(sort(diag(g)), d.orthoB_gdiag, 1e-10, [tag ' orthoB Gram']);
                end
                tc.check(d, 'mgs', @() sp.getMetricOrthogonalBasisViaMgs(d.X), 1e-10, [tag ' MGS']);
                tc.check(d, 'mgs_null', @() sp.getMetricOrthogonalBasisViaMgs(d.mgs_null_in), 1e-10, [tag ' MGS null']);
            end
        end

        function sylvesterFactoriesTolerancesErrors(tc)
            s = tc.R.S;
            mink = nuga.CanonicalQuadraticSpace.minkowski(3);
            t = mink.Tolerances;
            e = s.errs;
            tc.expectError(e, 'frame_shape', @() nuga.SylvesterQuadraticSpace(mink, ones(3, 1), eye(4), t), 'frame shape');
            tc.expectError(e, 'frame_orth', @() nuga.SylvesterQuadraticSpace(mink, ones(3, 1), 2 * eye(3), t), 'frame orth');
            tc.expectError(e, 's_len', @() nuga.SylvesterQuadraticSpace(mink, ones(4, 1), eye(3), t), 's length');
            tc.expectError(e, 's_neg', @() nuga.SylvesterQuadraticSpace(mink, [1; -1; 1], eye(3), t), 's negative');
            tc.expectError(e, 's_inf', @() nuga.SylvesterQuadraticSpace(mink, [1; Inf; 1], eye(3), t), 's infinite');
            tc.expectError(e, 'm_nonfinite', @() nuga.SylvesterQuadraticSpace.sylvester([1 NaN; NaN 1]), 'NaN metric');
            tc.expectError(e, 'm_rect', @() nuga.SylvesterQuadraticSpace.sylvester(ones(2, 3)), 'rectangular metric');
            tc.expectError(e, 'semi_neg', @() nuga.SylvesterQuadraticSpace.semiEuclidean(-1, 2), 'semiEuclidean(-1, 2)');
            tc.expectError(e, 'semi_zero', @() nuga.SylvesterQuadraticSpace.semiEuclidean(0, 2), 'semiEuclidean(0, 2)');
            tc.expectError(e, 'diag_inf', @() nuga.SylvesterQuadraticSpace.diagonal([1, Inf]), 'diagonal Inf');
            tc.expectError(e, 'base_only', @() nuga.SylvesterQuadraticSpace.sylvester(mink), 'sylvester(base)');
            tc.verifyError(@() nuga.SylvesterQuadraticSpace(mink, [], eye(3), t), 'nuga:ValueError');

            tl = s.tol;
            q4 = tc.R.S.expl.Q0;
            m4 = nuga.CanonicalQuadraticSpace.minkowski(4);
            tc.verifyEqual(nuga.SylvesterQuadraticSpace.sylvester(tl.Mt, 'Tolerances', 1e-11).Tolerances.Zero, tl.kw);
            tc.verifyEqual(nuga.SylvesterQuadraticSpace.sylvester(tl.Mt, 1e-11).Tolerances.Zero, tl.pos);
            tc.verifyEqual(nuga.SylvesterQuadraticSpace.sylvester(m4, ones(4, 1), q4, 1e-11).Tolerances.Zero, tl.bsq);
            tc.verifyEqual(nuga.SylvesterQuadraticSpace.sylvester(m4, q4, 'Tolerances', 1e-11).Tolerances.Zero, tl.bq_kw);
            tc.verifyEqual(nuga.SylvesterQuadraticSpace.sylvester(nuga.CanonicalQuadraticSpace.minkowski(4, 1e-10), q4).Tolerances.Zero, tl.bq_def);
            tc.verifyEqual(nuga.SylvesterQuadraticSpace.minkowski(4, 1e-11).Tolerances.Zero, tl.wrap_kw);
            tc.verifyEqual(nuga.SylvesterQuadraticSpace.diagonal([2, -1], 1e-11).Tolerances.Zero, tl.diag_kw);

            mn = q4 * diag([1, 1, -1, 1]) * q4.';
            same = [nuga.SylvesterQuadraticSpace.minkowski(4).isSameMetric(m4), ...
                nuga.SylvesterQuadraticSpace.minkowski(4).isSameMetric(nuga.SylvesterQuadraticSpace.lorentzian(4)), ...
                nuga.SylvesterQuadraticSpace.sylvester(mn).isSameMetric(nuga.SylvesterQuadraticSpace.sylvester(mn + 1e-12)), ...
                nuga.SylvesterQuadraticSpace.minkowski(4).isSameMetric(3.0)];
            tc.verifyEqual(double(same(:)), s.same(:));
            h = s.helpers;
            sq = [nuga.SylvesterQuadraticSpace.isSquareOrthogonal(q4, 1e-12), ...
                nuga.SylvesterQuadraticSpace.isSquareOrthogonal(ones(2, 3), 1e-12), ...
                nuga.SylvesterQuadraticSpace.isSquareOrthogonal(2 * eye(2), 1e-12)];
            tc.verifyEqual(double(sq(:)), h.sq_orth(:));
            pr = [nuga.SylvesterQuadraticSpace.isPrefixAllPositive([1, 1, -1]), nuga.SylvesterQuadraticSpace.isPrefixAllPositive([1, -1, 0])];
            tc.verifyEqual(double(pr(:)), h.prefix(:));
        end
    end
end
