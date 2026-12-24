classdef SylvesterEvaluatorBase < nuga.validations.SpaceEvaluatorBase
    %SYLVESTEREVALUATORBASE Base of the per-space Sylvester evaluators (port of validations/sylvester_spaces.py).
    %   Port of Validations/SylvesterAccuracyTestSpaces.cs and of the C# evaluators'
    %   Reference => ReferenceMetricContext.FromEigenFrame(...). The module functions of
    %   sylvester_spaces.py are Static methods (getSpaces, getSpacesFor, runFamily,
    %   symmetricCongruence); its private helpers are Static, Hidden.
    %
    %   e = nuga.validations.SylvesterEvaluatorBase(testSpace, trials = 1000, seed = 42, verbose = false)
    %   spaces = nuga.validations.SylvesterEvaluatorBase.getSpacesFor(n, seed = 42)     (1 x k cell)
    %   spaces = nuga.validations.SylvesterEvaluatorBase.getSpaces(minDim, maxDim, seed = 42)
    %   results = nuga.validations.SylvesterEvaluatorBase.runFamily(evaluatorType, dimensionsList, trials, seed, verbose)
    %
    %   The random scalings and frames come from CsRandom, so they differ from Python's; the
    %   space names and their order are the same (names that embed a random signature, e.g.
    %   'Scaled Diagonal (indefinite p,q)', may carry other numbers).

    properties (SetAccess = protected)
        TestSpace       % nuga.validations.SylvesterTestSpace
    end

    properties (Dependent)
        ReferenceMetric % TestSpace.ReferenceMetric
        MetricNorm      % max(TestSpace.MetricNorm, 5e-324)
    end

    methods
        function obj = SylvesterEvaluatorBase(testSpace, trials, seed, verbose)
            %SYLVESTEREVALUATORBASE SylvesterEvaluatorBase(testSpace, trials = 1000, seed = 42, verbose = false)
            if nargin < 2, trials = []; end
            if nargin < 3, seed = []; end
            if nargin < 4, verbose = []; end
            obj@nuga.validations.SpaceEvaluatorBase(testSpace.Space, testSpace.Name, trials, seed, verbose);
            obj.TestSpace = testSpace;
            obj.Reference = nuga.validations.ReferenceMetricContext.fromEigenFrame(testSpace.ReferenceMetric, ...
                testSpace.Frame, testSpace.Eigenvalues);
        end

        function m = get.ReferenceMetric(obj)
            m = obj.TestSpace.ReferenceMetric;
        end

        function x = get.MetricNorm(obj)
            x = nuga.validations.GrassmannChecks.pyMax(obj.TestSpace.MetricNorm, 5e-324);
        end
    end

    methods (Static)
        function r = symmetricCongruence(frame, diagonal)
            %SYMMETRICCONGRUENCE Q*diag(d)*Q' symmetrised as (m + m')/2 off the diagonal (the reference, not the library kernel).
            q = double(frame);
            m = (q .* reshape(double(diagonal), 1, [])) * q.';
            r = 0.5 * (m + m.');
            n = size(m, 1);
            r(1:n + 1:end) = m(1:n + 1:end);
        end

        function out = getSpacesFor(n, seed)
            %GETSPACESFOR The named Sylvester test spaces of dimension n (1 x k cell of SylvesterTestSpace).
            if nargin < 2 || isempty(seed), seed = 42; end
            rnd = nuga.validations.CsRandom(bitand(seed * 7919 + n * 104729, 2147483647));
            fromFactory = @nuga.validations.SylvesterEvaluatorBase.fromFactory;
            fromBase = @nuga.validations.SylvesterEvaluatorBase.fromBase;
            fromMatrixEigen = @nuga.validations.SylvesterEvaluatorBase.fromMatrixEigen;
            onesN = nuga.validations.SylvesterEvaluatorBase.onesInternal(n);
            scaling = @(lo, hi) nuga.validations.SylvesterEvaluatorBase.randomScaling(rnd, n, lo, hi);
            ortho = @() rnd.orthogonalMatrix(n);

            out = cell(1, 0);
            ident = eye(n);
            out{end + 1} = fromFactory('Euclidean', nuga.SylvesterQuadraticSpace.euclidean(n), onesN);
            out{end + 1} = fromFactory('Anti-Euclidean', nuga.SylvesterQuadraticSpace.diagonal(-ones(n, 1)), -ones(n, 1));
            if n >= 3
                out{end + 1} = fromFactory('Minkowski', nuga.SylvesterQuadraticSpace.minkowski(n), ...
                    nuga.validations.SylvesterEvaluatorBase.signature(n - 1, 1, 0));
                lor = -ones(n, 1);
                lor(1) = 1.0;
                out{end + 1} = fromFactory('Lorentzian', nuga.SylvesterQuadraticSpace.lorentzian(n), lor);
                out{end + 1} = fromFactory('Galilean', nuga.SylvesterQuadraticSpace.galilean(n), ...
                    nuga.validations.SylvesterEvaluatorBase.signature(n - 1, 0, 1));
                signs = nuga.validations.SylvesterEvaluatorBase.randomSigns(rnd, n);
                out{end + 1} = fromFactory('Random Signature (diagonal)', nuga.SylvesterQuadraticSpace.diagonal(signs), signs);
            end
            out{end + 1} = fromBase('Scaled Diagonal (positive definite)', nuga.CanonicalQuadraticSpace.euclidean(n), scaling(0.25, 4.0), ident);
            if n >= 3
                p = rnd.nextIn(1, n);
                out{end + 1} = fromBase(sprintf('Scaled Diagonal (indefinite %d,%d)', p, n - p), ...
                    nuga.CanonicalQuadraticSpace.semiEuclidean(p, n - p), scaling(0.25, 4.0), ident);
            end
            out{end + 1} = fromBase('Rotated Euclidean (M = I, dense frame)', nuga.CanonicalQuadraticSpace.euclidean(n), onesN, ortho());
            s = scaling(0.25, 4.0);
            out{end + 1} = fromBase('Dense Positive Definite', nuga.CanonicalQuadraticSpace.euclidean(n), s, ortho());
            s = scaling(0.25, 4.0);
            out{end + 1} = fromBase('Dense Negative Definite', nuga.CanonicalQuadraticSpace.antiEuclidean(n), s, ortho());
            if n >= 3
                s = scaling(0.25, 4.0);
                out{end + 1} = fromBase('Dense Minkowski', nuga.CanonicalQuadraticSpace.minkowski(n), s, ortho());
                out{end + 1} = fromBase('Permuted Minkowski (diag(-1,+1,…,+1))', nuga.CanonicalQuadraticSpace.minkowski(n), onesN, ...
                    nuga.validations.SylvesterEvaluatorBase.cyclicPermutationFrame(n));
                s = scaling(0.25, 4.0);
                out{end + 1} = fromBase('Dense Galilean', nuga.CanonicalQuadraticSpace.galilean(n), s, ortho());
            end
            if n >= 4
                p = rnd.nextIn(2, n - 1);
                s = scaling(0.25, 4.0);
                out{end + 1} = fromBase(sprintf('Dense Indefinite (%d,%d)', p, n - p), ...
                    nuga.CanonicalQuadraticSpace.semiEuclidean(p, n - p), s, ortho());
                q = rnd.nextIn(1, n - 2);
                pp = n - 1 - q;
                s = scaling(0.25, 4.0);
                out{end + 1} = fromBase(sprintf('Dense Degenerate Indefinite (%d,%d,1)', pp, q), ...
                    nuga.CanonicalQuadraticSpace.fromSignature(pp, q, 1), s, ortho());
            end
            out{end + 1} = nuga.validations.SylvesterEvaluatorBase.wittNullPairs(n);
            if n >= 4
                out{end + 1} = nuga.validations.SylvesterEvaluatorBase.conformalNullBasis(n);
            end
            f = ortho();
            out{end + 1} = fromMatrixEigen('Dense Positive Definite (from matrix)', f, scaling(0.5, 2.0));
            if n >= 3
                values = scaling(0.5, 2.0);
                signs = nuga.validations.SylvesterEvaluatorBase.randomSigns(rnd, n);
                out{end + 1} = fromMatrixEigen('Dense Indefinite (from matrix)', ortho(), values .* signs);
                deg = scaling(0.5, 2.0);
                deg(2:end) = deg(2:end) .* signs(2:end);
                deg(n) = 0.0;
                out{end + 1} = fromMatrixEigen('Dense Degenerate (from matrix)', ortho(), deg);
            end
            s = nuga.validations.SylvesterEvaluatorBase.logSpacedScaling(rnd, n, 1e3);
            out{end + 1} = fromBase('Ill-Conditioned Positive Definite (κ = 1e3)', nuga.CanonicalQuadraticSpace.euclidean(n), s, ortho());
            if n >= 3
                s = nuga.validations.SylvesterEvaluatorBase.logSpacedScaling(rnd, n, 1e3);
                out{end + 1} = fromBase('Ill-Conditioned Minkowski (κ = 1e3)', nuga.CanonicalQuadraticSpace.minkowski(n), s, ortho());
                s = scaling(0.5e-2, 2e-2);
                out{end + 1} = fromBase('Small-Scale Minkowski (‖M‖ ~ 1e-2)', nuga.CanonicalQuadraticSpace.minkowski(n), s, ortho());
                s = scaling(0.5e2, 2e2);
                out{end + 1} = fromBase('Large-Scale Minkowski (‖M‖ ~ 1e2)', nuga.CanonicalQuadraticSpace.minkowski(n), s, ortho());
            end
        end

        function out = getSpaces(minDim, maxDim, seed)
            %GETSPACES getSpacesFor(n, seed) for n = max(2, minDim)..maxDim, concatenated (1 x k cell).
            if nargin < 3 || isempty(seed), seed = 42; end
            out = cell(1, 0);
            for n = max(2, minDim):maxDim
                out = [out, nuga.validations.SylvesterEvaluatorBase.getSpacesFor(n, seed)]; %#ok<AGROW>
            end
        end

        function results = runFamily(evaluatorType, dimensionsList, trials, seed, verbose)
            %RUNFAMILY Run evaluatorType(testSpace, trials, seed, verbose) over getSpacesFor(n, seed) for each n; cell of results.
            %   evaluatorType is a class name or a function handle to the constructor.
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            if nargin < 5 || isempty(verbose), verbose = true; end
            results = {};
            for n = dimensionsList(:).'
                spaces = nuga.validations.SylvesterEvaluatorBase.getSpacesFor(n, seed);
                for t = 1:numel(spaces)
                    evaluator = feval(evaluatorType, spaces{t}, trials, seed, verbose);
                    results = [results, evaluator.runFullBenchmark()]; %#ok<AGROW>
                end
            end
        end
    end

    methods (Static, Hidden)
        function v = onesInternal(n)
            %ONESINTERNAL n ones (column; Python _ones).
            v = ones(n, 1);
        end

        function v = signature(p, q, r)
            %SIGNATURE p entries +1, q entries -1, r entries 0 (column; Python _signature).
            v = [ones(p, 1); -ones(q, 1); zeros(r, 1)];
        end

        function signs = randomSigns(rnd, n)
            %RANDOMSIGNS Random +-1 signs, the first +1 and the last -1 when n >= 2 (Python _random_signs).
            signs = zeros(n, 1);
            for i = 1:n
                if rnd.next(2) == 0
                    signs(i) = -1.0;
                else
                    signs(i) = 1.0;
                end
            end
            if n >= 2
                signs(1) = 1.0;
                signs(n) = -1.0;
            end
        end

        function values = randomScaling(rnd, n, lo, hi)
            %RANDOMSCALING n log-uniform values in [lo, hi] (Python _random_scaling).
            a = log(lo);
            b = log(hi);
            values = zeros(n, 1);
            for i = 1:n
                values(i) = exp(a + (b - a) * rnd.nextDouble());
            end
        end

        function values = logSpacedScaling(rnd, n, kappa)
            %LOGSPACEDSCALING n log-spaced values with max/min = kappa, shuffled (Python _log_spaced_scaling).
            half = 0.5 * log(kappa);
            values = zeros(n, 1);
            for i = 0:n - 1
                if n == 1
                    values(i + 1) = exp(0.0);
                else
                    values(i + 1) = exp(-half + 2.0 * half * i / (n - 1));
                end
            end
            for i = n - 1:-1:1
                j = rnd.next(i + 1);
                tmp = values(i + 1);
                values(i + 1) = values(j + 1);
                values(j + 1) = tmp;
            end
        end

        function p = cyclicPermutationFrame(n)
            %CYCLICPERMUTATIONFRAME The cyclic shift e_k -> e_(k+1) (Python _cyclic_permutation_frame).
            p = zeros(n, n);
            for k = 0:n - 1
                p(mod(k + 1, n) + 1, k + 1) = 1.0;
            end
        end

        function ts = fromFactory(name, space, eta)
            %FROMFACTORY A diagonal factory space with Q = I (Python _from_factory).
            ts = nuga.validations.SylvesterTestSpace(name, space, eye(numel(eta)), eta, false);
        end

        function ts = fromBase(name, base, scaling, frame)
            %FROMBASE sylvester(base, s, Q) with s = 1 on the radical (Python _from_base).
            n = base.Dimensions;
            eta = reshape(base.getMetricMatrixDiagonal(), [], 1);
            s = reshape(double(scaling), [], 1);
            s(eta == 0.0) = 1.0;
            space = nuga.SylvesterQuadraticSpace.sylvester(base, s, frame, ...
                nuga.NumericalLinearAlgebraTolerances.fromDimensions(n));
            ts = nuga.validations.SylvesterTestSpace(name, space, frame, eta .* s, false);
        end

        function ts = fromMatrixEigen(name, frame, eigenvalues)
            %FROMMATRIXEIGEN sylvester(M) of M = Q*diag(lambda)*Q' (Python _from_matrix_eigen).
            metric = nuga.validations.SylvesterEvaluatorBase.symmetricCongruence(frame, eigenvalues);
            ts = nuga.validations.SylvesterTestSpace(name, nuga.SylvesterQuadraticSpace.sylvester(metric), ...
                frame, eigenvalues, true, metric);
        end

        function ts = wittNullPairs(n)
            %WITTNULLPAIRS Hyperbolic pairs (e_a, e_b) with M_ab = 1, from the matrix (Python _witt_null_pairs).
            pairs = floor(n / 2);
            metric = zeros(n, n);
            frame = zeros(n, n);
            ev = zeros(n, 1);
            h = 1.0 / sqrt(2.0);
            for k = 0:pairs - 1
                a = 2 * k + 1;
                b = 2 * k + 2;
                metric(a, b) = 1.0;
                metric(b, a) = 1.0;
                frame(a, a) = h;
                frame(b, a) = h;
                ev(a) = 1.0;
                frame(a, b) = h;
                frame(b, b) = -h;
                ev(b) = -1.0;
            end
            for i = 2 * pairs + 1:n
                metric(i, i) = 1.0;
                frame(i, i) = 1.0;
                ev(i) = 1.0;
            end
            ts = nuga.validations.SylvesterTestSpace(sprintf('Witt Null Pairs (%d pairs, from matrix)', pairs), ...
                nuga.SylvesterQuadraticSpace.sylvester(metric), frame, ev, true, metric);
        end

        function ts = conformalNullBasis(n)
            %CONFORMALNULLBASIS Euclidean part plus the null pair (e0, einf) with M = -1 off the diagonal (Python _conformal_null_basis).
            metric = zeros(n, n);
            frame = zeros(n, n);
            ev = zeros(n, 1);
            h = 1.0 / sqrt(2.0);
            for i = 1:n - 2
                metric(i, i) = 1.0;
                frame(i, i) = 1.0;
                ev(i) = 1.0;
            end
            a = n - 1;
            b = n;
            metric(a, b) = -1.0;
            metric(b, a) = -1.0;
            frame(a, a) = h;
            frame(b, a) = h;
            ev(a) = -1.0;
            frame(a, b) = h;
            frame(b, b) = -h;
            ev(b) = 1.0;
            ts = nuga.validations.SylvesterTestSpace('Conformal Null Basis (e0, einf; from matrix)', ...
                nuga.SylvesterQuadraticSpace.sylvester(metric), frame, ev, true, metric);
        end
    end
end
