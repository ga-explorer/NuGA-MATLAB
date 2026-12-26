classdef SymmetricFiltersTest < CaseReplayTestCase
    %SYMMETRICFILTERSTEST Modes of groups, causal passivity, margins, and the filters for symmetric systems, against NuGApy.

    methods (Test)
        function modes(tc), tc.only('modes_'); end
        function namedGroups(tc), tc.only('named_'); tc.only('conjugation'); end
        function symmetricFilters(tc), tc.only('filter_'); end
        function covarianceSymmetry(tc), tc.only('covariance_symmetry'); end
        function polyphaseTracker(tc), tc.only('tracker'); end
        function markerSymmetries(tc), tc.only('markers_'); end
        function rotatingFrame(tc), tc.only('rotating_frame'); end
        function spectra(tc), tc.only('spectra'); end
        function ellipses(tc), tc.only('ellipse_'); end
        function causalPassivity(tc), tc.only('passive_'); end
        function stabilityMargin(tc), tc.only('margin_'); end
    end

    methods
        function only(tc, start)
            %ONLY Run the cases whose names have this start.
            tc.replay('symmetric_filters', @one);
            function one(c)
                if strncmp(c.name, start, numel(start)), tc.(['run_' c.in.kind])(c); else, tc.Seen = fieldnames(c.out).'; end
            end
        end

        function run_modes(tc, c)
            g = tc.group(c); A = c.in.a;
            d = nuga.symmetry.ModeDecomposition(g);
            tc.check(c, 'kinds', tc.kinds(d), 0);
            tc.check(c, 'dimension', d.Dimension, 0);
            tc.check(c, 'projectors', cellfun(@(m) m.projector(), d.Modes, 'UniformOutput', false), 1e-10);
            tc.check(c, 'nearest', d.operator(d.blocks(A)), 1e-10);
            tc.check(c, 'average', g.average(A), 1e-12);
            tc.check(c, 'defect', d.defect(A), 1e-10);
            tc.check(c, 'traces', cellfun(@(m) [real(trace(m.block(A))); imag(trace(m.block(A)))], d.Modes, 'UniformOutput', false), 1e-10);
            tc.check(c, 'subspaces', cellfun(@(b) size(b, 2), nuga.filtering.CovarianceSymmetry.invariantSubspaces(g)), 0);
            tc.check(c, 'average_covariance', nuga.filtering.CovarianceSymmetry.average(A * A.', g).matrix(), 1e-12);
            for k = 1:numel(d.Modes)
                m = d.Modes{k}; B = m.block(A);
                tc.verifyTrue(norm(m.blockOf(m.coefficients(A)) - B) < 1e-12 * max(1, norm(B)), 'coefficients');
                tc.verifyTrue(norm(m.block(m.operator(B)) - B) < 1e-12 * max(1, norm(B)), 'operator');
                tc.verifyTrue(norm(m.vector(m.coordinates(A(:, 1))) - m.projector() * A(:, 1)) < 1e-12, 'vector');
            end
        end

        function run_named(tc, c)
            G = nuga.symmetry.Groups;
            switch c.in.group
                case 'permutations4', g = G.phasePermutations(4);
                case 'dual', g = G.dualThreePhase();
                case 'dual_reciprocal', g = G.dualThreePhase(true);
                otherwise, g = G.quarterTurn(2);
            end
            d = nuga.symmetry.ModeDecomposition(g);
            tc.check(c, 'kinds', tc.kinds(d), 0);
            tc.check(c, 'average', g.average(c.in.a), 1e-12);
            tc.check(c, 'nearest', d.operator(d.blocks(c.in.a)), 1e-10);
            tc.check(c, 'projectors', cellfun(@(m) m.projector(), d.Modes, 'UniformOutput', false), 1e-10);
        end

        function run_conjugation(tc, c)
            f = @(n) nuga.symmetry.Commutant.cyclicWithQuarterTurnAndConjugationDecomposition(n);
            tc.check(c, 'parts', arrayfun(@(n) [[f(n).Type].', [f(n).IrrepDimension].', [f(n).Multiplicity].'], 3:6, 'UniformOutput', false), 0);
        end

        function run_filter(tc, c)
            in = c.in; g = tc.group(c); n = g.Dimension;
            start = in.p;
            if in.lost, start = nuga.filtering.Covariance.unknownIn(n); end
            k = nuga.filtering.SymmetricKalmanFilter(g, in.mean, start);
            results = cell(1, 4);
            for i = 1:4
                if i > 1, k.predict(in.f, in.q, 'Offset', in.offset); end
                gate = [];
                if i == 3, gate = 0.5; end
                u = k.update(in.z(i, :), in.h, in.r, 'Gate', gate);
                results{i} = {u.Innovation, u.NormalizedInnovationSquared, u.DegreesOfFreedom, u.LogLikelihood, u.IsAccepted};
            end
            tc.check(c, 'results', results, 1e-9);
            tc.check(c, 'mean', k.Mean, 1e-10);
            tc.check(c, 'covariance', k.Covariance.matrix(), 1e-10);
            tc.check(c, 'log_likelihood', k.LogLikelihood, 1e-10);
            tc.check(c, 'smooth', cellfun(@(g) {g.Mean, g.Covariance.matrix()}, k.smooth(), 'UniformOutput', false), 1e-9);
            s = nuga.filtering.SymmetricKalmanFilter.steadyState(g, in.f, in.q, in.h, in.r);
            tc.check(c, 'steady', {s.Prediction.matrix(), s.Estimate.matrix(), s.Gain, s.ClosedLoop, s.IsStable}, 1e-9);
            tc.checkResult(c, 'bad_noise', @() k.predict(in.f, diag(1:n)), 0);
            tc.checkResult(c, 'bad_matrix', @() k.predict(triu(ones(n)), in.q), 0);
            tc.check(c, 'filters', numel(k.filters()), 0);
        end

        function run_covariances(tc, c)
            in = c.in; S = nuga.filtering.CovarianceSymmetry;
            X = tc.pages(in.generators);
            g = nuga.symmetry.FiniteMatrixGroup('shift', X(1)); wide = nuga.symmetry.FiniteMatrixGroup('dihedral', X);
            parts = @(t) [t.Statistic; t.DegreesOfFreedom; t.PValue];
            tc.check(c, 'shares', S.shares(in.q, {g, wide}), 1e-12);
            tc.check(c, 'circularity', S.circularityCoefficients(in.six), 1e-10);
            tc.check(c, 'estimate', S.estimate(in.x, g).matrix(), 1e-12);
            tc.check(c, 'test', parts(S.test(in.x, g)), 1e-9);
            tc.check(c, 'test_mean', parts(S.test(in.x, wide, 'Mean', zeros(1, 3))), 1e-9);
            r = S.averagedFilterReport(g, g, in.f, in.q, in.h, in.r);
            tc.check(c, 'report', {r.Actual.matrix(), r.Averaged.Prediction.matrix(), r.Optimal.Prediction.matrix(), r.TotalVariance, r.Loss}, 1e-10);
            tc.checkResult(c, 'few', @() S.test(in.x(1:3, :), g), 0);
            t = S.test(in.x, g, 'Simulations', 50);
            tc.verifyTrue(t.PValue > 0 && t.PValue <= 1, 'simulated p-value');
        end

        function run_tracker(tc, c)
            in = c.in; x = in.x.';
            list = in.components; list(:, 3) = list(:, 3) + 1;
            tc.check(c, 'known', tracked(x, zeros(0, 2), 50, {}), 1e-8);
            tc.check(c, 'missing', tracked(x, in.gone, 50, {'Components', list}), 1e-8);
            tc.check(c, 'unknown', tracked(x(:, 1:20), [7 1], 51, {'Components', list, 'FrequencyDeviation', 2, 'FrequencyNoise', 0.1}), 1e-6);
            tc.check(c, 'start', tracked(x(:, 1:10), zeros(0, 2), 50, {'Start', {complex(in.start(:, 1), in.start(:, 2)), 0.1}}), 1e-9);
            wide = in.wide; wide(:, 3) = wide(:, 3) + 1;
            k = nuga.filtering.PolyphaseTracker(2000, 50, 'Components', wide, 'Noise', 4e-4, 'AmplitudeNoise', 0.01, 'Phases', 5);
            tc.verifyTrue(isa(k.Filter, 'nuga.filtering.SymmetricKalmanFilter'), 'filters for the modes');
            y = in.x5.'; y(3, 31) = NaN;
            k.track(y);
            e = k.estimate(); s = k.smooth();
            tc.check(c, 'modes', {e.Mean, e.Covariance.deviations(), k.LogLikelihood, s{4}.Mean}, 1e-8);

            function r = tracked(y, lost, frequency, options)
                k = nuga.filtering.PolyphaseTracker(2000, frequency, 'Noise', 4e-4, 'AmplitudeNoise', 0.01, options{:});
                for i = 1:size(lost, 1), y(lost(i, 2) + 1, lost(i, 1) + 1) = NaN; end
                first = zeros(1, size(y, 2));
                for i = 1:size(y, 2), u = k.update(y(:, i)); first(i) = u.NormalizedInnovationSquared; end
                e = k.estimate();
                [z, P] = e.phasePhasors();
                a = e.Phasors; b = e.SynchronousPhasors;
                r = {first, e.Time, real(a), imag(a), real(b), imag(b), e.Amplitudes, e.AmplitudeDeviations, e.Frequencies, ...
                    e.FrequencyDeviations, e.Signal, real(z), imag(z), P.matrix(), k.LogLikelihood};
                s = k.smooth();
                for i = 1:8:numel(s), r = [r, {s{i}.Mean, s{i}.Covariance.matrix()}]; end %#ok<AGROW>
            end
        end

        function run_markers(tc, c)
            in = c.in;
            if strcmp(in.model, 'pga'), g = nuga.geometry.PGaGeometricSpace.create(in.n);
            else, g = nuga.geometry.CanonicalCGaGeometricSpace.create(in.n);
            end
            X = in.markers.';
            y = nuga.filtering.PoseSymmetry(nuga.filtering.MotorStates(g, in.group), X, in.kinds);
            tc.check(c, 'count', size(y.Rotations, 3), 0);
            tc.check(c, 'center', y.Center, 1e-13);
            tc.check(c, 'to_center', y.ToCenter, 1e-13);
            tc.check(c, 'pattern', y.Pattern, 0);
            tc.check(c, 'defect', y.defect(in.p), 1e-10);
            tc.check(c, 'average', y.average(in.p).matrix(), 1e-10);
            tc.check(c, 'kinds', sortrows(tc.kinds(y.Modes)), 0);
            tc.check(c, 'sum', sum(nuga.filtering.PoseSymmetry.markerSymmetries(X - mean(X, 2), in.kinds), 3), 1e-10);
        end

        function run_frame(tc, c)
            in = c.in; T = nuga.filtering.RotatingFrameFilter.frameRotation(0.3);
            tc.check(c, 'optimal', turning(false, true), 1e-10);
            tc.check(c, 'steady', turning(true, false), 1e-10);
            [linear, mirror] = nuga.filtering.RotatingFrameFilter.mirrorParts(in.p);
            tc.check(c, 'mirror', {linear, mirror}, 1e-13);

            function r = turning(isSteady, misses)
                k = nuga.filtering.RotatingFrameFilter(in.mean, in.p, in.f, in.q, in.h, in.r, T, T, 'UsesSteadyGain', isSteady);
                r = {};
                for i = 1:6
                    k.predict(in.c);
                    y = in.z(i, :);
                    if misses && i == 4, y(1) = NaN; end
                    u = k.update(y);
                    r = [r, {u.Innovation, u.LogLikelihood}]; %#ok<AGROW>
                end
                e = k.estimate(); f = k.frameEstimate();
                r = [r, {k.LogLikelihood, e.Mean, e.Covariance.matrix(), f.Mean, f.Covariance.matrix(), k.frame()}];
                if ~isSteady, r = [r, cellfun(@(g) {g.Mean, g.Covariance.matrix()}, k.smooth(), 'UniformOutput', false)]; end
            end
        end

        function run_spectra(tc, c)
            in = c.in; g = tc.group(c);
            byPage = @(A) permute(A, [3 1 2]);
            both = @(A) {byPage(real(A)), byPage(imag(A))};
            S = nuga.filtering.SpectralFilters.stateSpaceSpectrum(in.f, in.q, in.period, in.h);
            w = nuga.filtering.SpectralFilters.wiener(S, repmat(in.r, [1 1 in.period]));
            tc.check(c, 'spectrum', both(S), 1e-11);
            tc.check(c, 'kernel', byPage(w.Operator.Taps), 1e-10);
            tc.check(c, 'error', both(w.ErrorSpectrum), 1e-10);
            tc.check(c, 'error_covariance', w.ErrorCovariance, 1e-10);
            r = nuga.filtering.SteadyResponse(nuga.filtering.FilterStep(in.f, in.q, in.h, in.r));
            tc.check(c, 'filter', both(r.filter(in.angles)), 1e-10);
            tc.check(c, 'prediction', both(r.prediction(in.angles)), 1e-10);
            tc.check(c, 'smoother', both(r.smoother(in.angles)), 1e-10);
            B = r.modeBlocks(r.filter(in.angles), nuga.symmetry.ModeDecomposition(g));
            traces = cellfun(@(b) arrayfun(@(i) trace(b(:, :, i)), 1:size(b, 3)), B, 'UniformOutput', false);
            tc.check(c, 'blocks', cellfun(@(t) {real(t), imag(t)}, traces, 'UniformOutput', false), 1e-10);
        end

        function run_ellipse(tc, c)
            e = nuga.filtering.UncertainEllipse(complex(c.in.z(1, :), c.in.z(2, :)), c.in.p);
            finite = @(x) max(min(x, 1e99), -1e99);
            tc.check(c, 'axes', [e.SemiMajor, e.SemiMinor], 1e-12);
            tc.check(c, 'axes_covariance', e.AxesCovariance.matrix(), 1e-12);
            tc.check(c, 'deviations', finite([e.PhaseDeviation; e.DirectionDeviation; e.TiltDeviations]), 1e-10);
            tc.check(c, 'flags', [e.HasAxes, e.HasPlane], 0);
            if isfield(c.out, 'frame'), tc.check(c, 'frame', {e.Phase, e.MajorAxis, e.MinorAxis}, 1e-12); end
            if isfield(c.out, 'sense'), tc.check(c, 'sense', [e.sense(), e.senseProbability()], 1e-12); end
            if isfield(c.out, 'normal'), tc.check(c, 'normal', {e.normal(), e.normalCovariance().matrix()}, 1e-12); end
        end

        function run_passive(tc, c)
            in = c.in; n = size(in.a, 1);
            m = nuga.symmetry.StateSpaceModel(in.a, reshape(in.b, n, []), reshape(in.c, [], n), in.d, logical(in.is_discrete));
            r = m.passivity();
            H = m.response(0.7);
            tc.check(c, 'passivity', tc.parts(r), 1e-9);
            tc.check(c, 'response', {real(H), imag(H)}, 1e-12);
            tc.checkResult(c, 'storage', @() m.storage(), 1e-9);
            if isfield(c.out, 'frequency'), tc.check(c, 'frequency', min(abs(r.Worst.Frequency), 1e99), 1e-5); end
            if isfield(c.out, 'discretized')
                d = m.discretized(3);
                tc.check(c, 'discretized', {d.A, d.B, d.C, d.D}, 1e-12);
            end
        end

        function run_passive_group(tc, c)
            m = nuga.symmetry.StateSpaceModel(c.in.a, c.in.b, c.in.c, c.in.d);
            tc.check(c, 'passivity', tc.parts(m.passivity(tc.group(c))), 1e-9);
            tc.check(c, 'full', tc.parts(m.passivity()), 1e-9);
        end

        function run_margin(tc, c)
            g = [];
            if ~isempty(c.in.generators), g = tc.group(c); end
            m = nuga.symmetry.StabilityMargin(c.in.a, g, 'IsDiscrete', logical(c.in.is_discrete));
            tc.check(c, 'modes', [[m.Modes.Margin].', [m.Modes.EigenvalueMargin].'], 1e-9);
            tc.check(c, 'margin', [m.Margin, m.EigenvalueMargin, m.IsStable], 1e-9);
            size = 0;
            if m.IsStable, size = norm(m.smallestPerturbation()); end
            tc.check(c, 'size', size, 1e-9);
        end
    end

    methods (Static)
        function X = pages(list)
            %PAGES The matrices of a K x n x n array as a cell row.
            if iscell(list), X = reshape(list, 1, []); return; end
            X = arrayfun(@(k) reshape(list(k, :, :), size(list, 2), size(list, 3)), 1:size(list, 1), 'UniformOutput', false);
        end

        function g = group(c), g = nuga.symmetry.FiniteMatrixGroup('G', SymmetricFiltersTest.pages(c.in.generators)); end

        function k = kinds(d)
            k = cellfun(@(m) [m.Type, m.IrrepDimension, m.Multiplicity], d.Modes, 'UniformOutput', false);
            k = vertcat(k{:});
        end

        function p = parts(r), p = [max([r.Modes.Margin].', -1e99), double([r.Modes.IsPassive].')]; end
    end
end
