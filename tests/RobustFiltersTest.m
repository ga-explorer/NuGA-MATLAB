classdef RobustFiltersTest < CaseReplayTestCase
    %ROBUSTFILTERSTEST Robust updates and the estimation of the noise: the values that all ports share, and the properties of the results.

    methods (Test)
        function sharedValues(tc)
            tc.replay('robust_filters', @(c) tc.(['run_' c.name])(c));
        end

        function densitiesAndWeights(tc)
            H = @nuga.filtering.HuberLoss; T = @nuga.filtering.StudentTLoss;
            for loss = {H(), H(0.7), T(), T(1.5)}
                for m = 1:3
                    % The integral over the numbers of a group is 1. The distance is u / (1 - u).
                    u = ((1:4000) - 0.5) / 4000; q = u ./ (1 - u);
                    v = arrayfun(@(s) loss{1}.logDensity(s, m), q .^ 2);
                    total = mean(2 * pi ^ (m / 2) / gamma(m / 2) * q .^ (m - 1) .* exp(v) ./ (1 - u) .^ 2);
                    tc.verifyTrue(abs(total - 1) < 1e-3, 'density');
                    for s = [0.3 9]
                        slope = (loss{1}.cost(s + 1e-5, m) - loss{1}.cost(s - 1e-5, m)) / 2e-5;
                        tc.verifyTrue(abs(loss{1}.weight(s, m) - slope) < 1e-6, 'weight');
                    end
                end
            end
        end

        function allFiltersAgree(tc)
            randn('state', 3); %#ok<RAND>
            A = randn(3); H = randn(6, 3); R = kron(eye(3), [0.04 0.01; 0.01 0.02]);
            z = H * [0.2; -0.4; 0.7] + 0.1 * randn(6, 1);
            z(3) = z(3) + 4;
            C = @nuga.filtering.Covariance; U = @nuga.filtering.Covariance.unknownIn; M = @nuga.filtering.StateMeasurement;
            for loss = {nuga.filtering.HuberLoss(), nuga.filtering.HuberLoss(2), nuga.filtering.StudentTLoss()}
                for prior = {C(A), U(3)}
                    f = nuga.filtering.LinearKalmanFilter(zeros(3, 1), prior{1});
                    r = f.update(z, H, R, 'Loss', loss{1}, 'GroupSize', 2);
                    tc.verifyTrue(r.IsConverged && r.Weights(2) < min(r.Weights([1 3])), 'weights');
                    for mode = {'iterated', 'singleStep', 'unscented'}
                        if strcmp(mode{1}, 'unscented') && ~prior{1}.IsFinite, continue; end
                        g = nuga.filtering.KalmanFilter(nuga.filtering.Gaussian(zeros(3, 1), prior{1}), 'Mode', mode{1}, 'Loss', loss{1});
                        other = g.update(M(@(x) H * x, z, R, 'GroupSize', 2));
                        tc.verifyTrue(norm(g.Mean - f.Mean) < 1e-8 && norm(g.Covariance.matrix() - f.Covariance.matrix()) < 1e-8, mode{1});
                        tc.verifyTrue(abs(other.LogLikelihood - r.LogLikelihood) < 1e-7, 'likelihood');
                    end
                end
            end
            % A missing number does not move the others to another group.
            z(1) = NaN; loss = nuga.filtering.HuberLoss();
            f = nuga.filtering.LinearKalmanFilter(zeros(3, 1), 1);
            r = f.update(z, H, R, 'Loss', loss, 'GroupSize', 2);
            tc.verifyTrue(numel(r.Weights) == 3 && r.Weights(2) < 0.5, 'missing');
            g = nuga.filtering.KalmanFilter(nuga.filtering.Gaussian(zeros(3, 1), 1), 'Loss', loss);
            g.update(M(@(x) H * x, z, R, 'GroupSize', 2));
            tc.verifyTrue(norm(g.Mean - f.Mean) < 1e-8, 'missing');
            tc.verifyTrue(isempty(g.update(M(@(x) H * x, z, R), 'Loss', []).Weights), 'no loss for one measurement');
        end

        function derivativesAndFit(tc)
            randn('state', 1); %#ok<RAND>
            F = [1 0.1 0; 0 1 0.1; 0 0 0.9]; G = [0 0; 1 0.2; 0 1]; H = [1 0 0; 0 1 0; 1 0 0; 0 1 0];
            x = zeros(3, 1); data = zeros(4, 100);
            for k = 1:100
                x = F * x + G * ([0.3; 0.5] .* randn(2, 1));
                data(:, k) = H * x + 0.2 * randn(4, 1);
            end
            data(2, 4) = NaN; data(:, 10) = NaN;
            N = @nuga.filtering.NoiseEstimate; A = [0.1 0.02; 0.02 0.2]; B = diag([0.05 0.03]);
            f = run(fixed(A), fixed(B), 25);
            % For one factor of the matrix, the parameter is sqrt(n) times the relative change.
            d = 1e-5 / sqrt(2);
            slope = [run(fixed((1 + d) * A), fixed(B), 25).LogLikelihood - run(fixed((1 - d) * A), fixed(B), 25).LogLikelihood
                run(fixed(A), fixed((1 + d) * B), 25).LogLikelihood - run(fixed(A), fixed((1 - d) * B), 25).LogLikelihood] / 2e-5;
            tc.verifyTrue(norm(f.NoiseLearner.Score - slope) < 1e-6 * norm(slope), 'score');
            q = N([1; 1]); r = N([1; 1]);
            fit = N([1; 1]).fit(@() run(q, r, 100), {q, r});
            tc.verifyTrue(fit.IsConverged && ~q.IsFixed, 'fit');
            tc.verifyTrue(all(abs(diag(q.matrix()) - [0.09; 0.25]) < 4 * q.varianceDeviations()), 'process');
            tc.verifyTrue(all(abs(diag(r.matrix()) - 0.04) < 4 * r.varianceDeviations()), 'sensor');
            function e = fixed(P)
                e = N(P, 'Structure', 'scale');
                e.IsFixed = true;
            end
            function f = run(q, r, count)
                f = nuga.filtering.LinearKalmanFilter(zeros(3, 1), nuga.filtering.Covariance.unknownIn(3));
                for i = 1:count
                    f.predict(F, q.through(G));
                    f.update(data(:, i), H, r);     % two sensors share one estimate
                end
            end
        end

        function runningEstimateWithGroup(tc)
            randn('state', 4); %#ok<RAND>
            shift = [0 0 1; 1 0 0; 0 1 0]; truth = 0.2 + 0.6 * eye(3);
            r = nuga.filtering.NoiseEstimate([3 3 3], 'Structure', nuga.symmetry.FiniteMatrixGroup('ring', {shift}));
            tc.verifyTrue(numel(r.Basis) == 2, 'basis');
            f = nuga.filtering.LinearKalmanFilter(zeros(3, 1), 1, 'KeepHistory', false);
            x = zeros(3, 1); L = chol(truth, 'lower');
            for k = 1:400
                x = 0.9 * x + 0.1 * randn(3, 1);
                f.predict(0.9 * eye(3), 0.01);
                f.update(x + L * randn(3, 1), eye(3), r);
            end
            tc.verifyTrue(max(max(abs(r.matrix() - truth))) < 0.3, 'estimate');
            tc.verifyTrue(norm(shift * r.matrix() * shift.' - r.matrix()) < 1e-12, 'symmetry');
        end

        function tracker(tc)
            randn('state', 2); rand('state', 2); %#ok<RAND>
            T = @nuga.filtering.PolyphaseTracker; N = @nuga.filtering.NoiseEstimate;
            signal = @(f, d, n) cos(2 * pi * (f * (0:n - 1) / 1000 - (0:2).' / 3)) + d * randn(3, n);
            z = signal(50.3, 0.02, 100) + 2 * randn(3, 100) .* (rand(3, 100) < 0.05);
            options = {'Noise', 4e-4, 'AmplitudeNoise', 1e-4, 'FrequencyDeviation', 1};
            normal = T(1000, 50, options{:}); normal.track(z);
            robust = T(1000, 50, options{:}, 'Loss', nuga.filtering.StudentTLoss(), 'GroupSize', 1); robust.track(z);
            errors = abs([normal.estimate().Frequencies, robust.estimate().Frequencies] - 50.3);
            tc.verifyTrue(errors(2) < 0.03 && errors(2) < errors(1), 'frequency');
            path = robust.smooth();
            tc.verifyTrue(abs(path{1}.Frequencies - 50.3) < 0.03, 'smoother');

            z = signal(50.2, 0.05, 40);
            r = N([0.01 0.01 0.01], 'Structure', 'scale');
            try T(1000, 50, 'Noise', r, 'AmplitudeNoise', 1e-6, 'FrequencyDeviation', 1); ok = false; catch, ok = true; end
            tc.verifyTrue(ok, 'only for a fit');
            fit = N(1).fit(@run, r);
            P = r.matrix();
            tc.verifyTrue(fit.IsConverged && abs(P(1) - 0.0025) < 4 * max(r.varianceDeviations()), 'fit');
            % With a known frequency, the estimate changes with each sample.
            r = N([0.1 0.1 0.1], 'Structure', 'scale'); q = N(ones(6, 1), 'Structure', 'scale');
            t = T(1000, 50.2, 'Noise', r, 'AmplitudeNoise', q); t.track(z);
            tc.verifyTrue(max(max(r.matrix())) < 0.02 && max(max(q.matrix())) ~= 1 && t.NoiseLearner.Count > 30, 'running');
            function t = run()
                t = T(1000, 50, 'Noise', r, 'AmplitudeNoise', 1e-6, 'FrequencyDeviation', 1);
                t.track(z);
            end
        end

        function inertialSensors(tc)
            % The noise of a satellite receiver on a body at rest
            randn('state', 6); %#ok<RAND>
            f = nuga.filtering.InertialFilter.create(eye(3), zeros(3, 1), zeros(3, 1), 0.01, 'BiasCovariance', 1e-6);
            r = nuga.filtering.NoiseEstimate([1 1 1]);
            for k = 1:40
                f.predictInertial(zeros(3, 1), [0; 0; 9.80665], 0.1, 1e-6);
                f.update(f.Measurements.position(0.2 * randn(3, 1), r));
            end
            v = diag(r.matrix());
            tc.verifyTrue(all(v > 0.015 & v < 0.1), 'noise');
            f.addLandmark([1; 0; 0], 0.01);
            f.predictInertial(zeros(3, 1), [0; 0; 9.80665], 0.1, 1e-6);
            f.update(f.Measurements.position(zeros(3, 1), r));
            tc.verifyTrue(f.NoiseLearner.Count == 41, 'other coordinates');
        end

        function errors(tc)
            H = @nuga.filtering.HuberLoss; N = @nuga.filtering.NoiseEstimate; h = H(); e = N([1 1]); one = eye(2);
            f = nuga.filtering.LinearKalmanFilter([0; 0], 1); R = @nuga.filtering.RotatingFrameFilter;
            g = nuga.symmetry.FiniteMatrixGroup('swap', {[0 1; 1 0]});
            steady = R([0; 0], 1, one, 0.1, one, 1, one, one, 'UsesSteadyGain', true);
            bad = {@() H(0), @() nuga.filtering.StudentTLoss(-1), ...
                @() nuga.filtering.KalmanFilter(nuga.filtering.Gaussian([0; 0], 1), 'Gate', 0.9, 'Loss', h), ...
                @() f.update([0; 0], one, 0, 'Loss', h), @() f.update([0; 0], one, [1 0.5; 0.5 1], 'Loss', h, 'GroupSize', 1), ...
                @() f.update([0; 0], one, 1, 'Loss', h, 'GroupSize', 3), @() f.update([0; 0], one, N([1 1 1])), ...
                @() N([1 2; 2 1]), @() N([1 0.5; 0.5 1], 'Structure', 'diagonal'), @() e.fit(@() f, e), ...
                @() nuga.filtering.SymmetricKalmanFilter(g, [0; 0], 1).predict(one, e), @() R([0; 0], 1, one, e, one, 1, one, one), ...
                @() steady.update([0; 0], 'Loss', h)};
            for k = 1:numel(bad)
                try
                    bad{k}();
                    id = 'no error';
                catch problem
                    id = problem.identifier;
                end
                tc.verifyTrue(strcmp(id, 'nuga:ValueError'), sprintf('%d: %s', k, id));
            end
            T = nuga.filtering.RotatingFrameFilter.frameRotation(0.3);
            turning = R([0; 0], 1, one, 0.1, one, 1, T, T);
            r = turning.update([30; 0], 'Loss', nuga.filtering.StudentTLoss());
            tc.verifyTrue(r.Weights < 0.1, 'turning');
        end
    end

    methods
        function run_robust(tc, c)
            in = c.in;
            pga = nuga.geometry.PGaGeometricSpace.create(3); s = nuga.filtering.MotorStates(pga);
            start = nuga.filtering.Gaussian(s, s.changeVersor(in.start(:)), 1);
            step = nuga.filtering.Gaussian(s, start.Mean, 1e-3);
            losses = {'huber', nuga.filtering.HuberLoss(); 'student', nuga.filtering.StudentTLoss(3)};
            for i = 1:2
                [name, loss] = losses{i, :};
                numbers = [];
                for m = [1 3 4]
                    for x = [0.5 20], numbers = [numbers, loss.weight(x, m), loss.logDensity(x, m)]; end %#ok<AGROW>
                    numbers(end + 1) = loss.meanShare(m); %#ok<AGROW>
                end
                tc.check(c, [name '_numbers'], numbers, 1e-10);
                first = {'known', nuga.filtering.Covariance(in.root); 'unknown', nuga.filtering.Covariance.unknownIn(3)};
                for k = 1:2
                    f = nuga.filtering.LinearKalmanFilter(zeros(3, 1), first{k, 2});
                    r = f.update(in.z(:), in.h, in.r, 'Loss', loss, 'GroupSize', 2);
                    key = [name '_' first{k, 1} '_'];
                    tc.check(c, [key 'mean'], f.Mean.', 1e-10);
                    tc.check(c, [key 'covariance'], f.Covariance.matrix(), 1e-10);
                    tc.check(c, [key 'weights'], r.Weights.', 1e-10);
                    tc.check(c, [key 'likelihood'], r.LogLikelihood, 1e-10);
                end
                f = nuga.filtering.MotorFilter(start, 'Loss', loss);
                seen = f.Measurements.points(in.points.', in.seen.', 0.01);
                r = f.update(seen);
                f.predictMotion(step);
                f.update(seen);
                m = pga.decodeMotion(f.Mean);
                path = f.smooth();
                tc.check(c, [name '_rotation'], m.Rotation, 1e-10);
                tc.check(c, [name '_translation'], m.Translation.', 1e-10);
                tc.check(c, [name '_pose_covariance'], f.Covariance.matrix(), 1e-10);
                tc.check(c, [name '_pose_weights'], r.Weights.', 1e-10);
                tc.check(c, [name '_pose_likelihood'], f.LogLikelihood, 1e-10);
                tc.check(c, [name '_smooth'], pga.decodeMotion(path{1}.Mean).Translation.', 1e-10);
            end
        end

        function run_noise(tc, c)
            in = c.in; N = @nuga.filtering.NoiseEstimate; none = {};
            options = {'normal', none; 'huber', {'Loss', nuga.filtering.HuberLoss(), 'GroupSize', 1}
                'student', {'Loss', nuga.filtering.StudentTLoss(3), 'GroupSize', 1}};
            create = @() deal(N([0.3 0.1; 0.1 0.2]), N([0.5; 0.5], 'Structure', 'diagonal'));
            for i = 1:3
                [q, r] = create();
                q.IsFixed = true; r.IsFixed = true;
                f = run(q, r, options{i, 2});
                tc.check(c, [options{i, 1} '_score'], f.NoiseLearner.Score.', 1e-10);
                [q, r] = create();
                f = run(q, r, options{i, 2});
                tc.check(c, [options{i, 1} '_process'], q.matrix(), 1e-10);
                tc.check(c, [options{i, 1} '_sensor'], r.matrix(), 1e-10);
                tc.check(c, [options{i, 1} '_likelihood'], f.LogLikelihood, 1e-10);
            end
            [q, r] = create();
            fit = q.fit(@() run(q, r, none), {q, r});
            tc.check(c, 'fit_process', q.matrix(), 1e-10);
            tc.check(c, 'fit_sensor', r.matrix(), 1e-10);
            tc.check(c, 'fit_likelihood', fit.LogLikelihood, 1e-10);
            tc.check(c, 'fit_deviations', [q.varianceDeviations(); r.varianceDeviations()].', 1e-10);
            pga = nuga.geometry.PGaGeometricSpace.create(3); s = nuga.filtering.MotorStates(pga);
            for mode = {'iterated', 'invariant', 'unscented'}
                q = N(0.01 * ones(6, 1), 'Structure', 'scale');
                r = N(0.01 * ones(3, 1), 'Structure', 'diagonal', 'Confidence', 2, 'Memory', 30);
                f = nuga.filtering.MotorFilter(nuga.filtering.Gaussian(s, s.identity(), 0.1), 'Mode', mode{1});
                for k = 0:5
                    f.predictVelocity(s.changeOf('Linear', [0.1; 0; 0]), 1, q);
                    f.update(f.Measurements.points(in.points.', (in.points + in.seen(4 * k + (1:4), :)).', r));
                end
                Q = q.matrix();
                tc.check(c, [mode{1} '_process'], Q(1), 1e-10);
                tc.check(c, [mode{1} '_sensor'], diag(r.matrix()).', 1e-10);
                tc.check(c, [mode{1} '_translation'], pga.decodeMotion(f.Mean).Translation.', 1e-10);
            end
            function f = run(q, r, options)
                f = nuga.filtering.LinearKalmanFilter([0; 0], nuga.filtering.Covariance.unknownIn(2));
                for k = 1:size(in.z, 1)
                    f.predict(0.9 * eye(2), q.through(in.g));
                    f.update(in.z(k, :).', eye(2), r, options{:});
                end
            end
        end
    end
end
