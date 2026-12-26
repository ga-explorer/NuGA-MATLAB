classdef LinearFiltersTest < CaseReplayTestCase
    %LINEARFILTERSTEST Covariances, the linear Kalman filter, steady states and consistency tests against NuGApy.

    methods (Test)
        function likePython(tc)
            tc.replay('linear_filters', @(c) tc.(['run_' c.name])(c));
        end

        function unknownStartThatNoSensorSeesYet(tc)
            % Two pairs of equal sensors see the first two coordinates. The exact results come from a calculation with 60 digits.
            f = nuga.filtering.LinearKalmanFilter(zeros(3, 1), nuga.filtering.Covariance.unknownIn(3));
            expected = [0.025, 0.025, 1 / 0; 0.020840266223, 0.025, 12.2466306156];
            for k = 1:2
                f.predict([1 0.1 0; 0 1 0.1; 0 0 0.9], 0.1);
                f.update(zeros(4, 1), [1 0 0; 0 1 0; 1 0 0; 0 1 0], 0.05);
                v = f.Covariance.deviations().' .^ 2;
                tc.verifyTrue(all(v == expected(k, :) | abs(v - expected(k, :)) < 1e-9 * expected(k, :)));
            end
        end

        function correctFilterIsConsistent(tc)
            r = nuga.filtering.Consistency.simulate(@run, 100, 5);
            c = nuga.filtering.Consistency.at(r, 10, 0.999);
            tc.verifyTrue(c.IsConsistent);
            tc.verifyTrue(numel(nuga.filtering.Consistency.means(r)) == 10);
            function pairs = run()
                x = randn(2, 1);
                f = nuga.filtering.LinearKalmanFilter([0; 0], 1);
                pairs = cell(10, 2);
                for i = 1:10
                    f.update(x(1) + 0.2 * randn(), [1 0], 0.04);
                    f.predict([1 0.1; 0 1], [0; 0.01]);
                    x = [1 0.1; 0 1] * x + [0; 0.1 * randn()];
                    pairs(i, :) = {f.estimate(), x};
                end
            end
        end
    end

    methods
        function run_covariance(tc, c)
            C = @nuga.filtering.Covariance;
            n = size(c.in.root, 1);
            p = C(c.in.root, tc.columns(c.in.unknown, n));
            other = C(c.in.other, tc.columns(c.in.other_unknown, n));
            m = p.map(c.in.matrix); s = p + other; b = p.block([2 1]); j = nuga.filtering.Covariance.join(p, other);
            tc.check(c, 'deviations', tc.finite(p.deviations()), 1e-12);
            tc.check(c, 'mapped_root', m.Root * m.Root', 1e-12);
            tc.check(c, 'mapped_unknown', tc.projector(m.Unknown), 1e-12);
            tc.check(c, 'sum_root', s.Root * s.Root', 1e-12);
            tc.check(c, 'sum_unknown', tc.projector(s.Unknown), 1e-12);
            tc.check(c, 'block', b.Root * b.Root', 1e-12);
            tc.check(c, 'joined', j.Root * j.Root', 1e-12);
            tc.checkResult(c, 'whitening', @() p.whitening()' * p.whitening(), 1e-10);
            if isfield(c.out, 'square'), tc.check(c, 'square', tc.finite(p.normalizedSquare(c.in.error)), 1e-10); end
        end

        function run_from_matrix(tc, c)
            tc.checkResult(c, 'result', @() nuga.filtering.Covariance.fromMatrix(c.in.matrix).matrix(), 1e-13);
        end

        function run_quantile(tc, c)
            tc.check(c, 'result', nuga.filtering.Consistency.chiSquaredQuantile(c.in.probability, c.in.freedom), 1e-11);
        end

        function run_consistency(tc, c)
            r = nuga.filtering.Consistency.check(c.in.squares, c.in.total / 40);
            tc.check(c, 'result', [r.Mean; r.Lower; r.Upper; r.PValue], 1e-11);
        end

        function run_conditioning(tc, c)
            C = @nuga.filtering.Covariance;
            H = c.in.matrix;
            if iscolumn(H) && size(c.in.root, 1) > 1, H = H.'; end
            [m, n] = size(H);
            noise = c.in.noise;
            if isempty(noise), noise = zeros(m, 0); end
            d = nuga.filtering.Conditioning(C(c.in.root, tc.columns(c.in.unknown, n)), H, C(noise));
            y = d.whiten(c.in.innovation);
            tc.check(c, 'square', sum(y .^ 2), 1e-9);
            tc.check(c, 'freedom', d.Rank, 0);
            tc.check(c, 'shift', d.shift(c.in.innovation, y), 1e-10);
            tc.check(c, 'gain', d.gain(), 1e-10);
            tc.check(c, 'density', d.logLikelihood(y), 1e-10);
            tc.check(c, 'posterior', d.Posterior.Root * d.Posterior.Root', 1e-10);
            tc.check(c, 'unknown', tc.projector(d.Posterior.Unknown), 1e-10);
        end

        function run_filter(tc, c)
            in = c.in;
            start = nuga.filtering.Covariance.unknownIn(4);
            if ~in.unknown, start = in.start; end
            f = nuga.filtering.LinearKalmanFilter(zeros(4, 1), start);
            in.measured(in.measured == 1e99) = NaN;
            r = cell(1, size(in.measured, 1));
            for i = 1:numel(r)
                r{i} = f.update(in.measured(i, :), in.measurement, in.measurement_noise, 'Gate', 0.999);
                f.predict(in.matrix, in.noise, 'Offset', in.offset);
            end
            tc.check(c, 'squares', cellfun(@(u) u.NormalizedInnovationSquared, r.'), 1e-8);
            tc.check(c, 'freedoms', cellfun(@(u) u.DegreesOfFreedom, r.'), 0);
            tc.check(c, 'accepted', cellfun(@(u) u.IsAccepted, r.'), 0);
            tc.check(c, 'mean', f.Mean, 1e-10);
            tc.check(c, 'covariance', f.Covariance.matrix(), 1e-10);
            tc.check(c, 'density', f.LogLikelihood, 1e-9);
            g = f.smooth();
            tc.check(c, 'path', cellfun(@(x) x.Mean, g, 'UniformOutput', false), 1e-9);
            tc.check(c, 'path_covariance', permute(cat(3, cell2mat(cellfun(@(x) reshape(x.Covariance.matrix(), 1, 16), g(:), 'UniformOutput', false))), [1 2 3]), 1e-9);
        end

        function run_geometry(tc, c)
            H = c.in.matrix;
            if iscolumn(H), H = H.'; end
            u = nuga.filtering.LinearKalmanFilter(c.in.mean, c.in.covariance).asBlade(c.in.measured, H, c.in.noise);
            g = u.estimate();
            tc.check(c, 'data', sum(u.dataVector() .^ 2), 1e-10);
            tc.check(c, 'estimate', g.Mean, 1e-10);
            tc.check(c, 'covariance', g.Covariance.matrix(), 1e-10);
            tc.check(c, 'density', u.logLikelihood(), 1e-10);
            tc.check(c, 'weight', abs(u.MeasurementBlade.Weight), 1e-10);
        end

        function run_steady(tc, c)
            in = c.in; F = nuga.filtering.FilterStep;
            step = nuga.filtering.FilterStep(in.matrix, in.noise, in.measurement, in.measurement_noise);
            s = step.steadyState();
            tc.check(c, 'prediction', s.Prediction.Root * s.Prediction.Root', 1e-9);
            tc.check(c, 'unknown', tc.projector(s.Prediction.Unknown), 1e-9);
            tc.check(c, 'gain', s.Gain, 1e-9);
            tc.check(c, 'stable', s.IsStable, 0);
            o = F.observability(in.matrix, in.measurement);
            tc.check(c, 'observability', o.Angles, 1e-10);
            tc.check(c, 'observable', o.IsComplete, 0);
            o = F.reachability(in.matrix, in.reach);
            tc.check(c, 'reachability', o.Angles, 1e-10);
            I = eye(size(in.matrix));
            if isfield(c.out, 'five_steps')
                tc.check(c, 'five_steps', F.covarianceOfBlade(step.apply(F.covarianceBlade(I), 5)).matrix(), 1e-9);
            end
            if isfield(c.out, 'distance'), tc.check(c, 'distance', F.covarianceDistance(s.Prediction, I), 1e-9); end
        end

        function run_points(tc, c)
            g = nuga.filtering.Gaussian(c.in.mean, c.in.covariance);
            r = g.bestLinearPart(@image, 'Order', c.in.order);
            u = g.mapUnscented(@image, 'Noise', 0.1, 'CenterWeight', 0.3);
            tc.check(c, 'mean', r.Mean, 1e-12);
            tc.check(c, 'gain', r.Gain, 1e-11);
            tc.check(c, 'distortion', r.Distortion.matrix(), 1e-11);
            tc.check(c, 'covariance', r.Covariance.matrix(), 1e-11);
            tc.check(c, 'share', r.LinearShare, 1e-11);
            tc.check(c, 'unscented_mean', u.Mean, 1e-10);
            tc.check(c, 'unscented', u.Covariance.matrix(), 1e-10);
            tc.check(c, 'density', g.logDensity([0; 0]), 1e-11);
            tc.check(c, 'distance', g.distance([0; 0]), 1e-11);
            m = g.map(@image); x = g.Mean;   % the derivative
            J = [3 * x(1) ^ 2, -1; cos(x(1)) * x(2), sin(x(1)); 0, 0.2 * exp(0.2 * x(2))];
            tc.verifyTrue(norm(m.Covariance.matrix() - J * g.Covariance.matrix() * J.') < 1e-12 * max(1, norm(J) ^ 2));
            function y = image(x)
                x = nuga.filtering.NumbersWithRates.components(x);
                y = {x{1} ^ 3 - x{2}, sin(x{1}) * x{2}, exp(0.2 * x{2})};
            end
        end
    end

    methods (Static)
        function D = columns(rows, n)
            if isempty(rows), D = zeros(n, 0); elseif iscolumn(rows) && n > 1, D = rows; else, D = rows.'; end
        end
        function P = projector(D)
            U = orth(D);
            if isempty(D), P = zeros(size(D, 1)); else, P = U * U.'; end
        end
        function x = finite(x), x(~isfinite(x)) = -1; end
    end
end
