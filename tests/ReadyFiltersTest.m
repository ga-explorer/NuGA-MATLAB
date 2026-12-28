classdef ReadyFiltersTest < CaseReplayTestCase
    %READYFILTERSTEST The filters for motors, extended poses, moving subspaces and round objects, against NuGApy.

    methods (Test)
        function motorsPga2(tc), tc.only('motors_pga2'); end
        function motorsPga3(tc), tc.only('motors_pga3'); end
        function similarities(tc), tc.only('motors_cga3'); end
        function motorsWitt(tc), tc.only('motors_witt3'); end
        function extendedPoses(tc), tc.only('poses'); end
        function inertialSensors(tc), tc.only('inertial'); end
        function turningSubspaces(tc), tc.only('turning'); end
        function roundObjects(tc), tc.only('round'); end
    end

    methods
        function only(tc, start)
            %ONLY Run the cases whose names have this start.
            tc.replay('ready_filters', @one);
            function one(c)
                if strncmp(c.name, start, numel(start)), tc.(['run_' c.in.kind])(c); else, tc.Seen = fieldnames(c.out).'; end
            end
        end

        function run_motors(tc, c)
            %RUN_MOTORS All measurements and predictions of the filter for motions.
            in = c.in; n = in.n; G = @nuga.filtering.Gaussian;
            switch in.model
                case 'pga', g = nuga.geometry.PGaGeometricSpace.create(n);
                case 'witt', g = nuga.geometry.WittCGaGeometricSpace.create(n);
                otherwise, g = nuga.geometry.CanonicalCGaGeometricSpace.create(n);
            end
            s = nuga.filtering.MotorStates(g, in.group, in.side);
            x = s.moveBy(s.identity(), in.x0(:)); velocity = in.velocity(:);
            start = G(s, x, in.p); m = nuga.filtering.MotorMeasurements(s);
            v = in.v.'; u = in.u.'; radii = in.radii(:).'; offsets = sum(v .* u, 1);
            sides = {'body', 'world'}; other = sides{~strcmp(sides, in.side)};
            for k = 1:2
                frame = sides{k}; z = in.(frame); q = z.noise;
                p = z.points.'; e = z.directions.'; seen = p; seen(1, 2) = NaN;
                q1 = blkdiag(q, 0.01); q2 = blkdiag(q, q); at = {'SeenFrom', frame};
                made = {'points', m.points(v, seen, q, at{:}); 'directions', m.directions(u, e, q, at{:})
                    'planes', m.planes(u, offsets, e, z.planes, q1, at{:}); 'lines', m.lines(v, u, p, e, q2, at{:})
                    'spheres', m.spheres(v, radii, p, z.radii, q1, at{:}); 'on_planes', m.pointsOnPlanes(v, e, z.planes, 0.01, sides{3 - k})};
                for i = 1:size(made, 1)
                    tc.check(c, [made{i, 1} '_' frame], tc.runFilter(start, made{i, 2}, 'iterated'), 1e-7);
                end
                if ~strcmp(in.group, 'similarity')
                    tc.check(c, ['invariant_' frame], cellfun(@(y) tc.runFilter(start, y, 'invariant'), made(1:3, 2).', 'UniformOutput', false), 1e-7);
                end
                h = nuga.filtering.MotorFilter(start);
                h.predictVelocity(velocity, 0.7, 0.01, frame);
                step = s.changeVersor(velocity);
                h.predictMotion(G(s, step, 0.1 * in.p), frame);
                h.predictMotion(G(nuga.filtering.MotorStates(g, in.group, other), step, 0.1 * in.p), frame);
                h.update(made{1, 2});
                tc.check(c, ['motion_' frame], tc.parts(h.Estimate), 1e-7);
                tc.check(c, ['smooth_' frame], cellfun(@tc.parts, h.smooth(), 'UniformOutput', false), 1e-7);
            end
            tc.check(c, 'motor', tc.runFilter(start, m.motor(G(s, s.moveBy(x, in.d(:)), 0.5 * in.p)), 'iterated'), 1e-7);
        end

        function run_poses(tc, c)
            %RUN_POSES The state space of extended poses and its measurements.
            in = c.in; s = nuga.filtering.ExtendedPoseStates(in.count, in.side);
            vectors = num2cell(in.vectors.', 1); d = in.d(:); q = in.noise; z = in.z.'; marks = in.marks.';
            x = s.encode(in.rotation, vectors{:}); y = s.moveBy(x, d);
            start = nuga.filtering.Gaussian(s, x, in.p); m = nuga.filtering.ExtendedPoseMeasurements(s);
            tc.check(c, 'y', pair(s, y), 1e-8);
            tc.check(c, 'difference', s.difference(x, y), 1e-8);
            tc.check(c, 'adjoint', s.adjointMatrix(x), 1e-8);
            tc.check(c, 'commutator', s.commutatorMatrix(d), 1e-8);
            tc.check(c, 'move_derivative', s.moveDerivative(x, d), 1e-8);
            tc.check(c, 'start_derivative', s.startDerivative(x, d), 1e-8);
            [~, rates] = s.readRates(s.withRates(x, in.rates));
            tc.check(c, 'read_rates', rates, 1e-8);
            deviations = num2cell(1:s.Count);
            tc.check(c, 'covariance_of', s.covarianceOf(0.1, deviations{:}).matrix(), 1e-8);
            [w, F, B] = s.inertialStep(x, in.w, in.a, 0.4, in.gravity);
            tc.check(c, 'inertial_step', {pair(s, w), F, B}, 1e-8);
            seen = z; seen(2, 1) = NaN;
            made = {'velocity', m.velocity(z(:, 1), q); 'velocity_body', m.velocity(z(:, 1), q, 'body'); 'position', m.position(z(:, 1), q, z(:, 2))
                'points', m.points(marks, seen, q); 'directions', m.directions(marks, z, q)};
            if s.Count > 2, made(end + 1, :) = {'landmarks', m.landmarks(1, z(:, 1), q)}; end
            for i = 1:size(made, 1)
                r = cell(1, 2); modes = {'iterated', 'invariant'};
                for k = 1:2
                    f = nuga.filtering.KalmanFilter(start, 'Mode', modes{k});
                    u = f.update(made{i, 2});
                    r{k} = {tc.update(u), pair(s, f.Mean), f.Covariance.matrix()};
                end
                tc.check(c, made{i, 1}, r, 1e-7);
            end
        end

        function run_inertial(tc, c)
            %RUN_INERTIAL The filter for inertial sensors with a satellite position, directions and landmarks.
            in = c.in; seen = in.seen.'; u = in.sensors.';
            f = nuga.filtering.InertialFilter.create(in.rotation, in.velocity, in.position, in.p, 'Biases', in.biases, 'BiasCovariance', in.bias_p);
            state = @(g) {pair(g.States.Parts{1}, g.Mean{1}), g.Mean{2}, g.Covariance.matrix()};
            for i = 1:4
                f.predictInertial(u(1:3, i), u(4:6, i), 0.1, in.noise, 1e-6);
                f.update(f.Measurements.position(in.fixes(i, :), 0.01, [0.1; 0; 0.2]));
            end
            f.update(f.Measurements.directions(in.field(:), in.field_seen(:), 0.01));
            tc.check(c, 'estimate', state(f.Estimate), 1e-7);
            tc.check(c, 'smooth', cellfun(state, f.smooth(), 'UniformOutput', false), 1e-7);
            tc.check(c, 'vector', tc.parts(f.vector(2)), 1e-7);
            index = [f.addLandmark(seen(:, 1), 0.02); f.addKnownLandmark(seen(:, 2), 0.03)];
            f.update(f.Measurements.landmarks(1:2, seen, 0.01));
            f.predictInertial(u(1:3, 1), u(4:6, 1), 0.1, in.noise, 1e-6);
            tc.check(c, 'with_landmarks', {index - 1, state(f.Estimate), f.Landmarks.', f.LogLikelihood}, 1e-7);
            f.removeLandmark(1);
            f.update(f.Measurements.landmarks(1, seen(:, 2), 0.01));
            tc.check(c, 'one_landmark', state(f.Estimate), 1e-7);
        end

        function run_turning(tc, c)
            %RUN_TURNING A subspace with a velocity.
            in = c.in; n = in.n;
            if in.is_euclidean, e = nuga.EuclideanQuadraticSpace.euclidean(n); else, e = nuga.SylvesterQuadraticSpace.sylvester(in.metric); end
            v = reshape(in.v, [], n).'; w = in.vectors.';
            if in.k == 1, v = in.v(:); end
            s = nuga.filtering.SubspaceMotionStates(e, in.k);
            f = nuga.filtering.SubspaceMotionFilter(nuga.filtering.Gaussian(s, {e.subspace(v, 1), e.bivector(in.w)}, 0.04));
            m = f.Measurements;
            steps = {tc.scalars(f.update(m.vectors(w(:, 1:2), 0.01)))};
            f.predictMotion(0.5, 0.2);
            steps{2} = tc.scalars(f.update(m.subspace(e.subspace(-v(:, end:-1:1), 1), 0.02)));
            steps{3} = tc.scalars(f.update(m.vectors(w(:, 3:4), 0.01)));
            spread = @(g) {g.Mean{1}, g.Mean{2}.CoefficientsMatrix, sort(eig(g.Covariance.matrix()))};
            tc.check(c, 'steps', steps, 1e-7);
            tc.check(c, 'estimate', spread(f.Estimate), 1e-7);
            tc.check(c, 'smooth', cellfun(spread, f.smooth(), 'UniformOutput', false), 1e-7);
        end

        function run_round(tc, c)
            %RUN_ROUND Circles and spheres.
            in = c.in; n = in.n; k = in.k;
            if strcmp(in.model, 'witt'), g = nuga.geometry.WittCGaGeometricSpace.create(n); else, g = nuga.geometry.CanonicalCGaGeometricSpace.create(n); end
            s = nuga.filtering.RoundStates(g, k); motors = nuga.filtering.MotorStates(g, 'similarity');
            direction = nuga.EuclideanQuadraticSpace.euclidean(n).subspace(in.direction.', 1);
            x = struct('Center', in.center(:), 'Direction', [], 'Radius', 1.1);
            if k < n, x.Direction = direction; end
            change = in.change(:); y = s.moveBy(x, change);
            spread = @(q) {all(q.Mean), sort(eig(q.Covariance.matrix()))};
            tc.check(c, 'decode', all(s.decode(g.opnsRound(in.center(:), direction, 1.21))), 1e-7);
            tc.check(c, 'moved', all(y), 1e-7);
            tc.check(c, 'difference', s.difference(x, y), 1e-7);
            f = nuga.filtering.RoundFilter(nuga.filtering.Gaussian(s, x, in.p));
            r = f.update(f.Measurements.points(in.points(1:4, :).', 0.01));
            tc.check(c, 'first', {tc.scalars(r), spread(f.Estimate)}, 1e-7);
            f.predictMotion(nuga.filtering.Gaussian(motors, motors.changeVersor(in.step(:)), in.step_p), 1e-4);
            r = f.update(f.Measurements.round(nuga.filtering.Gaussian(s, s.moveBy(f.Mean, change), 0.01)));
            tc.check(c, 'second', {tc.scalars(r), spread(f.Estimate)}, 1e-7);
            tc.check(c, 'smooth', cellfun(spread, f.smooth(), 'UniformOutput', false), 1e-7);
            function p = all(q)
                p = {q.Center, zeros(0, 1), q.Radius};
                if ~isempty(q.Direction), p{2} = q.Direction; end
            end
        end
    end

    methods (Static)
        function p = update(r)
            p = [{r.Innovation}, ReadyFiltersTest.scalars(r)];
        end

        function p = scalars(r)
            p = {r.NormalizedInnovationSquared, r.LogLikelihood, r.IsAccepted, r.IsConverged};
        end

        function p = parts(g)
            p = {g.Mean, g.Covariance.matrix()};
        end

        function p = runFilter(start, measurement, mode)
            %RUNFILTER The result of one update. The name run belongs to matlab.unittest.TestCase.
            f = nuga.filtering.KalmanFilter(start, 'Mode', mode);
            r = f.update(measurement);
            p = {ReadyFiltersTest.update(r), ReadyFiltersTest.parts(f.Estimate)};
        end
    end
end

function p = pair(s, x)
[R, T] = s.decode(x);
p = {R, T};
end
