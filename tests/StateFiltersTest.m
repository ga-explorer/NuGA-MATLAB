classdef StateFiltersTest < CaseReplayTestCase
    %STATEFILTERSTEST The state spaces, and the Kalman filter for versors, subspaces, products and nonlinear functions, against NuGApy.

    methods (Test)
        function versorsEuclidean(tc), tc.only('euclidean4'); end
        function versorsPga2(tc), tc.only('pga2'); end
        function motorsBody(tc), tc.only('pga3_rigid'); end
        function rotations(tc), tc.only('pga3_rotation'); end
        function translations(tc), tc.only('pga3_translation'); end
        function similarities(tc), tc.only('cga3'); end
        function wittMotors(tc), tc.only('witt3'); end
        function lines(tc), tc.only('subspaces_euclidean31'); end
        function subspaces(tc), tc.only('subspaces_euclidean42'); end
        function largerSubspaces(tc), tc.only('subspaces_euclidean52'); end
        function otherMetrics(tc), tc.only('subspaces_sylvester'); end
        function numbers(tc), tc.only('numbers'); end
    end

    methods
        function only(tc, start)
            %ONLY Run the cases whose names have this start.
            tc.replay('state_filters', @one);
            function one(c)
                if strncmp(c.name, start, numel(start)), tc.(['run_' c.in.kind])(c); else, tc.Seen = fieldnames(c.out).'; end
            end
        end

        function run_versors(tc, c)
            %RUN_VERSORS Versors with coordinates, and filters for motions.
            in = c.in; n = in.n; F = @nuga.filtering.KalmanFilter; G = @nuga.filtering.Gaussian; M = @nuga.filtering.StateMeasurement;
            isEuclidean = strcmp(in.model, 'euclidean');
            if isEuclidean
                e = nuga.EuclideanQuadraticSpace.euclidean(n);
                s = nuga.filtering.VersorStates(e, {}, in.side); one = e.identitySimilitude(1);
            else
                switch in.model
                    case 'pga', g = nuga.geometry.PGaGeometricSpace.create(n);
                    case 'witt', g = nuga.geometry.WittCGaGeometricSpace.create(n);
                    otherwise, g = nuga.geometry.CanonicalCGaGeometricSpace.create(n);
                end
                s = nuga.filtering.MotorStates(g, in.group, in.side); one = s.identity();
            end
            k = s.Dimension; x0 = in.x0(:); d = in.d(:); d2 = in.d2(:);
            % the rates of the fixture have one row for each coordinate
            rates = in.rates; if size(rates, 1) ~= k, rates = rates.'; end
            x = s.moveBy(one, x0); y = s.moveBy(x, d);
            a = G(s, x, in.p); b = G(s, s.moveBy(x, d2), in.p2);
            P = @(q) {q.Mean, q.Covariance.matrix()};
            sides = {'body', 'world'};
            r = {'x', @() x, 1e-9; 'y', @() y, 1e-9; 'difference', @() s.difference(x, y), 1e-9; 'adjoint', @() s.adjointMatrix(x), 1e-9
                'commutator', @() s.commutatorMatrix(d), 1e-9; 'move_derivative', @() s.moveDerivative(x, d), 1e-9
                'start_derivative', @() s.startDerivative(x, d), 1e-9; 'with_rates', @() s.withRates(x, rates), 1e-9
                'read_rates', @() second(@() s.readRates(s.withRates(x, rates))), 1e-9
                'other_side', @() P(a.withSide(sides{~strcmp(sides, in.side)})), 1e-9; 'compose', @() P(a.compose(b)), 1e-9
                'inverse', @() P(a.inverse()), 1e-9; 'fuse', @() P(a.fuse(b)), 1e-7; 'log_density', @() a.logDensity(y), 1e-9
                'moved', @() P(a.moved(d)), 1e-9};
            tc.results(c, r);
            if isEuclidean, return; end
            v = in.v.'; z = in.z.'; body = in.body.'; z(1, 2) = NaN;
            known = ~strcmp(in.group, 'similarity');
            side = @(name) {'InvariantSide', name(1:known * end)};
            world = side('world'); inBody = side('body');
            landmark = @(i) M(@(t) imageOf(g, t, v(:, i)), z(:, i), in.noise, world{:});
            seen = @(i) M(@(t) imageOf(g, t.getInverse(), v(:, i)), body(:, i), in.noise, inBody{:});
            step = s.changeVersor(d2);
            [f, ~] = run('iterated');
            keep = @(varargin) cellfun(P, f.smooth(varargin{:}), 'UniformOutput', false);
            angular = tril(ones(n), -1) - tril(ones(n), -2);
            hasLinear = ~strcmp(in.group, 'rotation'); hasAngular = ~strcmp(in.group, 'translation');
            hasScale = strcmp(in.group, 'similarity');
            r = {'iterated', @() second(@() run('iterated')), 1e-7; 'single_step', @() second(@() run('singleStep')), 1e-7
                'invariant', @() second(@() run('invariant')), 1e-7; 'unscented', @() second(@() run('unscented')), 1e-7
                'quadrature', @() second(@() run('quadrature')), 1e-7; 'smooth', @() keep(), 1e-7
                'backward', @() keep('MaxIterations', 0), 1e-7; 'unscented_step', @unscentedStep, 1e-7
                'unknown_start', @unknownStart, 1e-6; 'exact', @exact, 1e-7; 'prior_fit', @priorFit, 1e-7
                'change_of', @() s.changeOf('Linear', hasLinear * (1:n), 'Angular', hasAngular * (angular - angular.'), 'Scale', 0.3 * hasScale), 1e-9
                'velocity_of', @velocity, 1e-9
                'covariance_of', @() s.covarianceOf('Linear', 0.5, 'Angular', 0.2 * hasAngular, 'Scale', 0.1).matrix(), 1e-9};
            tc.results(c, r);

            function [f, all] = run(mode)
                f = F(a, 'Mode', mode); motion = step;
                U = @StateFiltersTest.parts;
                list = {U(f.update(seen(1))), U(f.update(landmark(2)))};
                f.predict(@(t) t.compose(motion), in.q);
                list{3} = U(f.update(landmark(3), 'Gate', 0.999999));
                all = {list, P(f.Estimate), f.LogLikelihood};
            end
            function p = unscentedStep()
                f = F(a); motion = step;
                f.predict(@(t) t.compose(motion), in.q, 'Unscented', true);
                f.update(landmark(1));
                p = cellfun(P, f.smooth(), 'UniformOutput', false);
            end
            function p = unknownStart()
                f = F(G(s, x, nuga.filtering.Covariance.unknownIn(k)));
                truth = s.moveBy(x, 0.5 * d);
                for i = [1 3 4], f.update(M(@(t) imageOf(g, t, v(:, i)), imageOf(g, truth, v(:, i)), in.noise)); end
                p = P(f.Estimate);
            end
            function p = exact()
                f = F(a);
                f.update(M(@(t) imageOf(g, t, v(:, 1)), imageOf(g, s.moveBy(x, 0.1 * d), v(:, 1)), 0));
                p = P(f.Estimate);
            end
            function p = priorFit()
                fit = nuga.estimation.TransformationFit(g, in.group, 'Prior', a.withSide('body'));
                q = fit.points(v(:, [1 3 4]), z(:, [1 3 4]), 'Weights', [30 30 30]);
                p = {q.Transformation, q.Residuals};
            end
            function p = velocity()
                w = s.velocityOf(d);
                p = {w.Linear, w.Angular, w.Scale};
            end
        end

        function run_subspaces(tc, c)
            %RUN_SUBSPACES Subspaces, and subspaces with a velocity.
            in = c.in; n = in.n; k = in.k; G = @nuga.filtering.Gaussian; M = @nuga.filtering.StateMeasurement; F = @nuga.filtering.KalmanFilter;
            if in.is_euclidean, e = nuga.EuclideanQuadraticSpace.euclidean(n); else, e = nuga.SylvesterQuadraticSpace.sylvester(in.metric); end
            s = nuga.filtering.SubspaceStates(e, k); u = in.u(:);
            byRow = @(m) reshape(m, [], n).';
            x = e.subspace(byRow(rows(in.v)), 1); y = s.aligned(e.subspace(byRow(rows(in.v2)), 1), x);
            W = in.w;
            if iscell(W), W = permute(cat(3, W{:}), [3 1 2]); end
            b1 = e.bivector(squeeze(W(1, :, :))); b2 = e.bivector(squeeze(W(2, :, :)));
            spread = @(g) {g.Mean, sort(eig(g.Covariance.matrix()))};
            scalars = @(r) nth(StateFiltersTest.parts(r), 2);
            all = @(f) cellfun(spread, f.smooth(), 'UniformOutput', false);
            way = s.changeCoordinates(x, b1); start = G(s, x, 0.04);
            f = F(start);
            steps = {scalars(f.update(M(@(t) t, G(s, y, 0.02))))};
            turn = b2.exp();
            f.predict(@(t) mapped(t.constant(turn), t), 0.01);
            steps{2} = scalars(f.update(M(@(t) along(t.projectVector(u)), in.number, 0.01)));
            ms = nuga.filtering.SubspaceMotionStates(e, k);
            h = F(G(ms, {x, b2}, 0.05));
            target = s.moveBy(x, 0.5 * s.changeCoordinates(x, b2));
            h.predict(@glide, 0.01);
            last = {scalars(h.update(M(@(t) s.aligned(t{1}, target), G(s, s.aligned(y, target), 0.02))))};
            motion = @(g) {g.Mean{1}, g.Mean{2}.CoefficientsMatrix, sort(eig(g.Covariance.matrix()))};
            r = {'move', @() s.moveBy(x, way), 1e-8; 'transported', @() spread(start.moved(way)), 1e-8; 'distance', @() start.distance(y), 1e-8
                'steps', @() steps, 1e-7; 'estimate', @() spread(f.Estimate), 1e-7; 'smooth', @() all(f), 1e-7
                'motion_steps', @() last, 1e-7; 'motion', @() cellfun(motion, h.smooth(), 'UniformOutput', false), 1e-7};
            tc.results(c, r);

            function m = rows(m), if k == 1, m = m(:); else, m = m.'; m = m(:); end, m = reshape(m, n, k).'; end
            function q = along(v)
                if isnumeric(v), q = v.' * e.getMetricMatrix() * u;
                else, q = v.innerProduct(nuga.calculus.VectorTangent(e, u, zeros(n, v.DirectionCount)));
                end
            end
            function q = glide(t)
                D = nuga.calculus.Geodesics; w = t{2} * 0.5;
                q = {D.exponential(t{1}, w), D.parallelTransport(t{1}, w, t{2})};
            end
        end

        function run_numbers(tc, c)
            %RUN_NUMBERS A product of states, and a filter for polar coordinates.
            in = c.in; G = @nuga.filtering.Gaussian; M = @nuga.filtering.StateMeasurement; F = @nuga.filtering.KalmanFilter;
            U = @StateFiltersTest.parts;
            g = nuga.geometry.PGaGeometricSpace.create(2); seen = @(t) polarOf(t); motion = @(t) polarStep(t);
            motors = nuga.filtering.MotorStates(g);
            s = nuga.filtering.ProductStates(motors, nuga.filtering.VectorStates(2));
            f = F(G(s, {motors.moveBy(motors.identity(), in.x0(:)), in.bias(:)}, in.p));
            steps = cell(1, 4);
            for i = 1:3, steps{i} = U(f.update(M(shifted(g, in.marks(i, :).'), in.z(i, :), 0.05))); end
            f.predict(@(t) t, 0.02);
            steps{4} = U(f.update(M(shifted(g, in.marks(1, :).'), in.z(2, :), 0.05)));
            P = @(q) {q.Mean, q.Covariance.matrix()};
            all = @(f) cellfun(P, f.smooth(), 'UniformOutput', false);
            start = G(in.polar_start(:), in.polar_p); noise = [0.01; 0.001];
            r = {'product_steps', @() steps, 1e-7; 'product', @() P(f.Estimate), 1e-7; 'product_smooth', @() all(f), 1e-7
                'iterated', @() run('iterated'), 1e-7; 'single_step', @() run('singleStep'), 1e-7; 'unscented', @() run('unscented'), 1e-7
                'quadrature', @() run('quadrature'), 1e-7; 'quadrature_step', @quadratureStep, 1e-7
                'map_gaussian', @() P(start.map(seen)), 1e-7; 'map_unscented', @() P(start.mapUnscented(seen)), 1e-7
                'map_quadrature', @() P(start.mapQuadrature(seen, 'Order', 4)), 1e-7};
            tc.results(c, r);

            function p = run(mode)
                h = F(start, 'Mode', mode);
                list = {U(h.update(M(seen, [2.4 0.6], noise)))};
                h.predict(motion, 0.01);
                list{2} = U(h.update(M(seen, [9 -2], noise), 'Gate', 0.999));
                list{3} = U(h.update(M(seen, [2.6 NaN], noise)));
                p = {list, P(h.Estimate), all(h)};
            end
            function p = quadratureStep()
                h = F(start);
                h.predict(motion, 0.01, 'QuadratureOrder', 4);
                p = P(h.Estimate);
            end
        end

        function results(tc, c, r)
            %RESULTS Check the results that the case has.
            for i = 1:size(r, 1)
                if isfield(c.out, r{i, 1}), tc.checkResult(c, r{i, :}); end
            end
        end
    end

    methods (Static)
        function p = parts(r)
            p = {r.Innovation, r.NormalizedInnovationSquared, r.LogLikelihood, r.IsAccepted, r.IsConverged};
        end
    end
end

function v = second(f)
[~, v] = f();
end

function v = nth(list, k)
v = list(k:end);
end

function b = mapped(versor, a)
b = versor.mapSubspace(a);
end

function p = imageOf(g, t, u)
%IMAGEOF The image of a point under a versor, with rates if the versor has them.
isPga = isa(g, 'nuga.geometry.PGaGeometricSpace'); q = g;
hasRates = isa(t, 'nuga.calculus.Tangent');
if hasRates
    if isPga, q = nuga.geometry.PGaCalculus(g, t); else, q = nuga.geometry.CGaCalculus(g, t); end
end
m = t.mapSubspace(g.point(u));
if isPga
    p = q.decodePoint(m);
else
    p = q.decodeIpnsHyperSphereCenterAndSquaredRadius(m);
    if ~isnumeric(p) && ~isa(p, 'nuga.calculus.VectorTangent'), p = p.Center; end
end
end

function h = shifted(g, mark)
h = @(t) imageOf(g, t{1}, mark) + t{2};
end

function p = polarOf(t)
t = nuga.filtering.NumbersWithRates.components(t);
p = {sqrt(t{1} * t{1} + t{2} * t{2}), atan2(t{2}, t{1})};
end

function p = polarStep(t)
t = nuga.filtering.NumbersWithRates.components(t);
p = {t{1} + t{3} * 0.5, t{2} + t{3} * t{3} * 0.1, t{3} * 0.9};
end
