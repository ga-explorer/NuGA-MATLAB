classdef IntegrationTest < CaseReplayTestCase
    %INTEGRATIONTEST Derivatives of derivatives, integrals over curves, surfaces, solids and meshes, and alternating and differential
    %   forms. The shared values of all ports are in OutermorphismTest.

    methods (Test)
        function nestedDerivatives(tc)
            tc.seed(1); D = nuga.calculus.Operators;
            for ga = {nuga.algebra.GeometricAlgebra.euclidean(3), tc.general()}
                g = ga{1}; a = g.multivector(randn(8, 1)); b = g.multivector(randn(8, 1)); x = g.vector(randn(3, 1));
                f = @(y) a * y * b * y * y + sin(scalarPart(y * y)) * b;
                tc.near(D.curl(@(y) D.curl(f, y), x), g.zero(), 1e-12, 'curl of a curl');
                tc.near(D.divergence(@(y) D.divergence(f, y), x), g.zero(), 1e-12, 'divergence of a divergence');
                tc.near(D.vectorDerivative(@(y) D.vectorDerivative(f, y), x), D.laplacian(f, x), 1e-12, 'laplacian');
                tc.near(D.differential(@(y) D.differential(f, y, a), x, b), D.secondDifferential(f, x, a, b), 1e-12, 'second differential');
                tc.near(D.differential(@(y) D.differential(@(z) D.differential(f, z, a), y, a), x, a), D.higherDifferential(f, x, a, 3), ...
                    1e-11, 'third derivative');
                q = @(z) scalarPart(z * z) ^ 2;
                tc.near(D.divergence(@(y) D.gradient(q, y), x), g.scalar(D.laplacian(q, x)), 1e-12, 'function with real values');
                % The variable of the outer derivative in the inner function: the two derivatives must not mix.
                tc.near(D.differential(@(y) D.differential(@(z) y * z * y, a, b), x, a), a * b * x + x * b * a, 1e-12, 'both variables');
                tc.near(D.differential(@(y) D.gradient(@(z) scalarPart(y * z), g.vector(1, 2, 3)), x, x), x, 1e-12, 'gradient');
                tc.near(D.differential(@(y) D.differential(@(z) z * z, x, y), x, a), a * x + x * a, 1e-12, 'variable direction');
                tc.near(D.differential(@(y) D.adjoint(@(z) z * y, a, b), x, b), D.adjoint(@(z) z * b, a, b), 1e-12, 'adjoint');
                v = {g.vector(1, 0, 0), x};
                tc.near(D.differential(@(y) D.simplicialDerivative(@(u, w) op(u, w) * y, v), x, b), ...
                    D.simplicialDerivative(@(u, w) op(u, w) * b, v), 1e-12, 'simplicial derivative');
            end
            % An error in the function leaves no trace.
            tc.verifyTrue(tc.fails(@() D.differential(@(y) error('nuga:ValueError', 'x'), x, a)), 'error');
            tc.verifyTrue(isa(D.differential(f, x, a), 'nuga.algebra.Multivector'), 'plain result');
            tc.checkError(@() D.jacobian(@(y) y, nuga.calculus.MultivectorJet.variable(x, x)), 'jacobian of a jet');
        end

        function rules(tc)
            R = nuga.calculus.QuadratureRule();
            for n = [1 2 5 16 101]
                r = R.gaussLegendre(n); p = 0:min(2 * n - 1, 40);
                tc.near(r.Weights * r.Nodes.' .^ p, 1 ./ (p + 1), 1e-14, 'Gauss and Legendre');
            end
            for m = 1:3
                r = R.simplex(m, 4); tc.verifyTrue(r.Count == 4 ^ m && all(r.Weights > 0), 'size');
                for p = {[2 0 0], [1 2 0], [1 1 3], [0 4 1]}
                    q = p{1}(1:m); exact = prod(factorial(q)) / factorial(sum(q) + m);
                    tc.near(r.Weights * prod(r.Nodes .^ (q.'), 1).', exact, 1e-13, 'simplex');
                end
            end
            r = R.periodic(9); tc.near(abs(r.Weights * exp(2i * pi * r.Nodes.' * (1:8))), zeros(1, 8), 1e-14, 'periodic');
            for f = {@() R.gaussLegendre(0), @() R.periodic(0), @() R.simplex(0, 3)}, tc.checkError(f{1}, 'number of nodes'); end
        end

        function knownSizes(tc)
            [ga, e1, e2, e3, D] = tc.setting(); zero = ga.zero();
            sphere = D.fromParametrization(@(t, p) 2 * (sin(t) * (cos(p) * e1 + sin(p) * e2) + cos(t) * e3) + e1, [0 pi; 0 2 * pi], ...
                'Periodic', [false true]);
            tc.near(sphere.measure('Order', [12 1]), 16 * pi, 1e-12, 'area of a sphere');
            m = moments(sphere.cone(5 * e3), [], 'Signed', true, 'Order', [3 12 2]);
            tc.near(m.Mass, 32 / 3 * pi, 1e-12, 'volume of a ball'); tc.near(m.Centroid, e1, 1e-12, 'centre of a ball');
            tc.near(m.SecondMoment, 4 * pi / 15 * 32 * eye(3), 1e-11, 'second moment of a ball');
            ring = D.curve(@(t) 3 * (cos(t) * e1 + sin(t) * e2), 0, 2 * pi, 'Periodic', true);
            tc.near(ring.measure(), 6 * pi, 1e-13, 'length of a circle'); tc.verifyTrue(isempty(ring.boundary()), 'closed curve');
            tc.near(directedMeasure(ring.cone(zero), 'Order', 2), op(e1, e2) * 9 * pi, 1e-12, 'disk');
            torus = D.fromParametrization(@(u, v) (2 + 0.5 * cos(v)) * (cos(u) * e1 + sin(u) * e2) + 0.5 * sin(v) * e3, [0 2 * pi; 0 2 * pi], ...
                'Periodic', true);
            tc.near(torus.measure('Order', 2), 4 * pi ^ 2, 1e-13, 'torus'); tc.verifyTrue(isempty(torus.boundary()), 'closed surface');
            brick = D.box(e1, {2 * e1, 3 * e2, e1 + 4 * e3});
            tc.near(brick.measure('Order', 2), 24, 1e-13, 'brick'); tc.verifyTrue(getfield(brick.boundary(), 'Count') == 6, 'faces'); %#ok<GFLD>
            triangle = D.fromParametrization(@(u, v) u * e1 + v * e2, [0 2; 1 4], 'Simplex', true);
            tc.near([triangle.measure('Order', 3), measure(triangle.boundary(), 'Order', 3)], [3, 5 + sqrt(13)], 1e-13, 'triangle');
            % The length of a world line in the metric of spacetime is the proper time.
            st = nuga.algebra.GeometricAlgebra.fromDiagonal([-1 1]);
            tc.near(measure(D.curve(@(s) s * st.vector(1, 0.6), 0, 5)), 4, 1e-13, 'proper time');
        end

        function gaussAndBonnet(tc)
            % The integral of the curvature of a closed surface without holes is 4 pi.
            [~, e1, e2, e3, D] = tc.setting();
            surface = nuga.calculus.VectorManifold.fromParametrization( ...
                @(t, p) (1 + 0.2 * cos(t)) * sin(t) * (cos(p) * e1 + 1.5 * sin(p) * e2) + cos(t) * e3, 2);
            domain = D.fromParametrization(@(t, p) t * e1 + p * e2, [0 pi; 0 2 * pi], 'Periodic', [false true]);
            tc.near(domain.integrate(@(u) tc.curvature(surface, u), 'Order', [12 4]), 4 * pi, 1e-3, 'curvature');
        end

        function meshes(tc)
            tc.seed(4); [ga, e1, e2, e3, D] = tc.setting(); zero = ga.zero();
            P = dec2bin(0:7).' - '0'; quads = [0 1 3 2; 4 6 7 5; 0 4 5 1; 2 3 7 6; 0 2 6 4; 1 5 7 3] + 1;
            cube = D.mesh(ga, P, [quads(:, [1 2 3]); quads(:, [1 3 4])]);
            tc.near(cube.measure(), 6, 1e-14, 'cube'); tc.verifyTrue(isempty(cube.boundary()), 'closed mesh');
            tc.near(cube.directedMeasure(), zero, 1e-14, 'closed mesh');
            for apex = {zero, ga.vector(3, -1, 0.4)}
                m = moments(cube.cone(apex{1}), [], 'Signed', true);
                tc.near([m.Mass; m.Centroid.toVector()], [1; 0.5; 0.5; 0.5], 1e-13, 'cube'); tc.near(m.SecondMoment, eye(3) / 12, 1e-13, 'cube');
                J = m.inertia(nuga.EuclideanQuadraticSpace.euclidean(3), zero);
                tc.near(J.Matrix, eye(3) * (2 / 3 + 0.25) - 0.25, 1e-13, 'inertia about a corner');
            end
            % The closed formula and the quadrature give the same moments, also for a surface in a general metric.
            g = nuga.algebra.GeometricAlgebra.fromMetric([1 0.3 0; 0.3 2 0.2; 0 0.2 3]);
            mesh = D.mesh(g, randn(3, 5), [1 2 3; 2 4 3; 3 4 5]); a = mesh.moments(); b = mesh.moments(@(x) 1, 'Order', 3);
            tc.near([a.Mass, mesh.measure()], [1 1] * b.Mass, 1e-13, 'mass'); tc.near(a.SecondMoment, b.SecondMoment, 1e-13, 'second moment');
            % Shared edges are not in the boundary, and the outer edges are.
            outer = mesh.boundary(); tc.verifyTrue(outer.Count == 5 && isempty(outer.boundary()), 'boundary');
            % The boundary of a cone is the base minus the cone of the boundary.
            base = D.simplex({e1, e2, e3}); rest = base - cone(base.boundary(), zero) - boundary(base.cone(zero));
            tc.near(rest.integrateDirected(@(x, s) s * x.coefficient(1)), zero, 1e-14, 'boundary of a cone');
            path = D.polyline({zero, e1, e1 + e2}); ends = path.boundary();
            tc.near([path.measure(), getfield(D.polyline({zero, e1, e2}, 'Closed', true), 'Count')], [2 3], 0, 'polyline'); %#ok<GFLD>
            tc.near(ends.integrateDirected(@(x, s) x * s.scalarPart()), e1 + e2, 0, 'end points'); tc.near(ends.measure(), 2, 0, 'points');
        end

        function fundamentalTheorem(tc)
            % The derivative of f(x, dS) = F(x) dS G(x) has two terms.
            tc.seed(5); g = tc.general(); D = nuga.calculus.IntegrationDomain(); a = g.multivector(randn(8, 1)); b = g.multivector(randn(8, 1));
            c = g.vectors(randn(3, 4)); f = @(x, blade) x * a * blade * (x * b); units = g.vectors(eye(3)); up = g.vectors(inv(g.metricMatrix(3)));
            for m = 1:2
                d = D.fromParametrization(@(varargin) tc.patch(c, varargin), repmat([0 1], m, 1));
                left = integrateDirected(d.boundary(), f, 'Order', 9);
                right = d.integrateDirected(@(x, blade) tc.rate(f, x, blade, units, up), 'Order', 9);
                tc.near(left, right, 1e-9, 'fundamental theorem');
            end
        end

        function adaptive(tc)
            [ga, e1, e2, e3, D] = tc.setting(); line = D.curve(@(t) t * e1, -1, 2);
            r = line.integrateAdaptive(@(x) 1 / (1e-3 + x.coefficient(1) ^ 2)); s = sqrt(1e-3); exact = (atan(2 / s) + atan(1 / s)) / s;
            tc.verifyTrue(r.Converged && abs(r.Value - exact) <= r.Error + 1e-13 * exact && r.Error <= 1e-10 * exact + 1e-14, 'peak');
            r = line.integrateAdaptive(@(x) sqrt(abs(x.coefficient(1))), 'RelativeTolerance', 1e-15, 'MaxEvaluations', 500);
            tc.verifyTrue(~r.Converged && r.Error > 0, 'limit');
            r = integrateAdaptive(D.box(ga.zero(), {e1, e2}), @(x) abs(x.coefficient(1) - x.coefficient(2)) * e3, 'RelativeTolerance', 1e-3, 'Order', 3);
            tc.near(r.Value, e3 / 3, 1e-3, 'square');
            for d = {D.simplex({ga.zero(), e1, e2}), D.fromParametrization(@(u, v) u * e1 + v * e2, [0 1; 0 1], 'Simplex', true)}
                r = d{1}.integrateDirectedAdaptive(@(x, s) exp(-10 * x.coefficient(1)) * s.coefficient([1 2]), 'RelativeTolerance', 1e-8);
                tc.verifyTrue(r.Converged, 'triangle'); tc.near(r.Value, (9 + exp(-10)) / 100, 1e-8, 'triangle');
            end
            tc.checkError(@() line.integrateAdaptive(@(x) NaN), 'not finite');
        end

        function alternatingForms(tc)
            tc.seed(3); F = nuga.forms.AlternatingForm(); small = nuga.algebra.GeometricAlgebra.euclidean(2);
            for item = tc.algebras()
                g = item{1}; n = g.Dimension; v = randn(n, 4); G = g.metricMatrix(n);
                for k = 0:n
                    w = tc.randomForm(g, k); value = 0; X = w.Components;
                    for t = 1:X.NumTerms, value = value + X.Values(t) * det(v(nuga.algebra.Basis.indicesOf(X.Blades(t)), 1:k)); end
                    list = num2cell(v(:, 1:k), 1);
                    tc.near(w.evaluate(list{:}), value, 1e-12, 'value');
                    if k > 1, tc.near(w.evaluate(list{[2 1 3:k]}), -value, 1e-12, 'sign'); end
                    if k > 0, tc.near(evaluate(w.interiorProduct(list{1}), list{2:k}), value, 1e-12, 'interior product'); end
                end
                a = F.linear(g, randn(n, 1)); b = F.linear(g, randn(n, 1)); u = v(:, 1); y = v(:, 2);
                tc.near(evaluate(a ^ b, u, y), a.evaluate(u) * b.evaluate(y) - a.evaluate(y) * b.evaluate(u), 1e-12, 'wedge');
                dx = F.coordinate(g, 3, 1); tc.near([dx.component([3 1]), dx.component([1 3])], [1 -1], 0, 'components');
                tc.near(evaluate(2 * a - b / 4 + -a, u), a.evaluate(u) - b.evaluate(u) / 4, 1e-12, 'arithmetic');
                A = randn(n, 2); w = tc.randomForm(g, 2); p = w.pullBack(A, small); q = randn(2);
                tc.near(p.evaluate(q(:, 1), q(:, 2)), w.evaluate(A * q(:, 1), A * q(:, 2)), 1e-12, 'pullback');
                f = nuga.outermorphisms.Outermorphism(nuga.EuclideanQuadraticSpace.euclidean(2), nuga.EuclideanQuadraticSpace.euclidean(n), A);
                tc.near(getfield(w.pullBack(f), 'Components'), p.Components, 1e-14, 'pullback'); %#ok<GFLD>
                tc.checkError(@() w.pullBack(A), 'space of the columns'); tc.checkError(@() w.pullBack(A.', small), 'size');
                if rank(G) < n
                    tc.checkError(@() a.toMultivector(), 'degenerate metric'); tc.checkError(@() a.hodgeDual(), 'degenerate metric');
                    continue;
                end
                volume = F.volume(g);
                for k = 0:n
                    a = tc.randomForm(g, k); b = tc.randomForm(g, k); C = @(form) form.Components;
                    tc.near(C(a ^ b.hodgeDual()), C(volume * a.innerProduct(b)), 1e-11, 'Hodge dual');
                    tc.near(C(F.fromMultivector(a.toMultivector(), k)), C(a), 1e-11, 'inner products');
                    tc.near(C(hodgeDual(a.hodgeDual())), C(a * (sign(det(G)) * (-1) ^ (k * (n - k)))), 1e-11, 'Hodge dual twice');
                end
                s = nuga.EuclideanQuadraticSpace.euclidean(n); b = nuga.forms.BilinearForm(s, randn(n)); skew = F.fromBilinear(b);
                tc.near(getfield(skew.toBilinear(s), 'Matrix'), getfield(b.skewPart(), 'Matrix'), 1e-14, 'bilinear form'); %#ok<GFLD>
            end
        end

        function stokes(tc)
            tc.seed(6); D = nuga.calculus.IntegrationDomain();
            for item = tc.algebras()
                g = item{1}; n = g.Dimension;
                for k = 0:1 + isequal(g.metricMatrix(n), eye(3))
                    w = tc.draw(g, k); c = g.vectors(randn(n, k + 2)); f = @(varargin) tc.patch(c, varargin); unit = repmat([0 1], k + 1, 1);
                    orders = [9 9; 8 8; 5 7];
                    for d = {D.fromParametrization(f, unit), D.simplex(c), D.fromParametrization(f, unit, 'Simplex', true)}
                        left = integrate(w.exteriorDerivative(), d{1}, 'Order', orders(k + 1, 1));
                        tc.near(left, w.integrate(d{1}.boundary(), 'Order', orders(k + 1, 2)), 1e-5, 'Stokes');
                        if k == 0, tc.near(integrate(w.exteriorDerivative(), -d{1}, 'Order', 9), -left, 1e-13, 'orientation'); end
                    end
                end
            end
        end

        function derivativesOfForms(tc)
            tc.seed(7); D = nuga.calculus.Operators; F = nuga.forms.DifferentialForm(); plane = nuga.algebra.GeometricAlgebra.euclidean(2);
            for item = tc.algebras()
                g = item{1}; n = g.Dimension; x = g.vector(randn(n, 1)); G = g.metricMatrix(n); A = @(w) getfield(w.at(x), 'Components'); %#ok<GFLD>
                c = g.vectors(randn(n, 3)); f = @(q) tc.patch(c, {q.coefficient(1), q.coefficient(2)}); y = plane.vector(randn(2, 1));
                for k = 0:min(n, 3)
                    w = tc.draw(g, k); d = w.exteriorDerivative();
                    tc.near(A(d.exteriorDerivative()), g.zero(), 1e-11, 'second exterior derivative');
                    if k < n
                        z = tc.draw(g, 1);
                        tc.near(A(exteriorDerivative(w ^ z)), A((d ^ z) + (w ^ z.exteriorDerivative()) * (-1) ^ k), 1e-11, 'product rule');
                        tc.verifyTrue(d.isClosed(x) && ~w.isClosed(x), 'closed');
                        tc.near(A(exteriorDerivative(d.potential(g.vector(randn(n, 1))))), A(d), 1e-11, 'potential');
                    end
                    if k < 2
                        B = @(form) getfield(form.at(y), 'Components'); %#ok<GFLD>
                        tc.near(B(exteriorDerivative(w.pullBack(f, plane))), B(d.pullBack(f, plane)), 1e-11, 'pullback');
                    end
                    if rank(G) < n, continue; end
                    tc.near(A(w.laplacian()), D.laplacian(@(p) w.componentsAt(p), x), 1e-10, 'Laplacian');
                    tc.near(A(F.fromField(g, k, w.toField())), A(w), 1e-11, 'field');
                    if k > 0
                        s = sign(det(G)) * (-1) ^ (n * (k + 1) + 1);
                        tc.near(A(w.codifferential()), s * A(hodgeDual(exteriorDerivative(w.hodgeDual()))), 1e-11, 'codifferential');
                    end
                end
                if rank(G) < n
                    tc.checkError(@() codifferential(tc.draw(g, 1)), 'degenerate metric');
                    continue;
                end
                a = g.multivector(randn(2 ^ n, 1)); field = @(p) grade(p * a * p, 1);
                tc.near(A(codifferential(F.fromField(g, 1, field))), -D.divergence(field, x), 1e-11, 'divergence');
                tc.near(A(exteriorDerivative(F.flux(g, field))), ...
                    getfield(nuga.forms.AlternatingForm.volume(g) * scalarPart(D.divergence(field, x)), 'Components'), 1e-11, 'flux'); %#ok<GFLD>
            end
        end

        function fieldsInSpace(tc)
            [ga, e1, e2, e3, D] = tc.setting(); F = nuga.forms.DifferentialForm();
            % The flux of x through a sphere is three times the volume, and the normal points out.
            sphere = D.fromParametrization(@(t, p) 2 * (sin(t) * (cos(p) * e1 + sin(p) * e2) + cos(t) * e3), [0 pi; 0 2 * pi], 'Periodic', [false true]);
            tc.near(integrate(F.flux(ga, @(x) x), sphere, 'Order', [12 3]), 32 * pi, 1e-12, 'flux');
            % The work in a conservative field is the difference of the potential.
            work = F.fromField(ga, 1, @(x) -x / scalarPart(x * x) ^ 1.5); path = D.curve(@(t) (1 + t) * (cos(t) * e1 + sin(t) * e2) + t * t * e3, 0, 3);
            tc.near(work.integrate(path, 'Order', 40), 1 / sqrt(97) - 1, 1e-11, 'work');
            r = work.integrateAdaptive(path); tc.verifyTrue(r.Converged, 'work'); tc.near(r.Value, 1 / sqrt(97) - 1, 1e-10, 'work');
            p = work.potential(e1, 'Order', 40); tc.near(p.at(e1 + e2).Components.scalarPart(), 1 / sqrt(2) - 1, 1e-12, 'potential');
            % The angle form is closed, but it has no potential around the axis.
            r2 = @(x) x.coefficient(1) ^ 2 + x.coefficient(2) ^ 2;
            angle = F.fromComponents(ga, 1, {1, @(x) -x.coefficient(2) / r2(x); 2, @(x) x.coefficient(1) / r2(x)});
            ring = D.curve(@(t) cos(t) * e1 + sin(t) * e2, 0, 2 * pi, 'Periodic', true);
            tc.verifyTrue(angle.isClosed(ga.vectors([1 0; 1 1; 0 0])), 'angle'); tc.near(angle.integrate(ring), 2 * pi, 1e-12, 'angle');
            height = F.fromFunction(ga, @(x) x.coefficient(3)); tc.near(height.integrate(path.boundary()), 9, 1e-13, 'function');
        end

        function electrodynamics(tc)
            % Faraday's law says that the exterior derivative of the field strength is zero. In a vacuum the codifferential is zero, too.
            g = nuga.algebra.GeometricAlgebra.fromDiagonal([-1 1 1 1]); wave = @(x) 2 * (x.coefficient(4) - x.coefficient(1));
            f = exteriorDerivative(nuga.forms.DifferentialForm.fromComponents(g, 1, {2, @(x) sin(wave(x)); 3, @(x) cos(wave(x))}));
            x = g.vector(0.3, 1, -2, 0.7); c = f.codifferential();
            tc.verifyTrue(f.isClosed(x) && enorm(c.componentsAt(x)) < 1e-14 && enorm(f.componentsAt(x)) > 1, 'plane wave');
            tube = nuga.calculus.IntegrationDomain.box(x, g.vectors([1 0.2 0 0.1; 0 1 0 1; 0 0 1 0.5].'));
            tc.near(f.integrate(tube.boundary(), 'Order', 8), 0, 1e-10, 'moving loop');
        end

        function errors(tc)
            [ga, e1, e2, e3, D] = tc.setting(); F = nuga.forms.DifferentialForm(); A = nuga.forms.AlternatingForm();
            w = A.linear(ga, [1 2 3]); z = F.coordinate(ga, 1, 2); segment = D.box(ga.zero(), e1);
            for f = {@() D.simplex({}), @() D.simplex({e1, e2}) + D.simplex({e1, e2, e3}), @() D.curve(@(u) u * e1, 0, inf), ...
                    @() measure(D.curve(@(u) u * (e1 * e2), 0, 1)), @() D.mesh(ga, eye(3), [1 2 2]), @() D.mesh(ga, eye(3), [1 2 4]), ...
                    @() moments(D.simplex({e1, e2}), [], 'Signed', true), @() segment.measure('Order', [3 4]), @() segment.measure('Orders', 3), ...
                    @() nuga.forms.AlternatingForm(ga.scalar(1) + e1), @() w.evaluate([1 0 0], [0 1 0]), @() w + (w ^ w), ...
                    @() A.fromComponents(ga, 2, {[2 2], 1}), @() nuga.forms.DifferentialForm(ga, 4, @(x) x), ...
                    @() nuga.forms.DifferentialForm(nuga.algebra.GeometricAlgebra.euclidean(), 1, @(x) x), @() z.integrate(segment), ...
                    @() z + z.interiorProduct(e1), @() potential(F.fromFunction(ga, @(x) x.coefficient(1)))}
                tc.checkError(f{1}, func2str(f{1}));
            end
            tc.verifyTrue(enorm(componentsAt(z ^ z, ga.zero())) == 0, 'product of too high degree');
        end
    end

    methods
        function near(tc, a, b, tolerance, label)
            %NEAR Compare numbers or multivectors relative to 1 plus the size of the expected value.
            if isnumeric(a)
                bad = norm(a(:) - b(:)); scale = 1 + norm(b(:));
            else
                bad = enorm(a - b); scale = 1 + enorm(b);
            end
            tc.verifyTrue(bad <= tolerance * scale, sprintf('%s: difference %.2e', label, bad));
        end

        function tf = fails(~, f)
            %FAILS True if f() raises an error.
            tf = false;
            try, f(); catch, tf = true; end %#ok<NOCOMMA>
        end

        function w = draw(tc, g, k)
            %DRAW A differential form with polynomials and sines as its components.
            a = arrayfun(@(i) getfield(tc.randomForm(g, k), 'Components'), 1:4, 'UniformOutput', false); %#ok<GFLD>
            V = 0.5 * randn(4, g.Dimension);
            w = nuga.forms.DifferentialForm(g, k, @(x) IntegrationTest.polynomial(a, V, x));
        end
    end

    methods (Static)
        function [ga, e1, e2, e3, D] = setting()
            %SETTING The space of three dimensions, its basis vectors, and the class of the domains.
            ga = nuga.algebra.GeometricAlgebra.euclidean(3); e1 = ga.basisVector(1); e2 = ga.basisVector(2); e3 = ga.basisVector(3);
            D = nuga.calculus.IntegrationDomain();
        end

        function g = general(), g = nuga.algebra.GeometricAlgebra.fromMetric([1 0.3 0; 0.3 -1 0.2; 0 0.2 2]); end

        function list = algebras()
            %ALGEBRAS Euclidean space, a general metric, a degenerate metric and spacetime.
            G = @nuga.algebra.GeometricAlgebra.fromDiagonal;
            list = {G([1 1 1]), IntegrationTest.general(), G([1 1 0]), G([-1 1 1 1])};
        end

        function w = randomForm(g, k)
            %RANDOMFORM An alternating form with random components.
            n = g.Dimension; masks = 0:2 ^ n - 1; grades = zeros(size(masks));
            for i = 1:n, grades = grades + bitget(masks, i); end
            masks = masks(grades == k);
            w = nuga.forms.AlternatingForm(g.multivector(masks, randn(numel(masks), 1)), k);
        end

        function total = polynomial(a, V, x)
            %POLYNOMIAL The components of the form of draw.
            total = a{1};
            for i = 2:4
                s = 0;
                for j = 1:size(V, 2), s = x.coefficient(j) * V(i, j) + s; end
                total = a{i} * (s ^ (i - 1) + sin(s)) + total;
            end
        end

        function x = patch(c, u)
            %PATCH A curved patch around the last column of c.
            x = c.column(c.Count);
            for i = 1:numel(u), x = c.column(i) * (u{i} + 0.3 * sin(u{i} * u{mod(i, numel(u)) + 1})) + x; end
        end

        function d = rate(f, x, blade, units, up)
            %RATE The derivative in the fundamental theorem.
            d = 0;
            for i = 1:units.Count
                d = nuga.calculus.Operators.differential(@(y) f(y, lcp(up.column(i), blade)), x, units.column(i)) + d;
            end
        end

        function k = curvature(surface, u)
            %CURVATURE The Gaussian curvature times the size of the area element.
            p = surface.at(u.coefficient(1), u.coefficient(2)); t = p.TangentVectors;
            k = p.sectionalCurvature(t.column(1), t.column(2)) * sqrt(det(p.GramMatrix));
        end
    end
end
