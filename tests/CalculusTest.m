classdef CalculusTest < CaseReplayTestCase
    %CALCULUSTEST The calculus of multivectors and surfaces (nuga.calculus) against NuGApy.

    methods (Test)
        function likePython(tc)
            tc.replay('calculus', @(c) tc.dispatch(c));
        end
    end

    methods
        function dispatch(tc, c)
            %DISPATCH Choose the comparison by the kind of the case.
            switch c.name
                case 'scalar_jet', tc.scalarJets(c);
                case 'operators', tc.operators(c);
                otherwise, tc.surface(c);
            end
        end

        function scalarJets(tc, c)
            %SCALARJETS All functions of numbers with derivatives.
            x = c.in.x; y = c.in.y;
            T = @(varargin) nuga.calculus.Truncation.taylor(varargin{:});
            J = @(varargin) nuga.calculus.ScalarJet(varargin{:});
            M = nuga.calculus.Truncation.multilinear(3);
            jets = {'taylor', J(T(4), [x, 0.3, -0.2, 0.5, 0.1]), J(T(4), [y, -0.4, 0.7, 0.2, -0.3]);
                'directions', nuga.calculus.ScalarJet.fromRates(x, [0.5, -1]), nuga.calculus.ScalarJet.fromRates(y, [2, 0.25]);
                'multilinear', J(M, [x, 1, .5, -.2, .3, 0, .1, .7]), J(M, [y, .2, 1, .4, -.6, .3, 0, .2])};
            for k = 1:3
                a = jets{k, 2}; b = jets{k, 3};
                r = {a + b, a - 2, 3 - a, a * b, a / b, 2 / b, a ^ 3, a ^ -2, a ^ 0.7, a ^ b, exp(a), log(a), sqrt(a), sin(a), cos(a), tan(a), ...
                    sinh(a), cosh(a), tanh(a), asin(a), acos(a), atan(a), asinh(a), acosh(b + 1), atanh(a), atan2(a, b), abs(-a)};
                tc.check(c, jets{k, 1}, cellfun(@(q) q.Coefficients, r, 'UniformOutput', false), 1e-13);
            end
        end

        function operators(tc, c)
            %OPERATORS The derivatives of functions of multivectors.
            D = nuga.calculus.Operators;
            metric = c.in.metric;
            n = size(metric, 1);
            ga = nuga.algebra.GeometricAlgebra.fromMetric(metric);
            m = @(name) ga.multivector(c.in.(name));
            X = m('X'); A = m('A'); B = m('B'); C = m('C'); v = m('v'); a = m('a'); b = m('b');
            f = @(x) x * C * x.reverse() + exp(x) * 0.5;
            h = @(x) x * x * C + lcp(op(x, C), x) * 2;
            q = @(x) scalarPart(x * x) + x.coefficient(1) * x.coefficient([1, 2]);
            k = @(x) sp(x, x) * x + op(x, C);
            same = @(name, actual, t) tc.check(c, name, actual, t);
            t = 1e-11;
            same('diff_f', D.differential(f, X, A), t);
            same('diff_h', D.differential(h, X, A), t);
            same('diff_q', D.differential(q, X, A), t);
            same('higher', D.higherDifferential(f, X, A, 3), t);
            same('mixed', D.mixedDifferential(h, X, {A, B, C}), t);
            same('second', D.secondDifferential(f, X, A, B), t);
            same('inverse', D.differential(@(x) inverse(x), X, A), 1e-9);
            same('sin', D.differential(@(x) sin(x), X, A), t);
            same('cosh', D.secondDifferential(@(x) cosh(x), X, A, B), t);
            same('power', D.differential(@(x) x ^ 4, X, A), t);
            same('enorm', D.differential(@(x) enorm(x), X, A), t);
            same('dual', D.differential(@(x) x.edual() * x, X, A), t);
            same('jacobian', D.jacobian(h, X, 'Grades', [1, 2]), t);
            same('jacobian_part', D.jacobian(k, v, 'Grades', 1, 'OutputGrades', 2), t);
            images = @(x) [{v + x.grade(1), a}, repmat({b}, 1, n - 2)];
            same('outermorphism', D.differential(@(x) nuga.calculus.MultivectorJet.outermorphism(images(x), C), A, B), t);
            same('derivative_e', D.derivative(h, X, 'Pairing', 'euclidean'), t);
            same('simplicial_e', D.simplicialDerivative(@(p, r) op(p, r) * C, {a, b}, 'Pairing', 'euclidean'), t);
            for product = {'gp', 'op', 'lcp', 'rcp', 'fdp', 'hip', 'cp', 'acp', 'egp', 'elcp', 'ercp', 'efdp', 'ehip', 'ecp', 'eacp'}
                same(['p_' product{1}], D.differential(@(x) feval(product{1}, x, x.reverse() * C), X, A), t);
            end
            if ~isfield(c.out, 'derivative')
                tc.checkError(@() D.derivative(h, X), 'degenerate metric');
                return;
            end
            t = 1e-10;
            same('derivative', D.derivative(h, X), t);
            same('derivative_1', D.derivative(h, X, 'Grades', 1), t);
            same('derivative_right', D.derivative(h, X, 'Grades', [0, 2], 'Side', 'right'), t);
            same('within', D.derivative(h, X, 'Grades', 1, 'Within', op(a, b)), t);
            same('vector_derivative', D.vectorDerivative(k, v), t);
            same('gradient', D.gradient(q, v), t);
            same('divergence', D.divergence(k, v), t);
            same('curl', D.curl(k, v), t);
            same('laplacian', D.laplacian(k, v), t);
            same('laplacian_q', D.laplacian(q, v), t);
            same('adjoint', D.adjoint(h, X, B), t);
            same('adjoint_q', D.adjoint(q, X, B), t);
            same('simplicial', D.simplicialDerivative(@(p, r) op(p, r) * C, {a, b}), t);
            same('versor_map', D.differential(@(x) nuga.calculus.MultivectorJet.versorMap(exp(x), C), op(a, b), op(v, a)), t);
            same('norm', D.differential(@(x) norm(x), v, a), t);
        end

        function surface(tc, c)
            %SURFACE The tangent space, the derivatives and the curvature at a point of a surface.
            at = c.in.at;
            euclid = any(strcmp(c.name, {'surface_torus', 'surface_ellipsoid'}));
            signs = [1, 1, 1, -1];
            if euclid, signs = signs(1:3); end
            ga = nuga.algebra.GeometricAlgebra.fromMetric(diag(signs));
            n = numel(signs);
            e = @(i) ga.basisVector(i);
            V = nuga.calculus.VectorManifold;
            x = @(i) @(p) p.coefficient(i);
            x1 = x(1); x2 = x(2); x3 = x(3); xn = x(n);
            switch c.name
                case 'surface_torus'
                    s = V.fromParametrization(@(s, t) (2 + 0.5 * cos(t)) * (cos(s) * e(1) + sin(s) * e(2)) + 0.5 * sin(t) * e(3), 2);
                case 'surface_surface4'
                    s = V.fromParametrization(@(s, t) cosh(t) * e(1) + s * t * e(2) + sin(s) * e(3) + 0.3 * s * s * e(4), 2);
                case 'surface_ellipsoid'
                    s = V.fromEquations(@(p) x1(p) ^ 2 + 2 * x2(p) ^ 2 + 0.5 * x3(p) ^ 2);
                case 'surface_hyper'
                    s = V.fromEquations(@(p) sp(p, p));
                case 'surface_pair'
                    s = V.fromEquations(@(p) {sp(p, p), x1(p) * x2(p) + x3(p)});
            end
            if any(strcmp(c.name, {'surface_torus', 'surface_surface4'}))
                p = s.at(at(1), at(2));
            else
                p = s.at(ga.vector(at));
            end
            a = p.project(ga.vector(c.in.directions(1, :)));
            b = p.project(ga.vector(c.in.directions(2, :)));
            fixed = [1, 2, 0.5, 0.3];
            fixed = ga.vector(fixed(1:n));
            field = @(q) q * x2(q) + op(q, fixed) + x1(q) ^ 2;
            f = @(q) x1(q) * x2(q) + sin(xn(q));
            same = @(name, actual) tc.check(c, name, actual, 1e-11);
            same('a', a);
            same('blade', p.TangentBlade);
            same('second_form', p.secondFundamentalForm(a, b));
            same('shape_bivector', p.shapeBivector(a));
            same('mean_vector', p.MeanCurvatureVector);
            same('curvature_bivector', p.curvatureBivector(a, b));
            same('sectional', p.sectionalCurvature(a, b));
            same('ricci', p.ricciCurvature(a, b));
            same('scalar', p.scalarCurvature());
            same('directional', p.directionalDerivative(field, a));
            same('covariant', p.directionalDerivative(field, a, 'Covariant', true));
            same('vector_derivative', p.vectorDerivative(field));
            same('gradient', p.gradient(f));
            same('divergence', p.divergence(field));
            same('curl', p.curl(field));
            same('laplacian_scalar', p.laplacian(f));
            same('laplacian_vector', p.laplacian(@(q) 2 * q + sp(q, q) * q));
            if isfield(c.out, 'normal')
                same('normal', p.Normal);
                same('shape_operator', p.shapeOperator(a));
                same('mean', p.meanCurvature());
            end
            if isfield(c.out, 'principal')
                same('principal', p.principalCurvatures());
            end
            if isfield(c.out, 'gram')
                g = @(s, t) sin(s) * t + s * s;
                same('gram', p.GramMatrix);
                same('reciprocal', p.ReciprocalVectors);
                same('c_laplacian', p.laplacian(g, 'OfCoordinates', true));
                same('c_gradient', p.gradient(g, 'OfCoordinates', true));
            end
        end
    end
end
