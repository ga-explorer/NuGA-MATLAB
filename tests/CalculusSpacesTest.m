classdef CalculusSpacesTest < CaseReplayTestCase
    %CALCULUSSPACESTEST The calculus of vectors, bivectors, blades and similitudes against NuGApy.

    methods (Test)
        function likePython(tc)
            tc.replay('calculus_spaces', @(c) tc.space(c));
        end
    end

    methods
        function space(tc, c)
            %SPACE All operations in one space.
            s = tc.spaceOf(c.in.space);
            in = c.in;
            jet = @(q) nuga.calculus.ScalarJet.fromRates(q(1), q(2:end));
            X = @(v, d) nuga.calculus.VectorTangent(s, v, reshape(d, [], numel(v)).');
            Blade = @(varargin) nuga.calculus.SubspaceTangent.fromVectors(varargin{:});
            x = arrayfun(@(i) X(in.v(i, :).', in.dv(i, :, :)), 1:8, 'UniformOutput', false);
            b = arrayfun(@(i) nuga.calculus.BivectorTangent(s.bivector(squeeze(in.c(i, :, :))), permute(in.dc(i, :, :, :), [3 4 2 1])), 1:2, 'UniformOutput', false);
            js = jet(in.s); jw = jet(in.w); m = in.a; v = in.v.';
            A = Blade(x(1:2), jw); B = Blade(x(3:4), js); T = Blade(x(5:7), 1.5);
            N = Blade({X(in.near(1, :).', in.dv(3, :, :)), X(in.near(2, :).', in.dv(4, :, :))}, jw);
            L = x{8}.toSubspace();
            H = nuga.calculus.SimilitudeTangent.fromNormals(x(1:2), js);
            E = exp(b{1});
            S = E.withScalingFactor(js);
            G = nuga.calculus.Geodesics; Z = nuga.calculus.Sensitivity; D = nuga.calculus.SpaceOperators;
            r = {'x_plus', @() x{1} + x{2}; 'x_minus', @() x{1} - v(:, 2); 'x_times', @() x{1} * js; 'x_divide', @() x{1} / js
                'x_inner', @() x{1}.innerProduct(x{2}); 'x_norm', @() norm(x{1}); 'x_dot', @() dot(x{1}, x{2})
                'x_wedge', @() x{1}.outerProduct(x{2}); 'x_map', @() m * x{1}
                'b_plus', @() b{1} + b{2}; 'b_minus', @() b{1} - b{2}; 'b_times', @() b{1} * js; 'b_map', @() b{1}.mapUsing(m)
                'b_commutator', @() b{1}.commutator(b{2}); 'b_inner', @() b{1}.innerProduct(b{2}); 'b_magnitude', @() b{1}.magnitude()
                'b_apply', @() b{1}.applyMatrix(x{1}); 'b_left', @() b{1}.leftContractionWithVector(x{1}); 'b_exp', @() E; 'b_cayley', @() b{1}.cayley()
                'a', @() A; 'a_times', @() A * js; 'a_divide', @() A / js; 'a_weight', @() A.withWeight(js); 'a_reverse', @() A.gaReverse()
                't_involution', @() T.gaGradeInvolution(); 't_conjugate', @() T.gaCliffordConjugate(); 'a_inverse', @() A.gaInverse()
                'a_inner', @() A.innerProduct(B); 'a_magnitude', @() A.magnitude(); 'a_unit', @() A.divideByMagnitude(); 'a_squared', @() A.squared()
                'l_vector', @() L.toVector(); 'a_bivector', @() A.toBivector(); 'a_op_l', @() A.gaOp(L); 'a_op_x', @() A.gaOp(x{6})
                'a_op_b', @() A.gaOp(B); 'a_op_t', @() A.gaOp(T); 'l_lc_t', @() L.leftContraction(T); 'a_lc_t', @() A.leftContraction(T)
                'a_lc_b', @() A.leftContraction(B); 't_lc_a', @() T.leftContraction(A); 't_rc_a', @() T.rightContraction(A)
                't_rc_l', @() T.rightContraction(L); 'a_fdp_t', @() A.symmetricInnerProduct(T)
                'x_lc_t', @() T.vectorLeftContraction(x{1}); 't_rc_x', @() T.vectorRightContraction(x{1})
                'a_undual', @() A.gaUndual(); 'a_dual', @() A.gaDual(); 'a_hodge', @() A.hodgeDual(); 'a_unhodge', @() A.hodgeUndual(); 'a_complement', @() A.complement(js)
                'a_map', @() A.mapUsing(m); 'project', @() A.projectVector(x{5}); 'reject', @() A.rejectVector(x{5}); 'reflect', @() A.reflectVector(x{5})
                'project_l', @() T.projectSubspace(A); 'reject_l', @() L.rejectSubspace(A); 'reflect_a', @() B.reflectSubspace(A)
                'reflect_oi', @() T.opnsReflectInIpnsSubspace(A); 'reflect_io', @() T.ipnsReflectInOpnsSubspace(A); 'reflect_ii', @() T.ipnsReflectInIpnsSubspace(L)
                'mirror', @() A.reflectInHyperPlane(x{6}); 'flatten', @() A.projectOnHyperPlane(x{6})
                'l_plus', @() L + x{4}.toSubspace(); 't_minus', @() T - Blade(x(2:4), jw); 'a_plus_own', @() A + A * js; 'a_plus_b', @() A + N
                'join', @() tc.oriented(A.join(L)); 'meet', @() tc.oriented(T.meet(Blade(x(2:4)))); 'join_fails', @() A.join(A.Value)
                'angles', @() A.getPrincipalAngles(N); 'distance', @() A.getGeodesicDistance(N); 'slerp', @() A.slerp(N, jet([0.3, 0.2, -1]))
                'mean', @() A.getKarcherMean({N}, 200)
                's', @() S; 'h', @() H; 's_compose', @() S * H; 's_inverse', @() S.getInverse(); 's_conjugate', @() S.mapSimilitude(H)
                's_log', @() S.getLogarithmBivector(); 's_vector', @() S.mapVector(x{3}); 's_blade', @() H.mapSubspace(A); 's_bivector', @() S.mapBivector(b{2}); 's_factor', @() S.ScalingFactor
                'tangent', @() G.tangentBivector(A, b{2}); 'log', @() G.logarithm(A, N); 'exp', @() G.exponential(A, b{2})
                'transport', @() G.parallelTransport(A, b{1}, b{2}); 'curvature', @() G.sectionalCurvature(A, b{1}, b{2})
                'curvature_plain', @() G.sectionalCurvature(A.Value, b{1}.Value, b{2}.Value); 'log_plain', @() G.logarithm(A.Value, N.Value)
                'exp_adjoint', @() Z.exponentialAdjoint(b{1}.Value, m); 'log_adjoint', @() Z.logarithmAdjoint(E.Value, m)
                'exp_condition', @() Z.exponentialCondition(b{1}.Value); 'log_condition', @() Z.logarithmCondition(E.Value)};
            for i = 1:size(r, 1), tc.checkResult(c, r{i, :}, 1e-9); end
            if isfield(c.out, 'planes')
                planes = b{1}.getInvariantSubspaces();
                [~, order] = sort(cellfun(@(p) -abs(p.Value.Weight), planes));
                tc.check(c, 'planes', cellfun(@(p) p.Weight * p.Value.Weight, planes(order), 'UniformOutput', false), 1e-9);
            end

            x0 = nuga.calculus.SpaceVector(s, v(:, 1));
            bv = b{1}.Value; b2 = b{2}.Value; blade = A.Value; sim = S.Value;
            d1 = reshape(in.dv(1, 1, :), [], 1); d2 = reshape(in.dv(1, 2, :), [], 1);
            ra = A.derivative(); rs = S.derivative(); rb = s.bivector(squeeze(in.dc(1, 1, :, :)));
            w = b2.applyMatrix(v(:, 2));
            fx = @(x) x * x.normSquared() + x.constant(w) * dot(x, v(:, 3));
            fb = @(q) q.commutator(b2) * q.normSquared();
            phi = @(t) t.innerProduct(B.Value) + t.magnitudeSquared();
            psi = @(t) dot(t.mapVector(v(:, 2)), v(:, 3));
            two = @(t, y) dot(t.mapVector(y), v(:, 3));
            g = @(q) dot(q.applyMatrix(v(:, 2)), v(:, 3));
            turned = @(q) mapVector(exp(q), v(:, 2));
            r = {'d_x', @() D.differential(fx, x0, d1); 'd_a', @() D.differential(phi, blade, ra); 'd_s', @() D.differential(psi, sim, rs)
                'd_two', @() D.differential(two, {sim, x0}, {rs, d1})
                'jac_x', @() D.jacobian(fx, x0); 'jac_b', @() D.jacobian(fb, bv); 'jac_s', @() D.jacobian(@(t) t.mapVector(v(:, 2)), sim)
                'grad_x', @() D.gradient(@(x) dot(fx(x), v(:, 4)), x0); 'grad_b', @() D.gradient(g, bv); 'grad_be', @() D.gradient(g, bv, 'Pairing', 'euclidean')
                'grad_a', @() D.gradient(phi, blade); 'grad_s', @() D.gradient(psi, sim); 'grad_two', @() D.gradient(two, {sim, x0})
                'div', @() D.divergence(fx, x0); 'curl', @() D.curl(fx, x0)
                'second_x', @() D.secondDifferential(fx, x0, d1, d2); 'second_b', @() D.secondDifferential(turned, bv, rb)
                'second_a', @() D.secondDifferential(phi, blade, ra); 'second_s', @() D.secondDifferential(psi, sim, rs)
                'fd_a', @() D.finiteDifference(@(t) t.mapUsing(m), blade, ra); 'fd_s', @() D.finiteDifference(@(t) t.compose(H.Value), sim, rs)
                'fd_x', @() D.finiteDifference(@(y) m * y * (y.' * y), x0, d1)};
            for i = 1:size(r, 1), tc.checkResult(c, r{i, :}, 1e-9); end
        end

        function a = oriented(~, a)
            %ORIENTED The blade or its negative, so that its first large coordinate is positive. The orientation of join and meet is free.
            X = nuga.algebra.Convert.fromSubspace(a.Value);
            q = X.toArray();
            q = q(abs(q) > 0.1 * max(abs(q(:))));
            if q(1) < 0, a = -a; end
        end
    end
end
