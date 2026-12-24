classdef AlgebraTest < NewModulesTestCase
    %ALGEBRATEST Sparse multivectors, maps, frames and conformal space of nuga.algebra.

    methods (TestClassSetup)
        function load(tc)
            tc.loadReference();
        end
    end

    methods (Test)
        function productsLikePython(tc)
            names = {'gp', 'op', 'lcp', 'rcp', 'fdp', 'hip', 'cp', 'acp', 'egp', 'elcp', 'ercp', 'efdp', 'ehip', 'ecp', 'eacp'};
            for c = tc.cases('algebra_products')
                x = c{1}.in; r = c{1}.out; id = c{1}.id;
                ga = nuga.algebra.GeometricAlgebra.fromMetric(x.metric);
                A = ga.multivector(x.a); B = ga.multivector(x.b);
                for name = names
                    tc.close(toArray(feval(name{1}, A, B)), r.(name{1}), 1e-13, [id ' ' name{1}]);
                end
                tc.close(A.sp(B), r.sp, 1e-13, 'sp');
                tc.close(A.esp(B), r.esp, 1e-13, 'esp');
                tc.close(A.normSquared(), r.norm_squared, 1e-13, 'normSquared');
                tc.close(A.enorm(), r.enorm, 1e-14, 'enorm');
                tc.close(A.gradeInvolution().toArray(), r.involution, 0, 'involution');
                tc.close(A.cliffordConjugate().toArray(), r.conjugate, 0, 'conjugate');
                tc.close(A.evenPart().toArray(), r.even, 0, 'even');
                tc.close(A.grade(2).toArray(), r.grade2, 0, 'grade2');
                tc.close(A.edual().toArray(), r.edual, 1e-14, 'edual');
                tc.sameOrError(@() A.dual(), r.dual, 1e-12, [id ' dual']);
                tc.sameOrError(@() A.undual(), r.undual, 1e-12, [id ' undual']);
                tc.sameOrError(@() A.inverse(), r.inverse, 1e-10, [id ' inverse']);
                tc.close(toArray(A ^ 3), r.power, 1e-12, 'power');
                tc.verifyTrue(isClose(A * B, A.cp(B) + A.acp(B)));
            end
        end

        function functionsLikePython(tc)
            for c = tc.cases('algebra_functions')
                x = c{1}.in; r = c{1}.out; id = c{1}.id;
                ga = nuga.algebra.GeometricAlgebra.fromMetric(x.metric);
                n = ga.Dimension;
                B = ga.bivector(x.c); X = ga.multivector(x.x);
                U = ga.vector(x.u); V = ga.vector(x.v);
                f = nuga.algebra.Outermorphism(ga, x.matrix);
                same = @(actual, name) tc.close(actual, r.(name), 1e-11, [id ' ' name]);
                same(toArray(exp(B)), 'exp');
                same(toArray(sin(B)), 'sin');
                same(toArray(cosh(B)), 'cosh');
                same(nuga.algebra.Versor(U * V).apply(X).toArray(), 'sandwich');
                same(nuga.algebra.Reflector(U).apply(X).toArray(), 'reflect');
                same(nuga.algebra.BladeSubspace(U ^ V).project(X).toArray(), 'project');
                same(toArray(f * X), 'outermorphism');
                same(f.determinant(), 'determinant');
                same(f.compoundMatrix(2), 'compound');
                same(U.leftProductMatrix('gp', n), 'left_matrix');
                same(U.rightProductMatrix('lcp', n), 'right_matrix');
            end
        end

        function framesLikePython(tc)
            ga = nuga.algebra.GeometricAlgebra.euclidean(4);
            F = @(M) nuga.algebra.VectorFrame.fromMatrix(ga, M);
            for c = tc.cases('algebra_frames')
                x = c{1}.in; r = c{1}.out; id = c{1}.id;
                same = @(actual, name) tc.close(actual, r.(name), 1e-12, [id ' ' name]);
                f = F(x.frame); g = f.gramSchmidt(); q = ga.vectors(x.q);
                R = 'nuga.algebra.Rotor.';
                same(f.gramMatrix(), 'gram');
                same(f.euclideanAngles(), 'angles');
                same(f.reciprocal().toMatrix(), 'reciprocal');
                same(g.curvatures(), 'curvatures');
                same(g.darbouxBivector().toSkewMatrix(), 'darboux');
                same(g.directions().toVector(), 'directions');
                start = F(x.q);
                same(start.rotorsTo(F(x.qt)).mapVectors(x.q), 'frame_image');
                same(feval([R 'fromTwoVectors'], q.column(1), q.column(2)).toMatrix(), 'two_vectors');
                same(feval([R 'fromTwoVectors'], q.column(1), q.column(2), q.column(3)).toMatrix(), 'two_vectors_fixed');
                same(feval([R 'givens'], ga, 1, 3, x.angle).toMatrix(), 'givens');
                same(nuga.algebra.ScalingRotor.fromVectorsPair(ga.vector(x.x), ga.vector(x.target(:, 1))).toMatrix(), 'scaling_rotor');
                normal = nuga.algebra.euclideanUnitNormal(q);
                same(abs(normal.toVector()), 'normal');
            end
        end

        function bivectorsLikePython(tc)
            ga = nuga.algebra.GeometricAlgebra.euclidean(4);
            for c = tc.cases('algebra_bivectors')
                x = c{1}.in; r = c{1}.out;
                B = ga.bivector(x.c);
                planes = nuga.algebra.BivectorAlgorithms.invariantPlanes(B);
                tc.close(sort([planes.W]), r.sizes, 1e-12, 'sizes');
                tc.close(nuga.algebra.BivectorAlgorithms.exp4D(B).toArray(), r.exp4, 1e-13, 'exp4');
                tc.close(nuga.algebra.BivectorAlgorithms.clusteringIndex(B), r.index, 1e-12, 'index');
                b = nuga.EuclideanQuadraticSpace.euclidean(4).bivectorFromCoefficientsMatrix(x.c);
                tc.close(nuga.algebra.Convert.fromBivector(b).toArray(), r.from_bivector, 1e-15, 'fromBivector');
                [T, Q] = nuga.algebra.BivectorAlgorithms.tridiagonalize(B);
                tc.verifyTrue(nuga.algebra.BivectorAlgorithms.isNearTridiagonal(T));
                tc.verifyFalse(nuga.algebra.BivectorAlgorithms.isNearTridiagonal(B));
                tc.verifyTrue(isClose(nuga.algebra.Outermorphism(ga, Q) * T, B, 1e-12, 1e-12));
                % A rotated bivector is found again
                turned = nuga.algebra.Rotor.fromBivector(ga.bivector(x.d)) * B;
                s = nuga.algebra.BivectorAlgorithms.align4D(B, turned * 2.5);
                tc.verifyTrue(isClose(s * B, turned, 1e-10, 1e-10));
            end
            tc.verifyError(@() nuga.algebra.BivectorAlgorithms.align4D(ga.bladeTerm([1 2]), B), 'nuga:ValueError');
        end

        function conformalLikePython(tc)
            cga = nuga.algebra.ConformalSpace(3);
            for c = tc.cases('algebra_conformal')
                x = c{1}.in; r = c{1}.out; id = c{1}.id;
                same = @(actual, name) tc.close(actual, r.(name), 1e-10, [id ' ' name]);
                p = x.pts.';
                s = cga.sphere(p(:, 1), x.r2);
                through = cga.toIpns(cga.roundThrough(p));
                plane = cga.toIpns(cga.flatThrough(p(:, 1:3)));
                same(cga.point(p(:, 1)).toArray(5), 'point');
                same(s.toArray(5), 'sphere');
                same(cga.center(s), 'center');
                same(cga.squaredRadius(s), 'squared_radius');
                same(cga.center(through), 'through_center');
                same(cga.squaredRadius(through), 'through_radius');
                same(abs(cga.distanceFromOrigin(plane)), 'plane_distance');
                same(cga.squaredDistance(cga.point(p(:, 1)), cga.point(p(:, 2))), 'distance');
                % All points lie on the sphere, and all differences of points in the plane
                P = cga.point(p);
                tc.verifyLessThan(max(abs(P.sp(through)) ./ through.enorm()), 1e-13);
                tc.close(cga.center(P), p, 1e-14, 'many points');
                tc.close(toArray(cga.flat(p(:, 1), cga.Algebra.vectors(p(:, 2:3) - p(:, 1)).column(1)), 5), ...
                    toArray(cga.flatThrough(p(:, 1:2)), 5), 1e-13, 'flat');
            end
        end

        function basisSpecsLikePython(tc)
            for c = tc.cases('specs_text')
                x = c{1}.in; r = c{1}.out;
                specs = struct('cga', nuga.QuadraticSpaceBasisSpecs.cga(x.n), 'orthogonal', nuga.QuadraticSpaceBasisSpecs.cga(x.n, true), ...
                    'vga', nuga.QuadraticSpaceBasisSpecs.vga(x.n));
                X = nuga.algebra.GeometricAlgebra.euclidean(x.n).multivector(x.x);
                for name = fieldnames(specs).'
                    tc.verifyEqual(specs.(name{1}).toText(X, 1e-12), r.(name{1}).text);
                    tc.verifyEqual(specs.(name{1}).toLatex(X, 1e-12), r.(name{1}).latex);
                end
            end
            s = nuga.QuadraticSpaceBasisSpecs.vga(3);
            tc.verifyEqual(s.toText(2.5), '2.5<>');
            tc.verifyEqual(s.toText(0), '0');
            tc.verifyEqual(s.toLatex(s.Space.vector([0; -1e-10; 0])), '-1\times10^{-10} \boldsymbol{e}_{2}');
        end

        function manyMultivectorsAtOnce(tc)
            % An object with N columns gives the same results as N objects, for each kind of metric.
            rng = RandStream('mt19937ar', 'Seed', 1);
            metrics = {eye(4), diag([1 2 -1 0]), [2 1 0 0; 1 0 1 0; 0 1 -1 0.5; 0 0 0.5 1]};
            for m = 1:3
                ga = nuga.algebra.GeometricAlgebra.fromMetric(metrics{m});
                A = ga.multivector(randn(rng, 16, 5)); B = ga.multivector(randn(rng, 16, 5));
                E = ga.bivector([0 1 0 0; -1 0 2 0; 0 -2 0 .5; 0 0 -.5 0]) * [0 .1 .2 .3 .4];
                for name = {'gp', 'op', 'lcp', 'rcp', 'fdp', 'hip', 'cp', 'acp', 'plus', 'minus'}
                    both = feval(name{1}, A, B);
                    left = feval(name{1}, A.column(2), B);
                    for k = 1:5
                        tc.verifyTrue(isClose(both.column(k), feval(name{1}, A.column(k), B.column(k))), name{1});
                        tc.verifyTrue(isClose(left.column(k), feval(name{1}, A.column(2), B.column(k))), name{1});
                    end
                end
                X = exp(E); Y = A.inverse();
                for k = 1:5
                    tc.verifyTrue(isClose(X.column(k), exp(E.column(k)), 1e-13, 1e-13));
                    tc.verifyTrue(isClose(Y.column(k), A.column(k).inverse(), 1e-9, 1e-9));
                end
            end
        end

        function largeAndOpenDimensions(tc)
            ga = nuga.algebra.GeometricAlgebra(1, 1);          % e1^2 = -1, e2^2 = 0, all others +1
            tc.verifyEqual(ga.square([1 2 3 64]), [-1 0 1 1]);
            a = ga.vectors(randn(RandStream('mt19937ar', 'Seed', 2), 64, 1));
            b = ga.basisVector(64) + 2 * ga.basisVector(1);
            tc.verifyTrue(isClose(a * b, a.sp(b) + (a ^ b), 1e-14, 1e-14));
            tc.verifyTrue(isClose(b * b, ga.scalar(1 - 4)));
            tc.verifyEqual(grades(a ^ b), 2);
            tc.verifyTrue(isZero(ga.basisVector(2) * ga.basisVector(2)));
            tc.verifyError(@() ga.basisVector(65), 'nuga:IndexError');
            tc.verifyError(@() ga.pseudoscalar(), 'nuga:ValueError');
            tc.verifyEqual(ga.bladeTerm([64 3]).toString(), '-1 e(3,64)');
            tc.verifyTrue(ga.bladeTerm([3 3]).isZero());
        end

        function rulesOfTheProducts(tc)
            rng = RandStream('mt19937ar', 'Seed', 3);
            ga = nuga.algebra.GeometricAlgebra.fromMetric([1 .5 0; .5 -1 .2; 0 .2 .3]);
            A = ga.randomMultivector(rng); B = ga.randomMultivector(rng); C = ga.randomMultivector(rng);
            near = @(x, y) tc.verifyTrue(isClose(x, y, 1e-12, 1e-12));
            near((A * B) * C, A * (B * C));
            near((A ^ B) ^ C, A ^ (B ^ C));
            near(~(A * B), ~B * ~A);
            near((A ^ B) | C, A | (B | C));
            near(A.dual().undual(), A);
            near(A.edual().eundual(), A);
            near(2 * A - A / 2, 1.5 * A);
            near(1 - A, -(A - 1));
            near(A ^ 2, A * A);
            near(A ^ -1, A.inverse());
            near(A' , A.reverse());
            tc.verifyTrue(A == A && A ~= B && ga.scalar(2) == 2);
            tc.verifyError(@() A * nuga.algebra.GeometricAlgebra.euclidean(3).scalar(1), 'nuga:ValueError');
            null = nuga.algebra.GeometricAlgebra.fromSignature(1, 1).vector(1, 1);
            tc.verifyError(@() null.inverse(), 'nuga:ValueError');
            tc.verifyError(@() null.normalized(), 'nuga:ValueError');
        end

        function bladesAndVersors(tc)
            rng = RandStream('mt19937ar', 'Seed', 4);
            space = nuga.CanonicalQuadraticSpace.canonical([1; 1; 1; -1; 1]);
            ga = nuga.algebra.GeometricAlgebra.fromSpace(space);
            C = 'nuga.algebra.Convert.';
            for k = 0:5
                X = ga.randomBlade(rng, k);
                tc.verifyTrue(X.isBlade());
                s = feval([C 'toSubspace'], X, space);
                tc.verifyTrue(isClose(feval([C 'fromSubspace'], s), X, 1e-10, 1e-10));
                [c, B] = feval([C 'bladeFactors'], X);
                tc.verifyTrue(isClose(feval([C 'bladeFromColumns'], ga, B, c), X, 1e-12, 1e-12));
            end
            tc.verifyFalse(isBlade(ga.bladeTerm([1 2]) + ga.bladeTerm([3 4])));
            tc.verifyError(@() feval([C 'bladeFactors'], ga.bladeTerm([1 2]) + ga.bladeTerm([3 4])), 'nuga:ValueError');
            b = space.randomBivector(rng);
            B = feval([C 'fromBivector'], b);
            tc.close(feval([C 'toBivector'], B, space).CoefficientsMatrix, b.CoefficientsMatrix, 1e-15, 'bivector');
            s = space.similitudeFromBivector(b, 2.0);
            V = feval([C 'fromSimilitude'], s);
            tc.verifyTrue(V.isVersor());
            tc.verifyFalse(isVersor(V + 1));
            M = s.getIsometryMatrix();
            tc.close(nuga.algebra.Versor(V).toMatrix(), M, 1e-9, 'versor matrix');
            tc.close(nuga.algebra.Rotor.fromBivector(B).toMatrix(), M, 1e-9, 'rotor matrix');
            tc.close(nuga.algebra.Versor.fromMatrix(ga, M).toMatrix(), M, 1e-9, 'fromMatrix');
            tc.close(feval([C 'toSimilitude'], V, space, 2.0).getSimilarityMatrix(), s.getSimilarityMatrix(), 1e-9, 'similitude');
        end

        function mapsAndFrames(tc)
            rng = RandStream('mt19937ar', 'Seed', 7);
            ga = nuga.algebra.GeometricAlgebra.euclidean(4);
            X = ga.multivector(randn(rng, 16, 3));
            f = nuga.algebra.Outermorphism(ga, randn(rng, 4)); g = nuga.algebra.Outermorphism(ga, randn(rng, 4));
            near = @(a, b) tc.verifyTrue(isClose(a, b, 1e-11, 1e-11));
            near((f * g) * X, f * (g * X));
            near((f * g) * X, nuga.algebra.Outermorphism(ga, f.Matrix * g.Matrix) * X);
            tc.close(f.toMultivectorMatrix() * X.toArray(), toArray(f * X), 1e-12, 'multivector matrix');
            tc.verifyTrue(f.isGradePreserving());
            tc.verifyEqual(numel(intermediate(f * g, X)), 3);
            near(f.transpose().transpose() * X, f * X);
            [Q, R] = nuga.algebra.householderQr(f);
            tc.close(Q.toMatrix() * R.Matrix, f.Matrix, 1e-13, 'QR');
            tc.verifyTrue(istriu(R.Matrix) && all(diag(R.Matrix) >= 0));
            id = nuga.algebra.LinearMap.identity(ga);
            near(id * X, X);
            h = nuga.algebra.LinearMap.fromImages(ga, {1, [1 2]}, nuga.algebra.Multivector.stack({ga.scalar(2), ga.basisVector(3)}));
            near(h * (ga.basisVector(1) + 5 * ga.bladeTerm([1 2]) + ga.basisVector(4)), 2 + 5 * ga.basisVector(3));
            % N rotors in one object, and vectors that are equal or opposite
            a = ga.vectors([eye(4), eye(4), eye(4)]); b = ga.vectors([randn(rng, 4), eye(4), -eye(4)]);
            r = nuga.algebra.Rotor.fromTwoVectors(a, b);
            tc.verifyTrue(r.isValid());
            tc.close(toVector(r * a), b.enormalized().toVector(), 1e-14, 'directions');
            [angle, plane] = r.angleAndPlane();
            near(nuga.algebra.Rotor.fromAngle(angle(1:4), plane.column(1:4)).Multivector, r.Multivector.column(1:4));
            s = nuga.algebra.MapSequence({r.inverse()}).toVersor();
            near(s * (r * a), a);
            near(nuga.algebra.ScalingRotor.fromVectorsPair(a, b) * a, b);
            tc.close(nuga.algebra.Rotor.identity(ga).withScaling(4.0).rotor().toMatrix(), eye(4), 1e-15, 'rotor');
            p = nuga.algebra.Projector(ga.bladeTerm([1 2]));
            tc.close(p.toMatrix(), diag([1 1 0 0]), 1e-15, 'projector');
            u = nuga.algebra.BladeSubspace(ga.bladeTerm([1 2]));
            tc.verifyEqual(u.contains(ga.basisVector(1:3)), [true true false]);
            near(u.reflect(ga.vector(1, 2, 3, 4)), ga.vector(1, 2, -3, -4));
            near(u.project(X) + u.reject(X), X);
        end

        function quadraticForms(tc)
            q = nuga.algebra.QuadraticForm([1 2 0; 2 1 0; 0 0 0]);
            tc.verifyEqual(q.Signature, [1 1 1]);
            tc.verifyTrue(q.IsDegenerate && ~q.IsDiagonal && ~q.IsEuclidean);
            u = [1 0; 0 1; 1 1];
            tc.close(q.bilinearForm(u, u), sum(u .* (q.Metric * u)), 0, 'bilinear');
            tc.close(q.gramMatrix(u), [1 2; 2 1], 1e-15, 'gram');
            tc.close(q.reciprocalFrame(u).' * q.Metric * u, eye(2), 1e-14, 'reciprocal');
            m = nuga.algebra.QuadraticForm.minkowski(4);
            tc.verifyTrue(m.IsMinkowski);
            tc.verifyEqual(m.isNullVector([1 1; 0 0; 0 0; 1 0]), [true false]);
            tc.verifyTrue(nuga.algebra.QuadraticForm.euclidean(3) == nuga.algebra.QuadraticForm(eye(3)));
            tc.verifyError(@() nuga.algebra.QuadraticForm([1 2; 3 4]), 'nuga:ValueError');
            tc.verifyError(@() nuga.algebra.QuadraticForm.galilean(0), 'nuga:ValueError');
        end
    end

    methods
        function sameOrError(tc, f, expected, tolerance, label)
            %SAMEORERROR Compare with a recorded array, or check that the function fails like NuGApy did.
            if isstruct(expected)
                tc.verifyError(f, 'nuga:ValueError', label);
            else
                tc.close(toArray(f()), expected, tolerance, label);
            end
        end
    end
end
