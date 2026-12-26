classdef GeometryCalculusTest < CaseReplayTestCase
    %GEOMETRYCALCULUSTEST Motions, decoders, and the calculus of the geometric spaces against NuGApy.

    methods (Test)
        function likePython(tc)
            tc.replay('geometry_calculus', @(c) tc.space(c));
        end
    end

    methods
        function space(tc, c)
            %SPACE All functions in one geometric space.
            in = c.in;
            e = nuga.EuclideanQuadraticSpace.euclidean(in.n);
            v = in.v.';
            x = arrayfun(@(i) nuga.calculus.VectorTangent(e, v(:, i), permute(in.dv(i, :, :), [3 2 1])), 1:6, 'UniformOutput', false);
            jets = arrayfun(@(i) nuga.calculus.ScalarJet.fromRates(in.numbers(i), in.number_rates(i, :)), 1:4, 'UniformOutput', false);
            plane = nuga.calculus.SubspaceTangent.fromVectors(x(2:3), jets{4});
            switch in.model
                case 'pga', tc.projective(c, x, v, jets, plane, nuga.geometry.PGaGeometricSpace.create(in.n));
                case 'witt', tc.conformal(c, x, v, jets, plane, nuga.geometry.WittCGaGeometricSpace.create(in.n));
                otherwise, tc.conformal(c, x, v, jets, plane, nuga.geometry.CanonicalCGaGeometricSpace.create(in.n));
            end
        end

        function [first, turn] = motions(tc, c, g, G, x, v, jets)
            %MOTIONS What both models have.
            field = @(f) {f.Linear.', permute(f.Angular, [3 1 2]), f.Scale, f.Special.'};
            motion = @(m) {m.Rotation, m.Translation, m.ScalingFactor};
            velocity = @(q) {q.Linear, q.Angular, q.Scale};
            [d, s, t] = jets{1:3};
            turn = exp(x{4}.outerProduct(x{5}));
            fine = x{3} - x{2} * (dot(x{3}, x{2}) / dot(x{2}, x{2}));
            first = G.translation(x{1}).compose(G.euclideanRotation(turn));
            a = x{2} / norm(x{2}); b = x{3} / norm(x{3});
            q = g.getVelocity(first, 2);
            r = {'translation', @() G.translation(x{1}); 'plane_reflection', @() G.hyperPlaneReflection(x{2}, d)
                'point_reflection', @() G.pointReflection(x{1}); 'rotation', @() G.euclideanRotation(turn)
                'motion', @() motion(g.decodeMotion(first.Value)); 'field', @() field(g.velocityField(first))
                'glide', @() G.glideReflection(a, d, fine); 'bad_glide', @() G.glideReflection(x{2}, d, x{3})
                'align', @() G.motorToAlignPlanes(a, d, b, s)
                'velocity', @() [velocity(q), {q.at(v(:, 4)), q.angularSpeed()}]; 'velocity_body', @() velocity(g.getVelocity(first, 1, true))};
            if c.in.n == 2
                r = [r; {'turn', @() G.euclideanRotationAroundPoint2d(x{1}, t)}];
            elseif c.in.n == 3
                w = g.getVelocity(first);
                r = [r; {'turn', @() G.euclideanRotationAroundAxis3d(x{1}, x{2}, t); 'screw', @() G.screwMotion3d(x{1}, x{2}, t, d)
                    'half_turn', @() G.lineReflection3d(x{1}, x{2}); 'screw_axis', @() {w.angularVelocity(), w.pitch(), w.axisPoint()}}];
            end
            for i = 1:size(r, 1), tc.checkResult(c, r{i, :}, 1e-10); end
            again = g.motionVersor(g.decodeMotion(first.Value));
            A = again.getSimilarityMatrix();
            tc.verifyTrue(norm(A - first.Value.getSimilarityMatrix(), 'fro') <= 1e-7 * norm(A, 'fro'), [c.name ': motionVersor']);
        end

        function projective(tc, c, x, v, jets, plane, g)
            %PROJECTIVE The functions of PGA.
            G = nuga.geometry.PGaCalculus(g, x{1});
            tc.motions(c, g, G, x, v, jets);
            [d, s, ~, w] = jets{:};
            f = G.flat(x{1}, plane, s);
            ideal = g.direction(v(:, 2));
            r = {'point', @() G.point(x{1}, w), 0.1; 'hyper_plane', @() G.hyperPlane(x{2}, d, w), 0.1; 'direction', @() G.direction(x{2}, w), 0.1
                'flat', @() f, 0.1; 'line', @() G.line(x{1}, x{2}, w), 0.1; 'from_points', @() G.flatFromPoints(x{1:3}), 0.1
                'center', @() G.decodeCenter(f, x{4}), 1; 'center_point', @() G.decodeCenter(G.point(x{1}, w)), 1
                'attitude', @() G.decodeAttitude(f), 1; 'decode_point', @() G.decodePoint(G.point(x{1}, w)), 1
                'decode_direction', @() G.decodeDirection(G.direction(x{2}, w)), 0.1; 'decode_plane', @() G.decodeHyperPlane(G.hyperPlane(x{2}, d, w)), 0.1
                'ideal', @() [g.isIdeal(ideal), g.isIdeal(f.Value), g.isIdeal(g.point(v(:, 1)))], 0; 'no_center', @() g.decodeCenter(ideal), 1
                'reflect_flat', @() g.reflection(f.Value), 1; 'reflect_line', @() g.reflection(g.line(v(:, 1), v(:, 2))), 1
                'reflect_ideal', @() g.reflection(ideal), 1; 'plain_attitude', @() g.decodeAttitude(f.Value), 1; 'plain_center', @() g.decodeCenter(f.Value, v(:, 4)), 1};
            if c.in.n == 3
                dm = @(k) cross(x{5}.derivative(k), v(:, 2)) + cross(v(:, 5), x{2}.derivative(k));
                m = nuga.calculus.VectorTangent(x{2}.Space, cross(v(:, 5), v(:, 2)), [dm(1), dm(2)]);
                r = [r; {'plucker', @() G.lineFromPlucker(x{2}, m, w), 0.1; 'decode_line', @() G.decodeLine3d(G.line(x{1}, x{2}, w)), 1}];
            end
            for i = 1:size(r, 1), tc.checkResult(c, r{i, 1:2}, r{i, 3} * 1e-9); end
        end

        function conformal(tc, c, x, v, jets, plane, g)
            %CONFORMAL The functions of CGA.
            G = nuga.geometry.CGaCalculus(g, x{1});
            [first, turn] = tc.motions(c, g, G, x, v, jets);
            field = @(f) {f.Linear.', permute(f.Angular, [3 1 2]), f.Scale, f.Special.'};
            motion = @(m) {m.Rotation, m.Translation, m.ScalingFactor};
            [d, s, t, w] = jets{:};
            straight = x{2}.toSubspace();
            f = G.opnsFlat(x{1}, plane, s);
            circle = G.opnsRound(x{1}, plane, d, w);
            pair = G.opnsRound(x{1}, straight, s, w);
            r = {'transversion', @() G.transversion(x{2}), 0.1; 'scaling', @() G.scaling(x{1}, s), 0.1
                'inversion', @() G.sphericalInversion(x{1}, s), 1e3    % the normal of a small sphere far away is nearly null
                'similitude', @() G.euclideanSimilitude(turn.withScalingFactor(s)), 0.1; 'vectors_turn', @() G.euclideanRotationFromPlaneAngle(x{2}, x{3}, t), 0.1
                'scale_field', @() field(g.velocityField(G.scaling(x{1}, s).compose(first))), 1
                'scale_motion', @() motion(g.decodeMotion(g.scaling(v(:, 1), 1.4).compose(first.Value))), 1
                'no_motion', @() g.decodeMotion(g.transversion(v(:, 2))), 1; 'point', @() G.point(x{1}, w), 0.1
                'hyper_plane', @() G.ipnsHyperPlane(x{2}, d, w), 0.1; 'sphere', @() G.ipnsHyperSphere(x{1}, s, w), 0.1
                'direction', @() G.opnsDirection(plane, s), 0.1; 'flat', @() f, 0.1; 'round', @() circle, 0.1; 'pair', @() pair, 0.1
                'flat_points', @() G.opnsFlatFromPoints(x{2:4}), 1; 'round_points', @() G.opnsRealRound(x{2:4}), 1; 'pair_points', @() G.opnsRealRound(x{2:3}), 1
                'flat_center', @() G.decodeOpnsFlatCenter(f, x{4}), 1; 'flat_attitude', @() G.decodeOpnsFlatVgaAttitude(f), 1
                'round_center', @() G.decodeOpnsRoundCenterAndSquaredRadius(circle), 1; 'round_attitude', @() G.decodeOpnsRoundVgaAttitude(circle), 1
                'decode_sphere', @() G.decodeIpnsHyperSphereCenterAndSquaredRadius(G.ipnsHyperSphere(x{1}, s, w)), 1
                'flat_distance', @() G.opnsFlatDistanceToPoint(G.opnsFlat(x{1}, straight, s), x{4}), 1
                'round_distance', @() G.opnsRoundDistanceToPoint(circle, x{4}), 1; 'pair_distance', @() G.opnsRoundDistanceToPoint(pair, x{4}), 1};
            if c.in.n == 2
                r = [r; {'turn_origin', @() G.euclideanRotation2d(t), 0.1}];
            elseif c.in.n == 3
                r = [r; {'turn_origin', @() G.euclideanRotation3d(x{2}, t), 0.1}];
            end
            for i = 1:size(r, 1), tc.checkResult(c, r{i, 1:2}, r{i, 3} * 1e-9); end
        end
    end
end
