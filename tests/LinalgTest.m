classdef LinalgTest < NewModulesTestCase
    %LINALGTEST Quaternions, dual quaternions and directed maps of nuga.linalg.

    methods (TestClassSetup)
        function load(tc)
            tc.loadReference();
        end
    end

    methods (Test)
        function mapsLikePython(tc)
            for c = tc.cases('linalg_maps')
                x = c{1}.in; r = c{1}.out; id = c{1}.id;
                rot = nuga.linalg.PlanarRotation.fromSpanningVectors(x.a, x.b);
                tc.close(nuga.linalg.angleBetween(x.a, x.b), r.angle, 1e-13, [id ' angle']);
                tc.close(rot.toMatrix(), r.rotation, 1e-13, [id ' rotation']);
                tc.close(rot.withAngle(1.2).apply(x.x), r.apply, 1e-13, [id ' apply']);
                tc.close(rot.project(x.x), r.project, 1e-13, [id ' project']);
                tc.close(rot.reflections().toMatrix(), r.reflections, 1e-13, [id ' reflections']);
                tc.close(nuga.linalg.DirectionalScaling(x.a, 2.5).toMatrix(), r.scaling, 1e-13, [id ' scaling']);
                tc.close(nuga.linalg.MapSequence.scalings(x.m).toMatrix(), r.scalings, 1e-12, [id ' scalings']);
                tc.close(nuga.linalg.MapSequence.scalings(x.m + x.m.').toMatrix(), r.symmetric, 1e-12, [id ' symmetric']);
                tc.verifyEqual(nuga.linalg.MapSequence.reflections(x.q).Count, r.reflection_count, id);
                tc.verifyEqual(nuga.linalg.MapSequence.orthogonal(x.q).SwapsHandedness, logical(r.swaps), id);
                tc.close(nuga.linalg.interpolateOrthonormalFrames(x.f1, x.f2, x.t), r.frame, 1e-11, [id ' frame']);
            end
        end

        function quaternionsLikePython(tc)
            Q = @(varargin) nuga.linalg.Quaternion.fromAxisAngle(varargin{:});
            ga = nuga.algebra.GeometricAlgebra.euclidean(3);
            cga = nuga.geometry.CanonicalCGaGeometricSpace.create(3);
            for c = tc.cases('linalg_quaternions')
                x = c{1}.in; r = c{1}.out; id = c{1}.id;
                q = Q(x.a1, x.h1); p = Q(x.a2, x.h2);
                [angle, axis] = q.angleAndAxis();
                same = @(actual, name) tc.close(actual, r.(name), 1e-13, [id ' ' name]);
                same(q.toArray(), 'q');
                same(q.toMatrix(), 'matrix');
                same(toArray(q * p), 'product');
                same(toArray(inverse(q * 1.7)), 'inverse');
                same(q.rotate(x.v), 'rotate');
                same(angle, 'angle');
                same(axis, 'axis');
                same(q.toRotationVector(), 'vector');
                same(nuga.linalg.Quaternion.fromRotationVector(x.v).toArray(), 'from_vector');
                same(nuga.linalg.Quaternion.fromMatrix(q.toMatrix()).toArray(), 'from_matrix');
                same(nuga.linalg.Quaternion.between(x.a1, x.a2).toArray(), 'between');
                same(q.lerp(p, x.t).toArray(), 'lerp');
                same(q.slerp(p, x.t).toArray(), 'slerp');
                same(nuga.linalg.Quaternion.fromYawPitchRoll(x.h1, x.h2, x.t).toArray(), 'ypr');
                same(q.toMultivector(ga).toArray(), 'multivector');
                same(cga.euclideanRotationFromQuaternion3d(q).getIsometryMatrix(), 'cga_rotation');
            end
        end

        function quaternionsLikeNet(tc)
            x = tc.R.net.quaternions.Inputs; r = tc.R.net.quaternions.Outputs;
            q = nuga.linalg.Quaternion.fromAxisAngle(x.axis, 1.1);
            p = nuga.linalg.Quaternion.fromAxisAngle(x.axis2, 2.3);
            tc.close(q.toArray(), tc.first(r.q), 1e-13, 'q');
            tc.close(toArray(q * p), tc.first(r.product), 1e-13, 'product');
            tc.close(q.rotate(x.v), tc.first(r.rotated), 1e-13, 'rotated');
            tc.close(q.then(p).rotate(x.v), tc.first(r.first_then_second), 1e-13, 'then');
            tc.close(q.slerp(p, 0.3).toArray(), tc.first(r.slerp), 1e-13, 'slerp');
            tc.close(nuga.linalg.Quaternion.fromYawPitchRoll(0.3, -0.5, 1.1).toArray(), tc.first(r.yaw_pitch_roll), 1e-13, 'ypr');
        end

        function quaternionArrays(tc)
            % An object with N quaternions gives the same results as N objects.
            rng = RandStream('mt19937ar', 'Seed', 5);
            n = 40;
            q = nuga.linalg.Quaternion.fromAxisAngle(randn(rng, 3, n), 3 * randn(rng, 1, n));
            p = nuga.linalg.Quaternion.fromAxisAngle(randn(rng, 3, n), 3 * randn(rng, 1, n));
            v = randn(rng, 3, n);
            t = rand(rng, 1, n);
            M = q.toMatrix();
            all1 = {toArray(q * p), q.rotate(v), q.slerp(p, t).toArray(), q.toRotationVector(), ...
                nuga.linalg.Quaternion.fromMatrix(M).toArray()};
            for k = 1:n
                a = q.at(k); b = p.at(k);
                one = {toArray(a * b), a.rotate(v(:, k)), a.slerp(b, t(k)).toArray(), a.toRotationVector(), ...
                    nuga.linalg.Quaternion.fromMatrix(M(:, :, k)).toArray()};
                for i = 1:numel(one)
                    tc.close(all1{i}(:, k), one{i}, 1e-14, sprintf('operation %d, column %d', i, k));
                end
            end
            tc.verifyTrue(all(q.isSameRotation(q * -1.0)));
            tc.verifyTrue(all(isNear(q * q.inverse(), nuga.linalg.Quaternion.identity(), 1e-14)));
        end

        function dualQuaternionsLikePython(tc)
            D = 'nuga.linalg.DualQuaternion.';
            f = @(name, varargin) feval([D name], varargin{:});
            for c = tc.cases('linalg_dual_quaternions')
                x = c{1}.in; r = c{1}.out; id = c{1}.id;
                same = @(actual, name) tc.close(actual, r.(name), 2e-12, [id ' ' name]);
                m = f('motion', x.t1, nuga.linalg.Quaternion.fromAxisAngle(x.a1, x.h1));
                k = f('screw', x.a2, x.h2, 0.3, x.t2);
                s = m.screwParameters();
                line = f('lineThrough', x.p, x.v);
                line2 = f('lineThrough', x.t1, x.t2);
                plane = f('plane', x.a1, x.h2);
                plane2 = f('plane', x.a2, 0.4);
                point = f('point', x.t2, 1.5);
                same(tc.dq(m), 'motion');
                same(tc.dq(k), 'screw');
                same(m.toMatrix(), 'matrix');
                same(tc.dq(m.log()), 'log');
                same(tc.dq(m.power(x.t)), 'power');
                same(tc.dq(m.sclerp(k, x.t)), 'sclerp');
                same(tc.dq(m.lerp(k, x.t)), 'lerp');
                same(tc.dq(m.inverse()), 'inverse');
                same(m.transformPoints(x.p), 'point');
                same(tc.dq(f('fromMatrix', m.toMatrix())), 'from_matrix');
                same([s.Axis, [s.Angle; s.Pitch; s.Distance], s.Point].', 'parameters');
                same(tc.dq(m.transformLine(line)), 'line');
                same(tc.dq(m.transformPlane(plane)), 'plane');
                same(tc.dq(m.transformPoint(point)), 'weighted_point');
                same(tc.dq(plane.reflectPoint(point)), 'reflect_point');
                same(tc.dq(plane.reflectLine(line)), 'reflect_line');
                same(tc.dq(plane.reflectPlane(plane2)), 'reflect_plane');
                same(tc.dq(f('joinLinePoint', line, point)), 'join');
                same(tc.dq(f('meetPlanes', plane, plane2)), 'meet_planes');
                same(f('meetLinePlane', line, plane).position(), 'meet');
                same(tc.dq(f('perpendicularLine', point, plane)), 'perpendicular');
                same(tc.dq(f('perpendicularPlane', point, line)), 'perpendicular_plane');
                same(f('closestPointToOrigin', line).position(), 'closest');
                same([f('distancePointLine', point, line), f('distancePointPlane', point, plane), ...
                    f('distanceLineLine', line, line2), f('distanceLineLine', line, line)], 'distances');
            end
        end

        function dualQuaternionsLikeNet(tc)
            x = tc.R.net.dual_quaternions.Inputs; r = tc.R.net.dual_quaternions.Outputs;
            D = @(varargin) nuga.linalg.DualQuaternion.motion(varargin{:});
            m = D(x.t1, nuga.linalg.Quaternion.fromAxisAngle(x.axis, 1.1));
            k = D(x.t2, nuga.linalg.Quaternion.fromAxisAngle(x.axis2, 2.3));
            line = nuga.linalg.DualQuaternion.line(x.v, cross(x.v(:), x.t1(:)));
            plane = nuga.linalg.DualQuaternion.plane(x.axis, 0.7);
            actual = struct('motion', tc.dq(m), 'product', tc.dq(m * k), 'log', tc.dq(m.log()), 'power', tc.dq(m.power(0.4)), ...
                'inverse', tc.dq(m.inverse()), 'sclerp', tc.dq(m.sclerp(k, 0.3)), 'point', m.transformPoints(x.v), ...
                'vector', m.transformVectors(x.v), 'line', tc.dq(m.transformLine(line)), 'plane', tc.dq(m.transformPlane(plane)), ...
                'screw', tc.dq(nuga.linalg.DualQuaternion.screw(x.axis, 1.1, 0.5, x.t1)));
            for name = fieldnames(actual).'
                tc.close(actual.(name{1}), r.(name{1}), 1e-12, name{1});
            end
        end

        function dualQuaternionArrays(tc)
            % Many motions at once, and the blend of equal motions.
            rng = RandStream('mt19937ar', 'Seed', 6);
            n = 25;
            m = nuga.linalg.DualQuaternion.motion(randn(rng, 3, n), nuga.linalg.Quaternion.fromAxisAngle(randn(rng, 3, n), randn(rng, 1, n)));
            k = nuga.linalg.DualQuaternion.motion(randn(rng, 3, n), nuga.linalg.Quaternion.fromAxisAngle(randn(rng, 3, n), randn(rng, 1, n)));
            p = randn(rng, 3, n);
            Y = m.transformPoints(p);
            S = tc.dq(m.sclerp(k, 0.4));
            for i = 1:n
                tc.close(Y(:, i), m.at(i).transformPoints(p(:, i)), 1e-14, 'points');
                one = m.at(i).sclerp(k.at(i), 0.4);
                tc.close(S([i, n + i], :), tc.dq(one), 1e-13, 'sclerp');
            end
            tc.verifyTrue(all(isMotion(m * k, 1e-12)));
            same = m.at([3, 3]);
            tc.close(tc.dq(nuga.linalg.DualQuaternion.blend(same, [0.3; 0.7])), tc.dq(m.at(3)), 1e-14, 'blend');
        end

        function degenerateInputs(tc)
            tc.verifyError(@() nuga.linalg.Quaternion.zero().inverse(), 'nuga:ZeroDivisionError');
            tc.verifyError(@() nuga.linalg.DirectionalScaling([0; 0], 2.0), 'nuga:ValueError');
            tc.verifyError(@() nuga.linalg.DirectionalScaling([1; 0], 0.0).inverse(), 'nuga:ZeroDivisionError');
            [angle, ~] = nuga.linalg.Quaternion.identity().angleAndAxis();
            tc.verifyEqual(angle, 0);
            q = nuga.linalg.Quaternion.between([1; 0; 0], [-1; 0; 0]);      % opposite vectors
            tc.close(q.rotate([1; 0; 0]), [-1; 0; 0], 1e-15, 'opposite');
            % Small angles keep their relative accuracy
            tc.close(nuga.linalg.angleBetween([1; 0; 0], [1; 1e-9; 0]) * 1e9, 1.0, 1e-12, 'small angle');
        end
    end

    methods (Static)
        function A = dq(q)
            %DQ Rows of the real parts, then of the dual parts.
            A = [q.Real.Components.'; q.Dual.Components.'];
        end

        function x = first(x)
            %FIRST The row in a list of one row.
            if iscell(x), x = x{1}; end
        end
    end
end
