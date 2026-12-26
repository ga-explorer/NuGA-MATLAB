classdef EstimationTest < CaseReplayTestCase
    %ESTIMATIONTEST Fitted objects and transformations against NuGApy.

    methods (Test)
        function likePython(tc)
            tc.replay('estimation', @(c) tc.one(c));
        end
    end

    methods
        function one(tc, c)
            if strcmp(c.in.kind, 'objects'), tc.objects(c); else, tc.transformations(c); end
        end

        function objects(tc, c)
            %OBJECTS Flats, rounds and subspaces.
            in = c.in; F = nuga.estimation.FittedObjects;
            e = nuga.EuclideanQuadraticSpace.euclidean(in.n);
            tangents = @(x) arrayfun(@(i) nuga.calculus.VectorTangent(e, x(i, :).', permute(in.dx(i, :, :), [3 2 1])), 1:size(x, 1), 'UniformOutput', false);
            r = {'flat', @() F.fitFlat(tangents(in.flat), in.k, in.w); 'flat_plain', @() F.fitFlat(in.flat.', in.k)
                'subspace', @() F.principalSubspace(tangents(in.flat), in.k); 'round', @() F.fitRound(tangents(in.ring), in.k + 1, in.w)
                'round_plain', @() F.fitRound(in.ring.', in.k + 1); 'few', @() F.fitRound(in.ring(1:in.k + 1, :).', in.k + 1)
                'isotropic', @() F.principalSubspace(eye(in.n), in.k)};
            for i = 1:size(r, 1), tc.checkResult(c, r{i, :}, 1e-9); end
        end

        function transformations(tc, c)
            %TRANSFORMATIONS Fits of all groups.
            in = c.in;
            switch in.model
                case 'pga', g = nuga.geometry.PGaGeometricSpace.create(in.n); s = g.GalileanSpaceBase;
                case 'witt', g = nuga.geometry.WittCGaGeometricSpace.create(in.n); s = g.Space;
                otherwise, g = nuga.geometry.CanonicalCGaGeometricSpace.create(in.n); s = g.Space;
            end
            x = in.x.'; y = in.y.'; d = in.d.'; f = in.f.';
            fit = nuga.estimation.TransformationFit(g, in.group);
            start = s.similitudeFromIsometryMatrix(in.start, 1);
            parts = @(q) {q.Transformation, q.Residuals, q.IsConverged};
            w = {'Weights', in.w};
            r = {'points', @() parts(fit.points(x, y, w{:})); 'points_start', @() parts(fit.points(x, y, 'Start', start))
                'to_planes', @() parts(fit.pointsToPlanes(x, y, f, w{:})); 'lines', @() parts(fit.lines(x, d, y, f, w{:}, 'DirectionWeight', 0.7))
                'planes', @() parts(fit.planes(x, d, y, f, w{:}, 'DirectionWeight', 0.7)); 'spheres', @() parts(fit.spheres(x, in.radii, y, in.images, w{:}))
                'by_function', @() parts(fit.function_(@differences, 'Start', start)); 'bad', @() parts(fit.points(x, y(:, 2:end)))};
            for i = 1:size(r, 1), tc.checkResult(c, r{i, :}, 1e-7); end

            function list = differences(versor)
                list = cell(1, 4);
                for k = 1:4
                    p = versor.mapSubspace(g.point(x(:, k)));
                    if strcmp(in.model, 'pga')
                        G = nuga.geometry.PGaCalculus(g, versor);
                        p = G.decodePoint(p);
                    else
                        G = nuga.geometry.CGaCalculus(g, versor);
                        p = G.decodeIpnsHyperSphereCenterAndSquaredRadius(p).Center;
                    end
                    list{k} = p - y(:, k);
                end
            end
        end
    end
end
