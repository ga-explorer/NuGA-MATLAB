classdef PGaCalculus < nuga.geometry.GeometryCalculus
    %PGACALCULUS Versors, encoders and decoders of PGA for arguments with rates.
    %   g = nuga.geometry.PGaCalculus(pga, p) for rates along p directions, or PGaCalculus(pga, x) for the directions of a tangent
    %   x. The functions have the names of the functions of nuga.geometry.PGaGeometricSpace. See nuga.geometry.GeometryCalculus for
    %   the arguments.
    %
    %   Example
    %     pga = nuga.geometry.PGaGeometricSpace.create(3);
    %     p = nuga.calculus.VectorTangent(pga.EuclideanSpaceBase, [1; 2; 5], eye(3));
    %     g = nuga.geometry.PGaCalculus(pga, p);
    %     c = g.decodeCenter(g.line(p, [0; 0; 1]));   % the point of the line nearest to the origin
    %     c.Rates                                     % how it moves with the point p
    %
    %   See also nuga.geometry.CGaCalculus, nuga.geometry.PGaGeometricSpace.

    methods
        function obj = PGaCalculus(pga, count), obj@nuga.geometry.GeometryCalculus(pga, count); end

        function a = point(obj, position, weight)
            %POINT A weighted point.
            if nargin < 3, weight = 1; end
            [x, dx] = obj.vector(position);
            [w, dw] = obj.number(weight);
            a = obj.moved(obj.Model.point(x, w), x, dx, zeros(obj.N, obj.N, obj.DirectionCount), nuga.calculus.SubspaceTangent.relative(w, dw));
        end

        function a = hyperPlane(obj, normal, distance, weight)
            %HYPERPLANE The plane weight * (normal + distance * e0).
            if nargin < 4, weight = 1; end
            [n, dn] = obj.vector(normal);
            [d, dd] = obj.number(distance);
            v = nuga.calculus.VectorTangent(obj.Model.GalileanSpaceBase, [n; d], [dn; dd]);
            a = nuga.calculus.SubspaceTangent.fromVectors({v}, obj.jet(weight));
        end

        function a = direction(obj, vector, weight)
            %DIRECTION An ideal point.
            if nargin < 3, weight = 1; end
            a = obj.hyperPlane(vector, 0, weight).hodgeDual();
        end

        function a = flat(obj, center, attitude, weight)
            %FLAT A flat through a point with a Euclidean attitude blade.
            if nargin < 4, weight = 1; end
            [x, dx] = obj.vector(center);
            e = obj.blade(attitude);
            [w, dw] = obj.number(weight);
            a = obj.moved(obj.Model.flat(x, e.Value, w), x, dx, obj.spin(e), e.WeightRates + nuga.calculus.SubspaceTangent.relative(w, dw));
        end

        function a = line(obj, position, direction, weight)
            %LINE The line through a point with a direction.
            if nargin < 4, weight = 1; end
            [d, dd] = obj.vector(direction);
            a = obj.flat(position, obj.tangent(d, dd).toSubspace(), weight);
        end

        function a = lineFromPlucker(obj, direction, moment, weight)
            %LINEFROMPLUCKER A line of the three-dimensional space from its Pluecker coordinates.
            if nargin < 4, weight = 1; end
            if obj.N ~= 3
                error('nuga:RuntimeError', 'This function is only valid in 3D Euclidean spaces (4D PGA).');
            end
            [d, dd] = obj.vector(direction);
            [m, dm] = obj.vector(moment);
            s = sum(d .^ 2);
            if s < obj.Model.Tolerances.Geometric, error('nuga:ValueError', 'The direction of a line cannot be zero.'); end
            x = cross(d, m) / s;
            dx = zeros(3, obj.DirectionCount);
            for k = 1:obj.DirectionCount
                dx(:, k) = (cross(dd(:, k), m) + cross(d, dm(:, k))) / s - 2 * sum(dd(:, k) .* d) / s * x;
            end
            a = obj.line(obj.tangent(x, dx), obj.tangent(d, dd), weight);
        end

        function a = flatFromPoints(obj, varargin)
            %FLATFROMPOINTS The flat through points, given as separate arguments.
            [e, center] = obj.attitudeAndCenter(varargin);
            a = obj.flat(center, e);
        end

        % ------------------------------------------------------------- decoders
        function c = decodeCenter(obj, pgaFlat, probe)
            %DECODECENTER The point of a flat nearest to a probe point or to the origin.
            if nargin < 3, probe = zeros(obj.N, 1); end
            f = obj.blade(pgaFlat);
            [x, dx] = obj.vector(probe);
            y = obj.Model.decodeCenter(f.Value, x);
            if f.Grade == 0, c = obj.tangent(y, dx); return; end
            % y = x - A z with (A'A) z = A'x + d
            A = f.Value.BasisMatrix(1:end-1, :);
            d = f.Value.BasisMatrix(end, :).';
            G = A.' * A;
            z = G \ (A.' * x + d);
            for k = 1:obj.DirectionCount
                dA = f.BasisRates(1:end-1, :, k);
                inside = dA.' * A;
                right = dA.' * x + A.' * dx(:, k) + f.BasisRates(end, :, k).' - (inside + inside.') * z;
                dx(:, k) = dx(:, k) - dA * z - A * (G \ right);
            end
            c = obj.tangent(y, dx);
        end

        function a = decodeAttitude(obj, pgaFlat)
            %DECODEATTITUDE The weighted Euclidean attitude of a flat.
            f = obj.blade(pgaFlat);
            value = obj.Model.decodeAttitude(f.Value);
            if f.Grade == 0
                a = nuga.calculus.SubspaceTangent(value, f.WeightRates, zeros(obj.N, obj.N, obj.DirectionCount));
                return;
            end
            A = f.Value.BasisMatrix(1:end-1, :);
            star = nuga.calculus.SubspaceTangent.fromFrame(obj.EuclideanSpace.subspace(A, f.Value.Weight), f.Value.Weight, A, ...
                f.BasisRates(1:end-1, :, :), f.WeightRates);
            a = star.gaUndual(nuga.geometry.PGaGeometricSpace.paritySign(obj.N - f.Grade));
        end

        function c = decodePoint(obj, pgaPoint)
            %DECODEPOINT The position of a finite point.
            f = obj.blade(pgaPoint);
            obj.Model.needGrade(f.Value, obj.N, 'A point');
            c = obj.decodeCenter(f);
        end

        function d = decodeDirection(obj, pgaPoint)
            %DECODEDIRECTION The weighted direction of an ideal point.
            f = obj.blade(pgaPoint);
            v = f.hodgeUndual().toVector();
            d = obj.tangent(obj.Model.decodeDirection(f.Value), v.Rates(1:end-1, :));
        end

        function s = decodeHyperPlane(obj, pgaPlane)
            %DECODEHYPERPLANE Struct (Normal, OriginDistance, Weight) of a finite hyperplane.
            f = obj.blade(pgaPlane);
            obj.Model.decodeHyperPlane(f.Value);
            v = f.toVector();
            normal = obj.tangent(v.Value(1:end-1), v.Rates(1:end-1, :));
            w = norm(normal);
            s = struct('Normal', normal / w, 'OriginDistance', v.component(obj.N + 1) / w, 'Weight', w);
        end

        function s = decodeLine3d(obj, pgaLine)
            %DECODELINE3D Struct (Direction, Moment, Weight) of a finite line of the three-dimensional space.
            f = obj.blade(pgaLine);
            obj.Model.decodeLine3d(f.Value);
            v = obj.decodeAttitude(f).toVector();
            c = obj.decodeCenter(f);
            w = norm(v);
            d = v / w;
            dm = zeros(3, obj.DirectionCount);
            for k = 1:obj.DirectionCount
                dm(:, k) = cross(c.Rates(:, k), d.Value) + cross(c.Value, d.Rates(:, k));
            end
            s = struct('Direction', d, 'Moment', obj.tangent(cross(c.Value, d.Value), dm), 'Weight', w);
        end
    end

    methods (Hidden)
        function s = planeSign(~), s = -1; end

        function a = moved(obj, value, x, dx, W, rho)
            %MOVED The rates of a PGA blade, a product of planes n + d e0, that turns about a moving point.
            Q = value.BasisMatrix;
            k = value.Grade;
            if k == 0, a = nuga.calculus.SubspaceTangent(value, rho, zeros(obj.N + 1, 0, obj.DirectionCount)); return; end
            A = Q(1:end-1, :); offsets = Q(end, :);
            j = obj.largestOffset(offsets, true(1, k));
            dA = zeros(obj.N + 1, k, obj.DirectionCount);
            for p = 1:obj.DirectionCount
                d = W(:, :, p) * A;
                ds = (W(:, :, p) * x - dx(:, p)).' * A;
                if j > 0
                    factors = ds / offsets(j);
                    rho(p) = rho(p) + factors(j);
                    d = d - A(:, j) * factors;
                    ds = zeros(1, k);
                end
                dA(:, :, p) = [d; ds];
            end
            a = nuga.calculus.SubspaceTangent.fromFrame(value, value.Weight, Q, dA, rho);
        end
    end
end
