classdef MotorMeasurements
    %MOTORMEASUREMENTS The ready measurements for a versor X that takes the coordinates of a body to those of the world.
    %   m = nuga.filtering.MotorMeasurements(states)        states is a nuga.filtering.MotorStates
    %
    %     points directions planes lines spheres pointsOnPlanes cameraPoints cameraLines motor
    %
    %   The option 'SeenFrom' says where the sensor is. A sensor on the 'body' (default) measures known objects of the world, and
    %   a sensor in the 'world' measures known objects of the body. The objects are the columns of matrices. noise is the
    %   covariance of the numbers of one object, or of all numbers, in the order of the description. The methods return a
    %   nuga.filtering.StateMeasurement. A robust loss gives each object its own weight.
    %
    %   Example
    %     s = nuga.filtering.MotorStates(nuga.geometry.PGaGeometricSpace.create(3));
    %     f = nuga.filtering.MotorFilter(nuga.filtering.Gaussian(s, s.identity(), 0.1));
    %     f.update(f.Measurements.points([1 0; 0 1; 0 0], [0.9 0.1; 0 1.1; 0.1 0], 0.01));
    %
    %   See also nuga.filtering.MotorFilter, nuga.filtering.StateMeasurement.

    properties (SetAccess = private)
        States
    end

    methods
        function obj = MotorMeasurements(states)
            if nargin > 0, obj.States = states; end
        end

        function m = points(obj, points, measured, noise, varargin)
            %POINTS The measured positions of known points. NaN means that a number is missing.
            %   m = obj.points(points, measured, noise, 'SeenFrom', 'body')
            H = nuga.filtering.ObjectNumbers; n = obj.States.N;
            d = struct('kind', 'points', 'x', H.columns(points, n));
            m = obj.measurement(d, H.columns(measured, n), noise, obj.frame(varargin));
        end

        function m = directions(obj, directions, measured, noise, varargin)
            %DIRECTIONS The measured directions of known directions, such as the vertical or a star.
            %   m = obj.directions(directions, measured, noise, 'SeenFrom', 'body')
            %
            %   All are used as unit vectors, so for small errors noise is the variance of the angle in radians.
            H = nuga.filtering.ObjectNumbers; n = obj.States.N;
            d = struct('kind', 'directions', 'x', H.units(directions, n));
            m = obj.measurement(d, H.units(measured, n), noise, obj.frame(varargin));
        end

        function m = planes(obj, normals, distances, measuredNormals, measuredDistances, noise, varargin)
            %PLANES The measured planes n.x = d of known planes. The numbers of an object are the unit normal and d.
            %   m = obj.planes(normals, distances, measuredNormals, measuredDistances, noise, 'SeenFrom', 'body')
            [x, a] = obj.unitPlanes(normals, distances);
            [y, b] = obj.unitPlanes(measuredNormals, measuredDistances);
            m = obj.measurement(struct('kind', 'planes', 'x', x, 'a', a), [y; b], noise, obj.frame(varargin));
        end

        function m = lines(obj, points, directions, measuredPoints, measuredDirections, noise, varargin)
            %LINES The measured lines of known lines.
            %   m = obj.lines(points, directions, measuredPoints, measuredDirections, noise, 'SeenFrom', 'body')
            %
            %   The numbers of an object are the vector from the measured line to the point of the known line, and the difference
            %   of the unit directions. The point should be near the part of the line that the sensor sees.
            H = nuga.filtering.ObjectNumbers; n = obj.States.N;
            d = struct('kind', 'lines', 'x', H.columns(points, n), 'a', H.units(directions, n), 'p', H.columns(measuredPoints, n), 'e', H.units(measuredDirections, n));
            m = obj.measurement(d, [zeros(size(d.p)); d.e], noise, obj.frame(varargin));
        end

        function m = spheres(obj, centers, radii, measuredCenters, measuredRadii, noise, varargin)
            %SPHERES The measured spheres of known spheres. The numbers of an object are the centre and the radius.
            %   m = obj.spheres(centers, radii, measuredCenters, measuredRadii, noise, 'SeenFrom', 'body')
            H = nuga.filtering.ObjectNumbers; n = obj.States.N;
            d = struct('kind', 'spheres', 'x', H.columns(centers, n), 'a', radii(:).');
            m = obj.measurement(d, [H.columns(measuredCenters, n); measuredRadii(:).'], noise, obj.frame(varargin));
        end

        function m = pointsOnPlanes(obj, points, normals, distances, noise, pointsOf)
            %POINTSONPLANES Measured points that belong to known planes n.x = d, such as the points of a laser scanner.
            %   m = obj.pointsOnPlanes(points, normals, distances, noise, pointsOf)
            %
            %   pointsOf is the frame of the points, 'body' (default) or 'world', and the planes belong to the other one. The number
            %   of an object is the distance from the plane, and noise is its variance.
            if nargin < 6, pointsOf = 'body'; end
            [e, a] = obj.unitPlanes(normals, distances);
            d = struct('kind', 'onPlanes', 'x', nuga.filtering.ObjectNumbers.columns(points, obj.States.N), 'a', a, 'e', e);
            frames = {'body', 'world'};
            frame = frames{~strcmp(frames, nuga.filtering.ObjectNumbers.checkedFrame(pointsOf))};
            m = obj.measurement(d, zeros(1, size(d.x, 2)), noise, frame);
        end

        function m = cameraPoints(obj, camera, points, measured, noise, varargin)
            %CAMERAPOINTS The image points of known points, seen by a camera.
            %   m = obj.cameraPoints(camera, points, measured, noise, 'SeenFrom', 'body')
            %
            %   camera is a nuga.geometry.PGaProjectiveMap, or its matrix P, and takes the coordinates of the sensor frame to the image.
            %   noise is the covariance of an image point. Leave out points behind the camera, because P cannot tell them from the ones
            %   in front of it. NaN means that a number is missing.
            H = nuga.filtering.ObjectNumbers;
            d = struct('kind', 'cameraPoints', 'x', H.columns(points, obj.States.N), 'P', obj.cameraMatrix(camera));
            m = obj.measurement(d, H.columns(measured, size(d.P, 1) - 1), noise, obj.frame(varargin));
        end

        function m = cameraLines(obj, camera, points, directions, measuredStarts, measuredEnds, noise, varargin)
            %CAMERALINES The images of known lines of the three-dimensional space, seen by a camera.
            %   m = obj.cameraLines(camera, points, directions, measuredStarts, measuredEnds, noise, 'SeenFrom', 'body')
            %
            %   A measured line is given by two of its points, such as the ends of a segment that a line detector found. They need not
            %   be the images of special points of the known line. The numbers of an object are the distances of the two points from
            %   the image of the known line, and noise is their covariance.
            H = nuga.filtering.ObjectNumbers;
            P = obj.cameraMatrix(camera);
            if obj.States.N ~= 3 || size(P, 1) ~= 3
                error('nuga:ValueError', 'cameraLines needs three dimensions and a camera with a plane as the image.');
            end
            d = struct('kind', 'cameraLines', 'x', H.columns(points, 3), 'a', H.units(directions, 3), 'P', P, ...
                'p', H.columns(measuredStarts, 2), 'e', H.columns(measuredEnds, 2));
            m = obj.measurement(d, zeros(2, size(d.x, 2)), noise, obj.frame(varargin));
        end

        function m = motor(~, measured)
            %MOTOR A measured pose with its own uncertainty, a nuga.filtering.Gaussian of nuga.filtering.MotorStates.
            m = nuga.filtering.StateMeasurement(@(x) x, measured);
        end
    end

    methods (Access = private)
        function P = cameraMatrix(obj, camera)
            P = camera;
            if isa(camera, 'nuga.geometry.PGaProjectiveMap'), P = camera.Matrix; end
            P = double(P);
            if size(P, 2) ~= obj.States.N + 1 || size(P, 1) < 2
                error('nuga:ValueError', 'Expected a camera that maps the homogeneous coordinates of %d dimensions.', obj.States.N);
            end
        end

        function frame = frame(~, values)
            o = nuga.filtering.Support.options(struct('SeenFrom', 'body'), values);
            frame = nuga.filtering.ObjectNumbers.checkedFrame(o.SeenFrom);
        end

        function [x, a] = unitPlanes(obj, normals, distances)
            H = nuga.filtering.ObjectNumbers; n = obj.States.N;
            x = H.columns(normals, n);
            a = distances(:).' ./ sqrt(sum(x .^ 2, 1));
            x = H.units(x, n);
        end

        function m = measurement(obj, d, value, noise, frame)
            side = 'body'; s = obj.States;
            if strcmp(frame, 'body'), side = 'world'; end
            if any(strcmp(d.kind, {'onPlanes', 'cameraPoints', 'cameraLines'})), side = ''; end
            R = nuga.filtering.ObjectNumbers.noise(noise, size(value, 1), size(value, 2));
            m = nuga.filtering.StateMeasurement(@(x) nuga.filtering.MotorMeasurements.predicted(s, x, frame, d), value(:), R, ...
                'InvariantSide', side, 'GroupSize', size(value, 1));
        end
    end

    methods (Static, Hidden)
        function y = predicted(states, x, frame, d)
            %PREDICTED The predicted numbers of the objects d, with rates if the state has them.
            [versor, rates] = states.readRates(x);
            m = states.Geometry.decodeMotion(versor);
            R = m.Rotation; t = m.Translation; s = m.ScalingFactor;
            f = [];
            if ~isempty(rates)
                if strcmp(states.Side, 'body'), rates = states.adjointMatrix(versor) * rates; end
                n = states.N; p = size(rates, 2); F = states.Fields;
                f = struct('a', F.Linear * rates, 'W', reshape(reshape(F.Angular, n * n, []) * rates, n, n, p), 'r', F.Scale * rates);
            end
            if strcmp(frame, 'body')
                % The inverse map, and its velocity field.
                if ~isempty(f)
                    a = f.a + nuga.geometry.VelocityField.apply(f.W, t) + t * f.r;
                    f = struct('a', -(R.' * a) / s, 'W', -nuga.calculus.MatrixFunctions.pages(@(w) R.' * w * R, f.W), 'r', -f.r);
                end
                t = -(R.' * t) / s; R = R.'; s = 1 / s;
            end
            x = d.x;
            points = @(x) s * R * x + t;
            speed = @(k, y) f.a(:, k) + f.W(:, :, k) * y + f.r(k) * y;
            dots = @(a, b) sum(a .* b, 1);
            switch d.kind
                case 'points', y = points(x); rate = speed;
                case 'directions', y = R * x; rate = @(k, y) f.W(:, :, k) * y;
                case 'planes'
                    u = R * x; h = s * d.a + t.' * u;
                    % A plane moves along its normal with the velocity of its point h n.
                    foot = u .* h; y = [u; h];
                    rate = @(k, ~) [f.W(:, :, k) * u; dots(speed(k, foot), u) + dots(f.W(:, :, k) * u, foot)];
                case 'lines'
                    q = points(x); u = R * d.a;
                    across = @(v) v - d.e .* dots(v, d.e);
                    y = [across(q - d.p); u];
                    rate = @(k, ~) [across(speed(k, q)); f.W(:, :, k) * u];
                case 'spheres'
                    q = points(x); h = s * d.a; y = [q; h];
                    rate = @(k, ~) [speed(k, q); f.r(k) * h];
                case 'onPlanes'
                    q = points(x); y = dots(q, d.e) - d.a;
                    rate = @(k, ~) dots(speed(k, q), d.e);
                case 'cameraPoints'
                    q = points(x); h = d.P(:, 1:end - 1) * q + d.P(:, end); depth = h(end, :);
                    if any(depth == 0)
                        error('nuga:ValueError', 'A point has no image, because it is in the plane of the camera centre.');
                    end
                    y = h(1:end - 1, :) ./ depth;
                    rate = @(k, y) (d.P(1:end - 1, 1:end - 1) * speed(k, q) - y .* (d.P(end, 1:end - 1) * speed(k, q))) ./ depth;
                case 'cameraLines'
                    % The image of the blade of two homogeneous points is the outer product of their images.
                    q = points(x); u = R * d.a; L = d.P(:, 1:3);
                    a = L * q + d.P(:, 4); b = L * u;
                    line = cross(a, b, 1); sizes = sqrt(dots(line(1:2, :), line(1:2, :)));
                    if any(sizes <= 1e-12 * sqrt(dots(a, a) .* dots(b, b)))
                        error('nuga:ValueError', 'A line has no image, because it goes through the camera centre or lies at infinity.');
                    end
                    ends = @(v) [dots(d.p, v(1:2, :)) + v(3, :); dots(d.e, v(1:2, :)) + v(3, :)] ./ sizes;
                    y = ends(line);
                    change = @(k) cross(L * speed(k, q), b, 1) + cross(a, L * (f.W(:, :, k) * u), 1);
                    total = @(v, y) ends(v) - y .* (dots(line(1:2, :), v(1:2, :)) ./ sizes .^ 2);
                    rate = @(k, y) total(change(k), y);
            end
            if isempty(f), y = y(:); return; end
            J = zeros(numel(y), size(f.a, 2));
            for k = 1:size(J, 2), J(:, k) = reshape(rate(k, y), [], 1); end
            y = nuga.filtering.NumbersWithRates(y(:), J);
        end
    end
end
