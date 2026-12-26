classdef ExtendedPoseMeasurements
    %EXTENDEDPOSEMEASUREMENTS The ready measurements for an extended pose, alone or as the first part of ProductStates.
    %   m = nuga.filtering.ExtendedPoseMeasurements(states)
    %
    %     velocity position vector points directions landmarks custom
    %
    %   noise is the covariance of the numbers of one object, or of all numbers. Several objects are the columns of a matrix. The
    %   methods return a nuga.filtering.StateMeasurement. A robust loss gives each object its own weight.
    %
    %   See also nuga.filtering.ExtendedPoseStates, nuga.filtering.InertialFilter.

    properties (SetAccess = private)
        States
        Poses       % the nuga.filtering.ExtendedPoseStates
    end

    methods
        function obj = ExtendedPoseMeasurements(states)
            if nargin == 0, return; end
            obj.States = states; obj.Poses = states;
            if isa(states, 'nuga.filtering.ProductStates'), obj.Poses = states.Parts{1}; end
            if ~isa(obj.Poses, 'nuga.filtering.ExtendedPoseStates'), error('nuga:ValueError', 'The state must be an extended pose.'); end
        end

        function m = custom(obj, f, value, noise, invariantSide)
            %CUSTOM Measured numbers of an extended pose.
            %   m = obj.custom(f, value, noise, invariantSide)
            %
            %   [y, H] = f(R, T) returns the numbers and their derivative by the coordinates of a change on the body side: the
            %   rotation changes by R [w x], and a vector by R u. value has one column for each object.
            if nargin < 5, invariantSide = ''; end
            s = obj.Poses;
            Q = nuga.filtering.ObjectNumbers.noise(noise, size(value, 1), size(value, 2));
            m = nuga.filtering.StateMeasurement(@(x) nuga.filtering.ExtendedPoseMeasurements.predicted(s, f, x), value(:), Q, ...
                'InvariantSide', invariantSide, 'GroupSize', max(size(value, 1), 1));
        end

        function m = vector(obj, index, value, noise, offset)
            %VECTOR A measured vector of the state in the world: 1 is the velocity, 2 the position.
            %   m = obj.vector(index, value, noise, offset)
            %
            %   offset is the place of the sensor in the body, such as the place of a satellite antenna for a measured position.
            if nargin < 5, offset = zeros(3, 1); end
            range = obj.Poses.rangeOf(index); p = obj.Poses.Dimension; o = offset(:);
            m = obj.custom(@(R, T) nuga.filtering.ExtendedPoseMeasurements.shifted(R, T, index, range, p, o), value(:), noise, 'body');
        end

        function m = velocity(obj, value, noise, seenFrom)
            %VELOCITY The measured velocity, with the components of the 'world' (default) or of the 'body'.
            if nargin < 4, seenFrom = 'world'; end
            if strcmp(nuga.filtering.ObjectNumbers.checkedFrame(seenFrom), 'world'), m = obj.vector(1, value, noise); return; end
            m = obj.seen(@(T) T(:, 1), [1; 1], value(:), noise);
        end

        function m = position(obj, value, noise, varargin)
            %POSITION The measured position in the world of a point of the body, the origin if no offset is given.
            %   m = obj.position(value, noise, offset)
            m = obj.vector(2, value, noise, varargin{:});
        end

        function m = points(obj, points, measured, noise)
            %POINTS The positions of known points of the world as the body sees them. NaN means that a number is missing.
            x = nuga.filtering.ObjectNumbers.columns(points, 3);
            m = obj.seen(@(T) x - T(:, 2), [-1; 2], nuga.filtering.ObjectNumbers.columns(measured, 3), noise);
        end

        function m = directions(obj, directions, measured, noise)
            %DIRECTIONS Known directions of the world as the body sees them, such as the magnetic field.
            %   All are used as unit vectors.
            x = nuga.filtering.ObjectNumbers.units(directions, 3);
            m = obj.seen(@(T) x, zeros(2, 0), nuga.filtering.ObjectNumbers.units(measured, 3), noise);
        end

        function m = landmarks(obj, indices, measured, noise)
            %LANDMARKS The positions of landmarks of the state as the body sees them. The first landmark has the index 1.
            index = reshape(indices, 1, []) + 2;
            if any(index < 3 | index > obj.Poses.Count), error('nuga:IndexError', 'There is no landmark with this index.'); end
            m = obj.seen(@(T) T(:, index) - T(:, 2), [-1; 2], nuga.filtering.ObjectNumbers.columns(measured, 3), noise, index);
        end
    end

    methods (Access = private)
        function m = seen(obj, world, parts, value, noise, index)
            %SEEN Points or vectors of the world with the components of the body.
            %   Each column of parts is a factor and the index of a vector: the sum of them moves with the state. index has one more
            %   vector for each object.
            if nargin < 6, index = []; end
            s = obj.Poses;
            m = obj.custom(@(R, T) nuga.filtering.ExtendedPoseMeasurements.inBody(s, R, world(T), parts, index), value, noise, 'world');
        end
    end

    methods (Static, Hidden)
        function y = predicted(s, f, x)
            if iscell(x), x = x{1}; end
            [versor, rates] = s.bodyRates(x);
            [R, T] = s.decode(versor);
            if isempty(rates), y = reshape(f(R, T), [], 1); return; end
            [y, H] = f(R, T);
            y = nuga.filtering.NumbersWithRates(y(:), H * rates);
        end

        function [y, H] = shifted(R, T, index, range, p, offset)
            y = T(:, index) + R * offset;
            H = zeros(3, p);
            H(:, 1:3) = -R * nuga.geometry.VelocityField.crossMatrix(offset); H(:, range) = R;
        end

        function [y, H] = inBody(s, R, x, parts, index)
            y = R.' * x;
            H = zeros(numel(y), s.Dimension);
            for k = 1:size(y, 2)
                rows = 3 * k - 2:3 * k;
                H(rows, 1:3) = nuga.geometry.VelocityField.crossMatrix(y(:, k));
                all = parts;
                if ~isempty(index), all = [parts, [1; index(k)]]; end
                for q = all, r = s.rangeOf(q(2)); H(rows, r) = H(rows, r) + q(1) * eye(3); end
            end
        end
    end
end
