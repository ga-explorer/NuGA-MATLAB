classdef ExtendedPoseStates < nuga.filtering.VersorStates
    %EXTENDEDPOSESTATES The versors of a rotation and several vectors, in the space with the signature (3, 0, count).
    %   s = nuga.filtering.ExtendedPoseStates(count, side)
    %
    %     encode decode inertialStep inertialPrediction covarianceOf rangeOf bodyRates
    %
    %   An extended pose has a rotation R from the body to the world and count vectors of the world, 2 if it is not given. By
    %   convention the first vector is a velocity and the second one is a position. The others are landmarks. The matrices
    %   [R T; 0 1] with the vectors as the columns of T multiply as the versors do. The error of an inertial navigation follows
    %   a linear equation in this group.
    %
    %   The coordinates of a change are the rotation vector and then one vector for each vector of the state. For an error on the
    %   'body' side (default) all of them have components along the axes of the body.
    %
    %   Example
    %     s = nuga.filtering.ExtendedPoseStates(2);
    %     x = s.encode(eye(3), [1; 0; 0], [0; 0; 5]);
    %     y = s.inertialStep(x, [0; 0; 0.1], [0; 0; 9.81], 0.01, [0; 0; -9.81]);
    %     [R, T] = s.decode(y);
    %
    %   See also nuga.filtering.InertialFilter, nuga.filtering.ExtendedPoseMeasurements.

    properties (SetAccess = private)
        Count
    end

    methods
        function obj = ExtendedPoseStates(count, side)
            if nargin < 1, count = 2; end
            if nargin < 2, side = 'body'; end
            if count < 1, error('nuga:ValueError', 'An extended pose has at least one vector.'); end
            n = 3 + count;
            pairs = [3 2; 1 3; 2 1; repmat((1:3).', count, 1), 3 + repelem((1:count).', 3)];
            list = cell(1, size(pairs, 1));
            for k = 1:numel(list)
                B = zeros(n); B(pairs(k, 1), pairs(k, 2)) = 1;
                list{k} = B - B.';
            end
            obj@nuga.filtering.VersorStates(nuga.CanonicalQuadraticSpace.fromSignature(3, 0, count), list, side);
            obj.Count = count;
        end

        function r = rangeOf(obj, index)
            %RANGEOF The coordinates of the vector with this index in a change.
            if ~(index >= 1 && index <= obj.Count), error('nuga:IndexError', 'There is no vector with this index.'); end
            r = 3 * index + (1:3);
        end

        function P = covarianceOf(obj, angular, varargin)
            %COVARIANCEOF Independent errors with one standard deviation for the angle in radians and one for each vector.
            %   P = s.covarianceOf(angle, velocity, position, ...)
            d = [angular, varargin{:}];
            if numel(d) ~= obj.Count + 1, error('nuga:ValueError', 'Expected %d deviations of vectors.', obj.Count); end
            P = nuga.filtering.Covariance.fromDeviations(repelem(d(:), 3));
        end

        function x = encode(obj, rotation, varargin)
            %ENCODE The versor of a rotation matrix and the vectors.
            T = cellfun(@(v) v(:), varargin, 'UniformOutput', false);
            T = [zeros(3, 0), T{:}];
            if ~isequal(size(rotation), [3 3]) || size(T, 2) ~= obj.Count
                error('nuga:ValueError', 'Expected a rotation matrix and %d vectors.', obj.Count);
            end
            % The vectors are linear functions of the points, so their matrix is the inverse transpose of [R T; 0 1].
            x = obj.Space.similitudeFromIsometryMatrix([rotation, zeros(3, obj.Count); -T.' * rotation, eye(obj.Count)], 1);
        end

        function [R, T] = decode(~, versor)
            %DECODE The rotation matrix, and a matrix with the vectors as columns.
            M = versor.getIsometryMatrix();
            R = M(1:3, 1:3);
            T = -R * M(4:end, 1:3).';
        end

        function [x, rates] = bodyRates(obj, x)
            %BODYRATES The versor and the coordinates of its rates on the body side.
            [x, rates] = obj.readRates(x);
            if ~isempty(rates) && ~strcmp(obj.Side, 'body'), rates = obj.adjointMatrix(x.getInverse()) * rates; end
        end

        function [y, F, B] = inertialStep(obj, x, angularVelocity, acceleration, time, gravity, slopes)
            %INERTIALSTEP The state after a time with a constant angular velocity and a constant measured acceleration in the body.
            %   [y, F, B] = s.inertialStep(x, angularVelocity, acceleration, time, gravity, slopes)
            %
            %   An acceleration sensor at rest measures the opposite of gravity. The result is exact. F is the derivative by a
            %   change of x, and B the one by the six numbers of the sensor. F does not depend on x for an error on the body side,
            %   and neither does the law d' = F d depend on the size of d.
            %
            %   slopes is optional: the six changes per second of the angular velocity and of the acceleration, for values that
            %   change linearly around their given means. The first commutator of the Magnus expansion then corrects the result, and
            %   the error is of fifth order in the time. This is the coning and sculling correction of inertial navigation. B keeps
            %   the slopes fixed, as for a bias.
            if obj.Count < 2, error('nuga:ValueError', 'An inertial step needs a velocity and a position.'); end
            hat = @nuga.geometry.VelocityField.crossMatrix;
            w = angularVelocity(:); a = acceleration(:); g = gravity(:);
            % The step is the matrix exp(L). It has the block [1 t; 0 1] below, which moves the position with the velocity.
            bySensor = eye(9, 6); p = zeros(3, 1);
            if nargin > 6 && ~isempty(slopes)
                % The correction is time^2 / 12 times the commutator of L with its slope.
                s = time ^ 2 / 12 * slopes(:); W = hat(s(1:3)); V = hat(s(4:6));
                bySensor(1:6, 1:6) = eye(6) - [W, zeros(3); V, W];
                corrected = bySensor(1:6, 1:6) * [w; a]; w = corrected(1:3); a = corrected(4:6);
                p = -s(4:6);
            end
            L = zeros(5); L(1:3, 1:3) = hat(w); L(1:3, 4) = a; L(1:3, 5) = p; L(4, 5) = 1;
            step = expm(time * L);
            [R, T] = obj.decode(x);
            T2 = T;
            T2(:, 1) = T2(:, 1) + R * step(1:3, 4) + time * g;
            T2(:, 2) = T2(:, 2) + R * step(1:3, 5) + time * T(:, 1) + 0.5 * time ^ 2 * g;
            turn = step(1:3, 1:3);
            vectors = num2cell(T2, 1);
            y = obj.encode(R * turn, vectors{:});
            if nargout < 2, return; end
            % The commutator with L on (rotation, velocity, position).
            C = kron(eye(3), hat(w));
            C(4:6, 1:3) = hat(a); C(7:9, 1:3) = hat(p); C(7:9, 4:6) = -eye(3);
            E = expm([-time * C, eye(9); zeros(9, 18)]);
            F = blkdiag(E(1:9, 1:9), kron(eye(obj.Count - 2), turn.'));
            B = [time * E(1:9, 10:18) * bySensor; zeros(obj.Dimension - 9, 6)];
            if ~strcmp(obj.Side, 'body')
                up = obj.adjointMatrix(y);
                F = up * F * obj.adjointMatrix(x.getInverse()); B = up * B;
            end
        end

        function f = inertialPrediction(obj, angularVelocity, acceleration, time, gravity, noise)
            %INERTIALPREDICTION An inertial step for predictWith of a filter. noise is the covariance of the six measured numbers.
            if nargin < 6, noise = []; end
            Q = nuga.filtering.Covariance.of(noise, 6);
            f = @(x) nuga.filtering.ExtendedPoseStates.withNoise(obj, x, angularVelocity, acceleration, time, gravity, Q);
        end
    end

    methods (Static, Hidden)
        function [y, F, P] = withNoise(s, x, w, a, time, gravity, Q)
            [y, F, B] = s.inertialStep(x, w, a, time, gravity);
            P = Q.map(B);
        end
    end
end
