classdef InertialFilter < nuga.filtering.KalmanFilter
    %INERTIALFILTER The Kalman filter for a body with sensors for its angular velocity and its acceleration.
    %   f = nuga.filtering.InertialFilter.create(rotation, velocity, position, covariance, ...)
    %   f = nuga.filtering.InertialFilter(start, ...)       start is a nuga.filtering.Gaussian of an extended pose and six biases
    %
    %     predictInertial addLandmark addKnownLandmark removeLandmark vector
    %
    %   The state is an extended pose (velocity, position, landmarks) and the six biases of the sensor. A zero covariance of the
    %   biases means that they are known. The error on the body side follows a linear law exactly if the biases are known. With
    %   unknown biases the law holds to first order. The options are 'Gravity' (default [0; 0; -9.80665]), 'ConingCorrection' and
    %   those of nuga.filtering.KalmanFilter. The property Measurements makes the measurements for update.
    %
    %   With 'ConingCorrection', true, a step takes into account that the angular velocity and the acceleration change during the
    %   step. Their slopes come from the difference to the step before, so this needs steps that follow each other without a gap.
    %
    %   Example
    %     f = nuga.filtering.InertialFilter.create(eye(3), [0; 0; 0], [0; 0; 0], 0.01);
    %     f.predictInertial([0; 0; 0.1], [0; 0; 9.80665], 0.01, 1e-4);
    %     f.update(f.Measurements.position([0; 0; 0.01], 0.01));
    %     f.Position
    %
    %   See also nuga.filtering.ExtendedPoseStates, nuga.filtering.ExtendedPoseMeasurements.

    properties (SetAccess = private)
        Gravity
        ConingCorrection = false
    end

    properties (Access = private)
        LastStep = []   % the measured numbers and the time of the last step
    end

    properties (Dependent)
        Poses           % the space of the extended pose. It changes with the number of landmarks.
        Measurements    % makes measurements with the landmarks that the state has now
        Rotation
        Velocity
        Position
        Landmarks       % the positions of the landmarks in the world, one in each column
        Biases          % the biases of the angular velocity (three numbers) and of the acceleration
    end

    methods
        function obj = InertialFilter(start, varargin)
            k = find(strcmp(varargin(1:2:end), 'Gravity'), 1); gravity = [0; 0; -9.80665];
            if ~isempty(k), gravity = varargin{2 * k}; varargin(2 * k - 1:2 * k) = []; end
            k = find(strcmp(varargin(1:2:end), 'ConingCorrection'), 1); coning = false;
            if ~isempty(k), coning = varargin{2 * k}; varargin(2 * k - 1:2 * k) = []; end
            obj@nuga.filtering.KalmanFilter(start, varargin{:});
            s = start.States;
            if ~(isa(s, 'nuga.filtering.ProductStates') && numel(s.Parts) == 2 && isa(s.Parts{1}, 'nuga.filtering.ExtendedPoseStates') ...
                    && s.Parts{1}.Count >= 2 && strcmp(s.Parts{1}.Side, 'body') && s.Parts{2}.Dimension == 6)
                error('nuga:ValueError', 'The state must be an extended pose with its error on the body side, and six biases.');
            end
            obj.Gravity = gravity(:);
            obj.ConingCorrection = logical(coning);
        end

        function s = get.Poses(obj), s = obj.States.Parts{1}; end
        function m = get.Measurements(obj), m = nuga.filtering.ExtendedPoseMeasurements(obj.States); end
        function R = get.Rotation(obj), R = obj.Poses.decode(obj.Mean{1}); end
        function v = get.Velocity(obj), [~, T] = obj.Poses.decode(obj.Mean{1}); v = T(:, 1); end
        function v = get.Position(obj), [~, T] = obj.Poses.decode(obj.Mean{1}); v = T(:, 2); end
        function v = get.Landmarks(obj), [~, T] = obj.Poses.decode(obj.Mean{1}); v = T(:, 3:end); end
        function b = get.Biases(obj), b = obj.Mean{2}; end

        function g = vector(obj, index)
            %VECTOR One vector of the state with its covariance in the world: 1 the velocity, 2 the position, then the landmarks.
            [R, T] = obj.Poses.decode(obj.Mean{1});
            g = nuga.filtering.Gaussian(T(:, index), obj.Covariance.block(obj.Poses.rangeOf(index)).map(R));
        end

        function predictInertial(obj, angularVelocity, acceleration, time, noise, biasNoise)
            %PREDICTINERTIAL A step with the measured angular velocity and acceleration of the body.
            %   f.predictInertial(angularVelocity, acceleration, time, noise, biasNoise)
            %
            %   noise is the covariance of the six measured numbers, the means over the step. biasNoise is the covariance of the
            %   change of the biases in the step.
            if nargin < 5, noise = []; end
            if nargin < 6, biasNoise = []; end
            Q = nuga.filtering.Covariance.of(noise, 6); change = nuga.filtering.Covariance.of(biasNoise, 6);
            s = obj.Poses; u = [angularVelocity(:); acceleration(:)]; gravity = obj.Gravity;
            slopes = [];
            if obj.ConingCorrection
                if ~isempty(obj.LastStep), slopes = 2 / (time + obj.LastStep(7)) * (u - obj.LastStep(1:6)); end
                obj.LastStep = [u; time];
            end
            obj.predictWith(@(x) nuga.filtering.InertialFilter.stepOf(s, x, u, time, gravity, Q, change, slopes));
        end

        function index = addLandmark(obj, seen, noise)
            %ADDLANDMARK Adds a landmark that the body sees at a place for the first time, and returns its index.
            %   The smoother starts again here, because the state gets another dimension. noise can have unknown directions, such as
            %   the distance of a landmark that only has a direction.
            y = seen(:);
            H = zeros(3, obj.States.Dimension);
            H(:, 1:3) = -nuga.geometry.VelocityField.crossMatrix(y); H(:, obj.Poses.rangeOf(2)) = eye(3);
            index = obj.add(obj.Position + obj.Rotation * y, H, nuga.filtering.Covariance.of(noise, 3));
        end

        function index = addKnownLandmark(obj, position, covariance)
            %ADDKNOWNLANDMARK Adds a landmark with an independent estimate of its position in the world, and returns its index.
            if nargin < 3, covariance = []; end
            P = nuga.filtering.Covariance.of(covariance, 3);
            index = obj.add(position(:), zeros(3, obj.States.Dimension), P.map(obj.Rotation.'));
        end

        function removeLandmark(obj, index)
            %REMOVELANDMARK Removes a landmark. The later ones get the next lower index. The smoother starts again here.
            if ~(index >= 1 && index <= obj.Poses.Count - 2), error('nuga:IndexError', 'There is no landmark with this index.'); end
            [R, T] = obj.Poses.decode(obj.Mean{1});
            rows = setdiff(1:obj.States.Dimension, obj.Poses.rangeOf(index + 2));
            T(:, index + 2) = [];
            obj.replace(R, T, obj.Covariance.block(rows));
        end
    end

    methods (Static)
        function f = create(rotation, velocity, position, covariance, varargin)
            %CREATE The filter with a first estimate.
            %   f = nuga.filtering.InertialFilter.create(rotation, velocity, position, covariance, 'Biases', b, 'BiasCovariance', P, ...)
            %
            %   covariance belongs to the nine coordinates of nuga.filtering.ExtendedPoseStates: the rotation, the velocity and the
            %   position, each with components along the axes of the body. The first three biases belong to the angular velocity.
            values = struct('Biases', zeros(6, 1), 'BiasCovariance', []);
            for name = fieldnames(values).'
                k = find(strcmp(varargin(1:2:end), name{1}), 1);
                if ~isempty(k), values.(name{1}) = varargin{2 * k}; varargin(2 * k - 1:2 * k) = []; end
            end
            C = @nuga.filtering.Covariance.of;
            s = nuga.filtering.ExtendedPoseStates(2);
            P = nuga.filtering.Covariance.join(C(covariance, 9), C(values.BiasCovariance, 6));
            states = nuga.filtering.ProductStates(s, nuga.filtering.VectorStates(6));
            start = nuga.filtering.Gaussian(states, {s.encode(rotation, velocity, position), values.Biases(:)}, P);
            f = nuga.filtering.InertialFilter(start, varargin{:});
        end
    end

    methods (Static, Hidden)
        function [y, F, P] = stepOf(s, x, u, time, gravity, Q, change, slopes)
            %STEPOF The next state, the derivative and the noise of a step.
            u = u - x{2};
            [z, A, B] = s.inertialStep(x{1}, u(1:3), u(4:6), time, gravity, slopes);
            y = {z, x{2}};
            F = [A, -B; zeros(6, s.Dimension), eye(6)];
            P = nuga.filtering.Covariance.join(Q.map(B), change);
        end
    end

    methods (Access = private)
        function index = add(obj, position, H, noise)
            n = obj.Poses.Dimension; m = obj.States.Dimension; one = eye(m); place = eye(m + 3);
            [R, T] = obj.Poses.decode(obj.Mean{1});
            P = obj.Covariance.map([one(1:n, :); H; one(n + 1:end, :)]) + noise.fixed().map(place(:, n + 1:n + 3));
            obj.replace(R, [T, position], P);
            index = obj.Poses.Count - 2;
        end

        function replace(obj, R, T, P)
            s = nuga.filtering.ExtendedPoseStates(size(T, 2)); vectors = num2cell(T, 1);
            states = nuga.filtering.ProductStates(s, obj.States.Parts{2});
            obj.restart(nuga.filtering.Gaussian(states, {s.encode(R, vectors{:}), obj.Mean{2}}, P));
        end
    end
end
