classdef RoundFilter < nuga.filtering.KalmanFilter
    %ROUNDFILTER The Kalman filter for a circle or a sphere that moves with known or uncertain motions.
    %   f = nuga.filtering.RoundFilter(start, ...)      with the options of nuga.filtering.KalmanFilter
    %
    %     predictMotion
    %
    %   The first state is a nuga.filtering.Gaussian of nuga.filtering.RoundStates. The property Measurements makes the
    %   measurements for update.
    %
    %   See also nuga.filtering.RoundStates, nuga.filtering.RoundMeasurements.

    properties (Dependent)
        Measurements
    end

    methods
        function obj = RoundFilter(start, varargin)
            obj@nuga.filtering.KalmanFilter(start, varargin{:});
            if ~isa(start.States, 'nuga.filtering.RoundStates'), error('nuga:ValueError', 'The state must be a round object.'); end
        end

        function m = get.Measurements(obj), m = nuga.filtering.RoundMeasurements(obj.States); end

        function predictMotion(obj, motion, noise)
            %PREDICTMOTION The object moves with a rigid motion or a similarity with an uncertainty, a versor of PGA or CGA.
            %   f.predictMotion(motion, noise)
            %
            %   motion is a nuga.filtering.Gaussian of nuga.filtering.MotorStates. noise is the covariance of more changes of the
            %   object, in the coordinates of nuga.filtering.RoundStates.
            if nargin < 3, noise = []; end
            s = obj.States; m = motion.States;
            if ~isa(m, 'nuga.filtering.MotorStates') || m.N ~= s.N
                error('nuga:ValueError', 'The motion must be a versor of MotorStates for the space of the object.');
            end
            step = m.Geometry.decodeMotion(motion.Mean);
            P = motion.withSide('world').Covariance;
            more = nuga.filtering.Covariance.of(noise, s.Dimension);
            fields = m.Fields;
            obj.predictWith(@(x) nuga.filtering.RoundFilter.stepOf(s, x, step, P, more, fields));
        end
    end

    methods (Static, Hidden)
        function [y, F, Q] = stepOf(s, x, step, P, more, fields)
            %STEPOF The moved object, the derivative and the noise.
            R = step.Rotation; r = step.ScalingFactor;
            [B, V] = s.frame(x);
            y = struct('Center', r * R * x.Center + step.Translation, 'Direction', [], 'Radius', r * x.Radius);
            if ~isempty(s.Directions), y.Direction = s.Directions.Space.subspace(R * x.Direction.BasisMatrix, 1); end
            [B2, V2] = s.frame(y);
            F = blkdiag(r * R, kron(V2.' * R * V, B2.' * R * B), 1);
            G = zeros(s.Dimension, numel(fields.Scale)); turn = s.directionRange();
            for i = 1:size(G, 2)
                W = fields.Angular(:, :, i);
                G(1:s.N, i) = fields.Linear(:, i) + W * y.Center + fields.Scale(i) * y.Center;
                G(turn, i) = reshape((V2.' * W * B2).', [], 1);
                G(end, i) = fields.Scale(i);
            end
            Q = P.map(G) + more;
        end
    end
end
