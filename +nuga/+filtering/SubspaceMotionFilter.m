classdef SubspaceMotionFilter < nuga.filtering.KalmanFilter
    %SUBSPACEMOTIONFILTER The Kalman filter for a subspace that turns with a slowly changing velocity.
    %   f = nuga.filtering.SubspaceMotionFilter(start, ...)     with the options of nuga.filtering.KalmanFilter
    %
    %     predictMotion
    %
    %   The first state is a nuga.filtering.Gaussian of nuga.filtering.SubspaceMotionStates. The property Measurements makes the
    %   measurements for update.
    %
    %   Example
    %     e = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     s = nuga.filtering.SubspaceMotionStates(e, 1);
    %     f = nuga.filtering.SubspaceMotionFilter(nuga.filtering.Gaussian(s, {e.subspace([1; 0; 0]), e.bivector(zeros(3))}, 0.1));
    %     f.predictMotion(0.1, 0.01);
    %     f.update(f.Measurements.vectors([1; 0.1; 0], 1e-4));
    %
    %   See also nuga.filtering.SubspaceMeasurements, nuga.filtering.SubspaceMotionStates.

    properties (Dependent)
        Measurements
    end

    methods
        function obj = SubspaceMotionFilter(start, varargin)
            obj@nuga.filtering.KalmanFilter(start, varargin{:});
            if ~isa(start.States, 'nuga.filtering.SubspaceMotionStates')
                error('nuga:ValueError', 'The state must be a subspace with its velocity.');
            end
        end

        function m = get.Measurements(obj), m = nuga.filtering.SubspaceMeasurements(obj.States); end

        function predictMotion(obj, time, acceleration)
            %PREDICTMOTION The subspace turns along a geodesic, and its velocity is transported along it.
            %   f.predictMotion(time, acceleration)
            %
            %   acceleration is the variance that each angular velocity gets in a unit of time from random accelerations.
            if nargin < 3, acceleration = 0; end
            if ~(time >= 0 && acceleration >= 0), error('nuga:ValueError', 'The time and the variance must not be negative.'); end
            % The covariance of the integral of white noise and of its second integral.
            root = sqrt(acceleration * time) * [time / sqrt(3), 0; sqrt(3) / 2, 1 / 2];
            noise = nuga.filtering.Covariance(kron(root, eye(obj.States.Subspaces.Dimension)));
            obj.predict(@(x) nuga.filtering.SubspaceMotionFilter.stepOf(x, time), noise);
        end
    end

    methods (Static, Hidden)
        function y = stepOf(x, time)
            way = x{2} * time;
            y = {nuga.calculus.Geodesics.exponential(x{1}, way), nuga.calculus.Geodesics.parallelTransport(x{1}, way, x{2})};
        end
    end
end
