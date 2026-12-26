classdef MotorFilter < nuga.filtering.KalmanFilter
    %MOTORFILTER The Kalman filter for a versor X that takes the coordinates of a body to those of the world.
    %   f = nuga.filtering.MotorFilter(start, ...)      with the options of nuga.filtering.KalmanFilter
    %
    %     predictVelocity predictMotion
    %
    %   The first state is a nuga.filtering.Gaussian of nuga.filtering.MotorStates. The property Measurements makes the
    %   measurements for update.
    %
    %   Example
    %     s = nuga.filtering.MotorStates(nuga.geometry.PGaGeometricSpace.create(3));
    %     f = nuga.filtering.MotorFilter(nuga.filtering.Gaussian(s, s.identity(), 0.1));
    %     f.predictVelocity(s.changeOf('Linear', [1; 0; 0]), 0.1, 1e-4);
    %     f.update(f.Measurements.points([1; 0; 0], [0.95; 0; 0], 0.01));
    %
    %   See also nuga.filtering.MotorMeasurements, nuga.filtering.MotorStates.

    properties (Dependent)
        Measurements
    end

    methods
        function obj = MotorFilter(start, varargin)
            obj@nuga.filtering.KalmanFilter(start, varargin{:});
            if ~isa(start.States, 'nuga.filtering.MotorStates'), error('nuga:ValueError', 'The state must be a versor of MotorStates.'); end
        end

        function m = get.Measurements(obj), m = nuga.filtering.MotorMeasurements(obj.States); end

        function predictVelocity(obj, velocity, time, noise, frame)
            %PREDICTVELOCITY A motion with a constant velocity.
            %   f.predictVelocity(velocity, time, noise, frame)
            %
            %   The state becomes X exp(t v + w) for a velocity in the 'body' (default), and exp(t v + w) X in the 'world'. velocity
            %   has the coordinates of nuga.filtering.MotorStates, or is a nuga.geometry.RigidVelocity. noise is the covariance of
            %   w, the error of the whole step.
            if nargin < 4, noise = []; end
            if nargin < 5, frame = 'body'; end
            s = obj.States;
            if isa(velocity, 'nuga.geometry.RigidVelocity')
                velocity = s.changeOf('Linear', velocity.Linear, 'Angular', velocity.Angular, 'Scale', velocity.Scale);
            end
            change = time * velocity(:);
            A = s.commutatorMatrix(change);
            if strcmp(nuga.filtering.ObjectNumbers.checkedFrame(frame), 'body'), A = -A; end
            Q = nuga.filtering.Covariance.of(noise, s.Dimension).map(nuga.filtering.VersorStates.phi(A));
            obj.predictStep(s.changeVersor(change), Q, frame, frame);
        end

        function predictMotion(obj, motion, frame)
            %PREDICTMOTION A measured motion M with its uncertainty: X M for a motion in the 'body' (default), M X in the 'world'.
            if nargin < 3, frame = 'body'; end
            obj.predictStep(motion.Mean, motion.Covariance, nuga.filtering.ObjectNumbers.checkedFrame(frame), motion.States.Side);
        end
    end

    methods (Access = private)
        function predictStep(obj, step, Q, frame, side)
            s = obj.States;
            back = s.adjointMatrix(step.getInverse()); ahead = s.adjointMatrix(step);
            % The error of the step on the side of its frame.
            if ~strcmp(side, frame)
                if strcmp(frame, 'body'), Q = Q.map(back); else, Q = Q.map(ahead); end
            end
            obj.predictWith(@(x) nuga.filtering.MotorFilter.stepOf(s, x, step, Q, strcmp(frame, 'body'), back, ahead));
        end
    end

    methods (Static, Hidden)
        function [y, F, P] = stepOf(s, x, step, Q, inBody, back, ahead)
            %STEPOF The next state, the derivative and the noise of a step.
            F = eye(s.Dimension); P = Q; isBody = strcmp(s.Side, 'body');
            if inBody
                y = x.compose(step);
                if isBody, F = back; else, P = Q.map(s.adjointMatrix(y)); end
            else
                y = step.compose(x);
                if isBody, P = Q.map(s.adjointMatrix(y.getInverse())); else, F = ahead; end
            end
        end
    end
end
