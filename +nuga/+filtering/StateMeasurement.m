classdef StateMeasurement
    %STATEMEASUREMENT A measured value of a function of the state.
    %   m = nuga.filtering.StateMeasurement(f, value, noise)            measured numbers. The values that are NaN are missing.
    %   m = nuga.filtering.StateMeasurement(f, measured)                a measured nuga.filtering.Gaussian
    %   m = nuga.filtering.StateMeasurement(..., 'InvariantSide', side, 'GroupSize', count)
    %
    %     residual linearize
    %
    %   f gets the state as a tangent and returns numbers, vectors, a versor or a blade. For the unscented update it gets plain
    %   states. If the measured value is a versor or a blade, the curvature of its space is included, because the derivative of
    %   the difference is exact.
    %
    %   InvariantSide is the side of the versor error, 'body' or 'world', for which the measurement has a derivative that does not
    %   depend on the estimate, if there is one.
    %
    %   Every GroupSize numbers in a row belong to one object, such as the coordinates of one point. A robust loss gives them a common
    %   weight. Without it, all numbers belong together.
    %
    %   See also nuga.filtering.KalmanFilter, nuga.filtering.NumbersWithRates.

    properties (SetAccess = private)
        Function
        Measured
        InvariantSide = ''
        Groups = []         % the number of the object of each measured number, or [] if all numbers belong together
    end

    properties (SetAccess = private, Hidden)
        NeedsRates = false  % the numbers belong to a basis that can jump from one state to the next: no unscented update
    end

    methods
        function obj = StateMeasurement(f, measured, varargin)
            if nargin == 0, return; end
            present = [];
            if ~isa(measured, 'nuga.filtering.Gaussian')
                if isempty(varargin), error('nuga:ValueError', 'Measured numbers need a noise.'); end
                z = double(measured(:));
                R = nuga.filtering.Covariance.of(varargin{1}, numel(z));
                varargin(1) = [];
                present = ~isnan(z);
                if ~all(present)
                    f = @(x) nuga.filtering.StateMeasurement.onlyPresent(f(x), present);
                    z = z(present); R = R.selectRows(present);
                end
                measured = nuga.filtering.Gaussian(z, R);
            end
            o = nuga.filtering.Support.options(struct('InvariantSide', '', 'NeedsRates', false, 'GroupSize', []), varargin);
            obj.Function = f;
            obj.Measured = measured;
            obj.InvariantSide = o.InvariantSide;
            obj.NeedsRates = o.NeedsRates;
            if ~isempty(o.GroupSize)
                if isempty(present), present = true(measured.Dimension, 1); end
                groups = nuga.filtering.GroupWhitening.labels(numel(present), o.GroupSize);
                obj.Groups = groups(present);
            end
        end

        function r = residual(obj, x)
            %RESIDUAL The measured value minus the predicted value, in the coordinates of the measured value.
            s = obj.Measured.States;
            r = -s.difference(obj.Measured.Mean, s.readRates(obj.Function(x)));
        end

        function [r, H] = linearize(obj, states, x)
            %LINEARIZE The residual and the derivative of the prediction by the coordinates of the state.
            s = obj.Measured.States;
            [y, H] = s.readRates(obj.Function(states.withRates(x, eye(states.Dimension))));
            d = s.difference(obj.Measured.Mean, y);
            r = -d;
            if isempty(H), H = zeros(s.Dimension, states.Dimension); end
            if ~isa(s, 'nuga.filtering.VectorStates'), H = s.moveDerivativeAt(obj.Measured.Mean, d, y) \ H; end
        end
    end

    methods (Static, Hidden)
        function y = onlyPresent(y, present)
            %ONLYPRESENT The predictions of the values that are not missing.
            [v, rates] = nuga.filtering.NumbersWithRates.read(y);
            y = v(present);
            if ~isempty(rates), y = nuga.filtering.NumbersWithRates(y, rates(present, :)); end
        end
    end
end
