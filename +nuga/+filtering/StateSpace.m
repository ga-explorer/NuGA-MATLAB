classdef (Abstract) StateSpace
    %STATESPACE States with coordinates for their small changes.
    %   The covariance of a nuga.filtering.Gaussian belongs to these coordinates.
    %
    %     nuga.filtering.VectorStates          the change is added
    %     nuga.filtering.VersorStates          the change is the exponential of a bivector, on the body side X exp(d) or on the
    %                                          world side exp(d) X. nuga.filtering.MotorStates are the versors of PGA and CGA.
    %     nuga.filtering.SubspaceStates        the change is a geodesic, with a tangent bivector as direction
    %     nuga.filtering.SubspaceMotionStates  a subspace together with its velocity
    %     nuga.filtering.ProductStates         several states together
    %
    %   A new kind of state needs the property Dimension and the methods below.
    %
    %   See also nuga.filtering.Gaussian, nuga.filtering.KalmanFilter.

    methods (Abstract)
        y = moveBy(obj, x, change)              % the state after a change
        d = difference(obj, x, y)               % the change from x to y. An error if it is not unique.
        t = withRates(obj, x, rates)            % the state with its rates. Each column of rates has the coordinates of a direction.
        [x, rates] = readRates(obj, t)          % the inverse of withRates. The rates are [] for a plain state.
        J = moveDerivative(obj, x, change)      % moveBy(x, change + e) = moveBy(moveBy(x, change), J e) to first order
        J = startDerivative(obj, x, change)     % the derivative of difference(x, y) when x moves, at y = moveBy(x, change)
    end

    methods
        function x = check(~, x)
            %CHECK The state in the form that the other methods expect.
        end

        function J = moveDerivativeAt(obj, x, change, ~)
            %MOVEDERIVATIVEAT moveDerivative with the coordinates of the result at another object for the same state.
            %   The coordinates of a subspace belong to the blade object.
            J = obj.moveDerivative(x, change);
        end
    end
end
