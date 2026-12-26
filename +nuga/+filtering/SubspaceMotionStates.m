classdef SubspaceMotionStates < nuga.filtering.StateSpace
    %SUBSPACEMOTIONSTATES A subspace and the velocity with which it turns.
    %   s = nuga.filtering.SubspaceMotionStates(space, dimension)
    %
    %   A state is a cell row {blade, velocity}, where the velocity is a tangent bivector. Both parts of a change have the
    %   coordinates of nuga.filtering.SubspaceStates. The velocity follows the subspace by parallel transport.
    %
    %   See also nuga.filtering.SubspaceStates, nuga.calculus.Geodesics.

    properties (SetAccess = private)
        Subspaces       % the nuga.filtering.SubspaceStates of the first part
    end

    properties (Dependent)
        Dimension
    end

    methods
        function obj = SubspaceMotionStates(space, dimension)
            if nargin > 0, obj.Subspaces = nuga.filtering.SubspaceStates(space, dimension); end
        end

        function d = get.Dimension(obj), d = 2 * obj.Subspaces.Dimension; end

        function x = check(obj, x)
            %CHECK The state with the tangent part of the velocity.
            s = obj.Subspaces;
            blade = s.check(x{1});
            x = {blade, s.changeBivector(blade, s.changeCoordinates(blade, x{2}))};
        end

        function y = moveBy(obj, x, change)
            %MOVEBY The state after a change.
            s = obj.Subspaces; G = nuga.calculus.Geodesics; blade = x{1};
            [d, u] = obj.halves(change);
            way = s.changeBivector(blade, d);
            stop = G.exponential(blade, way);
            turned = G.parallelTransport(blade, way, x{2} + s.changeBivector(blade, u));
            y = {stop, s.changeBivector(stop, s.changeCoordinates(stop, turned))};
        end

        function d = difference(obj, x, y)
            %DIFFERENCE The change from x to y.
            s = obj.Subspaces; G = nuga.calculus.Geodesics;
            back = G.parallelTransport(y{1}, G.logarithm(y{1}, x{1}), y{2});
            d = [s.difference(x{1}, y{1}); s.changeCoordinates(x{1}, back) - s.changeCoordinates(x{1}, x{2})];
        end

        function t = withRates(obj, x, rates)
            %WITHRATES The state with its rates as {SubspaceTangent, BivectorTangent}.
            s = obj.Subspaces; blade = x{1};
            [d, u] = obj.halves(rates);
            W = s.plainGenerator(x{2});
            dW = nuga.calculus.MatrixFunctions.pages(@(m, t) m + t * W - W * t, s.generators(blade, u), s.generators(blade, d));
            t = {s.withRates(blade, d), nuga.calculus.Geodesics.flatBivector(s.Space, nuga.calculus.Geodesics.euclideanFactor(s.Space), W, dW)};
        end

        function [x, rates] = readRates(obj, t)
            %READRATES The state and the coordinates of its rates.
            s = obj.Subspaces;
            known = find(cellfun(@(z) isa(z, 'nuga.calculus.Tangent'), t), 1);
            if isempty(known), x = t; rates = []; return; end
            p = t{known}.DirectionCount;
            [blade, d] = s.readRates(t{1});
            if isempty(d), d = zeros(s.Dimension, p); end
            rates = [d; s.turnedRates(blade, t{2}, s.generators(blade, d))];
            velocity = t{2};
            if isa(velocity, 'nuga.calculus.BivectorTangent'), velocity = velocity.Value; end
            x = {blade, velocity};
        end

        function J = moveDerivative(obj, x, change)
            %MOVEDERIVATIVE The derivative of moveBy by the change.
            s = obj.Subspaces; G = nuga.calculus.Geodesics;
            [d, u] = obj.halves(change); [one, other] = obj.halves(eye(obj.Dimension));
            way = s.directed(x{1}, d, one); more = s.directed(x{1}, u, other);
            [~, J] = obj.readRates({G.exponential(x{1}, way), G.parallelTransport(x{1}, way, more + x{2})});
        end

        function J = moveDerivativeAt(obj, x, change, stop)
            %MOVEDERIVATIVEAT moveDerivative in the coordinates of another blade for the same subspace.
            s = obj.Subspaces;
            J = kron(eye(2), s.frameChange(s.moveBy(x{1}, obj.halves(change)), stop{1})) * obj.moveDerivative(x, change);
        end

        function J = startDerivative(obj, x, change)
            %STARTDERIVATIVE The derivative of the difference by its start.
            s = obj.Subspaces; G = nuga.calculus.Geodesics; k = s.Dimension; one = eye(k);
            stop = obj.moveBy(x, change);
            back = G.parallelTransport(stop{1}, G.logarithm(stop{1}, s.withRates(x{1}, one)), stop{2});
            J = [s.startDerivative(x{1}, obj.halves(change)), zeros(k); s.turnedRates(x{1}, back, s.generators(x{1}, one)), -one];
        end
    end

    methods (Access = private)
        function [d, u] = halves(obj, change)
            k = obj.Subspaces.Dimension;
            if isvector(change), change = change(:); end
            d = change(1:k, :); u = change(k + 1:end, :);
        end
    end
end
