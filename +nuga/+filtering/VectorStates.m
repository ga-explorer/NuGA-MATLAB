classdef VectorStates < nuga.filtering.StateSpace
    %VECTORSTATES Vectors, whose changes are added.
    %   s = nuga.filtering.VectorStates(n)
    %
    %   A function of a state gets the vector as a nuga.calculus.VectorTangent, with one direction for each coordinate, or as a
    %   numeric column for sample points. Use nuga.filtering.NumbersWithRates.components(x) to get the components of both.
    %
    %   See also nuga.filtering.StateSpace, nuga.filtering.NumbersWithRates.

    properties (SetAccess = private)
        Dimension = 0
    end

    methods
        function obj = VectorStates(n)
            if nargin > 0, obj.Dimension = n; end
        end

        function x = check(obj, x)
            %CHECK The state as a column.
            x = double(x(:));
            if numel(x) ~= obj.Dimension, error('nuga:ValueError', 'Expected %d numbers.', obj.Dimension); end
        end

        function y = moveBy(~, x, change), y = x + change; end
        %MOVEBY The state after a change.
        function d = difference(~, x, y), d = y(:) - x; end
        %DIFFERENCE The change from x to y.

        function t = withRates(obj, x, rates)
            %WITHRATES The vector with its rates.
            t = nuga.calculus.VectorTangent(nuga.EuclideanQuadraticSpace.euclidean(obj.Dimension), x, rates);
        end

        function [x, rates] = readRates(~, t)
            %READRATES The numbers and their derivative matrix.
            [x, rates] = nuga.filtering.NumbersWithRates.read(t);
        end

        function J = moveDerivative(obj, ~, ~), J = eye(obj.Dimension); end
        %MOVEDERIVATIVE The unit matrix.
        function J = startDerivative(obj, ~, ~), J = -eye(obj.Dimension); end
        %STARTDERIVATIVE The negative unit matrix.
    end
end
