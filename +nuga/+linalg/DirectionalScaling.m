classdef DirectionalScaling < nuga.linalg.DirectedMap
    %DIRECTIONALSCALING Scales the component along one direction and keeps the orthogonal complement.
    %   f = nuga.linalg.DirectionalScaling(direction, factor) is x + (factor - 1) (d . x) d with
    %   the unit vector d of direction. The factor 0 gives the orthogonal projection along d, and
    %   the factor -1 the reflection nuga.linalg.HyperplaneReflection.
    %
    %   Example
    %     nuga.linalg.DirectionalScaling([1 1], 3).toMatrix()      % [2 1; 1 2]
    %
    %   See also nuga.linalg.HyperplaneReflection, nuga.linalg.MapSequence.scalings.

    properties (SetAccess = immutable)
        Direction   % unit direction (column)
        Factor      % scaling factor along Direction
    end

    methods
        function obj = DirectionalScaling(direction, factor)
            %DIRECTIONALSCALING DirectionalScaling(direction, factor); direction need not be a unit vector.
            if nargin > 0
                obj.Direction = nuga.linalg.DirectedMap.unit(direction);
                obj.Factor = double(factor);
            end
        end

        function Y = apply(obj, X)
            %APPLY Scale the columns of X.
            Y = X + obj.Direction * ((obj.Factor - 1) * (obj.Direction.' * X));
        end

        function g = inverse(obj)
            %INVERSE The scaling by 1 / Factor; an error for the factor 0.
            if obj.Factor == 0
                error('nuga:ZeroDivisionError', 'A scaling by 0 has no inverse.');
            end
            g = nuga.linalg.DirectionalScaling(obj.Direction, 1 / obj.Factor);
        end
    end

    methods (Hidden)
        function n = dimensionImpl(obj), n = numel(obj.Direction); end
        function tf = swapsHandednessImpl(obj), tf = obj.Factor < 0; end
    end
end
