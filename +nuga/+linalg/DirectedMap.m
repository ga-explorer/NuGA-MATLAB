classdef (Abstract) DirectedMap
    %DIRECTEDMAP Base class of the linear maps of R^n that are stored by planes and directions.
    %   The maps are nuga.linalg.PlanarRotation, nuga.linalg.DirectionalScaling,
    %   nuga.linalg.HyperplaneReflection and nuga.linalg.MapSequence (maps applied one after the
    %   other). Applying a stored map to m vectors costs O(n m), against O(n^2 m) for a matrix.
    %
    %     Y = map.apply(X)        maps the columns of X (n x m)
    %     A = map.toMatrix()      the n x n matrix, with Y = A * X
    %     map.inverse()           the inverse map
    %     map.then(g, h, ...)     this map, then g, then h, as a MapSequence
    %     map.Dimension           n
    %     map.SwapsHandedness     true when the determinant is negative
    %
    %   See also nuga.linalg.PlanarRotation, nuga.linalg.MapSequence.

    properties (Dependent)
        Dimension           % dimension n of the space
        SwapsHandedness     % true when the determinant is negative
    end

    methods (Abstract)
        Y = apply(obj, X)       % images of the columns of X
        g = inverse(obj)        % inverse map
    end

    methods (Abstract, Hidden)
        n = dimensionImpl(obj)
        tf = swapsHandednessImpl(obj)
    end

    methods
        function n = get.Dimension(obj), n = obj.dimensionImpl(); end
        function tf = get.SwapsHandedness(obj), tf = obj.swapsHandednessImpl(); end

        function A = toMatrix(obj)
            %TOMATRIX The n x n matrix of the map.
            A = obj.apply(eye(obj.Dimension));
        end

        function g = then(obj, varargin)
            %THEN This map followed by the others in order, as a nuga.linalg.MapSequence.
            g = nuga.linalg.MapSequence(obj.Dimension, [{obj}, varargin]);
        end
    end

    methods (Static, Hidden)
        function v = unit(v, what)
            %UNIT v as a unit column; an error for a zero or not finite vector.
            if nargin < 2, what = 'direction'; end
            v = double(v);
            if ~isvector(v)
                error('nuga:ValueError', 'The %s must be a vector.', what);
            end
            v = v(:);
            scale = max(abs(v));
            if scale == 0 || ~all(isfinite(v))
                error('nuga:ValueError', 'The %s must be finite and not zero.', what);
            end
            v = v / scale;
            v = v / norm(v);
        end

        function r = orthogonalUnit(u, v)
            %ORTHOGONALUNIT Unit component of v orthogonal to the unit vector u, or [] when it is lost in rounding errors.
            r = v - (u.' * v) * u;
            if norm(r) <= 4e-16 * norm(v)
                r = [];
                return;
            end
            r = r / norm(r);
            r = r - (u.' * r) * u;          % once more, for orthogonality to rounding accuracy
            r = r / norm(r);
        end
    end
end
