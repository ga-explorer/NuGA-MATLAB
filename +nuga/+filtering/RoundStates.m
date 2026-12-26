classdef RoundStates < nuga.filtering.StateSpace
    %ROUNDSTATES The round objects of a conformal space: spheres, circles and pairs of points.
    %   s = nuga.filtering.RoundStates(geometry, directionDimension)
    %
    %     decode frame
    %
    %   A state is a struct with the fields Center, Direction and Radius: the sphere around a centre in a plane of any dimension.
    %   Direction is the subspace of the directions of the plane, or [] for a sphere of the whole space. The parts of a round
    %   object with rates are a nuga.calculus.VectorTangent, a SubspaceTangent and a ScalarJet. directionDimension is the
    %   dimension of the plane of the object: 2 for a circle, 3 for a sphere of the space with three dimensions.
    %
    %   The coordinates of a change are the change of the centre, the angles of the direction as in nuga.filtering.SubspaceStates,
    %   and the change of the logarithm of the radius.
    %
    %   Example
    %     s = nuga.filtering.RoundStates(nuga.geometry.CanonicalCGaGeometricSpace.create(2), 2);
    %     f = nuga.filtering.RoundFilter(nuga.filtering.Gaussian(s, struct('Center', [0; 0], 'Direction', [], 'Radius', 1), 0.1));
    %     f.update(f.Measurements.points([1.1 0 -0.9; 0 1 0], 1e-4));
    %     f.Mean.Radius
    %
    %   See also nuga.filtering.RoundFilter, nuga.filtering.RoundMeasurements.

    properties (SetAccess = private)
        Geometry
        N                   % the Euclidean dimension
        DirectionDimension
    end

    properties (SetAccess = private, Hidden)
        Parts               % the nuga.filtering.ProductStates of the parts
        Directions = []     % the nuga.filtering.SubspaceStates of the direction, or []
    end

    properties (Dependent)
        Dimension
    end

    methods
        function obj = RoundStates(geometry, directionDimension)
            if nargin == 0, return; end
            if isa(geometry, 'nuga.geometry.PGaGeometricSpace'), error('nuga:ValueError', 'Round objects need a conformal space.'); end
            n = geometry.EuclideanSpaceBase.Dimensions; k = directionDimension;
            if ~(k > 0 && k <= n), error('nuga:ValueError', 'The direction must have a dimension between 1 and the dimension of the space.'); end
            obj.Geometry = geometry; obj.N = n; obj.DirectionDimension = k;
            V = @nuga.filtering.VectorStates;
            if k == n, obj.Parts = nuga.filtering.ProductStates(V(n), V(1)); return; end
            obj.Directions = nuga.filtering.SubspaceStates(geometry.EuclideanSpaceBase, k);
            obj.Parts = nuga.filtering.ProductStates(V(n), obj.Directions, V(1));
        end

        function d = get.Dimension(obj), d = obj.Parts.Dimension; end

        function x = check(obj, x)
            %CHECK The state with the centre as a column.
            if ~(x.Radius > 0), error('nuga:ValueError', 'The radius must be positive.'); end
            x = obj.close(obj.Parts.check(obj.open(x)));
        end

        function y = moveBy(obj, x, change), y = obj.close(obj.Parts.moveBy(obj.open(x), change)); end
        %MOVEBY The state after a change.
        function d = difference(obj, x, y), d = obj.Parts.difference(obj.open(x), obj.open(y)); end
        %DIFFERENCE The change from x to y.

        function t = withRates(obj, x, rates)
            %WITHRATES The state with its rates.
            t = obj.close(obj.Parts.withRates(obj.open(x), rates));
            t.Radius = nuga.calculus.ScalarJet.fromRates(x.Radius, x.Radius * rates(end, :));
        end

        function [x, rates] = readRates(obj, t)
            %READRATES The state and the coordinates of its rates.
            [parts, rates] = obj.Parts.readRates(obj.open(t));
            x = obj.close(parts);
        end

        function J = moveDerivative(obj, x, change), J = obj.Parts.moveDerivative(obj.open(x), change); end
        %MOVEDERIVATIVE The derivative of moveBy by the change.
        function J = moveDerivativeAt(obj, x, change, stop), J = obj.Parts.moveDerivativeAt(obj.open(x), change, obj.open(stop)); end
        %MOVEDERIVATIVEAT moveDerivative in the coordinates of another object for the same state.
        function J = startDerivative(obj, x, change), J = obj.Parts.startDerivative(obj.open(x), change); end
        %STARTDERIVATIVE The derivative of the difference by its start.

        function x = decode(obj, blade)
            %DECODE The round object of an outer-product blade.
            r = obj.Geometry.decodeOpnsRoundCenterAndSquaredRadius(blade);
            if ~(r.SquaredRadius > 0), error('nuga:ValueError', 'The blade is not a real round object.'); end
            x = obj.check(struct('Center', r.Center, 'Direction', obj.Geometry.decodeOpnsRoundVgaAttitude(blade), 'Radius', sqrt(r.SquaredRadius)));
        end

        function [Q, V] = frame(obj, x)
            %FRAME Orthonormal bases of the direction and of its complement.
            if isempty(obj.Directions), Q = eye(obj.N); V = zeros(obj.N, 0); return; end
            [Q, V] = obj.Directions.bases(x.Direction);
        end
    end

    methods (Hidden)
        function r = directionRange(obj), r = obj.N + 1:obj.Dimension - 1; end

        function parts = open(obj, x)
            if isempty(obj.Directions), parts = {x.Center, log(x.Radius)}; else, parts = {x.Center, x.Direction, log(x.Radius)}; end
        end

        function x = close(obj, parts)
            x = struct('Center', parts{1}, 'Direction', [], 'Radius', []);
            if ~isempty(obj.Directions), x.Direction = parts{2}; end
            if isnumeric(parts{end}), x.Radius = exp(parts{end}); end
        end
    end
end
