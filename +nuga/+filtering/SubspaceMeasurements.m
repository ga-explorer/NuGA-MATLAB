classdef SubspaceMeasurements
    %SUBSPACEMEASUREMENTS The ready measurements for a subspace, alone or with its velocity.
    %   m = nuga.filtering.SubspaceMeasurements(states)
    %
    %     subspace vectors
    %
    %   See also nuga.filtering.SubspaceStates, nuga.filtering.SubspaceMotionFilter.

    properties (SetAccess = private)
        Subspaces       % the nuga.filtering.SubspaceStates
    end

    methods
        function obj = SubspaceMeasurements(states)
            if nargin == 0, return; end
            if isa(states, 'nuga.filtering.SubspaceMotionStates'), states = states.Subspaces; end
            if ~isa(states, 'nuga.filtering.SubspaceStates'), error('nuga:ValueError', 'The state must be a subspace.'); end
            obj.Subspaces = states;
        end

        function m = subspace(obj, measured, noise)
            %SUBSPACE A measured subspace. The orientation of the blade does not count.
            %   m = obj.subspace(blade, noise)      noise is the covariance of the angles
            %   m = obj.subspace(gaussian)          a nuga.filtering.Gaussian of nuga.filtering.SubspaceStates
            s = obj.Subspaces;
            if ~isa(measured, 'nuga.filtering.Gaussian')
                if nargin < 3, noise = []; end
                measured = nuga.filtering.Gaussian(s, measured, noise);
            end
            blade = measured.Mean; part = @nuga.filtering.SubspaceMeasurements.bladeOf;
            m = nuga.filtering.StateMeasurement(@(x) s.aligned(part(x), blade), measured);
        end

        function m = vectors(obj, vectors, variance)
            %VECTORS Measured vectors that belong to the subspace, one in each column.
            %   variance is the variance of the error of a vector along every unit direction of the space. The part of a vector
            %   along the subspace says nothing about it, so only the part across it is used. There is no unscented update.
            s = obj.Subspaces; n = s.Space.Dimensions;
            V = nuga.filtering.ObjectNumbers.columns(vectors, n);
            R = nuga.calculus.Geodesics.euclideanFactor(s.Space);
            if ~isempty(R), V = R * V; end
            count = (n - s.SubspaceDimension) * size(V, 2);
            m = nuga.filtering.StateMeasurement(@(x) nuga.filtering.SubspaceMeasurements.across(s, x, V), zeros(count, 1), variance, ...
                'NeedsRates', true, 'GroupSize', max(count / max(size(V, 2), 1), 1));
        end
    end

    methods (Static, Hidden)
        function x = bladeOf(x)
            if iscell(x), x = x{1}; end
        end

        function y = across(s, x, V)
            %ACROSS The parts of the vectors across the subspace.
            [blade, rates] = s.readRates(nuga.filtering.SubspaceMeasurements.bladeOf(x));
            [Q, W] = s.bases(blade);
            y = reshape(W.' * V, [], 1);
            if isempty(rates), return; end
            % The complement turns against the subspace.
            inside = Q.' * V; k = size(Q, 2);
            J = zeros(numel(y), size(rates, 2));
            for i = 1:size(J, 2), J(:, i) = -reshape(reshape(rates(:, i), k, []).' * inside, [], 1); end
            y = nuga.filtering.NumbersWithRates(y, J);
        end
    end
end
