classdef ProductStates < nuga.filtering.StateSpace
    %PRODUCTSTATES Several states together, as a cell row.
    %   s = nuga.filtering.ProductStates(part1, part2, ...)
    %
    %   Example
    %     motors = nuga.filtering.MotorStates(nuga.geometry.PGaGeometricSpace.create(2));
    %     s = nuga.filtering.ProductStates(motors, nuga.filtering.VectorStates(2));
    %     g = nuga.filtering.Gaussian(s, {motors.identity(), [0; 0]}, 0.1);
    %
    %   See also nuga.filtering.StateSpace.

    properties (SetAccess = private)
        Parts = {}
        Ranges = {}     % the coordinates of each part
    end

    properties (Dependent)
        Dimension
    end

    methods
        function obj = ProductStates(varargin)
            obj.Parts = varargin;
            last = cumsum([0, cellfun(@(s) s.Dimension, varargin)]);
            obj.Ranges = arrayfun(@(i) last(i) + 1:last(i + 1), 1:numel(varargin), 'UniformOutput', false);
        end

        function d = get.Dimension(obj), d = sum(cellfun(@(s) s.Dimension, obj.Parts)); end

        function x = check(obj, x)
            %CHECK The states as a cell row.
            if ~iscell(x) || numel(x) ~= numel(obj.Parts), error('nuga:ValueError', 'Expected %d states.', numel(obj.Parts)); end
            x = cellfun(@(s, y) s.check(y), obj.Parts, x(:).', 'UniformOutput', false);
        end

        function y = moveBy(obj, x, change)
            %MOVEBY The states after a change.
            y = cellfun(@(s, r, y) s.moveBy(y, change(r)), obj.Parts, obj.Ranges, x, 'UniformOutput', false);
        end

        function d = difference(obj, x, y)
            %DIFFERENCE The change from x to y.
            d = cellfun(@(s, a, b) s.difference(a, b), obj.Parts, x, y, 'UniformOutput', false);
            d = vertcat(d{:});
        end

        function t = withRates(obj, x, rates)
            %WITHRATES The states with their rates.
            t = cellfun(@(s, r, y) s.withRates(y, rates(r, :)), obj.Parts, obj.Ranges, x, 'UniformOutput', false);
        end

        function [x, rates] = readRates(obj, t)
            %READRATES The states and the coordinates of their rates.
            [x, all] = cellfun(@(s, y) s.readRates(y), obj.Parts, t, 'UniformOutput', false);
            known = find(~cellfun(@isempty, all), 1);
            rates = [];
            if isempty(known), return; end
            p = size(all{known}, 2);
            for i = 1:numel(all)
                if isempty(all{i}), all{i} = zeros(obj.Parts{i}.Dimension, p); end
            end
            rates = vertcat(all{:});
        end

        function J = moveDerivative(obj, x, change)
            %MOVEDERIVATIVE The blocks of the parts.
            J = obj.blocks(@(s, r, y) s.moveDerivative(y, change(r)), x);
        end

        function J = moveDerivativeAt(obj, x, change, stop)
            %MOVEDERIVATIVEAT The blocks of the parts, in the coordinates of other objects for the same states.
            J = obj.blocks(@(s, r, y, z) s.moveDerivativeAt(y, change(r), z), x, stop);
        end

        function J = startDerivative(obj, x, change)
            %STARTDERIVATIVE The blocks of the parts.
            J = obj.blocks(@(s, r, y) s.startDerivative(y, change(r)), x);
        end
    end

    methods (Access = private)
        function J = blocks(obj, f, varargin)
            list = cellfun(f, obj.Parts, obj.Ranges, varargin{:}, 'UniformOutput', false);
            J = blkdiag(list{:});
        end
    end
end
