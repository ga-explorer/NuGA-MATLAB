classdef NumbersWithRates
    %NUMBERSWITHRATES The numbers of a function and their derivative matrix.
    %   y = nuga.filtering.NumbersWithRates(value, rates)      one row of rates for each number, one column for each direction
    %
    %     components read      (static)
    %
    %   See also nuga.filtering.StateMeasurement, nuga.calculus.ScalarJet.

    properties (SetAccess = private)
        Value
        Rates
    end

    methods
        function obj = NumbersWithRates(value, rates)
            if nargin == 0, return; end
            obj.Value = value(:);
            obj.Rates = rates;
        end
    end

    methods (Static)
        function c = components(x)
            %COMPONENTS The components of a vector as a cell array of numbers, or of nuga.calculus.ScalarJet if it has rates.
            if isnumeric(x), c = num2cell(x(:)); else, c = x.components(); end
        end

        function [v, rates] = read(x)
            %READ The values and the derivative matrix of the result of a function. The matrix is [] for plain numbers.
            %   x is numeric, a nuga.calculus.ScalarJet or VectorTangent, a NumbersWithRates, or a cell array of these.
            if iscell(x)
                [parts, all] = cellfun(@nuga.filtering.NumbersWithRates.read, x(:), 'UniformOutput', false);
                v = vertcat(parts{:});
                known = find(~cellfun(@isempty, all), 1);
                rates = [];
                if isempty(known), return; end
                p = size(all{known}, 2);
                for i = 1:numel(all)
                    if isempty(all{i}), all{i} = zeros(numel(parts{i}), p); end
                end
                rates = vertcat(all{:});
            elseif isa(x, 'nuga.calculus.ScalarJet')
                v = x.Value;
                rates = reshape(x.Coefficients(2:end), 1, []);
            elseif isnumeric(x)
                v = double(x(:)); rates = [];
            else
                v = x.Value; rates = x.Rates;
            end
        end
    end
end
