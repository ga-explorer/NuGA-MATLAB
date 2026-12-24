classdef UndefinedValue < nuga.validations.OracleValue
    %UNDEFINEDVALUE The oracle has no result: the contestant must throw (port of harness.UndefinedValue).
    %   Ambiguous marks a problem near the domain boundary (a throw and a result are both accepted).

    properties (SetAccess = protected)
        Reason      % text
        Ambiguous   % logical
    end

    methods
        function obj = UndefinedValue(reason, ambiguous)
            %UNDEFINEDVALUE UndefinedValue(reason, ambiguous = false).
            if nargin < 2
                ambiguous = false;
            end
            obj.Reason = reason;
            obj.Ambiguous = logical(ambiguous);
        end

        function s = compare(~, ~)
            %COMPARE Always a structural failure: a result where the oracle has none.
            s = nuga.validations.Score(Inf, 'returned where the oracle has no result');
        end

        function d = distance(~, ~)
            %DISTANCE NaN (no condition number).
            d = NaN;
        end

        function s = describe(obj)
            %DESCRIBE 'undefined (reason)[, near the domain boundary]'.
            s = sprintf('undefined (%s)', obj.Reason);
            if obj.Ambiguous
                s = [s, ', near the domain boundary'];
            end
        end
    end
end
