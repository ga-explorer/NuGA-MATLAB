classdef DecisionValue < nuga.validations.OracleValue
    %DECISIONVALUE A decision with its decisive quantity and threshold (port of harness.DecisionValue).
    %   A contestant's answer is DecisionValue.actual(tf) (quantity and threshold NaN).

    properties (SetAccess = protected)
        Value       % logical
        Quantity    % double
        Threshold   % double
        Ambiguous   % logical
    end

    methods
        function obj = DecisionValue(value, quantity, threshold, ambiguous)
            %DECISIONVALUE DecisionValue(value, quantity, threshold, ambiguous = false).
            if nargin < 4
                ambiguous = false;
            end
            obj.Value = logical(value);
            obj.Quantity = double(quantity);
            obj.Threshold = double(threshold);
            obj.Ambiguous = logical(ambiguous);
        end

        function s = compare(obj, actual)
            %COMPARE 0 for the same decision, otherwise 1 with 'decided X, oracle Y'.
            if ~isa(actual, 'nuga.validations.DecisionValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            if actual.Value == obj.Value
                s = nuga.validations.Score(0.0);
            else
                s = nuga.validations.Score(1.0, sprintf('decided %s, oracle %s', ...
                    nuga.validations.Harness.pyBool(actual.Value), nuga.validations.Harness.pyBool(obj.Value)));
            end
        end

        function d = distance(obj, perturbedTruth)
            %DISTANCE Relative change of the quantity (NaN when either quantity is not finite).
            if ~isa(perturbedTruth, 'nuga.validations.DecisionValue') || ~isfinite(obj.Quantity) ...
                    || ~isfinite(perturbedTruth.Quantity)
                d = NaN;
                return;
            end
            d = abs(perturbedTruth.Quantity - obj.Quantity) / max([abs(obj.Quantity), abs(obj.Threshold), 1e-300]);
        end

        function s = describe(obj)
            %DESCRIBE 'True (quantity q vs threshold t[, ambiguous])'.
            s = sprintf('%s (quantity %s vs threshold %s', nuga.validations.Harness.pyBool(obj.Value), ...
                nuga.validations.Harness.formatG(obj.Quantity, 6), nuga.validations.Harness.formatG(obj.Threshold, 6));
            if obj.Ambiguous
                s = [s, ', ambiguous'];
            end
            s = [s, ')'];
        end
    end

    methods (Static)
        function d = actual(value)
            %ACTUAL A contestant's decision (quantity and threshold NaN).
            d = nuga.validations.DecisionValue(value, NaN, NaN);
        end
    end
end
