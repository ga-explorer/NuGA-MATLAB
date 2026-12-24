classdef BladeListValue < nuga.validations.OracleValue
    %BLADELISTVALUE A list of blades matched greedily to the truth's (port of harness.BladeListValue).
    %   The error is the largest blade error after each actual blade takes its closest unused
    %   truth blade.

    properties (SetAccess = protected)
        Items   % 1 x k cell of nuga.validations.BladeValue
    end

    methods
        function obj = BladeListValue(items)
            %BLADELISTVALUE BladeListValue(items) with items a cell array of BladeValue.
            obj.Items = items;
        end

        function s = compare(obj, actual)
            %COMPARE Greedy matching; structural for another count or an unmatched blade.
            if ~isa(actual, 'nuga.validations.BladeListValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            if numel(actual.Items) ~= numel(obj.Items)
                s = nuga.validations.Score(Inf, sprintf('%d blades, expected %d', numel(actual.Items), numel(obj.Items)));
                return;
            end
            used = false(1, numel(obj.Items));
            err = 0.0;
            for k = 1:numel(actual.Items)
                blade = actual.Items{k};
                best = 0;
                bestError = Inf;
                for t = 1:numel(obj.Items)
                    if used(t)
                        continue;
                    end
                    e = obj.Items{t}.compare(blade).Error;
                    if e < bestError
                        best = t;
                        bestError = e;
                    end
                end
                if best < 1 || ~isfinite(bestError)
                    s = nuga.validations.Score(Inf, 'a blade has no counterpart');
                    return;
                end
                used(best) = true;
                err = max(err, bestError);
            end
            s = nuga.validations.Score(err);
        end
    end
end
