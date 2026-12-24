classdef SpanListValue < nuga.validations.OracleValue
    %SPANLISTVALUE A list of spans compared item by item (port of harness.SpanListValue).

    properties (SetAccess = protected)
        Items   % 1 x k cell of nuga.validations.SpanValue
    end

    methods
        function obj = SpanListValue(items)
            %SPANLISTVALUE SpanListValue(items) with items a cell array of SpanValue.
            obj.Items = items;
        end

        function s = compare(obj, actual)
            %COMPARE Largest item error; the first structural item fails the list ('item i: ...', 1-based).
            if ~isa(actual, 'nuga.validations.SpanListValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            if numel(actual.Items) ~= numel(obj.Items)
                s = nuga.validations.Score(Inf, sprintf('%d items, expected %d', numel(actual.Items), numel(obj.Items)));
                return;
            end
            err = 0.0;
            for i = 1:numel(obj.Items)
                si = obj.Items{i}.compare(actual.Items{i});
                if ~isempty(si.Structural)
                    s = si.withStructural(sprintf('item %d: %s', i, si.Structural));
                    return;
                end
                err = max(err, si.Error);
            end
            s = nuga.validations.Score(err);
        end
    end
end
