classdef TextValue < nuga.validations.OracleValue
    %TEXTVALUE A text compared exactly (port of harness.TextValue): error 0 or 1 ('different text').

    properties (SetAccess = protected)
        Text    % char
    end

    methods
        function obj = TextValue(text)
            %TEXTVALUE TextValue(text).
            obj.Text = char(text);
        end

        function s = compare(obj, actual)
            %COMPARE 0 for the same text, otherwise 1 with 'different text'.
            if isa(actual, 'nuga.validations.TextValue') && strcmp(actual.Text, obj.Text)
                s = nuga.validations.Score(0.0);
            else
                s = nuga.validations.Score(1.0, 'different text');
            end
        end

        function s = describe(obj)
            %DESCRIBE 'text "..."' (cut after 60 characters).
            t = obj.Text;
            if numel(t) > 60
                t = [t(1:60), '…'];
            end
            s = sprintf('text "%s"', t);
        end
    end
end
