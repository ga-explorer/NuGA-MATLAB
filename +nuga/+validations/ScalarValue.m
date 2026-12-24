classdef ScalarValue < nuga.validations.OracleValue
    %SCALARVALUE A scalar compared relatively, or against NaturalScale when it is > 0 (port of harness.ScalarValue).

    properties (SetAccess = protected)
        Value           % DD scalar (sym)
        NaturalScale    % double (NaN: relative to the truth)
    end

    methods
        function obj = ScalarValue(value, naturalScale)
            %SCALARVALUE ScalarValue(value, naturalScale = NaN); doubles are converted exactly.
            if nargin < 2
                naturalScale = NaN;
            end
            if isa(value, 'sym')
                obj.Value = value;
            else
                obj.Value = nuga.validations.DD.dd(value);
            end
            obj.NaturalScale = double(naturalScale);
        end

        function s = compare(obj, actual)
            %COMPARE |a - t| / |t| (or / NaturalScale); a non-finite actual is structural unless the truth is too.
            if ~isa(actual, 'nuga.validations.ScalarValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            if ~nuga.validations.DD.isFinite(actual.Value)
                if nuga.validations.DD.isFinite(obj.Value)
                    s = nuga.validations.Score(Inf, 'non-finite result');
                else
                    s = nuga.validations.Score(0.0);
                end
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            difference = nuga.validations.DD.toDouble(abs(actual.Value - obj.Value));
            if isnan(obj.NaturalScale) || ~(obj.NaturalScale > 0.0)
                scale = abs(nuga.validations.DD.toDouble(obj.Value));
            else
                scale = obj.NaturalScale;
            end
            if scale > 0.0
                s = nuga.validations.Score(difference / scale);
            else
                s = nuga.validations.Score(difference);
            end
        end

        function s = describe(obj)
            %DESCRIBE 'scalar <value>'.
            s = ['scalar ', nuga.validations.DD.describe(obj.Value)];
        end
    end
end
