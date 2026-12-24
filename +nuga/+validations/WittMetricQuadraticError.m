classdef (Hidden) WittMetricQuadraticError
    %WITTMETRICQUADRATICERROR An absolute error that remembers the size of the compared values (Python Error).
    %   Port of witt_metric_quadratic_validations.Error, a float subclass with an extra attribute
    %   scale >= 1. MATLAB cannot subclass double, so the value is a small value class: Value is
    %   the float itself and Scale the attribute; double(e) gives Value (Python float(e)).
    %   WittMetricQuadraticReport.check reads Scale from these objects and takes 1 for any other
    %   value (Python getattr(raw, "scale", 1.0)). Hidden: a helper of
    %   nuga.validations.WittMetricQuadraticValidations (the name Error would shadow MATLAB's error).
    %
    %   e = nuga.validations.WittMetricQuadraticError(value, scale);   % Scale = max(1, scale)

    properties (SetAccess = immutable)
        Value = 0.0     % the absolute error (the float value)
        Scale = 1.0     % max(1, size of the compared values)
    end

    methods
        function obj = WittMetricQuadraticError(value, scale)
            %WITTMETRICQUADRATICERROR Error(value, scale = 1): Scale = max(1, scale) (Python max: NaN gives 1).
            if nargin < 1
                return;
            end
            if nargin < 2 || isempty(scale)
                scale = 1.0;
            end
            obj.Value = double(value);
            scale = double(scale);
            if scale > 1.0
                obj.Scale = scale;
            else
                obj.Scale = 1.0;
            end
        end

        function d = double(obj)
            %DOUBLE The error value (Python float(e)).
            d = obj.Value;
        end

        function disp(obj)
            %DISP Print the value and its scale.
            fprintf('  %s (scale %s)\n', num2str(obj.Value, 17), num2str(obj.Scale, 17));
        end
    end
end
