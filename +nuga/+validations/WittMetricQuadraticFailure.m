classdef (Hidden) WittMetricQuadraticFailure
    %WITTMETRICQUADRATICFAILURE One failed comparison of the metric / quadratic validations (Python Failure).
    %   Port of the dataclass witt_metric_quadratic_validations.Failure (space, check, trial,
    %   error, tolerance, scale = 1) as a Hidden value class with its two properties
    %   (RelativeError, IsConditioning) and __str__ (toString). Trial is the 0-based Python trial
    %   number.
    %
    %   f = nuga.validations.WittMetricQuadraticFailure(space, check, trial, error, tolerance, scale);

    properties (SetAccess = immutable)
        Space = ''          % space label
        Check = ''          % check name
        Trial = 0           % trial number (0-based, as printed by Python)
        Error = NaN         % absolute error (NaN when the comparison threw)
        Tolerance = 0.0     % the C# absolute tolerance
        Scale = 1.0         % size of the compared values (>= 1)
    end

    properties (Dependent)
        RelativeError       % Error / Scale
        IsConditioning      % RelativeError <= Tolerance: a miss explained by the size of the values
    end

    methods
        function obj = WittMetricQuadraticFailure(space, check, trial, err, tolerance, scale)
            %WITTMETRICQUADRATICFAILURE Failure(space, check, trial, error, tolerance, scale = 1).
            if nargin == 0
                return;
            end
            if nargin < 6 || isempty(scale)
                scale = 1.0;
            end
            obj.Space = char(space);
            obj.Check = char(check);
            obj.Trial = double(trial);
            obj.Error = double(err);
            obj.Tolerance = double(tolerance);
            obj.Scale = double(scale);
        end

        function r = get.RelativeError(obj)
            r = obj.Error / obj.Scale;
        end

        function tf = get.IsConditioning(obj)
            %   True when the error is within tolerance relative to the size of the compared values
            %   (absolute-tolerance misses on large results, e.g. a reflection in a near-null
            %   hyperplane, whose matrix entries grow like 1/|v.v|).
            tf = obj.RelativeError <= obj.Tolerance;
        end

        function s = toString(obj)
            %TOSTRING Python __str__: "<space>: <check> trial <t>: error <e> > tolerance <tol> (scale ..., relative ...)".
            f = @nuga.validations.WittMetricQuadraticFailure.formatE;
            s = sprintf('%s: %s trial %d: error %s > tolerance %s (scale %s, relative %s)', obj.Space, ...
                obj.Check, obj.Trial, f(obj.Error, 3), f(obj.Tolerance, 0), f(obj.Scale, 2), ...
                f(obj.RelativeError, 2));
        end

        function disp(obj)
            %DISP Print toString.
            for k = 1:numel(obj)
                fprintf('%s\n', obj(k).toString());
            end
        end
    end

    methods (Static, Hidden)
        function s = formatE(x, precision)
            %FORMATE Python f"{x:.<precision>e}" (nan, inf and -inf spelled as Python does).
            if isnan(x)
                s = 'nan';
            elseif isinf(x)
                if x > 0
                    s = 'inf';
                else
                    s = '-inf';
                end
            else
                s = sprintf('%.*e', precision, x);
            end
        end
    end
end
