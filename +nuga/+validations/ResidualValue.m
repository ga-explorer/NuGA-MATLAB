classdef ResidualValue < nuga.validations.OracleValue
    %RESIDUALVALUE A truth scored by a residual of the actual result against the problem (port of harness.ResidualValue).
    %   Residual is a function handle actual -> nuga.validations.Score; Kappa (kept when finite
    %   and > 1, otherwise 1) normalises the error.

    properties (SetAccess = protected)
        Residual        % function handle @(actual) -> Score
        Description     % text
        Kappa           % double >= 1
    end

    methods
        function obj = ResidualValue(residual, description, kappa)
            %RESIDUALVALUE ResidualValue(residual, description, kappa = 1).
            if nargin < 3
                kappa = 1.0;
            end
            obj.Residual = residual;
            obj.Description = description;
            if isfinite(kappa) && kappa > 1.0
                obj.Kappa = double(kappa);
            else
                obj.Kappa = 1.0;
            end
        end

        function s = compare(obj, actual)
            %COMPARE The residual of actual.
            s = obj.Residual(actual);
        end

        function d = distance(~, ~)
            %DISTANCE NaN (the condition number is Kappa).
            d = NaN;
        end

        function s = describe(obj)
            %DESCRIBE The description, with '(κ = ...)' when Kappa > 1.
            if obj.Kappa > 1.0
                s = sprintf('%s (κ = %s)', obj.Description, nuga.validations.Harness.formatG(obj.Kappa, 3));
            else
                s = obj.Description;
            end
        end
    end
end
