classdef OracleValue < handle
    %ORACLEVALUE A value produced by the oracle (truth) or converted from a contestant's output (actual).
    %   Port of harness.OracleValue. Subclasses override compare (and distance, describe).
    %   distance(perturbedTruth) is the change of the truth under a perturbation of the input,
    %   used to estimate the condition number; DomainAmbiguous marks a truth near a domain
    %   boundary.

    properties (SetAccess = protected)
        DomainAmbiguous = false
    end

    methods
        function s = compare(obj, actual) %#ok<INUSD,STOUT>
            %COMPARE Score of actual against this truth (nuga.validations.Score).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function d = distance(obj, perturbedTruth)
            %DISTANCE compare(perturbedTruth).Error.
            d = obj.compare(perturbedTruth).Error;
        end

        function s = describe(obj)
            %DESCRIBE Text describing the value (the class name by default).
            s = nuga.validations.Harness.shortName(obj);
        end

        function obj = withDomainAmbiguous(obj, value)
            %WITHDOMAINAMBIGUOUS Set DomainAmbiguous (default true) and return the value itself.
            if nargin < 2
                value = true;
            end
            obj.DomainAmbiguous = logical(value);
        end
    end
end
