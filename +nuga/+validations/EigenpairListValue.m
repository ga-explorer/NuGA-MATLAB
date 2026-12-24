classdef EigenpairListValue < nuga.validations.OracleValue
    %EIGENPAIRLISTVALUE An actual list of eigenpairs (port of harness.EigenpairListValue); never a truth.
    %   Pairs is a struct array with fields Mu (eigenvalue, DD scalar) and Vector (n x 1
    %   DDMatrix), Python's list of (mu, v) tuples.

    properties (SetAccess = protected)
        Pairs   % struct array (Mu, Vector)
    end

    methods
        function obj = EigenpairListValue(pairs)
            %EIGENPAIRLISTVALUE EigenpairListValue(pairs) with pairs a struct array (Mu, Vector).
            if isempty(pairs)
                pairs = struct('Mu', {}, 'Vector', {});
            end
            obj.Pairs = pairs;
        end

        function s = compare(~, ~) %#ok<STOUT>
            %COMPARE nuga:NotImplementedError (an actual list is not a truth).
            error('nuga:NotImplementedError', 'An actual list is not a truth.');
        end
    end

    methods (Static)
        function p = pair(mu, vector)
            %PAIR One (Mu, Vector) element of Pairs.
            p = struct('Mu', mu, 'Vector', vector);
        end
    end
end
