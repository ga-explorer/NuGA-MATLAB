classdef SubspaceListValue < nuga.validations.OracleValue
    %SUBSPACELISTVALUE An actual list of subspace bases (port of harness.SubspaceListValue); never a truth.

    properties (SetAccess = protected)
        Bases   % 1 x k cell of nuga.validations.DDMatrix
    end

    methods
        function obj = SubspaceListValue(bases)
            %SUBSPACELISTVALUE SubspaceListValue(bases) with bases a cell array of DDMatrix.
            obj.Bases = bases;
        end

        function s = compare(~, ~) %#ok<STOUT>
            %COMPARE nuga:NotImplementedError (an actual list is not a truth).
            error('nuga:NotImplementedError', 'An actual list is not a truth.');
        end
    end
end
