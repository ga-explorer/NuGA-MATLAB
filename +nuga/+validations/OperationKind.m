classdef OperationKind
    %OPERATIONKIND How an operation is scored (port of harness.OperationKind).
    %   VALUE: a value scored against the oracle; DECISION: a boolean decision; CONSISTENCY:
    %   bit-exact data (the error is the number of mismatches); CONSENSUS: agreement between
    %   the contestants. Value is the Python enum value ('Value', ...).

    properties (SetAccess = immutable)
        Value   % Python enum value (text)
    end

    methods
        function obj = OperationKind(value)
            %OPERATIONKIND Store the values.
            obj.Value = value;
        end
    end

    enumeration
        VALUE       ('Value')
        DECISION    ('Decision')
        CONSISTENCY ('Consistency')
        CONSENSUS   ('Consensus')
    end
end
