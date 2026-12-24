classdef Outcome
    %OUTCOME Outcome of one contestant on one trial of one operation (port of harness.Outcome).
    %   Value is the Python enum value ('Accurate', 'WrongDecision', ...).

    properties (SetAccess = immutable)
        Value   % Python enum value (text)
    end

    methods
        function obj = Outcome(value)
            %OUTCOME Store the values.
            obj.Value = value;
        end
    end

    enumeration
        ACCURATE         ('Accurate')
        AMBIGUOUS        ('Ambiguous')
        WRONG_DECISION   ('WrongDecision')
        STRUCTURAL       ('Structural')
        MISSING_THROW    ('MissingThrow')
        UNEXPECTED_THROW ('UnexpectedThrow')
        CORRECT_THROW    ('CorrectThrow')
        ORACLE_FAILURE   ('OracleFailure')
    end
end
