classdef Operation < handle
    %OPERATION One catalog entry of an oracle evaluator (port of the harness.Operation dataclass).
    %   Invoke is @(contestant, input) -> OracleValue: runs the library on the rounded input.
    %   Oracle is @(problem) -> OracleValue or [] (Python None: the operation does not apply to
    %   this problem). Covers lists the MATLAB names of the API members the operation covers
    %   (see AccuracyEvaluatorBase.printCoverage).

    properties
        Name
        Group
        Covers                          % cell of member names
        Invoke                          % function handle
        Oracle                          % function handle
        Kind = nuga.validations.OperationKind.VALUE
        ConsensusAcrossFrames = false
    end

    methods
        function obj = Operation(name, group, covers, invoke, oracle, kind, consensusAcrossFrames)
            %OPERATION Operation(name, group, covers, invoke, oracle, kind = VALUE, consensusAcrossFrames = false).
            obj.Name = name;
            obj.Group = group;
            obj.Covers = covers;
            obj.Invoke = invoke;
            obj.Oracle = oracle;
            if nargin >= 6 && ~isempty(kind)
                obj.Kind = kind;
            end
            if nargin >= 7 && ~isempty(consensusAcrossFrames)
                obj.ConsensusAcrossFrames = logical(consensusAcrossFrames);
            end
        end
    end
end
