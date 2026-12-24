classdef Score
    %SCORE The score of an actual value against a truth (port of harness.Score, a frozen dataclass).
    %   Error is the distance (Inf for a structural mismatch), Structural the reason of a
    %   structural mismatch ([] for None) and Ambiguous marks a structural mismatch the oracle
    %   cannot decide.

    properties (SetAccess = immutable)
        Error = 0.0         % double
        Structural = []     % char, or [] (Python None)
        Ambiguous = false   % logical
    end

    methods
        function obj = Score(error, structural, ambiguous)
            %SCORE Score(error, structural = [], ambiguous = false).
            if nargin < 2
                structural = [];
            end
            if nargin < 3
                ambiguous = false;
            end
            obj.Error = double(error);
            obj.Structural = structural;
            obj.Ambiguous = logical(ambiguous);
        end

        function s = withStructural(obj, structural)
            %WITHSTRUCTURAL A copy with another Structural text (Python dataclasses.replace).
            s = nuga.validations.Score(obj.Error, structural, obj.Ambiguous);
        end
    end
end
