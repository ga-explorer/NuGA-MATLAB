classdef TrialRecord
    %TRIALRECORD The scored result of one contestant on one trial (port of harness.TrialRecord).
    %   Trial (0-based trial number), Stratum and Home (0-based codes into the evaluator's
    %   Strata and HomeFrames, as in Python), Outcome (nuga.validations.Outcome), the
    %   algorithmic and end-to-end errors, the transport floor, kappa, the kappa-normalised
    %   error and Detail (text, or [] for None). A value class (Python: frozen dataclass).

    properties (SetAccess = immutable)
        Trial
        Stratum
        Home
        Outcome
        Algorithmic
        EndToEnd
        Floor
        Kappa
        Normalized
        Detail
    end

    methods
        function obj = TrialRecord(trial, stratum, home, outcome, algorithmic, endToEnd, floor, kappa, normalized, detail)
            %TRIALRECORD TrialRecord(trial, stratum, home, outcome, algorithmic, endToEnd, floor, kappa, normalized, detail).
            if nargin == 0
                return;
            end
            obj.Trial = trial;
            obj.Stratum = stratum;
            obj.Home = home;
            obj.Outcome = outcome;
            obj.Algorithmic = double(algorithmic);
            obj.EndToEnd = double(endToEnd);
            obj.Floor = double(floor);
            obj.Kappa = double(kappa);
            obj.Normalized = double(normalized);
            obj.Detail = detail;
        end
    end
end
