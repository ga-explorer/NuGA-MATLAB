classdef (Hidden) CGaComparisonBackendRun < handle
    %CGACOMPARISONBACKENDRUN Error statistics, failure count and time of one backend in one test (port of the private _BackendRun).
    %   run(backend, input, trial) times trial(backend, input). A trial that throws, returns []
    %   (None), a non-finite error or an error >= FAILURE_SCORE counts as a failure and scores
    %   FAILURE_SCORE. summarize() returns the nuga.validations.BackendSummary.
    %
    %   Internal helper of nuga.validations.CGaImplementationComparisonEvaluator (Hidden class).

    properties (Hidden, SetAccess = protected)
        Stats               % nuga.validations.DataStatistics of the trial errors (Python _stats)
        Elapsed = 0.0       % seconds spent in the trials (Python _elapsed)
        Failures = 0        % failed trials (Python _failures)
    end

    methods
        function obj = CGaComparisonBackendRun(capacity)
            %CGACOMPARISONBACKENDRUN Empty run (capacity is passed to DataStatistics).
            obj.Stats = nuga.validations.DataStatistics(capacity);
        end

        function run(obj, backend, input, trial)
            %RUN Time trial(backend, input) and record its error (FAILURE_SCORE on any error).
            failureScore = nuga.validations.CGaImplementationComparisonEvaluator.FAILURE_SCORE;
            t0 = tic;
            try
                err = trial(backend, input);
            catch
                err = failureScore;   % C#: any exception scores FAILURE_SCORE
            end
            obj.Elapsed = obj.Elapsed + toc(t0);
            if isempty(err) || ~isfinite(err) || err >= failureScore
                err = failureScore;
                obj.Failures = obj.Failures + 1;
            end
            obj.Stats.add(err);
        end

        function s = summarize(obj)
            %SUMMARIZE BackendSummary(median, max, failures, elapsed ms).
            s = nuga.validations.BackendSummary(obj.Stats.getMedian(), obj.Stats.getMax(), obj.Failures, ...
                obj.Elapsed * 1000.0);
        end
    end
end
