classdef BackendSummary
    %BACKENDSUMMARY Per-backend summary of one comparison test (port of cga_implementation_comparison.BackendSummary).
    %   A value class like the frozen Python dataclass: the median and maximum error over the
    %   trials (failed trials count as FAILURE_SCORE), the number of failed trials and the time
    %   spent in the trials, in milliseconds.
    %
    %   s = nuga.validations.BackendSummary(median, max, failures, elapsedMilliseconds)

    properties (SetAccess = immutable)
        Median                  % median error over the trials
        Max                     % maximum error over the trials
        Failures                % number of failed trials
        ElapsedMilliseconds     % time spent in the trials (ms)
    end

    methods
        function obj = BackendSummary(median, max, failures, elapsedMilliseconds)
            %BACKENDSUMMARY BackendSummary(median, max, failures, elapsedMilliseconds).
            if nargin == 0
                return;
            end
            obj.Median = double(median);
            obj.Max = double(max);
            obj.Failures = double(failures);
            obj.ElapsedMilliseconds = double(elapsedMilliseconds);
        end

        function s = toString(obj)
            %TOSTRING Python repr of the dataclass.
            r = @nuga.PlaneExponential.pyFloatRepr;
            s = sprintf('BackendSummary(median=%s, max=%s, failures=%d, elapsed_milliseconds=%s)', ...
                r(obj.Median), r(obj.Max), obj.Failures, r(obj.ElapsedMilliseconds));
        end
    end
end
