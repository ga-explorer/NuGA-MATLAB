classdef ComparisonResult
    %COMPARISONRESULT One test of the canonical-vs-Witt CGA comparison (port of cga_implementation_comparison.ComparisonResult).
    %   A value class like the frozen Python dataclass: the test name and the
    %   nuga.validations.BackendSummary of each backend.
    %
    %   r = nuga.validations.ComparisonResult(testName, canonicalSummary, wittSummary)

    properties (SetAccess = immutable)
        TestName        % test name (char)
        Canonical       % nuga.validations.BackendSummary of the canonical backend
        Witt            % nuga.validations.BackendSummary of the Witt backend
    end

    methods
        function obj = ComparisonResult(testName, canonical, witt)
            %COMPARISONRESULT ComparisonResult(testName, canonical, witt).
            if nargin == 0
                return;
            end
            obj.TestName = char(testName);
            obj.Canonical = canonical;
            obj.Witt = witt;
        end

        function s = toString(obj)
            %TOSTRING Python repr of the dataclass.
            s = sprintf('ComparisonResult(test_name=''%s'', canonical=%s, witt=%s)', obj.TestName, ...
                obj.Canonical.toString(), obj.Witt.toString());
        end
    end
end
