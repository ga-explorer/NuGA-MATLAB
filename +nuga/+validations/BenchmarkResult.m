classdef BenchmarkResult
    %BENCHMARKRESULT One reported benchmark line (port of validations/statistics.py BenchmarkResult).
    %   A benchmark passes when its maximum error is finite and at most DisplayTolerance (the C#
    %   PrintResults prints nothing in that case).

    properties
        Dimensions
        Name
        Statistics          % nuga.validations.DataStatistics (handle)
        DisplayTolerance
        Note = ''
        Tags = {}
    end

    properties (Dependent)
        MaxError
        Passed
    end

    methods
        function obj = BenchmarkResult(dimensions, name, statistics, displayTolerance, note, tags)
            %BENCHMARKRESULT Store the values.
            if nargin == 0, return; end
            obj.Dimensions = dimensions;
            obj.Name = char(name);
            obj.Statistics = statistics;
            obj.DisplayTolerance = displayTolerance;
            if nargin >= 5 && ~isempty(note), obj.Note = char(note); end
            if nargin >= 6, obj.Tags = tags; end
        end

        function m = get.MaxError(obj)
            m = obj.Statistics.getMax();
        end

        function tf = get.Passed(obj)
            m = obj.MaxError;
            tf = isfinite(m) && abs(m) <= obj.DisplayTolerance;
        end

        function s = format(obj)
            %FORMAT The C# PrintResults block for this benchmark.
            st = obj.Statistics;
            prefix = '';
            if ~isempty(obj.Note)
                prefix = sprintf('[%s] ', obj.Note);
            end
            f = @nuga.validations.BenchmarkResult.formatE;
            s = sprintf(['\n%sDimension: %d, [%s]\n%-15s: %s\n%-15s: %s\n%-15s: %s\n%-15s: %s\n'], ...
                prefix, obj.Dimensions, obj.Name, ...
                'Minimum Error', f(st.getMin()), ' Median Error', f(st.getMedian()), ...
                'Maximum Error', f(st.getMax()), 'Modified Z-Score Outlier Ratio', ...
                f(st.getModifiedZScoreOutlierRatio()));
        end
    end

    methods (Static, Hidden)
        function s = formatE(x)
            %FORMATE Python's f"{x:12.5E}" (NAN / INF / -INF spelled as Python does).
            if isnan(x)
                s = sprintf('%12s', 'NAN');
            elseif isinf(x)
                if x > 0, s = sprintf('%12s', 'INF'); else, s = sprintf('%12s', '-INF'); end
            else
                s = sprintf('%12.5E', x);
            end
        end
    end
end
