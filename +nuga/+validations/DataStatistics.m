classdef DataStatistics < handle
    %DATASTATISTICS Accumulates scalar errors; reports min / median / max / modified z-score outlier ratio.
    %   Port of GAFL DataStatistics (validations/statistics.py). NaN propagates into min, max and
    %   median as in NumPy.

    properties (Hidden, SetAccess = protected)
        ValuesInternal = zeros(0, 1)
        CountInternal = 0
    end

    properties (Dependent)
        Values      % column of the accumulated values
    end

    methods
        function obj = DataStatistics(capacity) %#ok<INUSD>
            %DATASTATISTICS DataStatistics([capacity]); capacity is accepted and ignored, as in Python.
        end

        function add(obj, value)
            %ADD Append one value (converted to double).
            n = obj.CountInternal + 1;
            if n > numel(obj.ValuesInternal)
                obj.ValuesInternal(max(16, 2 * numel(obj.ValuesInternal)), 1) = 0;
            end
            obj.ValuesInternal(n) = double(value);
            obj.CountInternal = n;
        end

        function n = count(obj)
            %COUNT Number of accumulated values (Python len()).
            n = obj.CountInternal;
        end

        function v = get.Values(obj)
            v = obj.ValuesInternal(1:obj.CountInternal);
        end

        function x = getMin(obj)
            %GETMIN The smallest recorded value (NaN when there is none).
            if obj.CountInternal == 0, x = NaN; return; end
            x = min(obj.Values, [], 'includenan');
        end

        function x = getMax(obj)
            %GETMAX The largest recorded value (NaN when there is none).
            if obj.CountInternal == 0, x = NaN; return; end
            x = max(obj.Values, [], 'includenan');
        end

        function x = getMedian(obj)
            %GETMEDIAN The median recorded value (NaN when there is none).
            if obj.CountInternal == 0, x = NaN; return; end
            x = nuga.validations.DataStatistics.numpyMedian(obj.Values);
        end

        function r = getModifiedZScoreOutlierRatio(obj, threshold)
            %GETMODIFIEDZSCOREOUTLIERRATIO Fraction with |0.6745 (x - median) / MAD| > threshold (0 when MAD = 0).
            if nargin < 2, threshold = 3.5; end
            if obj.CountInternal == 0, r = 0; return; end
            v = obj.Values;
            med = nuga.validations.DataStatistics.numpyMedian(v);
            mad = nuga.validations.DataStatistics.numpyMedian(abs(v - med));
            if mad == 0
                r = 0;
                return;
            end
            z = 0.6745 * (v - med) / mad;
            r = mean(abs(z) > threshold);
        end
    end

    methods (Static, Hidden)
        function x = numpyMedian(v)
            %NUMPYMEDIAN np.median: NaN if any NaN; for an even count (a + b) / 2 of the two middle
            %   values (MATLAB's median can differ from it by one ulp).
            n = numel(v);
            if any(isnan(v))
                x = NaN;
                return;
            end
            s = sort(v(:));
            if mod(n, 2) == 1
                x = s((n + 1) / 2);
            else
                x = (s(n / 2) + s(n / 2 + 1)) / 2;
            end
        end
    end
end
