classdef HuberLoss < nuga.filtering.RobustLoss
    %HUBERLOSS Normal errors up to a distance of some standard deviations. A more distant group pulls with a constant force.
    %   loss = nuga.filtering.HuberLoss()
    %   loss = nuga.filtering.HuberLoss(threshold)
    %
    %   There is one best state for a linear model. Without a threshold, 17.9 % of the correct groups are beyond it. For a single
    %   number, this is the common threshold 1.345, which loses 5 % of the accuracy if all errors are normal.
    %
    %   Example
    %     f = nuga.filtering.LinearKalmanFilter(0, 1);
    %     r = f.update([0.1; 0.2; 9], [1; 1; 1], 0.01, 'Loss', nuga.filtering.HuberLoss(), 'GroupSize', 1);
    %     r.Weights
    %
    %   See also nuga.filtering.StudentTLoss, nuga.filtering.RobustLoss.

    properties (SetAccess = private)
        Threshold = []      % in standard deviations, or [] for the default one
    end

    methods
        function obj = HuberLoss(threshold)
            if nargin == 0 || isempty(threshold), return; end
            if ~(threshold > 0), error('nuga:ValueError', 'The threshold must be positive.'); end
            obj.Threshold = threshold;
        end

        function k = thresholdFor(obj, m)
            %THRESHOLDFOR The threshold for a group with m numbers.
            persistent known
            k = obj.Threshold;
            if ~isempty(k), return; end
            if numel(known) < m || known(m) == 0
                % The probability that one normal number is within 1.345 standard deviations.
                known(m) = sqrt(nuga.filtering.Consistency.chiSquaredQuantile(0.8213747654313257, m));
            end
            k = known(m);
        end

        function w = weight(obj, s, m)
            w = min(1, obj.thresholdFor(m) / sqrt(s));
        end

        function c = cost(obj, s, m)
            k = obj.thresholdFor(m);
            if s <= k ^ 2, c = s; else, c = 2 * k * sqrt(s) - k ^ 2; end
        end

        function v = logDensity(obj, s, m)
            k = obj.thresholdFor(m);
            % The integral of exp(-cost / 2). The part outside of the threshold is an incomplete gamma function.
            terms = cumprod([1, k ^ 2 ./ (1:m - 1)]);
            outside = log(2) + 0.5 * m * log(pi) - gammaln(0.5 * m) + gammaln(m) - 0.5 * k ^ 2 - m * log(k) + log(sum(terms));
            inside = 0.5 * m * log(2 * pi) + log(gammainc(0.5 * k ^ 2, 0.5 * m));
            top = max(inside, outside);
            v = -0.5 * obj.cost(s, m) - top - log(exp(inside - top) + exp(outside - top));
        end

        function v = meanShare(obj, m)
            k = obj.thresholdFor(m);
            beyond = exp(gammaln(0.5 * (m + 1)) - gammaln(0.5 * m)) * sqrt(2) * k / m;
            v = gammainc(0.5 * k ^ 2, 0.5 * m + 1) + beyond * gammainc(0.5 * k ^ 2, 0.5 * (m + 1), 'upper');
        end
    end
end
