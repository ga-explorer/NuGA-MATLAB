classdef StudentTLoss < nuga.filtering.RobustLoss
    %STUDENTTLOSS Errors with Student's t distribution. A very distant group has almost no influence.
    %   loss = nuga.filtering.StudentTLoss()                      4 degrees of freedom
    %   loss = nuga.filtering.StudentTLoss(degreesOfFreedom)
    %
    %   The degrees of freedom v are few for heavy tails, and the distribution is the normal one if there are infinitely many. R is
    %   the scale matrix of the distribution. The covariance of the errors is larger by the factor v / (v - 2). There can be more than
    %   one best state, and the update finds the one near the prediction.
    %
    %   See also nuga.filtering.HuberLoss, nuga.filtering.RobustLoss.

    properties (SetAccess = private)
        DegreesOfFreedom = 4
    end

    methods
        function obj = StudentTLoss(degreesOfFreedom)
            if nargin == 0, return; end
            if ~(degreesOfFreedom > 0), error('nuga:ValueError', 'The degrees of freedom must be positive.'); end
            obj.DegreesOfFreedom = degreesOfFreedom;
        end

        function w = weight(obj, s, m)
            w = (obj.DegreesOfFreedom + m) / (obj.DegreesOfFreedom + s);
        end

        function c = cost(obj, s, m)
            c = (obj.DegreesOfFreedom + m) * log1p(s / obj.DegreesOfFreedom);
        end

        function v = logDensity(obj, s, m)
            f = obj.DegreesOfFreedom;
            v = gammaln(0.5 * (f + m)) - gammaln(0.5 * f) - 0.5 * m * log(f * pi) - 0.5 * obj.cost(s, m);
        end
    end
end
