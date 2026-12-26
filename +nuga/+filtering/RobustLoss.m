classdef RobustLoss
    %ROBUSTLOSS A distribution of the measurement errors with heavier tails than the normal one.
    %   Use nuga.filtering.HuberLoss or nuga.filtering.StudentTLoss.
    %
    %     weight cost logDensity meanShare
    %
    %   The numbers of a measurement form groups, such as the coordinates of one point. For a group of m numbers with the residual v
    %   and the noise R, s = v' inv(R) v is the squared distance in standard deviations. The update looks for the state with the
    %   largest probability, and it uses R / w instead of R, with a weight w(s) that is small for a distant group. A gate keeps or
    %   drops a measurement. A loss lowers its influence gradually.
    %
    %   A loss of your own is a class derived from this one with the methods weight, cost and logDensity for scalars.

    methods
        function w = weight(~, ~, ~) %#ok<STOUT>
            %WEIGHT The weight w(s) of a group with m numbers.  w = loss.weight(s, m)
            error('nuga:NotImplemented', 'The loss needs the method weight.');
        end

        function c = cost(~, ~, ~) %#ok<STOUT>
            %COST The loss, which is s for normal errors. Its derivative is the weight.  c = loss.cost(s, m)
            error('nuga:NotImplemented', 'The loss needs the method cost.');
        end

        function v = logDensity(~, ~, ~) %#ok<STOUT>
            %LOGDENSITY The logarithm of the density of the residual in units of its standard deviations.  v = loss.logDensity(s, m)
            error('nuga:NotImplemented', 'The loss needs the method logDensity.');
        end

        function v = meanShare(~, ~)
            %MEANSHARE The mean of w s / m for errors that agree with R. The estimation of R divides by it.  v = loss.meanShare(m)
            v = 1;
        end
    end

    methods (Hidden)
        function w = weightsOf(obj, squares, sizes)
            w = arrayfun(@(s, m) obj.weight(s, m), squares, sizes);
        end

        function c = total(obj, squares, sizes)
            c = sum(arrayfun(@(s, m) obj.cost(s, m), squares, sizes));
        end

        function v = correction(obj, squares, weights, sizes)
            %CORRECTION The difference between the logarithm of the density and the one of normal errors with the noise R / w.
            v = sum(arrayfun(@(s, m) obj.logDensity(s, m), squares, sizes) + 0.5 * (weights .* squares + sizes .* (log(2 * pi) - log(weights))));
        end
    end
end
