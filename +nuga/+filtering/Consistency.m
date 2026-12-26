classdef Consistency
    %CONSISTENCY Tests that tell whether the covariance of a filter agrees with its errors.
    %     chiSquaredQuantile check simulate at means      (static)
    %
    %   The tests return a struct with the fields
    %     Mean          the mean of the normalised squares divided by the degrees of freedom. A correct filter has a value near
    %                   1, and a filter that trusts its estimate too much has a larger one.
    %     Lower, Upper  the limits between which the mean of a correct filter is with the given probability
    %     PValue        the probability that a correct filter has a mean at least as far from the centre of the distribution
    %     IsConsistent  true if the mean is between the limits
    %
    %   Example
    %     r = nuga.filtering.Consistency.check([1.1 0.3 2.0 0.7], 1);
    %     r.IsConsistent
    %
    %   See also nuga.filtering.UpdateResult, nuga.filtering.Gaussian.

    methods (Static)
        function x = chiSquaredQuantile(probability, degreesOfFreedom)
            %CHISQUAREDQUANTILE The number that a sample of the chi-squared distribution does not exceed with this probability.
            if ~(probability >= 0 && probability < 1), error('nuga:ValueError', 'The probability must be at least 0 and less than 1.'); end
            if probability > 0.5
                x = 2 * gammaincinv(1 - probability, 0.5 * degreesOfFreedom, 'upper');
            else
                x = 2 * gammaincinv(probability, 0.5 * degreesOfFreedom);
            end
        end

        function r = check(squares, degreesOfFreedom, probability)
            %CHECK The test of independent normalised squares.
            %   r = nuga.filtering.Consistency.check(squares, degreesOfFreedom, probability)
            %
            %   The squares are normalised estimation errors of different runs, or normalised innovations, also of the same run.
            %   degreesOfFreedom is one number or one for each square, and the probability is 0.95 if it is not given. The errors
            %   of one run at different times depend on each other, so they need simulate, which tests each time alone.
            if nargin < 3, probability = 0.95; end
            total = sum(degreesOfFreedom(:) .* ones(numel(squares), 1));
            if total == 0, error('nuga:ValueError', 'The test needs at least one degree of freedom.'); end
            s = sum(squares(:));
            side = 0.5 * (1 - probability);
            q = @(p) nuga.filtering.Consistency.chiSquaredQuantile(p, total) / total;
            tails = [1, 0];
            if isfinite(s), tails = [gammainc(0.5 * s, 0.5 * total), gammainc(0.5 * s, 0.5 * total, 'upper')]; end
            r = struct('Mean', s / total, 'Lower', q(side), 'Upper', q(1 - side), 'PValue', 2 * min(tails), 'IsConsistent', false);
            r.IsConsistent = r.Lower <= r.Mean && r.Mean <= r.Upper;
        end

        function r = simulate(run, count, seed)
            %SIMULATE Run a filter many times with random data.
            %   r = nuga.filtering.Consistency.simulate(run, count, seed)
            %
            %   run() makes the true states and the measurements with rand and randn, runs the filter, and returns a cell array
            %   with the rows {estimate, true state}, one for each time that should be tested. The result is a struct with the
            %   fields NormalizedErrors, one row for each run and one column for each time, and DegreesOfFreedom. Use it with at
            %   and means.
            if nargin < 3, seed = 0; end
            rng(seed);
            errors = cell(count, 1);
            for i = 1:count
                pairs = run();
                errors{i} = cellfun(@(g, x) g.normalizedErrorSquared(x), pairs(:, 1), pairs(:, 2)).';
            end
            r = struct('NormalizedErrors', vertcat(errors{:}), 'DegreesOfFreedom', pairs{1, 1}.Dimension);
        end

        function r = at(simulation, time, probability)
            %AT The test of the estimates of all runs at one time.
            if nargin < 3, probability = 0.95; end
            r = nuga.filtering.Consistency.check(simulation.NormalizedErrors(:, time), simulation.DegreesOfFreedom, probability);
        end

        function m = means(simulation)
            %MEANS The mean normalised square at each time, divided by the degrees of freedom.
            m = mean(simulation.NormalizedErrors, 1) / simulation.DegreesOfFreedom;
        end
    end
end
