classdef CovarianceSymmetry
    %COVARIANCESYMMETRY The symmetry of covariances: averages, distances, a statistical test and filters with averaged noise.
    %   All methods are static.
    %     average(P, group)                  the nearest covariance that has the symmetry
    %     invariantSubspaces(group)          small subspaces that every matrix commuting with the group maps to themselves
    %     shares(P, groups)                  the parts of the covariance that the layers of a chain of symmetries explain
    %     circularityCoefficients(P)         how far an uncertain phasor vector is from a proper one
    %     estimate(samples, group, mean)     the most likely covariance with a symmetry
    %     test(samples, group, ...)          tests if a covariance has a symmetry
    %     averagedFilterReport(...)          what a filter loses with averaged noise covariances
    %
    %   Example
    %     g = nuga.symmetry.Groups.cyclicChannelShift(3);
    %     t = nuga.filtering.CovarianceSymmetry.test(randn(50, 3), g);
    %     t.PValue
    %
    %   See also nuga.filtering.SymmetricKalmanFilter, nuga.symmetry.ModeDecomposition.

    methods (Static)
        function P = average(covariance, group)
            %AVERAGE The mean of g P g' over a group, the nearest covariance that has the symmetry.
            P = nuga.filtering.Covariance.of(covariance, group.Dimension);
            P = nuga.filtering.Covariance.fromMatrix(group.average(P.matrix()));
        end

        function B = invariantSubspaces(group)
            %INVARIANTSUBSPACES Orthonormal bases of subspaces that every matrix commuting with the group maps to themselves.
            %   They are the elements of a cell row. Together they span the space, and they are as small as possible.
            d = nuga.symmetry.ModeDecomposition.of(group);
            B = cellfun(@(m) m.realBases(), d.Modes, 'UniformOutput', false);
            B = [B{:}];
        end

        function s = shares(covariance, groups)
            %SHARES The parts of norm(P, 'fro')^2 that the layers of a chain of symmetries explain, as a column. Their sum is 1.
            %   groups is a cell row in which each group contains the one before it. The first number is the share that breaks even
            %   the smallest symmetry. Number i is the share that has the symmetry i - 1 and breaks the symmetry i. The last one has
            %   all symmetries.
            P = nuga.filtering.Covariance.of(covariance, groups{1}.Dimension).matrix();
            total = sum(P(:) .^ 2);
            if total == 0, error('nuga:ValueError', 'The covariance is zero.'); end
            parts = [{P}, cellfun(@(g) g.average(P), groups, 'UniformOutput', false), {zeros(size(P))}];
            s = zeros(numel(parts) - 1, 1);
            for i = 1:numel(s), s(i) = norm(parts{i} - parts{i + 1}, 'fro') ^ 2 / total; end
        end

        function c = circularityCoefficients(covariance)
            %CIRCULARITYCOEFFICIENTS How far an uncertain phasor vector is from a proper one: n numbers between 0 and 1, largest first.
            %   The covariance belongs to [real(z); imag(z)] of z in C^n. If all numbers are zero, the errors of z and exp(i*a) z
            %   have the same distribution, and a complex filter loses nothing. The number 1 means that some complex combination of z
            %   is real.
            P = covariance;
            if ~isa(P, 'nuga.filtering.Covariance'), P = nuga.filtering.Covariance.fromMatrix(P); end
            n = P.Dimension / 2;
            if n ~= fix(n), error('nuga:ValueError', 'The covariance needs an even number of coordinates.'); end
            % With whitened z = A u, the pseudo-covariance A^-1 E[z z.'] A^-T has these singular values.
            z = complex(P.Root(1:n, :), P.Root(n + 1:end, :));
            [U, s] = nuga.filtering.Support.thinSvd(z);
            r = sum(s > 1e-10 * max([0; s]));
            white = (U(:, 1:r)' * z) ./ s(1:r);
            c = [min(max(svd(white * white.'), 0), 1); zeros(n - r, 1)];
        end

        function P = estimate(samples, group, mean)
            %ESTIMATE The most likely covariance with a symmetry for normal samples, one in each row.
            %   The mean of the samples is used if it is not given. The symmetry reduces the error, so that fewer samples suffice.
            if nargin < 3, mean = []; end
            [x, count] = centered(samples, mean);
            if count < 1, error('nuga:ValueError', 'There are not enough samples.'); end
            P = nuga.filtering.CovarianceSymmetry.average(nuga.filtering.Covariance(x.' / sqrt(count)), group);
        end

        function r = test(samples, group, varargin)
            %TEST Test if the covariance of normal samples, one in each row, commutes with a group.
            %   r = nuga.filtering.CovarianceSymmetry.test(samples, group, 'Mean', [], 'Simulations', 0)
            %     r.Statistic          twice the logarithm of the likelihood ratio, scaled so that its mean is right for few samples
            %     r.DegreesOfFreedom   the number of independent conditions that the symmetry puts on a covariance
            %     r.PValue             the probability of a value at least as large if the symmetry is true
            %
            %   It needs more samples than coordinates. The p-value uses the chi-squared distribution. With simulations it comes from
            %   this number of random data sets, which is exact also for few samples, because the statistic has the same distribution
            %   for every covariance with the symmetry.
            o = nuga.filtering.Support.options(struct('Mean', [], 'Simulations', 0), varargin);
            d = nuga.symmetry.ModeDecomposition.of(group);
            group = d.Group;
            n = group.Dimension;
            [x, count] = centered(samples, o.Mean);
            if size(x, 2) ~= n, error('nuga:ValueError', 'The samples need %d coordinates.', n); end
            if count < n, error('nuga:ValueError', 'The test needs more samples than coordinates.'); end
            freedom = n * (n + 1) / 2;
            % The mean of the logarithm of the determinant of a Wishart matrix is known. This makes the mean of the statistic exact.
            expected = -meanLogDeterminant(n, count, 1);
            for k = 1:numel(d.Modes)
                m = d.Modes{k}; c = m.Multiplicity;
                freedom = freedom - c - m.Type * c * (c - 1) / 2;
                expected = expected + m.IrrepDimension * meanLogDeterminant(c, count * m.Repetitions, m.Type);
            end
            r = struct('Statistic', 0, 'DegreesOfFreedom', freedom, 'PValue', 1);
            if freedom == 0, return; end
            unit = freedom / (count * expected);
            r.Statistic = likelihoodRatio(x, count, group) * unit;
            if o.Simulations == 0
                r.PValue = gammainc(0.5 * max(r.Statistic, 0), 0.5 * freedom, 'upper');
            else
                larger = 0;
                for i = 1:o.Simulations
                    larger = larger + (likelihoodRatio(randn(count, n), count, group) * unit >= r.Statistic);
                end
                r.PValue = (1 + larger) / (o.Simulations + 1);
            end
        end

        function r = averagedFilterReport(group, measurementGroup, F, noise, H, measurementNoise)
            %AVERAGEDFILTERREPORT Compare the filter with averaged noise covariances with the best one.
            %   r = averagedFilterReport(group, measurementGroup, F, noise, H, measurementNoise) is a struct with the fields
            %     Averaged        the steady state that the filter with the averaged noise computes
            %     Optimal         the steady state of the filter with the true noise
            %     Actual          the covariance of the prediction error that the averaged filter really has with the true noise. Its
            %                     average over the group is Averaged.Prediction, so the total error that the filter reports is right.
            %     TotalVariance   the sum of the variances of the prediction error
            %     Loss            the relative increase of this sum against the optimal filter
            %
            %   F must commute with the group. H must turn the action of group on the states into the one of measurementGroup on the
            %   measurements, with the generators in the same order. Only the noise can break the symmetry.
            C = @nuga.filtering.Covariance.of; S = nuga.filtering.Support;
            Q = C(noise, group.Dimension); R = C(measurementNoise, measurementGroup.Dimension);
            if numel(group.Generators) ~= numel(measurementGroup.Generators)
                error('nuga:ValueError', 'The two groups need the same number of generators.');
            end
            for i = 1:numel(group.Generators)
                g = group.Generators{i}; k = measurementGroup.Generators{i};
                if S.largest(F * g - g * F) > 1e-9 * S.largest(F) || S.largest(H * g - k * H) > 1e-9 * S.largest(H)
                    error('nuga:ValueError', 'F or H does not have the symmetry.');
                end
            end
            A = @nuga.filtering.CovarianceSymmetry.average;
            averaged = nuga.filtering.FilterStep(F, A(Q, group), H, A(R, measurementGroup)).steadyState();
            optimal = nuga.filtering.FilterStep(F, Q, H, R).steadyState();
            if ~averaged.IsStable || ~optimal.IsStable, error('nuga:ValueError', 'The filter has no stable steady state.'); end
            actual = nuga.filtering.FilterStep.stationary(averaged.ClosedLoop, [Q.Root, F * averaged.Gain * R.Root]);
            total = trace(actual.matrix());
            r = struct('Averaged', averaged, 'Optimal', optimal, 'Actual', actual, 'TotalVariance', total, ...
                'Loss', total / trace(optimal.Prediction.matrix()) - 1);
        end
    end
end

function [x, count] = centered(samples, mean)
%CENTERED The samples minus their mean, and the number of independent ones.
count = size(samples, 1);
if isempty(mean)
    mean = sum(samples, 1) / count;
    count = count - 1;
end
x = samples - reshape(mean, 1, []);
end

function v = likelihoodRatio(x, count, group)
%LIKELIHOODRATIO Twice the logarithm of the likelihood ratio.
S = x.' * x / count;
v = count * 2 * (sum(log(diag(chol(group.average(S))))) - sum(log(diag(chol(S)))));
end

function v = meanLogDeterminant(m, count, d)
%MEANLOGDETERMINANT The mean of log det of the sample covariance of count vectors with m entries in R, C or H of the variance 1.
v = sum(psi(0.5 * d * (count - (0:m - 1)))) - m * log(0.5 * d * count);
end
