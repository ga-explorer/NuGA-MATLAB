classdef LinearKalmanFilter < handle
    %LINEARKALMANFILTER The Kalman filter for x' = F x + c + w and z = H x + c + v.
    %   f = nuga.filtering.LinearKalmanFilter(mean, covariance)
    %   f = nuga.filtering.LinearKalmanFilter(mean, covariance, 'KeepHistory', false)     without a smoother
    %
    %     predict update smooth estimate asBlade
    %
    %   The covariances of the start and of the noises are a nuga.filtering.Covariance, a matrix, a vector of variances or one
    %   variance. They can be singular. A start with unknown directions needs no large numbers:
    %   nuga.filtering.Covariance.unknownIn(n). A noise can also be a nuga.filtering.NoiseEstimate, which the filter then improves with
    %   each measurement.
    %
    %   Example
    %     f = nuga.filtering.LinearKalmanFilter([0; 0], nuga.filtering.Covariance.unknownIn(2));
    %     for z = [0.1 1.0 2.1]
    %         f.predict([1 1; 0 1]);
    %         f.update(z, [1 0], 0.01);
    %     end
    %     f.Mean
    %
    %   See also nuga.filtering.KalmanFilter, nuga.filtering.FilterStep, nuga.filtering.UpdateGeometry.

    properties (SetAccess = private)
        Mean
        Covariance
        LogLikelihood = 0   % the sum of the logarithms of the densities of all accepted measurements
        NoiseLearner = []   % what the measurements say about the noises that are a nuga.filtering.NoiseEstimate
    end

    properties (Access = private)
        History = {}        % one struct for each step in time
        KeepsHistory = true
    end

    methods
        function obj = LinearKalmanFilter(mean, covariance, varargin)
            if nargin == 0, return; end
            o = nuga.filtering.Support.options(struct('KeepHistory', true), varargin);
            obj.Mean = mean(:);
            obj.Covariance = nuga.filtering.Covariance.of(covariance, numel(mean));
            obj.KeepsHistory = o.KeepHistory;
        end

        function g = estimate(obj)
            %ESTIMATE The mean and the covariance as a nuga.filtering.Gaussian.
            g = nuga.filtering.Gaussian(obj.Mean, obj.Covariance);
        end

        function predict(obj, F, noise, varargin)
            %PREDICT One step in time, x' = F x + c + G w.
            %   f.predict(F, noise, 'Offset', c, 'NoiseMatrix', G)
            %
            %   noise is the covariance of w. G is 1 if it is not given.
            if nargin < 3, noise = []; end
            o = nuga.filtering.Support.options(struct('Offset', [], 'NoiseMatrix', []), varargin);
            if size(F, 2) ~= numel(obj.Mean)
                error('nuga:ValueError', 'The matrix needs one column for each coordinate of the state.');
            end
            if isempty(o.NoiseMatrix)
                Q = nuga.filtering.Covariance.of(noise, size(F, 1));
            else
                Q = nuga.filtering.Covariance.of(noise, size(o.NoiseMatrix, 2)).map(o.NoiseMatrix);
            end
            c = zeros(size(F, 1), 1);
            if ~isempty(o.Offset), c = o.Offset(:); end
            if obj.KeepsHistory
                obj.History{end + 1} = struct('Mean', obj.Mean, 'Covariance', obj.Covariance, 'F', F, 'c', c, 'Q', Q.fixed());
            end
            obj.learnerFor(Q);
            if ~isempty(obj.NoiseLearner), obj.NoiseLearner.predict(F, Q); end
            obj.Mean = F * obj.Mean + c;
            obj.Covariance = obj.Covariance.map(F) + Q.fixed();
        end

        function r = update(obj, z, H, noise, varargin)
            %UPDATE The measurement z = H x + c + v.
            %   r = f.update(z, H, noise, 'Offset', c, 'Gate', probability)     is a nuga.filtering.UpdateResult
            %   r = f.update(z, H, noise, 'Loss', loss, 'GroupSize', m)
            %
            %   The values of z that are NaN are missing. Gate is a probability such as 0.999. A measurement is rejected if a
            %   correct one would be nearer to its prediction with this probability.
            %
            %   Loss is a nuga.filtering.HuberLoss or a nuga.filtering.StudentTLoss, which lowers the influence of wrong values. Then
            %   every GroupSize numbers in a row get a common weight, or all numbers if it is not given. Use 1 for independent sensors.
            %   The filter cannot recognise a wrong value before the state is known, and it does not change old weights. The method
            %   smooth of nuga.filtering.KalmanFilter does.
            o = nuga.filtering.Support.options(struct('Offset', [], 'Gate', [], 'Loss', [], 'GroupSize', [], 'Residual', []), varargin);
            U = nuga.filtering.GroupWhitening;
            U.checkChoice(o.Gate, o.Loss);
            z = z(:);
            if ~isequal(size(H), [numel(z), numel(obj.Mean)])
                error('nuga:ValueError', 'The matrix must fit the measured numbers and the state.');
            end
            R = nuga.filtering.Covariance.of(noise, numel(z));
            if ~isempty(o.Offset), z = z - o.Offset(:); end
            present = ~isnan(z); groups = []; residual = o.Residual;
            if ~isempty(o.Loss), groups = U.labels(numel(z), o.GroupSize); end
            if ~all(present)
                z = z(present); H = H(present, :); R = R.selectRows(present);
                if ~isempty(groups), groups = groups(present); end
                if ~isempty(residual), residual = residual(present); end
            end
            e = z - H * obj.Mean; P = obj.Covariance;
            [c, R, r, solution] = U.condition(@(R) nuga.filtering.Conditioning(P, H, R), e, R, o.Loss, groups, P.IsFinite, ...
                abs(z) + abs(H) * abs(obj.Mean), residual);
            [r, isOutlier] = r.tested(o.Gate);
            if isOutlier, return; end
            obj.learnerFor(R);
            if ~isempty(obj.NoiseLearner), obj.NoiseLearner.update(c, H, R, e, solution); end
            obj.Mean = obj.Mean + c.shift(e, r.NormalizedInnovation);
            obj.Covariance = c.Posterior;
            obj.LogLikelihood = obj.LogLikelihood + r.LogLikelihood;
        end

        function u = asBlade(obj, z, H, noise)
            %ASBLADE The update with a measurement as a projection, a nuga.filtering.UpdateGeometry. The filter does not change.
            u = nuga.filtering.UpdateGeometry(obj.Mean, obj.Covariance, z, H, noise);
        end

        function g = smooth(obj)
            %SMOOTH The estimates at the start and after each step in time, given all measurements up to now, as a cell row.
            %   Robust measurements keep the weights that they had in the filter. The method of nuga.filtering.KalmanFilter finds new ones.
            if ~obj.KeepsHistory, error('nuga:ValueError', 'The filter was made without a history.'); end
            g = cell(1, numel(obj.History) + 1);
            m = obj.Mean; P = obj.Covariance;
            g{end} = nuga.filtering.Gaussian(m, P);
            for k = numel(obj.History):-1:1
                % The next state acts as an exact measurement of this state with the noise of the step.
                h = obj.History{k};
                c = nuga.filtering.Conditioning(h.Covariance, h.F, h.Q);
                K = c.gain();
                m = h.Mean + K * (m - (h.F * h.Mean + h.c));
                P = P.map(K) + c.Posterior;
                g{k} = nuga.filtering.Gaussian(m, P);
            end
        end
    end

    methods (Hidden)
        function restart(obj, mean, covariance, logLikelihood, noiseLearner)
            %RESTART Replace the estimate. For filters that are made of this one.
            if nargin > 4, obj.NoiseLearner = noiseLearner; end
            obj.Mean = mean;
            obj.Covariance = covariance;
            if nargin > 3, obj.LogLikelihood = logLikelihood; end
        end
    end

    methods (Access = private)
        function learnerFor(obj, noise)
            obj.NoiseLearner = nuga.filtering.NoiseLearner.learnerFor(obj.NoiseLearner, noise, numel(obj.Mean));
        end
    end
end
