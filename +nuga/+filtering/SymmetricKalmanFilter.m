classdef SymmetricKalmanFilter < handle
    %SYMMETRICKALMANFILTER The linear Kalman filter of a system with a symmetry, as one small filter for each mode.
    %   f = nuga.filtering.SymmetricKalmanFilter(group, mean, covariance, 'KeepHistory', true, 'Tolerance', 1e-9)
    %
    %     predict update smooth estimate filters modeCovariances
    %     steadyState      (static)
    %
    %   If the matrices of a system commute with a group, the filter commutes with it too. Each mode of the group then has its own
    %   small filter. A mode that the space contains several times in the same way has several estimates, but only one covariance and
    %   gain. The result is the one of nuga.filtering.LinearKalmanFilter.
    %
    %   group is a nuga.symmetry.SymmetryGroup or a nuga.symmetry.ModeDecomposition that acts on the state by orthogonal matrices.
    %   The start, F and the process noise must commute with it, and so must H' inv(R) H for each measurement. It is an error if they
    %   do not. The matrices are checked and split once. As long as the next step has the same matrices, only the small filters have
    %   to work.
    %
    %   Example
    %     g = nuga.symmetry.Groups.cyclicChannelShift(3);
    %     f = nuga.filtering.SymmetricKalmanFilter(g, zeros(3, 1), nuga.filtering.Covariance.unknownIn(3));
    %     f.update([1; 2; 4], eye(3), 0.01);
    %     f.predict(0.9 * eye(3), 0.1);
    %     f.Mean
    %
    %   See also nuga.filtering.LinearKalmanFilter, nuga.filtering.CovarianceSymmetry, nuga.symmetry.ModeDecomposition.

    properties (SetAccess = private)
        LogLikelihood = 0   % the sum of the logarithms of the densities of all accepted measurements
    end

    properties (Dependent)
        Mean
        Covariance
        Modes               % the nuga.symmetry.ModeDecomposition
    end

    properties (Access = private)
        System
        Small = {}          % one struct with Mean, Covariance and LogLikelihood for each mode
        History = {}
        KeepsHistory = true
        LastStep = []
        LastMeasurement = []
    end

    methods
        function obj = SymmetricKalmanFilter(group, mean, covariance, varargin)
            if nargin == 0, return; end
            o = nuga.filtering.Support.options(struct('KeepHistory', true, 'Tolerance', 1e-9), varargin);
            s = nuga.filtering.SymmetricSystem(group, o.Tolerance);
            if numel(mean) ~= s.Dimension, error('nuga:ValueError', 'The mean needs one number for each coordinate.'); end
            obj.System = s;
            obj.KeepsHistory = o.KeepHistory;
            start = s.splitCovariance(nuga.filtering.Covariance.of(covariance, s.Dimension), 'start');
            means = s.splitVector(mean(:));
            for i = 1:numel(start)
                obj.Small{i} = struct('Mean', means{i}, 'Covariance', start{i}, 'LogLikelihood', zeros(1, size(means{i}, 2)));
            end
        end

        function m = get.Mean(obj), m = obj.System.joinVector(cellfun(@(f) f.Mean, obj.Small, 'UniformOutput', false)); end
        function P = get.Covariance(obj), P = obj.System.joinCovariance(obj.modeCovariances()); end
        function m = get.Modes(obj), m = obj.System.Modes; end

        function g = estimate(obj)
            %ESTIMATE The mean and the covariance as a nuga.filtering.Gaussian.
            g = nuga.filtering.Gaussian(obj.Mean, obj.Covariance);
        end

        function P = modeCovariances(obj)
            %MODECOVARIANCES The covariance of the coordinates of each mode, complex if the mode is not of real type, as a cell row.
            P = cellfun(@(f) f.Covariance, obj.Small, 'UniformOutput', false);
        end

        function list = filters(obj)
            %FILTERS Copies of the small filters in real coordinates, one for each repetition of each mode, as a cell row.
            %   They are nuga.filtering.LinearKalmanFilter without a history. The method realBases of each mode has the coordinates.
            list = {};
            for i = 1:numel(obj.Small)
                f = obj.Small{i};
                P = f.Covariance; means = f.Mean;
                if obj.Modes.Modes{i}.Type > 1
                    P = nuga.filtering.Covariance(nuga.symmetry.Kernels.realify(P.Root), nuga.symmetry.Kernels.realify(P.Unknown));
                    means = [real(means); imag(means)];
                end
                for j = 1:size(means, 2)
                    list{end + 1} = nuga.filtering.LinearKalmanFilter(means(:, j), P, 'KeepHistory', false); %#ok<AGROW>
                end
            end
        end

        function predict(obj, F, noise, varargin)
            %PREDICT One step in time, x' = F x + c + G w.
            %   f.predict(F, noise, 'Offset', c, 'NoiseMatrix', G)
            if nargin < 3, noise = []; end
            o = nuga.filtering.Support.options(struct('Offset', [], 'NoiseMatrix', []), varargin);
            obj.prepareStep(F, noise, o.NoiseMatrix);
            c = zeros(obj.System.Dimension, 1);
            if ~isempty(o.Offset), c = o.Offset(:); end
            shifts = obj.System.splitVector(c);
            if obj.KeepsHistory
                obj.History{end + 1} = struct('Small', {obj.Small}, 'F', {obj.LastStep.F}, 'c', {shifts}, 'Q', {obj.LastStep.Q});
            end
            for i = 1:numel(obj.Small)
                f = obj.Small{i}; B = obj.LastStep.F{i};
                f.Mean = B * f.Mean + shifts{i};
                f.Covariance = f.Covariance.map(B) + obj.LastStep.Q{i};
                obj.Small{i} = f;
            end
        end

        function r = update(obj, z, H, noise, varargin)
            %UPDATE The measurement z = H x + c + v.
            %   r = f.update(z, H, noise, 'Offset', c, 'Gate', probability)     is a nuga.filtering.UpdateResult
            %
            %   The noise must not have exact directions, and no value can be missing.
            o = nuga.filtering.Support.options(struct('Offset', [], 'Gate', []), varargin);
            z = z(:);
            if any(isnan(z)), error('nuga:ValueError', 'A missing value breaks the symmetry.'); end
            if ~isequal(size(H), [numel(z), obj.System.Dimension])
                error('nuga:ValueError', 'The matrix must fit the measured numbers and the state.');
            end
            if ~isempty(o.Offset), z = z - o.Offset(:); end
            obj.prepareMeasurement(H, noise);
            m = obj.LastMeasurement.Parts;
            innovation = z - H * obj.Mean;
            before = obj.Small;
            numbers = zeros(0, 1); density = m.Volume;
            for i = 1:numel(obj.Small)
                h = m.Blocks{i};
                if isempty(h), continue; end
                f = obj.Small{i};
                y = cellfun(@(T) T * z, m.Turns{i}, 'UniformOutput', false);
                y = [y{:}];
                c = nuga.filtering.Conditioning(f.Covariance, h, nuga.filtering.Covariance(eye(size(h, 1))));
                e = y - h * f.Mean;
                w = c.whiten(e, abs(y) + abs(h) * abs(f.Mean));
                isComplex = obj.Modes.Modes{i}.Type > 1;
                d = c.logLikelihood(w);
                if isComplex, d = d + c.logLikelihood(zeros(size(w))); end   % two real numbers for each complex one
                f.Mean = f.Mean + c.shift(e, w);
                f.Covariance = c.Posterior;
                f.LogLikelihood = f.LogLikelihood + d;
                obj.Small{i} = f;
                numbers = [numbers; real(w(:))]; %#ok<AGROW>
                if isComplex, numbers = [numbers; imag(w(:))]; end %#ok<AGROW>
                density = density + sum(d);
            end
            y = m.Rest * z;   % the part of the measurement that says nothing about the state
            density = density - 0.5 * (sum(y .^ 2) + numel(y) * log(2 * pi));
            [r, isOutlier] = nuga.filtering.UpdateResult(innovation, [numbers; y], density).tested(o.Gate);
            if isOutlier, obj.Small = before; return; end
            obj.LogLikelihood = obj.LogLikelihood + density;
        end

        function g = smooth(obj)
            %SMOOTH The estimates at the start and after each step in time, given all measurements up to now, as a cell row.
            if ~obj.KeepsHistory, error('nuga:ValueError', 'The filter was made without a history.'); end
            now = obj.Small;
            count = numel(obj.History);
            g = cell(1, count + 1);
            g{end} = obj.estimate();
            for k = count:-1:1
                h = obj.History{k};
                for i = 1:numel(now)
                    % The next state acts as an exact measurement of this state with the noise of the step.
                    f = h.Small{i};
                    c = nuga.filtering.Conditioning(f.Covariance, h.F{i}, h.Q{i});
                    K = c.gain();
                    now{i}.Mean = f.Mean + K * (now{i}.Mean - (h.F{i} * f.Mean + h.c{i}));
                    now{i}.Covariance = now{i}.Covariance.map(K) + c.Posterior;
                end
                g{k} = nuga.filtering.Gaussian(obj.System.joinVector(cellfun(@(f) f.Mean, now, 'UniformOutput', false)), ...
                    obj.System.joinCovariance(cellfun(@(f) f.Covariance, now, 'UniformOutput', false)));
            end
        end
    end

    methods (Static)
        function r = steadyState(group, F, noise, H, measurementNoise, tolerance)
            %STEADYSTATE The result of nuga.filtering.FilterStep.steadyState for a system with a symmetry.
            %   r = nuga.filtering.SymmetricKalmanFilter.steadyState(group, F, noise, H, measurementNoise)
            %
            %   There is one small problem for each mode. The struct r has the fields Prediction, Estimate, Gain, ClosedLoop and
            %   IsStable, and the cell row Modes with structs with the fields Mode, Prediction, Estimate and ClosedLoop. The
            %   covariances, Gain * H and ClosedLoop belong to the operator class.
            if nargin < 6, tolerance = 1e-9; end
            s = nuga.filtering.SymmetricSystem(group, tolerance);
            n = s.Dimension;
            m = s.splitMeasurement(H, measurementNoise);
            B = s.splitMatrix(F, 'The matrix F');
            Q = s.splitCovariance(nuga.filtering.Covariance.of(noise, n), 'noise');
            K = zeros(n, size(H, 1)); isStable = true;
            modes = cell(1, numel(B)); before = modes; after = modes;
            for i = 1:numel(B)
                mode = s.Modes.Modes{i};
                b = B{i}; q = Q{i}.Root; h = m.Blocks{i};
                if mode.Type > 1
                    b = nuga.symmetry.Kernels.realify(b); q = nuga.symmetry.Kernels.realify(q); h = nuga.symmetry.Kernels.realify(h);
                end
                t = nuga.filtering.FilterStep(b, nuga.filtering.Covariance(q), h, ones(size(h, 1), 1)).steadyState();
                gain = t.Gain; loop = t.ClosedLoop; before{i} = t.Prediction; after{i} = t.Estimate;
                if mode.Type > 1
                    gain = half(gain); loop = half(loop); before{i} = halfOf(before{i}); after{i} = halfOf(after{i});
                end
                U = s.Analysis{i};
                for j = 1:numel(U), K = K + real(U{j}' * gain * m.Turns{i}{j}); end
                modes{i} = struct('Mode', mode, 'Prediction', before{i}, 'Estimate', after{i}, 'ClosedLoop', loop);
                isStable = isStable && t.IsStable;
            end
            r = struct('Prediction', s.joinCovariance(before), 'Estimate', s.joinCovariance(after), 'Gain', K, ...
                'ClosedLoop', F * (eye(n) - K * H), 'IsStable', isStable, 'Modes', {modes});
        end
    end

    methods (Hidden)
        function restart(obj, logLikelihood)
            %RESTART Replace the likelihood. For filters that are made of this one.
            obj.LogLikelihood = logLikelihood;
        end

        function prepareStep(obj, F, noise, G)
            %PREPARESTEP Check and split the matrices of a step in time, if they are not the ones of the last step.
            checkKnown(noise);
            l = obj.LastStep;
            if ~isempty(l) && isequal(F, l.Matrix) && same(noise, l.Noise) && isequal(G, l.NoiseMatrix), return; end
            if isempty(G)
                Q = nuga.filtering.Covariance.of(noise, obj.System.Dimension);
            else
                Q = nuga.filtering.Covariance.of(noise, size(G, 2)).map(G);
            end
            obj.LastStep = struct('Matrix', F, 'Noise', noise, 'NoiseMatrix', G, 'F', {obj.System.splitMatrix(F, 'The matrix F')}, ...
                'Q', {obj.System.splitCovariance(Q, 'noise')});
        end

        function prepareMeasurement(obj, H, noise)
            %PREPAREMEASUREMENT Check and split the matrices of a measurement, if they are not the ones of the last measurement.
            checkKnown(noise);
            l = obj.LastMeasurement;
            if ~isempty(l) && isequal(H, l.Matrix) && same(noise, l.Noise), return; end
            obj.LastMeasurement = struct('Matrix', H, 'Noise', noise, 'Parts', obj.System.splitMeasurement(H, noise));
        end
    end
end

function checkKnown(noise)
%CHECKKNOWN An error if a filter should estimate the noise.
if isa(noise, 'nuga.filtering.NoiseEstimate') || isa(noise, 'nuga.filtering.MappedNoise') || ...
        isa(noise, 'nuga.filtering.Covariance') && ~isempty(noise.Sources)
    error('nuga:ValueError', 'This filter needs known noises. LinearKalmanFilter can estimate them.');
end
end

function tf = same(p, q)
%SAME True for equal covariances in any form.
if isa(p, 'nuga.filtering.Covariance') && isa(q, 'nuga.filtering.Covariance')
    tf = isequal(p.Root, q.Root) && isequal(p.Unknown, q.Unknown);
else
    tf = isnumeric(p) && isnumeric(q) && isequal(p, q);
end
end

function C = half(A)
%HALF The complex matrix with the real form A.
[r, c] = size(A); r = r / 2; c = c / 2;
C = 0.5 * complex(A(1:r, 1:c) + A(r + 1:end, c + 1:end), A(r + 1:end, 1:c) - A(1:r, c + 1:end));
end

function P = halfOf(Q)
%HALFOF The complex covariance with the real form Q.
n = Q.Dimension / 2;
[U, s] = nuga.filtering.Support.thinSvd(complex(Q.Unknown(1:n, :), Q.Unknown(n + 1:end, :)));
U = U(:, 1:sum(s > 1e-10 * max([0; s])));
P = nuga.filtering.Covariance(complex(Q.Root(1:n, :), Q.Root(n + 1:end, :)) / sqrt(2), U).map(eye(n));
end
