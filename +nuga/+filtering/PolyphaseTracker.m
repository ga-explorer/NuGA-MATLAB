classdef PolyphaseTracker < handle
    %POLYPHASETRACKER Follows the phasors of chosen sequences and harmonics of a polyphase signal, sample by sample.
    %   t = nuga.filtering.PolyphaseTracker(samplingRate, frequency, 'Noise', r, 'AmplitudeNoise', q, ...)
    %
    %     update track estimate smooth
    %
    %   The phasors turn at known frequencies, and their amplitude and phase change slowly by random steps. If the frequencies are
    %   known, this is a linear filter, and its result is the best estimate. Otherwise the frequencies belong to the state. The
    %   tracker then solves the problem again from the start after 4, 8, 16, ... samples, until the errors are so small that the model
    %   is almost linear.
    %
    %   frequency is the frequency of the only tone, or a vector with one for each tone. Tones that are closer than the resolution of a
    %   Fourier transform can be separated, if the number of components is right.
    %
    %   Options
    %     'Noise'                the covariance of one sample of all phases, or one variance (required)
    %     'AmplitudeNoise'       how fast the phasors change: the variance that real(z) and imag(z) get in one second (required). It is
    %                            one number or one for each component. A small value gives a smooth result, and a large one follows
    %                            sudden changes. If it is not known, choose the value with the largest LogLikelihood.
    %     'Components'           a matrix with the rows [sequence, harmonic, tone]. The default has all sequences 0 ... n - 1 at the
    %                            fundamental. With the phase order abc of three phases, 0 is the zero sequence, 1 the negative and 2 the
    %                            positive one, as in nuga.symmetry.SequenceTransform.
    %     'Phases'               the number n of phases (3)
    %     'FrequencyDeviation'   the standard deviation of the first frequencies, or [] if they are known
    %     'FrequencyNoise'       the variance that the frequencies get in one second (0)
    %     'Start'                a cell {phasors, covariance}. Without it, the first phasors are unknown.
    %     'KeepHistory'          false for a tracker without a smoother
    %     'Loss'                 a nuga.filtering.HuberLoss or a nuga.filtering.StudentTLoss, which gives wrong samples a small weight
    %     'GroupSize'            1 gives each phase its own weight. Without it, a sample has one weight for all phases.
    %
    %   Noise and AmplitudeNoise can be a nuga.filtering.NoiseEstimate. If the frequencies are unknown, the estimates change only in
    %   nuga.filtering.NoiseEstimate.fit.
    %
    %   Example
    %     t = nuga.filtering.PolyphaseTracker(1000, 50, 'Noise', 1e-4, 'AmplitudeNoise', 1e-3);
    %     for k = 0:19, t.update(2 * cos(2 * pi * (0.05 * k - [0 1 2] / 3))); end
    %     t.estimate().Amplitudes        % 0 0 2
    %
    %   See also nuga.filtering.PolyphaseEstimate, nuga.filtering.SymmetricKalmanFilter, nuga.signals.FrequencyEstimation.

    properties (SetAccess = private)
        SamplingRate
        Phases
        Components          % rows [sequence, harmonic, tone]
        Filter              % the filter that works now
    end

    properties (Dependent)
        LogLikelihood       % the sum of the logarithms of the densities of all samples
        NoiseLearner        % what the samples say about the noises that are a nuga.filtering.NoiseEstimate
    end

    properties (Access = private)
        Nominal
        Unknown = 0         % the number of unknown frequencies
        Speeds
        AmplitudeNoise
        FrequencyNoise
        StepNoise = []      % [] if there are noises to estimate
        HasEstimates = false
        Loss = []
        GroupSize = []
        Matrix
        Noise
        Start
        KeepsHistory
        Samples = {}        % needed for unknown frequencies until the linear model at the estimate is good enough
        KeepsSamples
        Path = {}
        KeepsPath = false
        NextRestart = 0
        Count = 0
        StepsWithoutModes = 0
        IsComplete = true
        Transition = {}
        Modes = []
    end

    properties (Constant, Hidden)
        MODE_DIMENSION = 80         % with fewer states, one filter for all states is faster than one for each mode
        SYMMETRY_CHECK_STEPS = 50
        LAST_RESTART = 16384
        % With a robust loss, the weights need more iterations, and wrong samples among the first ones can only be found with more data.
        ROBUST_ITERATIONS = 20
        ROBUST_SAMPLES = 64
    end

    methods
        function obj = PolyphaseTracker(samplingRate, frequency, varargin)
            if nargin == 0, return; end
            o = nuga.filtering.Support.options(struct('Noise', [], 'AmplitudeNoise', [], 'Components', [], 'Phases', 3, ...
                'FrequencyDeviation', [], 'FrequencyNoise', 0, 'Start', {{}}, 'KeepHistory', true, 'Loss', [], 'GroupSize', []), varargin);
            if isempty(o.Noise) || isempty(o.AmplitudeNoise), error('nuga:ValueError', 'Noise and AmplitudeNoise are required.'); end
            obj.SamplingRate = samplingRate; obj.Phases = o.Phases; obj.KeepsHistory = o.KeepHistory;
            obj.Nominal = frequency(:);
            tones = numel(frequency);
            c = o.Components;
            if isempty(c)
                [k, i] = ndgrid(0:o.Phases - 1, 1:tones);
                c = [k(:), ones(numel(k), 1), i(:)];
            end
            if size(c, 2) < 2, c(:, 2) = 1; end
            if size(c, 2) < 3, c(:, 3) = 1; end
            if ~all(ismember(c(:, 3), 1:tones)), error('nuga:ValueError', 'A component has a tone without a frequency.'); end
            if size(unique([mod(c(:, 1), o.Phases), c(:, 2:3)], 'rows'), 1) < size(c, 1)
                error('nuga:ValueError', 'A component occurs twice.');
            end
            obj.Components = c;
            count = size(c, 1);
            obj.Speeds = 2 * pi * c(:, 2) / samplingRate;
            obj.Loss = o.Loss; obj.GroupSize = o.GroupSize;
            isEstimate = @(x) isa(x, 'nuga.filtering.NoiseEstimate') || isa(x, 'nuga.filtering.MappedNoise');
            for x = {o.Noise, o.AmplitudeNoise}
                if ~isEstimate(x{1}), continue; end
                obj.HasEstimates = true;
                if ~isempty(o.FrequencyDeviation) && ~x{1}.IsFixed
                    error('nuga:ValueError', 'With unknown frequencies, the noise can only be estimated by NoiseEstimate.fit.');
                end
            end
            obj.AmplitudeNoise = o.AmplitudeNoise;
            if ~isEstimate(o.AmplitudeNoise), obj.AmplitudeNoise = kron(o.AmplitudeNoise(:) .* ones(count, 1), [1; 1]); end
            obj.FrequencyNoise = zeros(0, 1);
            mean = zeros(2 * count, 1); P = nuga.filtering.Covariance.unknownIn(eye(2 * count));
            if ~isempty(o.Start)
                z = o.Start{1}(:);
                if numel(z) ~= count, error('nuga:ValueError', 'The start needs one phasor for each component.'); end
                mean = reshape([real(z), imag(z)].', [], 1);
                P = nuga.filtering.Covariance.of(o.Start{2}, 2 * count);
            end
            if ~isempty(o.FrequencyDeviation)
                obj.Unknown = tones;
                obj.FrequencyNoise = o.FrequencyNoise(:) .* ones(tones, 1);
                mean = [obj.Nominal; mean];
                P = nuga.filtering.Covariance(nuga.filtering.Support.blocks(diag(o.FrequencyDeviation(:) .* ones(tones, 1)), P.Root), ...
                    [zeros(tones, size(P.Unknown, 2)); P.Unknown]);
                obj.KeepsPath = true;
                obj.NextRestart = 4;
            end
            Q = obj.createStepNoise();
            if ~obj.HasEstimates, obj.StepNoise = Q; end
            obj.Matrix = obj.signalMatrix(c, o.Phases, obj.Unknown);
            obj.Noise = o.Noise;
            if ~obj.HasEstimates, obj.Noise = nuga.filtering.Covariance.of(o.Noise, o.Phases); end
            obj.Start = {mean, P};
            obj.KeepsSamples = o.KeepHistory || obj.Unknown > 0;
            obj.Filter = nuga.filtering.LinearKalmanFilter(mean, P, 'KeepHistory', o.KeepHistory && ~obj.Unknown);
            if ~obj.Unknown
                [F, d] = obj.linearize(mean);
                obj.Transition = {F, d};
                if numel(mean) >= obj.MODE_DIMENSION && ~obj.HasEstimates && isempty(obj.Loss), obj.useModes(); end
            end
        end

        function v = get.LogLikelihood(obj), v = obj.Filter.LogLikelihood; end

        function l = get.NoiseLearner(obj)
            l = [];
            if isa(obj.Filter, 'nuga.filtering.LinearKalmanFilter'), l = obj.Filter.NoiseLearner; end
        end

        function e = estimate(obj)
            %ESTIMATE The components at the time of the last sample, a nuga.filtering.PolyphaseEstimate.
            e = obj.estimateAt(max(obj.Count - 1, 0), obj.Filter.Mean, obj.Filter.Covariance);
        end

        function r = update(obj, sample, varargin)
            %UPDATE Use the next sample of all phases. The values that are NaN are missing.
            %   r = t.update(sample, 'Gate', probability)     is a nuga.filtering.UpdateResult
            %
            %   Gate is the probability of the outlier test, such as 0.999. A rejected sample counts as missing.
            z = sample(:);
            if numel(z) ~= obj.Phases, error('nuga:ValueError', 'Expected %d values.', obj.Phases); end
            if isa(obj.Filter, 'nuga.filtering.SymmetricKalmanFilter')
                if any(isnan(z)), obj.changeFilter(false); end
            elseif ~isempty(obj.Modes) && ~any(isnan(z))
                % The influence of a missing value decays, and the covariance gets its symmetry back.
                obj.StepsWithoutModes = obj.StepsWithoutModes + 1;
                if mod(obj.StepsWithoutModes, obj.SYMMETRY_CHECK_STEPS) == 0, obj.changeFilter(true); end
            end
            if obj.Count > 0
                if obj.Unknown
                    [F, c] = obj.linearize(obj.Filter.Mean);
                    obj.Filter.predict(F, obj.createStepNoise(), 'Offset', c);
                else
                    obj.Filter.predict(obj.Transition{1}, obj.createStepNoise());
                end
            end
            obj.Count = obj.Count + 1;
            r = obj.updateFilter(obj.Filter, z, [], obj.Loss, varargin{:});
            if obj.KeepsSamples
                if ~r.IsAccepted, z(:) = NaN; end
                obj.Samples{end + 1} = z;
            end
            if obj.KeepsPath
                obj.Path{end + 1} = obj.Filter.Mean;
                if obj.Count == obj.NextRestart, obj.solveAgain(); end
            end
        end

        function list = track(obj, samples, varargin)
            %TRACK Use many samples, the columns of a matrix, and return the estimate after each of them as a cell row.
            list = cell(1, size(samples, 2));
            for k = 1:numel(list)
                obj.update(samples(:, k), varargin{:});
                list{k} = obj.estimate();
            end
        end

        function list = smooth(obj, maxIterations)
            %SMOOTH The estimates at the times of all samples, given all samples up to now, as a cell row.
            %   With unknown frequencies or a robust loss, the model is linearised again at the new path until the path is the most
            %   probable one, at most maxIterations times, 10 if it is not given.
            if nargin < 2, maxIterations = 10; end
            if ~obj.KeepsHistory, error('nuga:ValueError', 'The tracker was made without a history.'); end
            list = {};
            if obj.Count == 0, return; end
            if obj.Unknown
                list = obj.refine(obj.Path, maxIterations + 1, obj.Loss);
            elseif obj.IsComplete
                list = obj.Filter.smooth();
            else
                list = obj.run({}, false, obj.Loss);
            end
            if ~obj.Unknown && ~isempty(obj.Loss)
                list = obj.refine(cellfun(@(g) g.Mean, list, 'UniformOutput', false), maxIterations + 1, obj.Loss);
            end
            for k = 1:numel(list), list{k} = obj.estimateAt(k - 1, list{k}.Mean, list{k}.Covariance); end
        end
    end

    methods (Static, Hidden)
        function M = phaseMatrix(components, n, unknown, used)
            %PHASEMATRIX The matrix from the state to the real and the imaginary parts of the phases, for the chosen components.
            M = zeros(2 * n, unknown + 2 * size(components, 1));
            p = (0:n - 1).';
            for i = find(used(:)).'
                w = nuga.symmetry.Kernels.unitRoots(n, components(i, 1) * p);
                M(:, unknown + 2 * i + (-1:0)) = [real(w), -imag(w); imag(w), real(w)];
            end
        end

        function M = signalMatrix(components, n, unknown)
            %SIGNALMATRIX The matrix from the state to the values of the phases.
            M = nuga.filtering.PolyphaseTracker.phaseMatrix(components, n, unknown, true(size(components, 1), 1));
            M = M(1:n, :);
        end
    end

    methods (Access = private)
        function Q = createStepNoise(obj)
            %CREATESTEPNOISE The noise of one step. The parts that are estimated have their present value.
            Q = obj.StepNoise;
            if ~isempty(Q), return; end
            C = @nuga.filtering.Covariance.of; u = numel(obj.FrequencyNoise); n = 2 * size(obj.Components, 1);
            Q = nuga.filtering.Covariance.join(C(obj.FrequencyNoise, u), C(obj.AmplitudeNoise, n)).scaleRows(ones(u + n, 1) / sqrt(obj.SamplingRate));
        end

        function r = updateFilter(obj, f, z, state, loss, varargin)
            %UPDATEFILTER The update of a filter. With a loss and a state, the weights are the ones at this state.
            if ~isempty(loss)
                varargin = [varargin, {'Loss', loss, 'GroupSize', obj.GroupSize}];
                if ~isempty(state), varargin = [varargin, {'Residual', z - obj.Matrix * state}]; end
            end
            r = f.update(z, obj.Matrix, obj.Noise, varargin{:});
        end

        function e = estimateAt(obj, step, mean, covariance)
            e = nuga.filtering.PolyphaseEstimate(step / obj.SamplingRate, obj.Components, obj.Phases, mean, covariance, obj.Nominal, obj.Unknown);
        end

        function [F, c] = linearize(obj, x)
            %LINEARIZE The matrix F and the vector c of x' = F x + c at a state.
            u = obj.Unknown;
            F = eye(numel(x)); c = zeros(numel(x), 1);
            f = obj.Nominal;
            if u, f = x(1:u); end
            for i = 1:numel(obj.Speeds)
                tone = obj.Components(i, 3); rows = u + 2 * i + (-1:0);
                a = obj.Speeds(i) * f(tone);
                R = [cos(a), -sin(a); sin(a), cos(a)];
                F(rows, rows) = R;
                if u
                    slope = obj.Speeds(i) * ([0 -1; 1 0] * (R * x(rows)));
                    F(rows, tone) = slope;
                    c(rows) = -slope * f(tone);
                end
            end
        end

        function useModes(obj)
            %USEMODES One filter for each mode of the shift of the phases, if the noise has this symmetry.
            turns = arrayfun(@(k) nuga.symmetry.Kernels.realify(nuga.symmetry.Kernels.unitRoots(obj.Phases, k)), obj.Components(:, 1), ...
                'UniformOutput', false);
            modes = nuga.symmetry.ModeDecomposition( ...
                nuga.symmetry.FiniteMatrixGroup('shift of the phases', {nuga.filtering.Support.blocks(turns{:})}));
            try
                f = nuga.filtering.SymmetricKalmanFilter(modes, obj.Start{1}, obj.Start{2}, 'KeepHistory', obj.KeepsHistory);
                f.prepareStep(obj.Transition{1}, obj.createStepNoise(), []);
                f.prepareMeasurement(obj.Matrix, obj.Noise);
            catch problem
                if ~nuga.filtering.Support.isValueError(problem), rethrow(problem); end
                return;
            end
            obj.Modes = modes;
            obj.Filter = f;
        end

        function changeFilter(obj, usesModes)
            %CHANGEFILTER Go on with a filter for all states, or with one for each mode if the covariance has the symmetry.
            before = obj.Filter;
            if usesModes
                try
                    obj.Filter = nuga.filtering.SymmetricKalmanFilter(obj.Modes, before.Mean, before.Covariance, 'KeepHistory', false);
                catch problem
                    if ~nuga.filtering.Support.isValueError(problem), rethrow(problem); end
                    return;
                end
                obj.Filter.restart(before.LogLikelihood);
            else
                obj.Filter = nuga.filtering.LinearKalmanFilter(before.Mean, before.Covariance, 'KeepHistory', false);
                obj.Filter.restart(before.Mean, before.Covariance, before.LogLikelihood);
            end
            obj.IsComplete = false;
        end

        function solveAgain(obj)
            %SOLVEAGAIN Replace the estimate by the most probable one.
            %   The first estimates are bad, because the phasors and the frequencies are both uncertain. The linear model at them can
            %   lead the filter to a wrong frequency. After 4, 8, 16, ... samples, the phasors for the present frequencies are a good
            %   start for a new solution with all samples. This ends when the errors are so small that the model is almost linear.
            means = @(list) cellfun(@(g) g.Mean, list, 'UniformOutput', false);
            start = obj.run(repmat({obj.Filter.Mean}, 1, obj.Count), true, obj.Loss);
            iterations = 6;
            if ~isempty(obj.Loss)
                iterations = obj.ROBUST_ITERATIONS;
                % The Huber loss has one best path in the linear model. The result is a safe start for a loss that can have several.
                if ~isa(obj.Loss, 'nuga.filtering.HuberLoss'), start = obj.refine(means(start), iterations, nuga.filtering.HuberLoss()); end
            end
            [path, f] = obj.refine(means(start), iterations, obj.Loss);
            obj.Filter = nuga.filtering.LinearKalmanFilter(f.Mean, f.Covariance, 'KeepHistory', false);
            obj.Filter.restart(f.Mean, f.Covariance, f.LogLikelihood, f.NoiseLearner);
            obj.Path = means(path);
            isSure = obj.Count >= obj.LAST_RESTART;
            if f.Covariance.IsFinite && ~isSure && (isempty(obj.Loss) || obj.Count >= obj.ROBUST_SAMPLES)
                now = obj.estimate();
                amplitudes = now.Amplitudes; errors = now.AmplitudeDeviations;
                isSure = true;
                for tone = 1:obj.Unknown
                    of = obj.Components(:, 3) == tone;
                    isSure = isSure && max([0; errors(of)]) < 0.1 * norm(amplitudes(of));
                end
            end
            obj.NextRestart = 2 * obj.Count * ~isSure;
            if isSure && ~obj.KeepsHistory
                obj.Samples = {}; obj.Path = {}; obj.KeepsSamples = false; obj.KeepsPath = false;
            end
        end

        function [list, f] = refine(obj, path, maxIterations, loss)
            %REFINE Linearise the model at the smoothed path again and again until the path does not change.
            for i = 1:maxIterations
                [list, f] = obj.run(path, false, loss);
                change = 0;
                for k = 1:numel(list)
                    change = max(change, norm((path{k} - list{k}.Mean) ./ max(list{k}.Covariance.deviations(), 1e-300)));
                    path{k} = list{k}.Mean;
                end
                if change < 1e-6, break; end
            end
        end

        function [list, f] = run(obj, path, isFrequencyKnown, loss)
            %RUN The smoothed estimates of one filter for all states, linearised at a path if there is one, and this filter.
            %   With a robust loss, the weights are the ones at the path, except in the first run, which knows only the frequency.
            mean = obj.Start{1}; P = obj.Start{2}; Q = obj.createStepNoise();
            if isFrequencyKnown
                u = obj.Unknown;
                mean(1:u) = path{1}(1:u);
                S = P.Root; S(1:u, :) = 0; P = nuga.filtering.Covariance(S, P.Unknown);
                S = Q.Root; S(1:u, :) = 0; Q = nuga.filtering.Covariance(S);
            end
            f = nuga.filtering.LinearKalmanFilter(mean, P);
            for k = 1:numel(obj.Samples)
                if k > 1
                    if obj.Unknown, [F, c] = obj.linearize(path{k - 1}); else, F = obj.Transition{1}; c = []; end
                    f.predict(F, Q, 'Offset', c);
                end
                state = [];
                if ~isempty(path) && ~isFrequencyKnown, state = path{k}; end
                obj.updateFilter(f, obj.Samples{k}, state, loss);
            end
            list = f.smooth();
        end
    end
end
