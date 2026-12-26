classdef SteadyResponse
    %STEADYRESPONSE The transfer matrices of a filter in its steady state.
    %   r = nuga.filtering.SteadyResponse(step) for a nuga.filtering.FilterStep
    %     r.filter(angles)               from z to the estimate that uses the measurements up to the same time
    %     r.prediction(angles)           from z to the estimate that uses the measurements before its time
    %     r.smoother(angles)             from z to the estimate that uses all measurements. For a stable F it is the Wiener filter.
    %     r.modeBlocks(response, modes)  the blocks of the response of the estimate to the true state for each mode of a symmetry
    %
    %   The frequencies are angles in radians for each step. The results are n x m x K arrays with one page for each angle.
    %
    %   See also nuga.filtering.FilterStep, nuga.filtering.SpectralFilters.

    properties (SetAccess = private)
        Step
        Steady          % the struct of nuga.filtering.FilterStep.steadyState
    end

    methods
        function obj = SteadyResponse(step)
            if nargin == 0, return; end
            obj.Step = step;
            obj.Steady = step.steadyState();
            if ~obj.Steady.IsStable, error('nuga:ValueError', 'The filter has no stable steady state.'); end
        end

        function H = filter(obj, angles)
            %FILTER From z to the estimate that uses the measurements up to the same time.
            K = obj.Steady.Gain; I = eye(size(obj.Step.Matrix));
            A = (I - K * obj.Step.MeasurementMatrix) * obj.Step.Matrix;
            H = zeros([size(K), numel(angles)]);
            for i = 1:numel(angles), H(:, :, i) = (I - exp(-1i * angles(i)) * A) \ K; end
        end

        function H = prediction(obj, angles)
            %PREDICTION From z to the estimate of the state that uses the measurements before its time.
            H = obj.filter(angles);
            for i = 1:numel(angles), H(:, :, i) = exp(-1i * angles(i)) * (obj.Step.Matrix * H(:, :, i)); end
        end

        function H = smoother(obj, angles)
            %SMOOTHER From z to the estimate that uses all measurements before and after.
            H = obj.filter(angles);
            c = nuga.filtering.Conditioning(obj.Steady.Estimate, obj.Step.Matrix, obj.Step.Noise);
            G = c.gain(); I = eye(size(G));
            for i = 1:numel(angles), H(:, :, i) = (I - exp(1i * angles(i)) * G) \ ((I - G * obj.Step.Matrix) * H(:, :, i)); end
        end

        function B = modeBlocks(obj, response, modes)
            %MODEBLOCKS The blocks of the response of the estimate to the true state for each mode of a symmetry of the system.
            %   response is a result of the other methods, and modes a nuga.symmetry.ModeDecomposition. The cell row B has one array
            %   for each mode. The block of a mode maps its coordinates of the oscillating state to the ones of the estimate. Positive
            %   and negative frequencies together describe a complex mode, as positive and negative sequences do.
            B = cell(1, numel(modes.Modes));
            for k = 1:numel(B)
                m = modes.Modes{k};
                B{k} = zeros(m.BlockSize, m.BlockSize, size(response, 3));
                for i = 1:size(response, 3)
                    T = response(:, :, i) * obj.Step.MeasurementMatrix;
                    B{k}(:, :, i) = m.block(real(T)) + 1i * m.block(imag(T));
                end
            end
        end
    end
end
