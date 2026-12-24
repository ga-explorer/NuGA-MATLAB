classdef ChannelUniformAnalysis
    %CHANNELUNIFORMANALYSIS A linear map on scalar signals applied to every channel alike.
    %   a = nuga.symmetry.ChannelUniformAnalysis(name, T, map) with a function that takes an N x T
    %   matrix and returns an N x C matrix, working on each row alike. Such a map commutes with
    %   every channel matrix, so symmetrical components can be taken before or after it.
    %
    %     a.apply(x)                       the map
    %     a.commutationDefect(g, x)        largest entry of |W(g*x) - g*W(x)|
    %     ChannelUniformAnalysis.stft(window, hop, T, circular)     windowed unitary DFTs
    %     ChannelUniformAnalysis.analytic(T)                        x + i * hilbert(x)
    %
    %   See also nuga.symmetry.TimeFrequency.

    properties (SetAccess = private)
        Name            % text
        InputLength     % number T of samples
        Map             % the function
    end

    methods
        function obj = ChannelUniformAnalysis(name, inputLength, map)
            %CHANNELUNIFORMANALYSIS ChannelUniformAnalysis(name, inputLength, map).
            obj.Name = name;
            obj.InputLength = inputLength;
            obj.Map = map;
        end

        function y = apply(obj, x)
            %APPLY The map applied to every channel of an N x T signal.
            if size(x, 2) ~= obj.InputLength
                error('nuga:ValueError', 'A signal with %d samples is required.', obj.InputLength);
            end
            y = obj.Map(x);
        end

        function d = commutationDefect(obj, g, x)
            %COMMUTATIONDEFECT Largest entry of |W(g*x) - g*W(x)|, zero up to rounding.
            d = max(max(abs(obj.apply(g * x) - g * obj.apply(x))));
        end
    end

    methods (Static)
        function a = stft(window, hop, period, circular)
            %STFT Windowed unitary DFTs. The column frame * L + bin + 1 holds one coefficient of all channels.
            %   circular = true (default) lets the frames wrap around; otherwise only the frames
            %   that fit are kept. See nuga.symmetry.TimeFrequency.circularStftFrameBounds.
            if nargin < 4, circular = true; end
            L = numel(window);
            if hop < 1 || L > period
                error('nuga:ValueError', 'The hop must be at least 1, and the window not longer than the signal.');
            end
            if circular
                frames = floor(period / hop);
                name = sprintf('STFT (L = %d, hop %d, circular)', L, hop);
            else
                frames = floor((period - L) / hop) + 1;
                name = sprintf('STFT (L = %d, hop %d)', L, hop);
            end
            index = mod((0:L - 1).' + (0:frames - 1) * hop, period) + 1;
            window = reshape(window, 1, L);
            a = nuga.symmetry.ChannelUniformAnalysis(name, period, ...
                @(x) nuga.symmetry.ChannelUniformAnalysis.windowedDfts(x, window, index));
        end

        function a = analytic(period)
            %ANALYTIC The map from a signal to its analytic signal.
            a = nuga.symmetry.ChannelUniformAnalysis('analytic map', period, @nuga.symmetry.TimeFrequency.analyticSignal);
        end
    end

    methods (Static, Hidden)
        function y = windowedDfts(x, window, index)
            %WINDOWEDDFTS All frames x(:, index(:, f)) .* window, transformed along the time in the frame.
            [L, F] = size(index);
            n = size(x, 1);
            frames = window .* reshape(x(:, index(:)), n, L, F);
            y = reshape(fft(frames, [], 2) / sqrt(L), n, L * F);
        end
    end
end
