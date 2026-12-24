classdef ConvolutionOperator
    %CONVOLUTIONOPERATOR Periodic convolution y(:, t) = sum over s of h_s * x(:, t - s) with N x N real taps.
    %   c = nuga.symmetry.ConvolutionOperator(taps) for an N x N x T array of taps. With taps that
    %   commute with a channel group, these are all operators that commute with the channel group
    %   and the time shifts. For circulant taps the two-dimensional DFT turns the operator into
    %   the multiplication by a transfer surface H(k, m).
    %
    %     c.apply(x)               y for an N x T signal, computed with FFTs
    %     c.transferMatrices()     N x N x T DFT of the taps
    %     c.transferSurface()      N x T surface H(k, m), for circulant taps
    %     c.toMatrix()             the matrix on x(:)
    %     ConvolutionOperator.fromCirculantKernel(kernel), randomEquivariant(group, T, rng)  (static)
    %
    %   See also nuga.symmetry.Transforms, nuga.symmetry.Passivity.

    properties (SetAccess = private)
        Taps            % N x N x T array; page s + 1 is the tap of the delay s
        Period          % T
        Channels        % N
    end

    methods
        function obj = ConvolutionOperator(taps)
            %CONVOLUTIONOPERATOR ConvolutionOperator(taps).
            if size(taps, 1) ~= size(taps, 2) || isempty(taps) || ndims(taps) > 3
                error('nuga:ValueError', 'The taps must be an N x N x T array.');
            end
            obj.Taps = double(taps);
            obj.Channels = size(taps, 1);
            obj.Period = size(taps, 3);
        end

        function y = apply(obj, x)
            %APPLY The convolution with an N x T signal.
            n = obj.Channels;
            T = obj.Period;
            if ~isequal(size(x), [n, T])
                error('nuga:ValueError', 'A signal of size %d x %d is required.', n, T);
            end
            X = reshape(fft(x, [], 2), 1, n, T);
            Y = sum(obj.transferMatrices() .* X, 2);
            y = real(ifft(reshape(Y, n, T), [], 2));
        end

        function H = transferMatrices(obj)
            %TRANSFERMATRICES DFT of the taps over the delay; page m + 1 belongs to the harmonic m.
            H = fft(obj.Taps, [], 3);
        end

        function H = transferSurface(obj)
            %TRANSFERSURFACE H(k, m) = s_k' * H_m * s_k for circulant taps, so that Y(k, m) = H(k, m) * X(k, m).
            n = obj.Channels;
            S = nuga.symmetry.SequenceTransform(n).Matrix;
            % Row k holds the weights of the n^2 entries of a tap
            W = reshape(conj(S.') .* reshape(S.', n, 1, n), n, n * n);
            H = W * reshape(obj.transferMatrices(), n * n, obj.Period);
        end

        function A = toMatrix(obj)
            %TOMATRIX The operator on x(:); its N x N block (t, u) is the tap of the delay t - u.
            n = obj.Channels;
            T = obj.Period;
            t = 0:T - 1;
            pages = mod(t.' - t, T) + 1;
            A = reshape(permute(reshape(obj.Taps(:, :, pages(:)), n, n, T, T), [1, 3, 2, 4]), n * T, n * T);
        end
    end

    methods (Static)
        function c = fromCirculantKernel(kernel)
            %FROMCIRCULANTKERNEL Balanced convolution from an N x T kernel: tap s is the circulant with the first column kernel(:, s + 1).
            [n, T] = size(kernel);
            i = 0:n - 1;
            rows = mod(i.' - i, n) + 1;
            c = nuga.symmetry.ConvolutionOperator(reshape(kernel(rows(:), :), n, n, T));
        end

        function c = randomEquivariant(channelGroup, period, rng)
            %RANDOMEQUIVARIANT A convolution with random taps that commute with the channel group.
            if nargin < 3, rng = []; end
            n = channelGroup.Dimension;
            c = nuga.symmetry.ConvolutionOperator(channelGroup.average(randn(nuga.GrassmannSpace.resolveRng(rng), n, n, period)));
        end
    end
end
