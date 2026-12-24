classdef SteeredConvolution
    %STEEREDCONVOLUTION Rotor convolution y(:, t) = sum over s of |x_s| * F(x_s / |x_s|) * h(:, t - s).
    %   c = nuga.symmetry.SteeredConvolution(kernel) for an N x T kernel h uses the steering field
    %   nuga.symmetry.Steering.minimalRotor (Dalal's rotor convolution).
    %   c = nuga.symmetry.SteeredConvolution(kernel, field) uses another field, a function from unit
    %   vectors (N x M) to rotations (N x N x M).
    %
    %   The convolution is periodic, time-invariant and positively homogeneous. It is linear for
    %   every kernel only when the field is a bilinear product, which exists for N = 1, 2, 4, 8.
    %
    %     c.apply(x)               y, computed with FFTs in O(N^2 T log T)
    %     c.linearPart(x)          its projection on the rotation-equivariant operators
    %     c.nonlinearPart(x)       the rest: apply(x) = linearPart(x) + nonlinearPart(x)
    %     c.haarAverage(x, samples, rng)    Monte Carlo estimate of the linear part
    %     c.wienerKernel()         best linear kernel for white Gaussian input, N x N x T
    %     c.AlignedKernel, c.PerpendicularKernel, c.withKernel(kernel)
    %
    %   For signals that are not periodic see nuga.signals.VectorSignals.vvConvolve.
    %
    %   See also nuga.symmetry.Steering, nuga.symmetry.ConvolutionOperator.

    properties (SetAccess = private)
        Kernel                  % N x T kernel
        Field                   % the steering field
    end

    properties (Dependent)
        Channels                % N
        Period                  % T
        AlignedKernel           % first row of the kernel, the scalar kernel of the linear part
        PerpendicularKernel     % kernel without its first row
    end

    methods
        function obj = SteeredConvolution(kernel, field)
            %STEEREDCONVOLUTION SteeredConvolution(kernel, field).
            if nargin < 2, field = @nuga.symmetry.Steering.minimalRotor; end
            if ~ismatrix(kernel)
                error('nuga:ValueError', 'The kernel must be an N x T matrix.');
            end
            obj.Kernel = double(kernel);
            obj.Field = field;
        end

        function n = get.Channels(obj), n = size(obj.Kernel, 1); end
        function n = get.Period(obj), n = size(obj.Kernel, 2); end
        function k = get.AlignedKernel(obj), k = obj.Kernel(1, :); end

        function k = get.PerpendicularKernel(obj)
            k = obj.Kernel;
            k(1, :) = 0.0;
        end

        function c = withKernel(obj, kernel)
            %WITHKERNEL The same steering field with another kernel.
            c = nuga.symmetry.SteeredConvolution(kernel, obj.Field);
        end

        function y = apply(obj, x)
            %APPLY The steered convolution of an N x T signal with the kernel.
            obj.check(x);
            [n, T] = size(x);
            len = sqrt(sum(x .^ 2, 1));
            active = len > 0;
            S = zeros(n, n, T);
            if any(active)
                S(:, :, active) = reshape(len(active), 1, 1, []) .* obj.Field(x(:, active) ./ len(active));
            end
            Y = sum(fft(S, [], 3) .* reshape(fft(obj.Kernel, [], 2), 1, n, T), 2);
            y = real(ifft(reshape(Y, n, T), [], 2));
        end

        function y = linearPart(obj, x)
            %LINEARPART Convolution of every channel with the aligned kernel.
            obj.check(x);
            y = real(ifft(fft(obj.AlignedKernel) .* fft(x, [], 2), [], 2));
        end

        function y = nonlinearPart(obj, x)
            %NONLINEARPART The steered convolution with the perpendicular kernel.
            y = obj.withKernel(obj.PerpendicularKernel).apply(x);
        end

        function y = haarAverage(obj, x, samples, rng)
            %HAARAVERAGE Mean of g' * apply(g * x) over random rotations; it converges to linearPart(x).
            if nargin < 4, rng = []; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            y = zeros(size(x));
            for k = 1:samples
                g = nuga.symmetry.Steering.randomRotation(obj.Channels, rng);
                y = y + g.' * obj.apply(g * x);
            end
            y = y / samples;
        end

        function W = wienerKernel(obj)
            %WIENERKERNEL Best linear kernel h_1*I + h_p*e_1'/(N-1) - e_1*h_p' of the minimal rotor for white Gaussian input.
            n = obj.Channels;
            hp = reshape(obj.PerpendicularKernel, n, 1, []);
            W = reshape(obj.AlignedKernel, 1, 1, []) .* eye(n);
            W(:, 1, :) = W(:, 1, :) + hp / (n - 1);
            W(1, :, :) = W(1, :, :) - permute(hp, [2, 1, 3]);
        end
    end

    methods (Hidden)
        function check(obj, x)
            %CHECK Error unless the signal has the size of the kernel.
            if ~isequal(size(x), size(obj.Kernel))
                error('nuga:ValueError', 'A signal of size %d x %d is required.', size(obj.Kernel));
            end
        end
    end
end
