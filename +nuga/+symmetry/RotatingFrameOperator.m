classdef RotatingFrameOperator
    %ROTATINGFRAMEOPERATOR A rotating-frame ("dq") operator on complex periodic signals z(t).
    %   In the frame w(t) = exp(-i*w0*t) * z(t) it is w -> a * w + b * conj(w) with periodic
    %   convolutions and w0 at the bin baseBin. These are the operators that commute with the
    %   twisted time shifts. Bin m is coupled only to itself and to its mirror 2*baseBin - m.
    %
    %   r = nuga.symmetry.RotatingFrameOperator(baseBin, a, b) for kernels of length T
    %   r = RotatingFrameOperator.fromDqGains(T, baseBin, dGain, qGain)       memoryless gains
    %   r = RotatingFrameOperator.fromMultipliers(baseBin, A, B)              from the DFTs
    %
    %     r.apply(z)              for a 1 x T signal, or an M x T matrix of M signals
    %     r.toRealMatrix()        the matrix on [real(z(:)); imag(z(:))]
    %     r.mirrorBin(m), r.frequencyResponse(m), r.pairRho(m)
    %     r.augmentedBlocks()     2 x 2 x T blocks that decide on passivity
    %     r.minAugmentedHermitianEigenvalue(), r.isPassive(tol)
    %     r.twistedShift(s)       a shift that commutes with the operator
    %
    %   See also nuga.symmetry.Groups.twistedTimeShift, nuga.symmetry.MemorylessPassivity.

    properties (SetAccess = private)
        Period          % T
        BaseBin         % bin of the frame frequency, 0 ... T-1
        A               % 1 x T kernel of the direct part
        B               % 1 x T kernel of the conjugate part
    end

    properties (Access = private)
        AHat            % DFT of A
        BHat            % DFT of B
    end

    methods
        function obj = RotatingFrameOperator(baseBin, a, b)
            %ROTATINGFRAMEOPERATOR RotatingFrameOperator(baseBin, a, b).
            if ~isvector(a) || ~isvector(b) || numel(a) ~= numel(b)
                error('nuga:ValueError', 'The kernels a and b must be vectors of the same length.');
            end
            obj.A = reshape(a, 1, []);
            obj.B = reshape(b, 1, []);
            obj.Period = numel(a);
            obj.BaseBin = mod(baseBin, obj.Period);
            obj.AHat = fft(obj.A);
            obj.BHat = fft(obj.B);
        end

        function y = apply(obj, z)
            %APPLY The operator on the rows of z.
            frame = nuga.symmetry.Kernels.unitRoots(obj.Period, obj.BaseBin * (0:obj.Period - 1));
            if iscolumn(z) && ~isscalar(z)
                y = obj.apply(z.').';
                return;
            end
            w = conj(frame) .* z;
            y = frame .* ifft(obj.AHat .* fft(w, [], 2) + obj.BHat .* fft(conj(w), [], 2), [], 2);
        end

        function M = toRealMatrix(obj)
            %TOREALMATRIX The operator on [Re z; Im z].
            I = eye(obj.Period);
            Y = obj.apply([I; 1i * I]).';
            M = [real(Y); imag(Y)];
        end

        function k = mirrorBin(obj, m)
            %MIRRORBIN The bin 2*baseBin - m that is coupled to the bin m.
            k = mod(2 * obj.BaseBin - m, obj.Period);
        end

        function [direct, mirror] = frequencyResponse(obj, m)
            %FREQUENCYRESPONSE Gain of the bin m into itself, and gain of conj(Z(m)) into the mirror bin.
            direct = obj.AHat(mod(m - obj.BaseBin, obj.Period) + 1);
            mirror = obj.BHat(mod(obj.BaseBin - m, obj.Period) + 1);
        end

        function r = pairRho(obj, m)
            %PAIRRHO Conjugate-linear share |B| / sqrt(|A|^2 + |B|^2) of the mirror pair through the bin m.
            [direct, mirror] = obj.frequencyResponse(m);
            d = hypot(abs(direct), abs(mirror));
            r = abs(mirror) ./ (d + (d == 0));
        end

        function M = augmentedBlocks(obj)
            %AUGMENTEDBLOCKS [A(v), B(v); conj(B(-v)), conj(A(-v))] for the bins v = 0 ... T-1, 2 x 2 x T.
            minus = [1, obj.Period:-1:2];
            M = reshape([obj.AHat; conj(obj.BHat(minus)); obj.BHat; conj(obj.AHat(minus))], 2, 2, []);
        end

        function d = minAugmentedHermitianEigenvalue(obj)
            %MINAUGMENTEDHERMITIANEIGENVALUE Smallest eigenvalue of the Hermitian parts of the augmented blocks.
            %   It equals the smallest eigenvalue of the symmetric part of toRealMatrix().
            M = obj.augmentedBlocks();
            p = real(M(1, 1, :));
            q = real(M(2, 2, :));
            r = 0.5 * abs(M(1, 2, :) + conj(M(2, 1, :)));
            d = min(0.5 * (p + q) - hypot(0.5 * (p - q), r));
        end

        function tf = isPassive(obj, tolerance)
            %ISPASSIVE True if x' * L * x >= 0 for every x.
            if nargin < 2, tolerance = 1e-12; end
            tf = obj.minAugmentedHermitianEigenvalue() >= -tolerance;
        end

        function M = twistedShift(obj, s)
            %TWISTEDSHIFT The twisted time shift on [Re z; Im z], which commutes with the operator.
            M = nuga.symmetry.Kernels.realify(nuga.symmetry.Groups.twistedShiftMatrix(obj.Period, obj.BaseBin, s));
        end
    end

    methods (Static)
        function r = fromDqGains(period, baseBin, dGain, qGain)
            %FROMDQGAINS Memoryless gains on the d and q axes.
            first = double((0:period - 1) == 0);
            r = nuga.symmetry.RotatingFrameOperator(baseBin, 0.5 * (dGain + qGain) * first, 0.5 * (dGain - qGain) * first);
        end

        function r = fromMultipliers(baseBin, A, B)
            %FROMMULTIPLIERS From the unscaled DFTs of the kernels.
            r = nuga.symmetry.RotatingFrameOperator(baseBin, ifft(A), ifft(B));
        end
    end
end
