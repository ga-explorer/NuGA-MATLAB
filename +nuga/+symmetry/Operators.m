classdef Operators
    %OPERATORS Distances of operators from symmetry classes, the Hilbert transform and coupled circuits (static methods).
    %   Distance from a class. The group average is the orthogonal projection on the operators that
    %   commute with a group, so rho = norm(A - average(A)) / norm(A) is the relative distance.
    %     project, rho, rhoJ, nestedResidual, complexLinearPart, conjugateLinearPart
    %   Hilbert transform of N x T signals
    %     hilbert, hilbertMatrix, zeroMeanProjector, conjugatePartOnZeroMean
    %   Several coupled n-phase circuits (index (circuit - 1) * n + phase)
    %     transposedLine, sequenceDomain, sequenceNetworks, fromSequenceNetworks,
    %     offSequenceCoupling, predictedNetworks
    %   Invariants of spectra
    %     parsevalDefect, realPairingDefect, mirror, isSelfConjugateSequence
    %
    %   See also nuga.symmetry.SymmetryGroup, nuga.symmetry.CirculantOperator,
    %   nuga.symmetry.ConvolutionOperator, nuga.symmetry.RotatingFrameOperator.

    methods (Static)
        % -------------------------------------------------------- distance from a class

        function P = project(A, group)
            %PROJECT The best approximation of A among the operators that commute with the group.
            P = group.average(A);
        end

        function r = rho(A, group)
            %RHO Relative distance norm(A - average(A)) / norm(A) from the class, in [0, 1]; 0 for A = 0.
            size1 = norm(A, 'fro');
            r = 0.0;
            if size1 > 0
                r = norm(A - group.average(A), 'fro') / size1;
            end
        end

        function r = nestedResidual(A, smaller, larger)
            %NESTEDRESIDUAL Squared distances for a group inside a larger group.
            %   Struct with ToSmall and ToLarge (squared distances of A to the two classes), Between
            %   (that of the two projections) and PythagorasDefect = |ToLarge - ToSmall - Between|,
            %   which is zero up to rounding.
            P1 = smaller.average(A);
            P2 = larger.average(A);
            r = struct('ToSmall', sum((A(:) - P1(:)) .^ 2), 'ToLarge', sum((A(:) - P2(:)) .^ 2), ...
                'Between', sum((P1(:) - P2(:)) .^ 2));
            r.PythagorasDefect = abs(r.ToLarge - (r.ToSmall + r.Between));
        end

        function P = complexLinearPart(A, J)
            %COMPLEXLINEARPART (A - J*A*J) / 2, which commutes with the complex structure J.
            P = 0.5 * (A - J * A * J);
        end

        function P = conjugateLinearPart(A, J)
            %CONJUGATELINEARPART (A + J*A*J) / 2, which anticommutes with J.
            P = 0.5 * (A + J * A * J);
        end

        function r = rhoJ(A, J)
            %RHOJ norm(A*J - J*A) / (2 * norm(A)), the conjugate-linear share of A.
            size1 = norm(A, 'fro');
            r = 0.0;
            if size1 > 0
                r = norm(A * J - J * A, 'fro') / (2.0 * size1);
            end
        end

        % ----------------------------------------------------------- Hilbert transform

        function y = hilbert(x)
            %HILBERT Periodic Hilbert transform of each channel of a real N x T signal.
            %   The multiplier is -i for positive and +i for negative frequencies, and zero at DC and
            %   Nyquist.
            y = real(ifft(nuga.symmetry.Operators.hilbertMultiplier(size(x, 2)) .* fft(x, [], 2), [], 2));
        end

        function H = hilbertMatrix(period, channels)
            %HILBERTMATRIX The Hilbert transform on x(:). H*H = -zeroMeanProjector, and every time-invariant operator commutes with H.
            if nargin < 2, channels = 1; end
            F = nuga.symmetry.Transforms.dftMatrix(period);
            H = kron(real(F' * (nuga.symmetry.Operators.hilbertMultiplier(period).' .* F)), eye(channels));
        end

        function P = zeroMeanProjector(period, channels)
            %ZEROMEANPROJECTOR Projector on the signals without DC (and, for an even period, Nyquist) part.
            if nargin < 2, channels = 1; end
            F = nuga.symmetry.Transforms.dftMatrix(period);
            keep = double(nuga.symmetry.Operators.hilbertMultiplier(period).' ~= 0);
            P = kron(real(F' * (keep .* F)), eye(channels));
        end

        function P = conjugatePartOnZeroMean(A, period, channels)
            %CONJUGATEPARTONZEROMEAN Conjugate-linear part relative to H; zero for every time-invariant A.
            if nargin < 3, channels = 1; end
            H = nuga.symmetry.Operators.hilbertMatrix(period, channels);
            P0 = nuga.symmetry.Operators.zeroMeanProjector(period, channels);
            P = 0.5 * (P0 * A * P0 + H * A * H);
        end

        % ----------------------------------------------------- several coupled circuits

        function Z = transposedLine(n, selfTerms, mutualTerms)
            %TRANSPOSEDLINE Phase impedance of c transposed n-phase circuits, from c x c tables.
            %   The block of the circuits (a, b) has selfTerms(a, b) on its diagonal and
            %   mutualTerms(a, b) elsewhere.
            if size(selfTerms, 1) ~= size(selfTerms, 2) || ~isequal(size(selfTerms), size(mutualTerms))
                error('nuga:ValueError', 'The self and mutual tables must both be c x c.');
            end
            Z = kron(selfTerms - mutualTerms, eye(n)) + kron(mutualTerms, ones(n));
        end

        function Zq = sequenceDomain(Z, n)
            %SEQUENCEDOMAIN Z in sequence coordinates, index (circuit - 1) * n + sequence + 1.
            c = size(Z, 1) / n;
            if size(Z, 1) ~= size(Z, 2) || c ~= fix(c)
                error('nuga:ValueError', 'Z must be square of size c * n.');
            end
            S = kron(eye(c), nuga.symmetry.SequenceTransform(n).Matrix);
            Zq = S' * Z * S;
        end

        function N = sequenceNetworks(Z, n)
            %SEQUENCENETWORKS The c x c network of each sequence, c x c x n.
            c = size(Z, 1) / n;
            Zq = permute(reshape(nuga.symmetry.Operators.sequenceDomain(Z, n), n, c, n, c), [2, 4, 1, 3]);
            N = reshape(Zq, c, c, n * n);
            N = N(:, :, 1:n + 1:n * n);         % the pairs of equal sequences
        end

        function Z = fromSequenceNetworks(N)
            %FROMSEQUENCENETWORKS The inverse of sequenceNetworks for a matrix without coupling between sequences.
            [c, ~, n] = size(N);
            Zq = zeros(c, c, n * n);
            Zq(:, :, 1:n + 1:n * n) = N;
            Zq = reshape(permute(reshape(Zq, c, c, n, n), [3, 1, 4, 2]), c * n, c * n);
            S = kron(eye(c), nuga.symmetry.SequenceTransform(n).Matrix);
            Z = S * Zq * S';
        end

        function d = offSequenceCoupling(Z, n)
            %OFFSEQUENCECOUPLING Norm of the coupling between different sequences; zero when all n x n blocks are circulant.
            Zq = nuga.symmetry.Operators.sequenceDomain(Z, n);
            k = mod(0:size(Zq, 1) - 1, n);
            d = norm(Zq(k.' ~= k));
        end

        function [zeroNetwork, otherNetwork] = predictedNetworks(n, selfTerms, mutualTerms)
            %PREDICTEDNETWORKS Networks of the zero sequence and of all other sequences of transposed circuits.
            zeroNetwork = selfTerms + (n - 1) * mutualTerms;
            otherNetwork = selfTerms - mutualTerms;
        end

        % ------------------------------------------------------------------ invariants

        function d = parsevalDefect(x)
            %PARSEVALDEFECT Difference of the energies of a signal and of its joint DFT.
            X = nuga.symmetry.Transforms.jointDft(x);
            d = abs(sum(x(:) .^ 2) - sum(abs(X(:)) .^ 2));
        end

        function d = realPairingDefect(X)
            %REALPAIRINGDEFECT Largest |X(-k, -m) - conj(X(k, m))|; zero for the spectrum of a real signal.
            d = max(max(abs(nuga.symmetry.Operators.mirror(X) - conj(X))));
        end

        function Y = mirror(X)
            %MIRROR Y(k, m) = X(-k, -m), with the indices modulo the size.
            Y = X([1, end:-1:2], [1, end:-1:2]);
        end

        function tf = isSelfConjugateSequence(n, k)
            %ISSELFCONJUGATESEQUENCE True for k = 0 and, for even n, for k = n/2.
            tf = mod(2 * k, n) == 0;
        end
    end

    methods (Static, Hidden)
        function m = hilbertMultiplier(period)
            %HILBERTMULTIPLIER Row of the factors of the DFT bins.
            m = 2 * (0:period - 1);
            m = -1i * ((m > 0 & m < period) - (m > period));
        end
    end
end
