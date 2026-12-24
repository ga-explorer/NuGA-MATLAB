classdef Transforms
    %TRANSFORMS Discrete transforms of vector signals (static methods).
    %   Signals are N x T matrices: one column per sample, one row per channel.
    %
    %     dftMatrix(L)                unitary DFT matrix
    %     dft(x), idft(x)             unitary DFT over time, for each channel
    %     jointDft(x)                 spectrum X(k, m) over sequences and harmonics
    %     inverseJointDft(X)
    %     harmonicCount(T)            positive harmonics without DC and Nyquist
    %     phasor(x, m)                amplitude phasors of the harmonics m, one column each
    %     analyticMap(x)              the phasors of all positive harmonics
    %     inverseAnalyticMap(P, T)
    %     jordanWignerGammas(m)       matrices that generate the Clifford algebra of R^(2m)
    %
    %   Sequence numbers k = 0 ... N-1 and harmonics m = 0 ... T-1 are the usual ones, so entry
    %   (k, m) of a spectrum is at X(k + 1, m + 1).
    %
    %   See also nuga.symmetry.SequenceTransform, nuga.symmetry.ClarkeTransform.

    methods (Static)
        function F = dftMatrix(n)
            %DFTMATRIX The unitary DFT matrix exp(-2*pi*i*m*t/n) / sqrt(n).
            k = 0:n - 1;
            F = nuga.symmetry.Kernels.unitRoots(n, k.' * k, -1) / sqrt(n);
        end

        function X = dft(x)
            %DFT Unitary DFT over time (the columns).
            X = fft(x, [], 2) / sqrt(size(x, 2));
        end

        function x = idft(X)
            %IDFT Inverse unitary DFT over time.
            x = ifft(X, [], 2) * sqrt(size(X, 2));
        end

        function X = jointDft(x)
            %JOINTDFT Unitary two-dimensional DFT X(k, m) of a signal over sequences and harmonics.
            X = fft2(x) / sqrt(numel(x));
        end

        function x = inverseJointDft(X)
            %INVERSEJOINTDFT The real signal of a spectrum with X(-k, -m) = conj(X(k, m)); an imaginary part is dropped.
            x = real(ifft2(X)) * sqrt(numel(X));
        end

        function M = harmonicCount(period)
            %HARMONICCOUNT Number of positive harmonics that excludes DC and Nyquist.
            M = floor((period + 1) / 2) - 1;
        end

        function p = phasor(x, harmonics)
            %PHASOR Amplitude phasors p with x(t) = sum of real(p(m) * exp(2*pi*i*m*t/T)), one column for each harmonic.
            T = size(x, 2);
            p = (2.0 / T) * (x * nuga.symmetry.Kernels.unitRoots(T, (0:T - 1).' * reshape(harmonics, 1, []), -1));
        end

        function P = analyticMap(x)
            %ANALYTICMAP Phasors of the harmonics 1 ... harmonicCount(T), one column each.
            %   sqrt(T/2) * norm(P, 'fro') = norm(x, 'fro') for signals without DC and Nyquist parts.
            T = size(x, 2);
            X = fft(x, [], 2);
            P = (2.0 / T) * X(:, 2:nuga.symmetry.Transforms.harmonicCount(T) + 1);
        end

        function x = inverseAnalyticMap(P, period)
            %INVERSEANALYTICMAP The real signal without DC and Nyquist parts of the phasors of analyticMap.
            x = real(P * nuga.symmetry.Kernels.unitRoots(period, (1:size(P, 2)).' * (0:period - 1)));
        end

        function G = jordanWignerGammas(m)
            %JORDANWIGNERGAMMAS The 2m generators of Cl(2m) as complex matrices, 2^m x 2^m x 2m.
            x = [0, 1; 1, 0];
            y = [0, -1i; 1i, 0];
            z = [1, 0; 0, -1];
            G = zeros(2 ^ m, 2 ^ m, 2 * m);
            for k = 1:m
                before = 1;
                for q = 1:k - 1, before = kron(before, z); end
                after = eye(2 ^ (m - k));
                G(:, :, 2 * k - 1) = kron(kron(before, x), after);
                G(:, :, 2 * k) = kron(kron(before, y), after);
            end
        end
    end
end
