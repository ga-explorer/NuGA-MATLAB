classdef TimeFrequency
    %TIMEFREQUENCY Analytic signals, instantaneous polarization and window functions (static methods).
    %   For an N x T signal x:
    %     z = analyticSignal(x)                          x + i * hilbert(x)
    %     instantaneousPolarization(z)                   ellipses of all samples
    %     instantaneousSymmetricalComponents(z)          sequence phasors of all samples
    %     majorAxisTurns(z, p, q, step)                  turns of the major axis over the record
    %   Windows and energies:
    %     periodicHann(L), circularStftFrameBounds(window, hop, T)
    %     sequenceProjectors(n), pieceEnergies(analysis, projectors)
    %
    %   See also nuga.symmetry.ChannelUniformAnalysis, nuga.symmetry.Polarization.

    methods (Static)
        function z = analyticSignal(x)
            %ANALYTICSIGNAL Analytic signal of each channel. DC and Nyquist are kept once, so real(z) = x for a real x.
            T = size(x, 2);
            m = 2 * (0:T - 1);
            weights = (m == 0 | m == T) + 2.0 * (m > 0 & m < T);
            z = ifft(fft(x, [], 2) .* weights, [], 2);
        end

        function r = instantaneousPolarization(z)
            %INSTANTANEOUSPOLARIZATION Polarization of all samples (a nuga.symmetry.PolarizationResult).
            r = nuga.symmetry.Polarization.split(z);
        end

        function q = instantaneousSymmetricalComponents(z)
            %INSTANTANEOUSSYMMETRICALCOMPONENTS Sequence phasors of all samples, N x T.
            q = nuga.symmetry.SequenceTransform(size(z, 1)).analyze(z);
        end

        function turns = majorAxisTurns(z, p, q, step)
            %MAJORAXISTURNS Turns of the major axis over the record in the oriented plane (p, q), from a least-squares line.
            if nargin < 4, step = 4; end
            T = size(z, 2);
            t = 0:step:T - 1;
            d = nuga.symmetry.Polarization.majorAxis(z(:, t + 1));
            doubled = unwrap(2.0 * atan2(q(:).' * d, p(:).' * d));     % an axis is a line, so angles count modulo pi
            line = polyfit(t, doubled, 1);
            turns = line(1) / 2.0 * T / (2.0 * pi);
        end

        function w = periodicHann(n)
            %PERIODICHANN The window sin(pi*k/n)^2 for k = 0 ... n-1.
            w = sin(pi * (0:n - 1) / n) .^ 2;
        end

        function [A, B] = circularStftFrameBounds(window, hop, period)
            %CIRCULARSTFTFRAMEBOUNDS Bounds with A * norm(x)^2 <= norm(STFT of x)^2 <= B * norm(x)^2.
            %   A = B for a periodic Hann window with a hop of a quarter of its length.
            starts = 0:hop:period - hop;
            L = numel(window);
            index = mod((0:L - 1).' + starts, period) + 1;
            weights = reshape(window, [], 1) .^ 2 * ones(1, numel(starts));
            total = accumarray(index(:), weights(:), [period, 1]);
            A = min(total);
            B = max(total);
        end

        function P = sequenceProjectors(n)
            %SEQUENCEPROJECTORS Projectors s_k * s_k' on the sequences, n x n x n.
            S = nuga.symmetry.SequenceTransform(n).Matrix;
            P = reshape(S, n, 1, n) .* reshape(conj(S), 1, n, n);
        end

        function E = pieceEnergies(analysis, projectors)
            %PIECEENERGIES Energy of each projection of each column of an N x C analysis, pieces x C.
            [n, ~, K] = size(projectors);
            C = size(analysis, 2);
            Y = reshape(permute(projectors, [1, 3, 2]), n * K, n) * analysis;
            E = reshape(sum(reshape(abs(Y) .^ 2, n, K, C), 1), K, C);
        end
    end
end
