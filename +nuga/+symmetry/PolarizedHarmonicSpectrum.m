classdef PolarizedHarmonicSpectrum
    %POLARIZEDHARMONICSPECTRUM Circles and lines that make up a real periodic vector signal.
    %   s = nuga.symmetry.PolarizedHarmonicSpectrum(x) for an N x T signal splits each harmonic into
    %   its N sequence components ('symmetry-fixed'). The sequences (k, N-k) are a pair of
    %   counter-rotating circles in one plane, and the zero and alternating sequences are lines.
    %   This analysis is linear.
    %
    %   s = nuga.symmetry.PolarizedHarmonicSpectrum(x, 'signal-adaptive') splits each harmonic into
    %   two circles in its own plane. This is not additive.
    %
    %   The components real(w * exp(2*pi*i*m*t/T)) are stored as arrays, one column each:
    %     s.Harmonics     1 x C harmonics m
    %     s.Pieces        1 x C sequence numbers, or -1 for the DC and Nyquist parts
    %     s.Phasors       N x C vectors w
    %     s.IsCircle      1 x C, false for lines
    %     s.Sizes         1 x C circle radii, or half-lengths of the lines
    %     s.Energy        equal to norm(x, 'fro')^2
    %     s.reconstruct() the signal
    %
    %   See also nuga.symmetry.Polarization, nuga.symmetry.Transforms.

    properties (SetAccess = private)
        Period          % T
        Channels        % N
        Mode            % 'symmetry-fixed' or 'signal-adaptive'
        Harmonics       % 1 x C harmonics
        Pieces          % 1 x C sequence numbers
        Phasors         % N x C vectors
        IsCircle        % 1 x C logical
    end

    properties (Dependent)
        Sizes           % 1 x C radii or half-lengths
        Energy          % sum of the energies of the components
    end

    methods
        function obj = PolarizedHarmonicSpectrum(x, mode)
            %POLARIZEDHARMONICSPECTRUM PolarizedHarmonicSpectrum(x, mode).
            if nargin < 2, mode = 'symmetry-fixed'; end
            [n, T] = size(x);
            Z = nuga.symmetry.Transforms.analyticMap(x);
            M = size(Z, 2);
            m = 1:M;
            switch mode
                case 'symmetry-fixed'
                    s = nuga.symmetry.SequenceTransform(n);
                    W = reshape(s.Matrix, n, n, 1) .* reshape(s.analyze(Z), 1, n, M);    % q_k * s_k
                    perHarmonic = n;
                    pieces = 0:n - 1;
                    circles = ~nuga.symmetry.Operators.isSelfConjugateSequence(n, pieces);
                case 'signal-adaptive'
                    r = nuga.symmetry.Polarization.split(Z);
                    W = permute(cat(3, r.PlusPhasor, r.MinusPhasor), [1, 3, 2]);
                    perHarmonic = 2;
                    pieces = [0, 0];
                    circles = [true, true];
                otherwise
                    error('nuga:ValueError', 'The mode must be ''symmetry-fixed'' or ''signal-adaptive''.');
            end
            obj.Period = T;
            obj.Channels = n;
            obj.Mode = mode;
            obj.Harmonics = [0, reshape(m(ones(perHarmonic, 1), :), 1, [])];
            obj.Pieces = [-1, repmat(pieces, 1, M)];
            obj.IsCircle = [false, repmat(circles, 1, M)];
            obj.Phasors = [nuga.symmetry.Transforms.phasor(x, 0) / 2, reshape(W, n, [])];
            if mod(T, 2) == 0
                obj.Harmonics(end + 1) = T / 2;
                obj.Pieces(end + 1) = -1;
                obj.IsCircle(end + 1) = false;
                obj.Phasors(:, end + 1) = nuga.symmetry.Transforms.phasor(x, T / 2) / 2;
            end
        end

        function s = get.Sizes(obj)
            s = sqrt(sum(abs(obj.Phasors) .^ 2, 1));
            s(obj.IsCircle) = s(obj.IsCircle) / sqrt(2.0);
        end

        function e = get.Energy(obj)
            T = obj.Period;
            weights = (T / 2) * (1 + (obj.Harmonics == 0 | obj.Harmonics == T / 2));
            e = sum(weights .* sum(abs(obj.Phasors) .^ 2, 1));
        end

        function x = reconstruct(obj)
            %RECONSTRUCT The N x T signal.
            x = real(obj.Phasors * nuga.symmetry.Kernels.unitRoots(obj.Period, obj.Harmonics.' * (0:obj.Period - 1)));
        end
    end
end
