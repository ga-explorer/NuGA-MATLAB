classdef SpectralFilters
    %SPECTRALFILTERS Filters as functions of the frequency: Wiener filters and spectra (static methods).
    %   r = nuga.filtering.SpectralFilters.wiener(S, N)
    %   S = nuga.filtering.SpectralFilters.stateSpaceSpectrum(F, noise, T, H)
    %
    %   A spectrum is an N x N x T array. The page m + 1 is the DFT, the sum of R(s) exp(-2 pi i m s / T), of the covariance
    %   R(s) = E[x(t + s) x(t)'].
    %
    %   See also nuga.filtering.SteadyResponse, nuga.symmetry.ConvolutionOperator.

    methods (Static)
        function r = wiener(signal, noise)
            %WIENER The filter S (S + N)^-1 for each frequency, which gives the least mean squared error for the signal.
            %   r.Operator           the filter as a nuga.symmetry.ConvolutionOperator. It has the symmetry that both spectra have.
            %   r.ErrorSpectrum      the spectrum of the error
            %   r.ErrorCovariance    the covariance of the error at one time
            %
            %   For a balanced signal, the filter multiplies each cell (sequence, harmonic) by one number between 0 and 1.
            S = checked(signal); N = checked(noise);
            if ~isequal(size(S), size(N)), error('nuga:ValueError', 'The spectra need the same size.'); end
            W = zeros(size(S)); E = W;
            for m = 1:size(S, 3)
                A = S(:, :, m);
                W(:, :, m) = A * pinv(A + N(:, :, m), 1e-13 * norm(A + N(:, :, m)));
                E(:, :, m) = A - W(:, :, m) * A;
            end
            r = struct('Operator', nuga.symmetry.ConvolutionOperator(real(ifft(W, [], 3))), 'ErrorSpectrum', E, ...
                'ErrorCovariance', real(mean(E, 3)));
        end

        function S = stateSpaceSpectrum(F, noise, period, H)
            %STATESPACESPECTRUM The spectrum of the signal H x of a stable system x' = F x + w at the frequencies m / T.
            if nargin < 4, H = eye(size(F, 1)); end
            root = nuga.filtering.Covariance.of(noise, size(F, 1)).Root;
            S = zeros(size(H, 1), size(H, 1), period);
            for m = 0:period - 1
                A = H * ((eye(size(F)) - exp(-2i * pi * m / period) * F) \ root);
                S(:, :, m + 1) = A * A';
            end
        end
    end
end

function S = checked(S)
%CHECKED The spectrum of a real signal without rounding errors.
[n, m, T] = size(S);
if n ~= m, error('nuga:ValueError', 'A spectrum needs the size N x N x T.'); end
limit = 1e-9 * nuga.filtering.Support.largest(S);
mirror = conj(S(:, :, mod(-(0:T - 1), T) + 1));
if nuga.filtering.Support.largest(S - conj(permute(S, [2 1 3]))) > limit || nuga.filtering.Support.largest(S - mirror) > limit
    error('nuga:ValueError', 'The spectrum of a real signal is Hermitian, and it is conjugate at -m.');
end
S = 0.5 * (S + mirror);
end
