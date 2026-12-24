classdef VectorSignals
    %VECTORSIGNALS Scale-rotations, vector-valued convolution and Fourier transforms of vector signals (static methods).
    %   A signal is a real n x T matrix: column k is the sample x_k, a vector of the Euclidean space
    %   R^n. The functions follow the rotor-based signal theory of Dalal and Sandoval ("Vector
    %   Signals and Invariant Systems: Re-Tooling Linear Systems Theory", Signals 6(2):28, 2025).
    %
    %   Polar similitudes. For x ~= 0 with the unit direction u, the polar rotation R_x is the
    %   smallest rotation that takes the reference axis e to u, and the polar similitude is
    %   v -> |x| * R_x * v. See nuga.signals.PolarDecomposition for its angle and plane.
    %     polarRotationMatrices(x), polarSimilarityMatrices(x)      n x n x T
    %     polarReflectionNormals(x)       the same maps as two reflections each
    %     polarSimilitudes(space, x)      the same maps as NuGA similitude objects
    %     scaleRotate(x, v)               |x_k| * R_xk * v_k for all k, in O(n T)
    %     mapVectorsByReflections(normals, scaling, v)      any similitude per sample
    %
    %   Convolution
    %     vvConvolve(x, h, dt)            y_k = dt * sum over j of |x_j| * R_xj * h_(k-j)
    %     vvConvolveAt(x, h, dt, indices) the same at some samples only
    %     matrixSequenceConvolve(S, h, dt)     y_k = dt * sum over j of S_j * h_(k-j)
    %
    %   Fourier transforms. Planes are given as an n x 2 x P array of orthonormal pairs (u, w), read
    %   with the complex structure z = x.'*u + i * x.'*w. A column w = 0 marks a line. The
    %   transform is Z(o) = sum over k of z(t_k) * exp(-i*o*t_k) * dt with t_k = t0 + (k-1)*dt.
    %     canonicalPlanes(n), invariantPlanes(bivector)
    %     planarComponents(x, planes), planarSpectra(x, dt, t0, omegas, planes)
    %     planarSpectraDft(x, dt, t0, planes), planarInverseDft(Z, dt, t0, planes)
    %     sandwichFourierTransform(x, dt, t0, plane, omegas)
    %
    %   Options of the polar functions and convolutions, as trailing name-value pairs
    %     'Reference'            number of the reference axis e (default 1)
    %     'Antipodal'            what to do with samples along -e, for which the rotation is not
    %                            unique: 'skip' (default; they contribute nothing), 'raise' (an
    %                            error), or a vector p for the half-turn in the plane of e and p
    %     'AntipodalTolerance'   default 1e-12
    %     'ZeroTolerance'        default 0
    %     'Method'               'auto' (default), 'direct' or 'fft', for the convolutions
    %   The functions that take x also accept a PolarDecomposition, whose reference and
    %   tolerances are then used.
    %
    %   Example: a vector-valued low-pass filter
    %     dt = 0.01;  t = 0:dt:10;
    %     x = [cos(t); sin(t)] + 0.2 * randn(2, numel(t));
    %     h = [exp(-t); zeros(1, numel(t))];           % the response to e_1 * impulse
    %     y = nuga.signals.VectorSignals.vvConvolve(x, h, dt);
    %
    %   See also nuga.signals.PolarDecomposition, nuga.symmetry.SteeredConvolution.

    properties (Constant)
        FFT_CROSSOVER = 4096        % 'auto' uses FFTs when T * L is larger and both lengths are above 32
    end

    methods (Static)
        % ----------------------------------------------------------- polar similitudes

        function M = polarRotationMatrices(x, varargin)
            %POLARROTATIONMATRICES n x n x T matrices of the polar rotations; zero for samples that do not contribute.
            o = nuga.signals.VectorSignals.options(varargin);
            p = nuga.signals.VectorSignals.polar(x, varargin);
            [c, s, b, active] = p.resolveAntipodal(o.Antipodal);
            n = p.Dimensions;
            T = p.Count;
            r = p.Reference;
            c = reshape(c, 1, 1, T);
            s = reshape(s, 1, 1, T);
            column = reshape(b, n, 1, T);
            row = reshape(b, 1, n, T);
            M = eye(n) + (c - 1.0) .* column .* row;
            M(r, r, :) = c;
            M(:, r, :) = M(:, r, :) + s .* column;
            M(r, :, :) = M(r, :, :) - s .* row;
            M(:, :, ~active) = 0.0;
        end

        function M = polarSimilarityMatrices(x, varargin)
            %POLARSIMILARITYMATRICES n x n x T matrices |x_k| * R_xk of the polar similitudes.
            p = nuga.signals.VectorSignals.polar(x, varargin);
            M = reshape(p.Magnitudes, 1, 1, []) .* nuga.signals.VectorSignals.polarRotationMatrices(p, varargin{:});
        end

        function [normals, scaling, active] = polarReflectionNormals(x, varargin)
            %POLARREFLECTIONNORMALS The polar similitudes as two reflections each.
            %   [normals, scaling, active] = polarReflectionNormals(x): normals(:, :, k) = [m_k, e]
            %   (n x 2 x T; the last column is applied first), scaling is |x_k|, and active marks the
            %   samples that contribute. m = cos(a/2)*e + sin(a/2)*b is accurate for all angles a.
            o = nuga.signals.VectorSignals.options(varargin);
            p = nuga.signals.VectorSignals.polar(x, varargin);
            [~, ~, b, active] = p.resolveAntipodal(o.Antipodal);
            half = p.Angles / 2.0;
            half(~active) = 0.0;
            m = sin(half) .* b;
            m(p.Reference, :) = cos(half);
            normals = zeros(p.Dimensions, 2, p.Count);
            normals(:, 1, :) = reshape(m, p.Dimensions, 1, p.Count);
            normals(p.Reference, 2, :) = 1.0;
            scaling = p.Magnitudes;
        end

        function list = polarSimilitudes(space, x, varargin)
            %POLARSIMILITUDES 1 x T cell array of the polar similitudes as objects of a Euclidean space; [] where undefined.
            if ~isa(space, 'nuga.EuclideanQuadraticSpace')
                error('nuga:ValueError', 'Polar similitudes are defined for a nuga.EuclideanQuadraticSpace only.');
            end
            nuga.signals.VectorSignals.signal(x, 'x', space.Dimensions);
            [normals, scaling, active] = nuga.signals.VectorSignals.polarReflectionNormals(x, varargin{:});
            list = cell(1, numel(scaling));
            for k = find(active)
                list{k} = space.similitude(normals(:, :, k), scaling(k));
            end
        end

        function y = scaleRotate(x, v, varargin)
            %SCALEROTATE The vectors |x_k| * R_xk * v_k for all k; v is n x T, or one vector for all samples.
            %   Samples that do not contribute (zero x, skipped antipodal x) give zero columns.
            o = nuga.signals.VectorSignals.options(varargin);
            p = nuga.signals.VectorSignals.polar(x, varargin);
            if isvector(v) && numel(v) == p.Dimensions, v = v(:); end
            v = nuga.signals.VectorSignals.signal(v, 'v', p.Dimensions);
            if size(v, 2) ~= p.Count && size(v, 2) ~= 1
                error('nuga:ValueError', 'x and v must have the same number of samples.');
            end
            [c, s, b, active] = p.resolveAntipodal(o.Antipodal);
            y = nuga.signals.VectorSignals.rotate(v, c, s, b, p.Reference) .* (p.Magnitudes .* active);
        end

        function y = mapVectorsByReflections(normals, scaling, v)
            %MAPVECTORSBYREFLECTIONS One similitude per sample: scaling_k * H_1 * H_2 * ... * v_k.
            %   normals is n x K x T with the reflection normals in the columns. As in
            %   space.similitude(columns), the last column is applied first. The normals need not be
            %   unit vectors. scaling is a scalar or 1 x T.
            [n, K, T] = size(normals);
            v = nuga.signals.VectorSignals.signal(v, 'v', n);
            if size(v, 2) ~= T
                error('nuga:ValueError', 'normals and v must have the same number of samples.');
            end
            if ~all(isfinite(normals(:))) || ~all(isfinite(scaling(:)))
                error('nuga:ValueError', 'normals and scaling must be finite.');
            end
            y = v;
            for k = K:-1:1
                m = reshape(normals(:, k, :), n, T);
                mm = sum(m .^ 2, 1);
                if any(mm <= 0)
                    error('nuga:ValueError', 'A reflection normal is zero.');
                end
                y = y - (2.0 * sum(y .* m, 1) ./ mm) .* m;
            end
            y = y .* reshape(scaling, 1, []);
        end

        % ----------------------------------------------------------------- convolution

        function y = matrixSequenceConvolve(S, h, dt, method)
            %MATRIXSEQUENCECONVOLVE Causal convolution y_k = dt * sum over j of S(:, :, j) * h_(k-j+1).
            %   S is n x n x T, for example the similarity matrices of any sequence of similitudes, and
            %   h is n x L, sampled from t = 0. The output has T samples. 'fft' uses n^2 scalar
            %   convolutions in O(n^2 (T + L) log(T + L)), 'direct' sums the terms, and 'auto'
            %   (default) uses FFTs for long sequences.
            if nargin < 3, dt = 1.0; end
            if nargin < 4, method = 'auto'; end
            [n, m, T] = size(S);
            if n ~= m || ndims(S) > 3
                error('nuga:ValueError', 'S must be an n x n x T array.');
            elseif ~all(isfinite(S(:)))
                error('nuga:ValueError', 'S contains NaN or infinity.');
            end
            h = nuga.signals.VectorSignals.signal(h, 'h', n);
            nuga.signals.VectorSignals.checkStep(dt);
            L = size(h, 2);
            if strcmp(nuga.signals.VectorSignals.chooseMethod(method, T, L), 'direct')
                y = zeros(n, T);
                for l = 1:min(L, T)
                    y(:, l:T) = y(:, l:T) + reshape(reshape(permute(S(:, :, 1:T - l + 1), [1, 3, 2]), [], n) * h(:, l), n, []);
                end
            else
                p = 2 ^ nextpow2(T + L - 1);
                Y = sum(fft(S, p, 3) .* reshape(fft(h, p, 2), 1, n, p), 2);
                y = real(ifft(reshape(Y, n, p), [], 2));
                y = y(:, 1:T);
            end
            y = y * dt;
        end

        function [y, info] = vvConvolve(x, h, dt, varargin)
            %VVCONVOLVE Vector-valued convolution y_k = dt * sum over j of |x_j| * R_xj * h_(k-j).
            %   x is n x T on t_j = t0 + j*dt, and the response h to the impulse along the reference
            %   axis is n x L on 0, dt, 2*dt, ... y is n x T on the grid of x. 'direct' costs
            %   O(n T L), and 'fft' costs O(n^2 (T + L) log(T + L)).
            %
            %   [y, info] = vvConvolve(...) also returns a struct with ZeroCount and AntipodalCount
            %   (samples of x without a direction and along -e) and the Method that was used.
            if nargin < 3, dt = 1.0; end
            o = nuga.signals.VectorSignals.options(varargin);
            p = nuga.signals.VectorSignals.polar(x, varargin);
            h = nuga.signals.VectorSignals.signal(h, 'h', p.Dimensions);
            nuga.signals.VectorSignals.checkStep(dt);
            T = p.Count;
            L = size(h, 2);
            info = struct('ZeroCount', sum(p.Status == p.ZERO), 'AntipodalCount', sum(p.Status == p.ANTIPODAL), ...
                'Method', nuga.signals.VectorSignals.chooseMethod(o.Method, T, L));
            if strcmp(info.Method, 'fft')
                M = nuga.signals.VectorSignals.polarSimilarityMatrices(p, varargin{:});
                y = nuga.signals.VectorSignals.matrixSequenceConvolve(M, h, dt, 'fft');
                return;
            end
            [c, s, b, active] = p.resolveAntipodal(o.Antipodal);
            y = zeros(p.Dimensions, T);
            weight = p.Magnitudes .* active;
            if L <= T
                % One step for each sample of h: it is turned by all samples of x
                for l = 1:L
                    j = 1:T - l + 1;
                    y(:, l:T) = y(:, l:T) + weight(j) .* ...
                        nuga.signals.VectorSignals.rotate(h(:, l), c(j), s(j), b(:, j), p.Reference);
                end
            else
                % One step for each sample of x: it turns all samples of h
                for j = find(active)
                    k = j:T;
                    y(:, k) = y(:, k) + weight(j) * ...
                        nuga.signals.VectorSignals.rotate(h(:, 1:T - j + 1), c(j), s(j), b(:, j), p.Reference);
                end
            end
            y = y * dt;
        end

        function y = vvConvolveAt(x, h, dt, indices, varargin)
            %VVCONVOLVEAT The convolution of vvConvolve at the given sample numbers (1-based) only.
            x = nuga.signals.VectorSignals.signal(x, 'x');
            h = nuga.signals.VectorSignals.signal(h, 'h', size(x, 1));
            nuga.signals.VectorSignals.checkStep(dt);
            if any(indices(:) < 1 | indices(:) > size(x, 2))
                error('nuga:IndexError', 'A sample number is out of range.');
            end
            y = zeros(size(x, 1), numel(indices));
            for q = 1:numel(indices)
                k = indices(q);
                j = max(1, k - size(h, 2) + 1):k;
                y(:, q) = dt * sum(nuga.signals.VectorSignals.scaleRotate(x(:, j), h(:, k - j + 1), varargin{:}), 2);
            end
        end

        % ---------------------------------------------------------- planes and spectra

        function planes = canonicalPlanes(n)
            %CANONICALPLANES The planes of the axes (1, 2), (3, 4), ..., n x 2 x ceil(n/2).
            %   For odd n the last entry is the line (e_n, 0), whose component is real.
            if n < 1
                error('nuga:ValueError', 'The dimension must be positive.');
            end
            I = eye(n);
            I(:, n + 1:2 * ceil(n / 2)) = 0.0;
            planes = reshape(I, n, 2, []);
        end

        function [planes, rates] = invariantPlanes(bivector)
            %INVARIANTPLANES Invariant planes (n x 2 x P) and rates (1 x P) of a Euclidean bivector object.
            %   A signal x(t) = expm(t*G) * x0 with the isometry generator G of the bivector rotates in
            %   plane p at the rate rates(p), so its spectra in these planes show one line each.
            blades = bivector.decomposeToBlades();
            if ~iscell(blades), blades = num2cell(blades); end
            planes = zeros(bivector.Dimensions, 2, numel(blades));
            rates = zeros(1, numel(blades));
            for p = 1:numel(blades)
                planes(:, :, p) = blades{p}.BasisMatrix;
                rates(p) = blades{p}.Weight;
            end
        end

        function z = planarComponents(x, planes)
            %PLANARCOMPONENTS Complex components z_p(t_k) = x_k.'*u_p + i * x_k.'*w_p, P x T.
            if nargin < 2, planes = []; end
            x = nuga.signals.VectorSignals.signal(x, 'x');
            planes = nuga.signals.VectorSignals.checkPlanes(planes, size(x, 1));
            U = reshape(planes(:, 1, :), size(x, 1), []);
            W = reshape(planes(:, 2, :), size(x, 1), []);
            z = complex(U.' * x, W.' * x);
        end

        function Z = planarSpectra(x, dt, t0, omegas, planes)
            %PLANARSPECTRA Spectra of the planar components at any frequencies, P x numel(omegas).
            %   The cost is O(P T W). For the DFT grid use planarSpectraDft.
            if nargin < 5, planes = []; end
            z = nuga.signals.VectorSignals.planarComponents(x, planes);
            nuga.signals.VectorSignals.checkStep(dt);
            if ~all(isfinite(omegas(:))) || ~isfinite(t0)
                error('nuga:ValueError', 'omegas and t0 must be finite.');
            end
            t = t0 + dt * (0:size(z, 2) - 1);
            Z = zeros(size(z, 1), numel(omegas));
            block = max(1, floor(2 ^ 20 / max(1, numel(t))));
            for a = 1:block:numel(omegas)
                k = a:min(a + block - 1, numel(omegas));
                Z(:, k) = z * exp(-1i * t.' * reshape(omegas(k), 1, []));
            end
            Z = Z * dt;
        end

        function [omegas, Z] = planarSpectraDft(x, dt, t0, planes)
            %PLANARSPECTRADFT [omegas, Z]: spectra on the DFT grid 2*pi*q/(T*dt), by FFT.
            %   The frequencies are in the order of fft: zero, the positive ones, then the negative
            %   ones. The normalization is that of planarSpectra.
            if nargin < 3, t0 = 0.0; end
            if nargin < 4, planes = []; end
            z = nuga.signals.VectorSignals.planarComponents(x, planes);
            nuga.signals.VectorSignals.checkStep(dt);
            omegas = nuga.signals.VectorSignals.dftFrequencies(size(z, 2), dt);
            Z = fft(z, [], 2) .* (dt * exp(-1i * omegas * t0));
        end

        function x = planarInverseDft(Z, dt, t0, planes)
            %PLANARINVERSEDFT The n x T signal of the spectra Z of planarSpectraDft.
            %   planes is an n x 2 x P array, or the dimension n for the canonical planes. The result is
            %   exact when the planes are orthonormal and together span R^n. For a line the imaginary
            %   part is dropped.
            if nargin < 3, t0 = 0.0; end
            if nargin < 4 || isempty(planes)
                error('nuga:ValueError', 'Give the planes, or the dimension n for the canonical planes.');
            end
            if isscalar(planes), planes = nuga.signals.VectorSignals.canonicalPlanes(planes); end
            n = size(planes, 1);
            planes = nuga.signals.VectorSignals.checkPlanes(planes, n);
            if size(planes, 3) ~= size(Z, 1)
                error('nuga:ValueError', 'Z and the planes disagree on the number of planes.');
            end
            nuga.signals.VectorSignals.checkStep(dt);
            omegas = nuga.signals.VectorSignals.dftFrequencies(size(Z, 2), dt);
            z = ifft(Z .* exp(1i * omegas * t0) / dt, [], 2);
            x = reshape(planes(:, 1, :), n, []) * real(z) + reshape(planes(:, 2, :), n, []) * imag(z);
        end

        function F = sandwichFourierTransform(x, dt, t0, plane, omegas)
            %SANDWICHFOURIERTRANSFORM Dalal's sandwich Fourier transform in one plane (n x 2), as vectors, n x W.
            %   F(o) = sum over k of exp(j*o*t_k/2) * x_k * exp(-j*o*t_k/2) * dt with the unit blade j of
            %   the plane (u, w). The sandwich turns the part of x_k in the plane by -o*t_k and leaves
            %   the rest fixed, so F = u*real(Z) + w*imag(Z) + the integral of the rest, with the
            %   planar spectrum Z.
            x = nuga.signals.VectorSignals.signal(x, 'x');
            plane = nuga.signals.VectorSignals.checkPlanes(plane, size(x, 1));
            if size(plane, 3) ~= 1 || all(plane(:, 2) == 0)
                error('nuga:ValueError', 'The sandwich transform needs one plane; w must be a unit vector.');
            end
            Z = nuga.signals.VectorSignals.planarSpectra(x, dt, t0, omegas, plane);
            rest = sum(x - plane * (plane.' * x), 2) * dt;
            F = plane * [real(Z); imag(Z)] + rest;
        end
    end

    methods (Static, Hidden)
        function o = options(args)
            %OPTIONS Struct of the trailing name-value pairs with their defaults.
            o = struct('Reference', 1, 'Antipodal', 'skip', 'AntipodalTolerance', 1e-12, 'ZeroTolerance', 0.0, 'Method', 'auto');
            if mod(numel(args), 2) ~= 0
                error('nuga:ValueError', 'Options must be name-value pairs.');
            end
            for k = 1:2:numel(args)
                if ~isfield(o, args{k})
                    error('nuga:ValueError', 'Unknown option ''%s''.', args{k});
                end
                o.(args{k}) = args{k + 1};
            end
        end

        function p = polar(x, args)
            %POLAR The PolarDecomposition of x, or x itself if it is one.
            p = x;
            if ~isa(x, 'nuga.signals.PolarDecomposition')
                p = nuga.signals.PolarDecomposition(x, args{:});
            end
        end

        function y = rotate(v, c, s, b, r)
            %ROTATE The polar rotations (c, s, b) of the columns of v; single columns expand.
            va = v(r, :);
            vb = sum(v .* b, 1);
            y = v + (va .* s + vb .* (c - 1.0)) .* b;
            y(r, :) = y(r, :) + va .* (c - 1.0) - vb .* s;
        end

        function x = signal(x, name, n)
            %SIGNAL x as a checked n x T matrix of finite numbers.
            x = double(x);
            if ~ismatrix(x) || size(x, 1) < 1 || ~isreal(x)
                error('nuga:ValueError', '%s must be a real n x T matrix with one vector in each column.', name);
            elseif nargin > 2 && size(x, 1) ~= n
                error('nuga:ValueError', '%s has vectors of dimension %d, but %d is required.', name, size(x, 1), n);
            elseif ~all(isfinite(x(:)))
                error('nuga:ValueError', '%s contains NaN or infinity.', name);
            end
        end

        function checkStep(dt)
            %CHECKSTEP Error unless dt is a positive finite number.
            if ~isscalar(dt) || ~isfinite(dt) || dt <= 0
                error('nuga:ValueError', 'dt must be a positive finite number.');
            end
        end

        function method = chooseMethod(method, T, L)
            %CHOOSEMETHOD 'direct' or 'fft' for the lengths T and L.
            if ~any(strcmp(method, {'auto', 'direct', 'fft'}))
                error('nuga:ValueError', 'The method must be ''auto'', ''direct'' or ''fft''.');
            end
            if strcmp(method, 'auto')
                method = 'direct';
                if min(T, L) > 32 && T * L > nuga.signals.VectorSignals.FFT_CROSSOVER
                    method = 'fft';
                end
            end
        end

        function omegas = dftFrequencies(T, dt)
            %DFTFREQUENCIES Angular frequencies in the order of fft.
            q = 0:T - 1;
            q(2 * q >= T) = q(2 * q >= T) - T;
            omegas = 2.0 * pi * q / (T * dt);
        end

        function planes = checkPlanes(planes, n)
            %CHECKPLANES The canonical planes for [], or the planes after a check of their orthonormality.
            if isempty(planes)
                planes = nuga.signals.VectorSignals.canonicalPlanes(n);
                return;
            end
            planes = double(planes);
            if size(planes, 1) ~= n || size(planes, 2) ~= 2 || ndims(planes) > 3 || ~all(isfinite(planes(:)))
                error('nuga:ValueError', 'The planes must be a finite %d x 2 x P array of pairs (u, w).', n);
            end
            uu = sum(planes(:, 1, :) .^ 2, 1);
            ww = sum(planes(:, 2, :) .^ 2, 1);
            uw = sum(planes(:, 1, :) .* planes(:, 2, :), 1);
            ok = abs(uu - 1.0) <= 1e-9 & abs(uw) <= 1e-9 & (ww == 0.0 | abs(ww - 1.0) <= 1e-9);
            if ~all(ok(:))
                error('nuga:ValueError', 'Plane %d is not an orthonormal pair (u, w); w may be zero for a line.', find(~ok, 1));
            end
        end
    end
end
