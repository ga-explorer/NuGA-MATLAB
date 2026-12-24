classdef Polarization
    %POLARIZATION Fourier coefficients of vector signals as pairs of counter-rotating circles (static methods).
    %   split(z)                    split each column in its own plane span(real(z), imag(z))
    %   splitInPlane(z, p, q)       split in a prescribed oriented plane; this is linear in z
    %   semiAxes(z)                 semi-axes of the ellipses real(z * exp(i*a))
    %   majorAxis(z)                their unit major axes
    %   isIsotropic(w), radiusSpread(w), sequenceSelfProduct(n, k), sequencePlane(n, k)
    %
    %   All functions work on the columns of an n x M matrix.
    %
    %   Example
    %     r = nuga.symmetry.Polarization.split([1; 1i; 0]);
    %     [r.SemiMajor, r.SemiMinor]          % a circle: [1 1]
    %
    %   See also nuga.symmetry.PolarizationResult, nuga.symmetry.PolarizedHarmonicSpectrum.

    methods (Static)
        function r = split(z, tolerance)
            %SPLIT Split each column in its own plane, oriented by real(z) and imag(z). Exact, but not additive in z.
            if nargin < 2, tolerance = 1e-12; end
            if size(z, 1) < 2 || ~ismatrix(z)
                error('nuga:ValueError', 'Polarization needs vectors with at least two channels.');
            end
            [n, M] = size(z);
            a = real(z);
            b = imag(z);
            len = @(v) sqrt(sum(v .^ 2, 1));
            scale = max(len(a), len(b));
            useB = len(a) < tolerance * scale;
            lead = a;
            other = b;
            lead(:, useB) = b(:, useB);
            other(:, useB) = a(:, useB);
            isZero = scale == 0;
            lead(1, isZero) = 1.0;
            p = lead ./ len(lead);
            r = other - p .* sum(p .* other, 1);
            isLinear = len(r) <= tolerance * scale;
            % Any plane through p works for a line: use the coordinate axis least aligned with p
            [~, k] = min(abs(p), [], 1);
            k = k(isLinear);
            axes1 = full(sparse(k, 1:numel(k), 1.0, n, numel(k)));
            r(:, isLinear) = axes1 - p(:, isLinear) .* sum(p(:, isLinear) .* axes1, 1);
            q = r ./ len(r);
            q = q - p .* sum(p .* q, 1);        % keeps q orthogonal to p for an almost linear z
            r = nuga.symmetry.PolarizationResult(z, p, q ./ len(q), reshape(isLinear, 1, M));
        end

        function r = splitInPlane(z, p, q)
            %SPLITINPLANE Split each column in the oriented plane of the orthonormal vectors p and q.
            M = size(z, 2);
            a = real(z);
            b = imag(z);
            aa = sum(a .^ 2, 1);
            bb = sum(b .^ 2, 1);
            area = sqrt(max(0.0, aa .* bb - sum(a .* b, 1) .^ 2));
            p = p(:);
            q = q(:);
            r = nuga.symmetry.PolarizationResult(z, p(:, ones(1, M)), q(:, ones(1, M)), area <= 1e-12 * max(1.0, aa + bb));
        end

        function [major, minor] = semiAxes(z)
            %SEMIAXES Semi-axes of the ellipses real(z * exp(i*a)), 1 x M each.
            [aa, bb, ab] = nuga.symmetry.Polarization.gram(z);
            major = sqrt(0.5 * (aa + bb) + hypot(0.5 * (aa - bb), ab));
            % The product of the semi-axes is the area sqrt(aa*bb - ab^2), so no difference cancels
            minor = sqrt(max(aa .* bb - ab .^ 2, 0.0)) ./ (major + (major == 0));
        end

        function d = majorAxis(z)
            %MAJORAXIS Unit vectors along the major axes of the ellipses (up to sign), n x M.
            [aa, bb, ab] = nuga.symmetry.Polarization.gram(z);
            angle = 0.5 * atan2(2.0 * ab, aa - bb);
            d = cos(angle) .* real(z) + sin(angle) .* imag(z);
            len = sqrt(sum(d .^ 2, 1));
            d = d ./ (len + (len == 0));
        end

        function tf = isIsotropic(w, tolerance)
            %ISISOTROPIC True where w.' * w = 0, that is, where real(w * exp(i*a)) is a circle.
            if nargin < 2, tolerance = 1e-12; end
            tf = abs(nuga.symmetry.Kernels.bilinearDot(w, w)) <= tolerance * max(sum(abs(w) .^ 2, 1), realmin);
        end

        function s = sequenceSelfProduct(n, k)
            %SEQUENCESELFPRODUCT s_k.' * s_k by summation: 1 if 2k is a multiple of n, else 0.
            s = mean(nuga.symmetry.Kernels.unitRoots(n, 2 * k * (0:n - 1)));
        end

        function d = radiusSpread(w, samples)
            %RADIUSSPREAD Largest minus smallest length of real(w * exp(i*a)) over sampled angles; zero for a circle.
            if nargin < 2, samples = 721; end
            r = sqrt(sum(real(w(:) * nuga.symmetry.Kernels.unitRoots(samples, 0:samples - 1)) .^ 2, 1));
            d = max(r) - min(r);
        end

        function [p, q] = sequencePlane(n, k)
            %SEQUENCEPLANE Oriented orthonormal plane sqrt(2) * (real(s_k), imag(s_k)) of the sequences (k, n-k), 0 < k < n/2.
            s = sqrt(2.0) * nuga.symmetry.SequenceTransform(n).balancedSet(k);
            p = real(s);
            q = imag(s);
        end
    end

    methods (Static, Hidden)
        function [aa, bb, ab] = gram(z)
            %GRAM Inner products of the real and imaginary parts of the columns.
            aa = sum(real(z) .^ 2, 1);
            bb = sum(imag(z) .^ 2, 1);
            ab = sum(real(z) .* imag(z), 1);
        end
    end
end
