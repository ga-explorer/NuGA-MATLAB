classdef SpinLift
    %SPINLIFT The spinor S = exp(B/2) of the rotation Q = expm(B), as a complex 2^m x 2^m matrix (small m).
    %   s = nuga.symmetry.SpinLift(B) for a skew matrix B of the size 2m.
    %     s.Spinor, s.Rotation, s.Gammas, s.ScalarPart
    %     s.embed(v)                  the matrix of a vector, the sum of v(a) * Gammas(:, :, a)
    %     s.vectorActionError()       size of S*g*inv(S) - embed(Q*e) over the basis vectors e
    %     s.period(maxPeriod, tol)    smallest p with S^p = I, or 0
    %     SpinLift.closedProduct(cartan, gammas)    lift of the DFT rotor as a product over its planes
    %
    %   See also nuga.symmetry.DftCartanStructure, nuga.algebra.Rotor.

    properties (SetAccess = private)
        Generator       % the skew matrix B
        Gammas          % 2^m x 2^m x 2m matrices of the basis vectors
        Spinor          % S
        Rotation        % Q = expm(B)
    end

    properties (Dependent)
        ScalarPart      % trace(S) / 2^m
    end

    methods
        function obj = SpinLift(skewGenerator)
            %SPINLIFT SpinLift(skewGenerator).
            B = double(skewGenerator);
            n = size(B, 1);
            if ~ismatrix(B) || size(B, 2) ~= n || mod(n, 2) ~= 0
                error('nuga:ValueError', 'The generator must be a square matrix of an even size.');
            end
            obj.Generator = B;
            obj.Gammas = nuga.symmetry.Transforms.jordanWignerGammas(n / 2);
            d = 2 ^ (n / 2);
            half = reshape(reshape(obj.Gammas, d * d, n) * (B - diag(diag(B))).', d, d, n);
            % Sum over a of Gammas(a) * half(a), as one product of two stacked matrices
            total = reshape(obj.Gammas, d, d * n) * reshape(permute(half, [1, 3, 2]), d * n, d);
            obj.Spinor = expm(0.25 * total);
            obj.Rotation = expm(B);
        end

        function G = embed(obj, v)
            %EMBED The matrix of the vector v.
            d = size(obj.Gammas, 1);
            G = reshape(reshape(obj.Gammas, d * d, []) * v(:), d, d);
        end

        function e = vectorActionError(obj)
            %VECTORACTIONERROR Largest deviation of S * gamma * inv(S) from the rotated vector.
            e = 0.0;
            for b = 1:size(obj.Gammas, 3)
                e = max(e, norm(obj.Spinor * obj.Gammas(:, :, b) / obj.Spinor - obj.embed(obj.Rotation(:, b)), 'fro'));
            end
        end

        function s = get.ScalarPart(obj)
            s = trace(obj.Spinor) / size(obj.Spinor, 1);
        end

        function p = period(obj, maxPeriod, tolerance)
            %PERIOD Smallest p with S^p = I, or 0 if there is none up to maxPeriod (default 16).
            if nargin < 2, maxPeriod = 16; end
            if nargin < 3, tolerance = 1e-9; end
            I = eye(size(obj.Spinor, 1));
            S = I;
            for p = 1:maxPeriod
                S = S * obj.Spinor;
                if norm(S - I, 'fro') < tolerance, return; end
            end
            p = 0;
        end
    end

    methods (Static)
        function S = closedProduct(cartan, gammas)
            %CLOSEDPRODUCT Lift of the DFT rotor as a product over its invariant planes (equal up to the sign).
            [d, ~, ~] = size(gammas);
            n = cartan.Size;
            flat = reshape(gammas, d * d, []);
            I = eye(d);
            S = I;
            s = 1.0 / sqrt(2.0);
            for e = [-1, -1i, 1i]
                for v = cartan.realEigenbasis(e)
                    blade = reshape(flat(:, 1:n) * v, d, d) * reshape(flat(:, n + 1:2 * n) * v, d, d);
                    if e == -1
                        S = S * -blade;
                    else
                        S = S * (s * (I - imag(e) * blade));
                    end
                end
            end
        end
    end
end
