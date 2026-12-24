classdef CsRandom < handle
    %CSRANDOM A System.Random-shaped wrapper over a MATLAB RandStream (port of validations/random.py).
    %   The C# evaluators call NextDouble, Next(k) and the GAFL extensions GetMathNetRealVector /
    %   GetMathNetRealDenseMatrix / GetMathNetOrthogonalMatrix. The streams differ from .NET's and
    %   from NumPy's, so only the distributions are reproduced (uniform entries in [-1, 1];
    %   Haar-like orthonormal columns from the QR factor of such a matrix).
    %
    %   Generator is the RandStream passed to the library's random* methods.

    properties (SetAccess = protected)
        Generator   % RandStream
    end

    methods
        function obj = CsRandom(seed)
            %CSRANDOM CsRandom(seed): a Mersenne-twister stream seeded with seed ([] = shuffled).
            if nargin < 1 || isempty(seed)
                obj.Generator = RandStream('mt19937ar', 'Seed', 'shuffle');
            else
                obj.Generator = RandStream('mt19937ar', 'Seed', mod(double(seed), 2^32));
            end
        end

        % System.Random ---------------------------------------------------------------------
        function x = nextDouble(obj)
            %NEXTDOUBLE Uniform in [0, 1).
            x = rand(obj.Generator);
        end

        function k = next(obj, upper)
            %NEXT next() uniform in [0, 2^31 - 1); next(upper) uniform in [0, upper), 0 when upper <= 0.
            if nargin < 2 || isempty(upper)
                k = randi(obj.Generator, 2^31 - 1) - 1;
            elseif upper <= 0
                k = 0;
            else
                k = randi(obj.Generator, double(upper)) - 1;
            end
        end

        function k = nextIn(obj, lower, upper)
            %NEXTIN Next(lower, upper): uniform in [lower, upper), lower when the range is empty.
            if upper <= lower
                k = double(lower);
            else
                k = double(lower) + randi(obj.Generator, double(upper - lower)) - 1;
            end
        end

        function items = shuffled(obj, items)
            %SHUFFLED A random permutation of items (vector or cell).
            items = items(randperm(obj.Generator, numel(items)));
        end

        % GAFL MathNet extensions -----------------------------------------------------------
        function v = realVector(obj, n)
            %REALVECTOR n x 1 vector with entries uniform in [-1, 1).
            v = -1 + 2 * rand(obj.Generator, n, 1);
        end

        function m = realMatrix(obj, rows, cols)
            %REALMATRIX rows x cols matrix with entries uniform in [-1, 1).
            m = -1 + 2 * rand(obj.Generator, rows, cols);
        end

        function q = orthogonalMatrix(obj, n, k)
            %ORTHOGONALMATRIX First k (default n) columns of the sign-fixed Q factor of a random matrix.
            if nargin < 3 || isempty(k)
                k = n;
            end
            if k == 0
                q = zeros(n, 0);
                return;
            end
            [q, r] = qr(obj.realMatrix(n, n));
            d = r(sub2ind(size(r), 1:n, 1:n));
            d(d == 0) = 1;
            q = q .* sign(d);
            q = q(:, 1:k);
        end
    end
end
