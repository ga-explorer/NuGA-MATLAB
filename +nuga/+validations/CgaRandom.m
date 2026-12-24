classdef CgaRandom < nuga.validations.CsRandom
    %CGARANDOM System.Random plus the GAFL extensions used by the Geometry validations (port of cga_common.CgaRandom).
    %   r = nuga.validations.CgaRandom(seed) adds getFloat64, getMathNetRealVector and the
    %   getMathNet*Matrix extensions to nuga.validations.CsRandom (nextDouble, next, nextIn,
    %   shuffled, realVector, realMatrix, orthogonalMatrix).
    %
    %   Python forwards every numpy.random.Generator method through __getattr__, so the Python
    %   CgaRandom can be passed to the library's random_* methods. MATLAB has no such forwarding:
    %   pass r.Generator (the RandStream) wherever Python passes the CgaRandom itself, e.g.
    %   space.randomOrthonormalMatrix(r.Generator).

    methods
        function obj = CgaRandom(seed)
            %CGARANDOM CgaRandom(seed): a Mersenne-twister stream seeded with seed ([] = shuffled).
            if nargin < 1
                seed = [];
            end
            obj@nuga.validations.CsRandom(seed);
        end

        function x = getFloat64(obj, lo, hi)
            %GETFLOAT64 getFloat64(lo = 0, hi = 1): uniform in [lo, hi).
            if nargin < 2 || isempty(lo), lo = 0.0; end
            if nargin < 3 || isempty(hi), hi = 1.0; end
            x = double(lo + (hi - lo) * rand(obj.Generator));
        end

        function v = getMathNetRealVector(obj, n, scale)
            %GETMATHNETREALVECTOR getMathNetRealVector(n, scale = 1): scale times an n x 1 vector uniform in [-1, 1).
            if nargin < 3 || isempty(scale), scale = 1.0; end
            v = scale * (-1.0 + 2.0 * rand(obj.Generator, n, 1));
        end

        function q = getMathNetRotationMatrix(obj, n)
            %GETMATHNETROTATIONMATRIX Random n x n orthogonal matrix with determinant +1 (first column flipped if needed).
            q = obj.orthogonalMatrix(n);
            if det(q) < 0
                q(:, 1) = -q(:, 1);
            end
        end

        function q = getMathNetOrthogonalMatrix(obj, n)
            %GETMATHNETORTHOGONALMATRIX Random n x n orthogonal matrix (orthogonalMatrix(n)).
            q = obj.orthogonalMatrix(n);
        end

        function m = getMathNetRealSymmetricDenseMatrix(obj, n)
            %GETMATHNETREALSYMMETRICDENSEMATRIX Symmetric part 0.5 (A + A') of a random n x n matrix uniform in [-1, 1).
            a = obj.realMatrix(n, n);
            m = 0.5 * (a + a.');
        end
    end
end
