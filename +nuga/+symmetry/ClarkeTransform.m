classdef ClarkeTransform
    %CLARKETRANSFORM The real orthogonal, generalized Clarke matrix.
    %   c = nuga.symmetry.ClarkeTransform(n) for n >= 3. The rows of c.Matrix are the zero
    %   sequence, the pairs cos and sin of the sequences k = 1, 2, ... and, for even n, the
    %   alternating sequence. c.analyze(u) is c.Matrix * u.
    %
    %   See also nuga.symmetry.SequenceTransform, nuga.symmetry.SparseSequenceRealization.

    properties (SetAccess = private)
        Phases          % number n of phases
        PairCount       % number of (cos, sin) pairs, floor((n - 1) / 2)
        Matrix          % orthogonal n x n matrix
    end

    methods
        function obj = ClarkeTransform(n)
            %CLARKETRANSFORM ClarkeTransform(n).
            if n < 3
                error('nuga:ValueError', 'The Clarke transform needs n >= 3.');
            end
            m = floor((n - 1) / 2);
            i = 0:n - 1;
            w = nuga.symmetry.Kernels.unitRoots(n, (1:m).' * i) * sqrt(2.0 / n);
            C = zeros(n);
            C(1, :) = 1.0 / sqrt(n);
            C(2:2:2 * m, :) = real(w);
            C(3:2:2 * m + 1, :) = imag(w);
            if mod(n, 2) == 0
                C(n, :) = (1 - 2 * mod(i, 2)) / sqrt(n);
            end
            obj.Phases = n;
            obj.PairCount = m;
            obj.Matrix = C;
        end

        function z = analyze(obj, u)
            %ANALYZE Components of the columns of u, in the order of the rows of Matrix.
            z = obj.Matrix * u;
        end
    end
end
