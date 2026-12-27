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

        function f = getPlaneOutermorphism(obj, pairs)
            %GETPLANEOUTERMORPHISM The reduced transform from the n channels to the planes of some sequence pairs.
            %   f = c.getPlaneOutermorphism([1 2]), or all pairs without the argument. f is a
            %   nuga.outermorphisms.Outermorphism between Euclidean spaces with the two rows cos and sin
            %   for each pair, so it also maps bivectors, such as the voltage-current bivector u ^ i.
            %   The rows are orthonormal. The components it leaves out are lost.
            if nargin < 2, pairs = 1:obj.PairCount; end
            pairs = reshape(pairs, 1, []);
            if numel(unique(pairs)) ~= numel(pairs) || isempty(pairs) || ~all(ismember(pairs, 1:obj.PairCount))
                error('nuga:ValueError', 'Expected different pairs from 1 to %d.', obj.PairCount);
            end
            rows = reshape([2 * pairs; 2 * pairs + 1], 1, []);
            f = nuga.outermorphisms.Outermorphism.fromMatrix(nuga.EuclideanQuadraticSpace.euclidean(obj.Phases), ...
                obj.Matrix(rows, :), nuga.EuclideanQuadraticSpace.euclidean(numel(rows)));
        end
    end
end
