classdef CirculantOperator
    %CIRCULANTOPERATOR A balanced operator Z(i, j) = c(i - j) on n-phase phasors.
    %   z = nuga.symmetry.CirculantOperator(c) for the first column c. The balanced sets s_k of
    %   nuga.symmetry.SequenceTransform are its eigenvectors, Z*s_k = z.Eigenvalues(k + 1) * s_k.
    %
    %     z.apply(u)                 Z * u
    %     z.applyViaSequences(u)     the same through the sequence domain
    %     z.applyViaBalancedSets(u)  the same as a sum over the balanced sets of u
    %     z.draftRoute(u)            a counterexample, see its help
    %     z.isReciprocal(tol), z.reciprocityGap()
    %     CirculantOperator.random(n, rng, reciprocal)     (static)
    %
    %   See also nuga.symmetry.SequenceTransform, nuga.symmetry.BalancedStability.

    properties (SetAccess = private)
        Phases          % number n of phases
        FirstColumn     % n x 1 first column c
        Matrix          % n x n circulant matrix
        Eigenvalues     % n x 1 eigenvalues, the DFT of c, for the sequences k = 0 ... n-1
        Sequences       % the nuga.symmetry.SequenceTransform
    end

    methods
        function obj = CirculantOperator(firstColumn)
            %CIRCULANTOPERATOR CirculantOperator(firstColumn).
            c = firstColumn(:);
            n = numel(c);
            i = 0:n - 1;
            obj.Phases = n;
            obj.FirstColumn = c;
            obj.Matrix = reshape(c(mod(i.' - i, n) + 1), n, n);
            obj.Eigenvalues = fft(c);
            obj.Sequences = nuga.symmetry.SequenceTransform(n);
        end

        function v = apply(obj, u)
            %APPLY Z * u.
            v = obj.Matrix * u;
        end

        function v = applyViaSequences(obj, u)
            %APPLYVIASEQUENCES S * diag(eigenvalues) * S' * u.
            v = obj.Sequences.synthesize(obj.Eigenvalues .* obj.Sequences.analyze(u));
        end

        function v = applyViaBalancedSets(obj, u)
            %APPLYVIABALANCEDSETS Sum of Z * (q_k * s_k) over the balanced sets of one phasor vector u.
            q = obj.Sequences.analyze(u(:));
            v = sum(obj.Matrix * (obj.Sequences.Matrix .* q.'), 2);
        end

        function v = draftRoute(obj, u)
            %DRAFTROUTE Counterexample: weighting the balanced sets by the phase phasors gives diag(eigenvalues) * u, not Z * u.
            v = obj.Sequences.analyze(sum(obj.Matrix * (obj.Sequences.Matrix .* u(:).'), 2));
        end

        function tf = isReciprocal(obj, tolerance)
            %ISRECIPROCAL True if Z is symmetric.
            if nargin < 2, tolerance = 1e-12; end
            tf = norm(obj.Matrix - obj.Matrix.', 'fro') <= tolerance * max(1.0, norm(obj.Matrix, 'fro'));
        end

        function d = reciprocityGap(obj)
            %RECIPROCITYGAP Largest difference of the eigenvalues k and n - k, zero for a reciprocal device.
            e = obj.Eigenvalues(2:end);
            d = max([0.0; abs(e - flip(e))]);
        end
    end

    methods (Static)
        function z = random(n, rng, reciprocal)
            %RANDOM A circulant with random complex entries; symmetric when reciprocal is true.
            if nargin < 2, rng = []; end
            if nargin < 3, reciprocal = false; end
            rng = nuga.GrassmannSpace.resolveRng(rng);
            c = complex(randn(rng, n, 1), randn(rng, n, 1));
            if reciprocal
                k = 1:floor(n / 2);
                c(n - k + 1) = c(k + 1);
            end
            z = nuga.symmetry.CirculantOperator(c);
        end
    end
end
