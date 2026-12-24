classdef SequenceTransform
    %SEQUENCETRANSFORM Symmetrical components of n-phase phasors.
    %   s = nuga.symmetry.SequenceTransform(n). The columns s_k of s.Matrix are the balanced sets
    %   exp(2*pi*i*k*(0:n-1)'/n) / sqrt(n), k = 0 ... n-1. The matrix is unitary and diagonalizes
    %   every circulant (balanced) operator.
    %
    %     q = s.analyze(u)        sequence phasors of the columns of u, q = S' * u
    %     u = s.synthesize(q)     u = S * q
    %     s.component(u, k)       the part q_k * s_k of u
    %     s.balancedSet(k)        the column s_k
    %     s.fortescueAnalysisMatrix()
    %     SequenceTransform.label(n, k, order), positiveSequenceBin(n, order)     (static)
    %
    %   Example
    %     u = [1; exp(-2i*pi/3); exp(2i*pi/3)];                   % a positive sequence a, b, c
    %     abs(nuga.symmetry.SequenceTransform(3).analyze(u))      % [0; 0; sqrt(3)]
    %
    %   See also nuga.symmetry.ClarkeTransform, nuga.symmetry.CirculantOperator.

    properties (SetAccess = private)
        Phases          % number n of phases
        Matrix          % unitary n x n matrix with the columns s_k
    end

    methods
        function obj = SequenceTransform(n)
            %SEQUENCETRANSFORM SequenceTransform(n) with n >= 2.
            if n < 2
                error('nuga:ValueError', 'At least two phases are required.');
            end
            obj.Phases = n;
            obj.Matrix = conj(nuga.symmetry.Transforms.dftMatrix(n));
        end

        function s = balancedSet(obj, k)
            %BALANCEDSET The unit vector s_k; k counts modulo n.
            s = obj.Matrix(:, mod(k, obj.Phases) + 1);
        end

        function q = analyze(obj, u)
            %ANALYZE Sequence phasors S' * u of the columns of u.
            q = obj.Matrix' * u;
        end

        function u = synthesize(obj, q)
            %SYNTHESIZE Phase phasors S * q.
            u = obj.Matrix * q;
        end

        function c = component(obj, u, k)
            %COMPONENT Projection of the columns of u on the sequence k.
            s = obj.balancedSet(k);
            c = s * (s' * u);
        end

        function A = fortescueAnalysisMatrix(obj)
            %FORTESCUEANALYSISMATRIX The classical analysis matrix S / sqrt(n).
            A = obj.Matrix / sqrt(obj.Phases);
        end
    end

    methods (Static)
        function name = label(n, k, order)
            %LABEL 'zero', 'positive', 'negative', 'alternating' or 'higher'.
            %   In the order 'abc' (default) phase b lags phase a, so the positive sequence is
            %   k = n - 1, not k = 1.
            if nargin < 3, order = 'abc'; end
            k = mod(k, n);
            if k == 0
                name = 'zero';
            elseif 2 * k == n
                name = 'alternating';
            elseif k == nuga.symmetry.SequenceTransform.positiveSequenceBin(n, order)
                name = 'positive';
            elseif k == 1 || k == n - 1
                name = 'negative';
            else
                name = 'higher';
            end
        end

        function k = positiveSequenceBin(n, order)
            %POSITIVESEQUENCEBIN Number k of the positive sequence for the phase order 'abc' (default) or 'acb'.
            if nargin < 2, order = 'abc'; end
            switch order
                case 'abc', k = n - 1;
                case 'acb', k = 1;
                otherwise, error('nuga:ValueError', 'The phase order must be ''abc'' or ''acb''.');
            end
        end
    end
end
