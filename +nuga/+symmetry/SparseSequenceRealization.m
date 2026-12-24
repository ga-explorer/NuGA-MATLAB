classdef SparseSequenceRealization
    %SPARSESEQUENCEREALIZATION Symmetrical components by a constant real Clarke stage and a sparse map.
    %   s = nuga.symmetry.SparseSequenceRealization(n). With Z = C*u,
    %     q_0 = Z_0,  q_k = (Zc_k - i*Zs_k) / sqrt(2),  q_(n-k) = (Zc_k + i*Zs_k) / sqrt(2),
    %   and q_(n/2) is the alternating component for even n.
    %
    %     s.analyze(u)          the same as SequenceTransform(n).analyze(u)
    %     s.ComplexTransfer     the sparse complex map; s.TransferMatrix is its real form
    %     s.planeTransfers()    its 2 x 2 blocks, one of each orientation per pair
    %
    %   See also nuga.symmetry.ClarkeTransform, nuga.symmetry.SequenceTransform.

    properties (SetAccess = private)
        Phases              % number n of phases
        Clarke              % the nuga.symmetry.ClarkeTransform
        ComplexTransfer     % n x n matrix from Clarke components to sequence phasors
        TransferMatrix      % its real form on [Re; Im]
    end

    methods
        function obj = SparseSequenceRealization(n)
            %SPARSESEQUENCEREALIZATION SparseSequenceRealization(n).
            obj.Phases = n;
            obj.Clarke = nuga.symmetry.ClarkeTransform(n);
            s = 1.0 / sqrt(2.0);
            M = complex(zeros(n));
            M(1, 1) = 1.0;
            for k = 1:obj.Clarke.PairCount
                M(k + 1, 2 * k:2 * k + 1) = [s, -1i * s];
                M(n - k + 1, 2 * k:2 * k + 1) = [s, 1i * s];
            end
            if mod(n, 2) == 0
                M(n / 2 + 1, n) = 1.0;
            end
            obj.ComplexTransfer = M;
            obj.TransferMatrix = nuga.symmetry.Kernels.realify(M);
        end

        function q = analyze(obj, u)
            %ANALYZE Sequence phasors of the columns of u.
            q = obj.ComplexTransfer * obj.Clarke.analyze(u);
        end

        function t = planeTransfers(obj)
            %PLANETRANSFERS Struct array of the 2 x 2 blocks from Clarke planes into phase planes.
            %   Fields: Sequence, Pair, Block, OrientationPreserving, Weight. For each pair k the
            %   block into sequence k reverses the orientation and the one into n - k keeps it.
            t = struct('Sequence', {}, 'Pair', {}, 'Block', {}, 'OrientationPreserving', {}, 'Weight', {});
            for k = 1:obj.Clarke.PairCount
                for target = [k, obj.Phases - k]
                    B = obj.TransferMatrix([target, target + obj.Phases] + 1, 2 * k:2 * k + 1);
                    t(end + 1) = struct('Sequence', target, 'Pair', k, 'Block', B, ...
                        'OrientationPreserving', det(B) > 0, 'Weight', sqrt(abs(det(B)))); %#ok<AGROW>
                end
            end
        end
    end
end
