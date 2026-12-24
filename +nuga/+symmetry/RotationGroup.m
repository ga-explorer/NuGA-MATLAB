classdef RotationGroup < nuga.symmetry.SymmetryGroup
    %ROTATIONGROUP SO(N) on R^N.
    %   g = nuga.symmetry.RotationGroup(N). For N >= 3 only the multiples of the identity commute
    %   with it, so the average is trace(A)/N * I.
    %
    %   See also nuga.symmetry.TorusGroup.

    methods
        function obj = RotationGroup(n)
            %ROTATIONGROUP RotationGroup(n) with n >= 2.
            if n < 2
                error('nuga:ValueError', 'SO(N) needs N >= 2.');
            end
            obj.Name = sprintf('SO(%d) on ℝ^%d', n, n);
            obj.Dimension = n;
            pairs = nchoosek(1:n, 2);
            obj.Generators = cell(1, size(pairs, 1));
            for k = 1:size(pairs, 1)
                X = zeros(n);
                X(pairs(k, 1), pairs(k, 2)) = -1.0;
                X(pairs(k, 2), pairs(k, 1)) = 1.0;
                obj.Generators{k} = X;
            end
        end

        function P = average(obj, A)
            %AVERAGE Mean over all rotations, for each page of A.
            n = obj.Dimension;
            if n == 2
                P = obj.commuting(double(A), obj.Generators{1});
            else
                traces = sum(reshape(A, n * n, []) .* reshape(eye(n), [], 1), 1);
                P = reshape(reshape(eye(n), [], 1) * (traces / n), size(A));
            end
        end
    end
end
