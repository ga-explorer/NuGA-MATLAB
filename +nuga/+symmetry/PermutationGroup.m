classdef PermutationGroup < nuga.symmetry.SymmetryGroup
    %PERMUTATIONGROUP All permutations of the coordinates of R^n.
    %   g = nuga.symmetry.PermutationGroup(n). For n >= 2, only the matrices a*I + b*ones(n) commute with them.
    %
    %   See also nuga.symmetry.Groups.

    methods
        function obj = PermutationGroup(n)
            %PERMUTATIONGROUP PermutationGroup(n) with n >= 2.
            if n < 2, error('nuga:ValueError', 'At least two coordinates are required.'); end
            obj.Name = sprintf('S%d on ℝ^%d', n, n);
            obj.Dimension = n;
            I = eye(n);
            obj.Generators = {nuga.symmetry.Groups.cyclicShiftMatrix(n), I([2, 1, 3:n], :)};
        end

        function P = average(obj, A)
            %AVERAGE Mean over all permutations, for each page of A.
            n = obj.Dimension;
            columns = reshape(double(A), n * n, []);
            traces = sum(columns .* reshape(eye(n), [], 1), 1);
            others = (sum(columns, 1) - traces) / (n * (n - 1));
            P = reshape(ones(n * n, 1) * others + reshape(eye(n), [], 1) * (traces / n - others), size(A));
        end
    end
end
