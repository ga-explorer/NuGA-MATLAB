classdef TorusGroup < nuga.symmetry.SymmetryGroup
    %TORUSGROUP SO(2)^M, the rotations in M orthogonal coordinate planes of R^(2M).
    %   g = nuga.symmetry.TorusGroup(M) acts on the planes of the axes (1, 2), (3, 4), ... These are
    %   totally orthogonal planes (TOPs). The commutant consists of one complex number per plane.
    %
    %   See also nuga.symmetry.RotationGroup.

    properties (SetAccess = private)
        Planes          % number M of planes
    end

    methods
        function obj = TorusGroup(planes)
            %TORUSGROUP TorusGroup(planes).
            if planes < 1
                error('nuga:ValueError', 'At least one plane is required.');
            end
            n = 2 * planes;
            obj.Planes = planes;
            obj.Dimension = n;
            obj.Name = sprintf('SO(2)^%d (TOPs torus) on ℝ^%d', planes, n);
            obj.Generators = cell(1, planes);
            for p = 1:planes
                X = zeros(n);
                X(2 * p - 1, 2 * p) = -1.0;
                X(2 * p, 2 * p - 1) = 1.0;
                obj.Generators{p} = X;
            end
        end

        function P = average(obj, A)
            %AVERAGE The complex-linear part of each diagonal 2 x 2 block, for each page of A.
            A = double(A);
            P = zeros(size(A));
            for p = 1:obj.Planes
                i = 2 * p - 1;
                j = 2 * p;
                r = 0.5 * (A(i, i, :) + A(j, j, :));
                s = 0.5 * (A(j, i, :) - A(i, j, :));
                P(i, i, :) = r;
                P(j, j, :) = r;
                P(j, i, :) = s;
                P(i, j, :) = -s;
            end
        end
    end
end
