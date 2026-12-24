classdef SpecialUnitaryPolarizationGroup < nuga.symmetry.SymmetryGroup
    %SPECIALUNITARYPOLARIZATIONGROUP SU(2) on one or more Jones vectors.
    %   g = nuga.symmetry.SpecialUnitaryPolarizationGroup(modes). Its average is that of the
    %   quaternion group with 8 elements, a finite subgroup that has the same commutant.
    %
    %   See also nuga.symmetry.DualPolarization.

    properties (SetAccess = private)
        Modes               % number of Jones vectors
        QuaternionGroup     % the finite subgroup
    end

    methods
        function obj = SpecialUnitaryPolarizationGroup(modes)
            %SPECIALUNITARYPOLARIZATIONGROUP SpecialUnitaryPolarizationGroup(modes), one mode by default.
            if nargin < 1, modes = 1; end
            if modes < 1
                error('nuga:ValueError', 'At least one mode is required.');
            end
            obj.Modes = modes;
            obj.Dimension = 4 * modes;
            obj.Name = ['SU(2) on ', nuga.symmetry.DualPolarization.spaceName(modes)];
            sigma = nuga.symmetry.DualPolarization.pauliMatrices();
            obj.Generators = arrayfun(@(k) nuga.symmetry.DualPolarization.onModes(1i * sigma(:, :, k), modes), 1:3, 'UniformOutput', false);
            obj.QuaternionGroup = nuga.symmetry.DualPolarization.quaternionGroup(modes);
        end

        function P = average(obj, A)
            %AVERAGE Mean over the group, for each page of A.
            P = obj.QuaternionGroup.average(A);
        end
    end
end
