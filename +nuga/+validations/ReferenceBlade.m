classdef ReferenceBlade
    %REFERENCEBLADE A blade as its Plucker coordinates (port of reference_subspace.py ReferenceBlade).
    %   Grade k and the C(n, k) coordinates in the order of nuga.validations.ReferenceSubspace.masks
    %   (k-subsets as bit masks, Gosper order). An immutable value class (Python frozen dataclass).
    %
    %   b = nuga.validations.ReferenceBlade(grade, coordinates)

    properties (SetAccess = immutable)
        Grade           % k
        Coordinates     % column of C(n, k) Plucker coordinates
    end

    properties (Dependent)
        Norm            % scaled 2-norm of the coordinates (ReferenceSubspace.norm)
    end

    methods
        function obj = ReferenceBlade(grade, coordinates)
            %REFERENCEBLADE ReferenceBlade(grade, coordinates).
            obj.Grade = double(grade);
            obj.Coordinates = reshape(double(coordinates), [], 1);
        end

        function x = get.Norm(obj)
            x = nuga.validations.ReferenceSubspace.norm(obj.Coordinates);
        end

        function r = scale(obj, factor)
            %SCALE The blade times a scalar.
            r = nuga.validations.ReferenceBlade(obj.Grade, factor * obj.Coordinates);
        end

        function r = add(obj, other, otherFactor)
            %ADD obj + otherFactor*other (otherFactor default 1); nuga:ValueError for different grades.
            if nargin < 3
                otherFactor = 1.0;
            end
            if other.Grade ~= obj.Grade || ~isequal(size(other.Coordinates), size(obj.Coordinates))
                error('nuga:ValueError', 'Blades of different grades cannot be added coordinate-wise.');
            end
            r = nuga.validations.ReferenceBlade(obj.Grade, obj.Coordinates + otherFactor * other.Coordinates);
        end
    end
end
