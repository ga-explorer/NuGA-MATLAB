classdef (Abstract) SymmetryGroup
    %SYMMETRYGROUP A compact group that acts orthogonally on R^D.
    %   Properties
    %     Name          text
    %     Dimension     D
    %     Generators    1 x G cell array of matrices X. An operator A commutes with the group exactly
    %                   when A*X = X*A for each of them. They are group elements for a finite
    %                   group and Lie-algebra elements for a connected one.
    %   Method
    %     average(A)    the mean of g*A*g' over the group. It is the orthogonal projection of A on
    %                   the operators that commute with the group. A can have the size D x D x K,
    %                   for K operators at once.
    %
    %   Subclasses: FiniteMatrixGroup, CircleGroup, RotationGroup, TorusGroup, ProductGroup,
    %   LiftedChannelGroup, SpecialUnitaryPolarizationGroup. Named groups are in
    %   nuga.symmetry.Groups, nuga.symmetry.Dihedral and nuga.symmetry.DualPolarization.
    %
    %   Layouts: a phasor vector z of C^n is embedded as [real(z); imag(z)] in R^(2n). A signal x
    %   with N channels and T samples is an N x T matrix, and x(:) is its vector, so a channel
    %   matrix g acts as kron(eye(T), g) and a time matrix t as kron(t, eye(N)).
    %
    %   See also nuga.symmetry.Groups, nuga.symmetry.OperatorClass.

    properties (SetAccess = protected)
        Name = ''               % text
        Dimension = 0           % dimension D of the space
        Generators = {}         % cell array of D x D matrices
    end

    methods (Abstract)
        P = average(obj, A)     % mean of g*A*g' over the group
    end

    methods
        function disp(obj)
            %DISP Print the class and the name.
            fprintf('  %s: %s\n', class(obj), obj.Name);
        end
    end

    methods (Static, Hidden)
        function P = commuting(A, J)
            %COMMUTING (A - J*A*J) / 2 for each page of A, with J*J = -I.
            P = 0.5 * (A - nuga.symmetry.Kernels.pageMultiply(J, A, J));
        end
    end
end
