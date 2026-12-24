classdef RealifiedDftRotor
    %REALIFIEDDFTROTOR The real form of the unitary DFT, a rotation of R^(2n) whose fourth power is the identity.
    %   r = nuga.symmetry.RealifiedDftRotor(n)
    %     r.Matrix, r.ComplexMatrix, r.Generator, r.SpinLiftPeriod
    %     r.eigenvalueMultiplicities()    computed numerically from ranks, for 1, -1, -1i, 1i
    %     r.fractionalPath(t)             rotation from the identity (t = 0) to the DFT (t = 1)
    %     r.Cartan                        the nuga.symmetry.DftCartanStructure
    %
    %   See also nuga.symmetry.DftCartanStructure.

    properties (SetAccess = private)
        Size            % n
        ComplexMatrix   % unitary DFT matrix
        Matrix          % its real form on [Re; Im]
        Cartan          % the nuga.symmetry.DftCartanStructure
    end

    properties (Dependent)
        Generator       % skew matrix B with expm(B) = Matrix
        SpinLiftPeriod  % order of the DFT in the spin group: 4 or 8
    end

    methods
        function obj = RealifiedDftRotor(n)
            %REALIFIEDDFTROTOR RealifiedDftRotor(n) with n >= 2.
            obj.Cartan = nuga.symmetry.DftCartanStructure(n);
            obj.Size = n;
            obj.ComplexMatrix = obj.Cartan.Dft;
            obj.Matrix = nuga.symmetry.Kernels.realify(obj.ComplexMatrix);
        end

        function B = get.Generator(obj), B = obj.Cartan.Generator; end
        function p = get.SpinLiftPeriod(obj), p = obj.Cartan.SpinLiftPeriod; end

        function m = eigenvalueMultiplicities(obj)
            %EIGENVALUEMULTIPLICITIES n - rank(F - e*I) for the eigenvalues e = 1, -1, -1i, 1i.
            m = arrayfun(@(e) obj.Size - nuga.symmetry.Kernels.complexRank(obj.ComplexMatrix - e * eye(obj.Size), 1e-9), ...
                obj.Cartan.EIGENVALUES);
        end

        function M = fractionalPath(obj, t)
            %FRACTIONALPATH expm(t * Generator).
            M = obj.Cartan.realFractionalPath(t);
        end
    end
end
