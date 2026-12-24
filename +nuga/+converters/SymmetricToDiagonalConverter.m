classdef SymmetricToDiagonalConverter < handle
    %SYMMETRICTODIAGONALCONVERTER Eigen-decomposition converter: Sylvester space <-> its diagonal (canonical) form.
    %   Port of SymmetricToDiagonalConverter (converters/symmetric_to_diagonal.py, C#
    %   Converters/SymmetricToDiagonalConverter.cs). With M = V*diag(l)*V' the forward map is
    %   V' and the reverse map V.
    %
    %   Deviation from C# (kept from NuGApy): C# builds the canonical space from the raw
    %   eigenvalues, but a canonical space holds only {-1, 0, +1}. Here the eigenvalues must
    %   be within the equivalence tolerance of -1, 0 or +1 and are stored as exact signs;
    %   other metrics raise nuga:RuntimeError and should use SymmetricToInertiaConverter.
    %
    %   c = nuga.converters.SymmetricToDiagonalConverter(sylvesterSpace)

    properties (SetAccess = protected)
        SymmetricSpaceBase      % the Sylvester space
        DiagonalSpaceBase       % nuga.CanonicalQuadraticSpace of the eigenvalue signs (eigh order)
    end

    properties (SetAccess = protected, Hidden)
        Reverse                 % V
        Forward                 % V'
    end

    methods
        function obj = SymmetricToDiagonalConverter(symmetricSpaceBase)
            %SYMMETRICTODIAGONALCONVERTER Converter of a Sylvester space whose metric eigenvalues are -1, 0 or +1.
            obj.SymmetricSpaceBase = symmetricSpaceBase;
            [eigenvalues, v] = nuga.kernels.Utils.eigh(double(symmetricSpaceBase.MetricMatrix));
            tol = symmetricSpaceBase.Tolerances.Equivalence;
            signs = zeros(size(eigenvalues));
            for i = 1:numel(eigenvalues)
                lam = eigenvalues(i);
                if abs(lam) <= tol
                    continue;
                end
                if abs(abs(lam) - 1.0) > tol
                    error('nuga:RuntimeError', ...
                        'The metric eigenvalues must be -1, 0 or +1; use SymmetricToInertiaConverter for other metrics.');
                end
                if lam > 0
                    signs(i) = 1.0;
                else
                    signs(i) = -1.0;
                end
            end
            obj.Reverse = v;
            obj.Forward = v.';
            obj.DiagonalSpaceBase = nuga.CanonicalQuadraticSpace.canonical(signs, symmetricSpaceBase.Tolerances);
        end

        function y = toDiagonal(obj, x)
            %TODIAGONAL Sylvester subspace / similitude / coordinates to the diagonal space.
            if isa(x, 'nuga.SylvesterSubspace')
                y = nuga.CanonicalSubspace(obj.DiagonalSpaceBase, obj.Forward * x.BasisMatrix, x.Weight, true);
            elseif isa(x, 'nuga.SylvesterSimilitude')
                y = obj.DiagonalSpaceBase.similitude(obj.Forward * x.ReflectionVectorsMatrix, x.ScalingFactor);
            else
                y = obj.Forward * nuga.converters.SymmetricToDiagonalConverter.asArray(x);
            end
        end

        function y = toSymmetric(obj, x)
            %TOSYMMETRIC Diagonal (canonical) subspace / similitude / coordinates back to the Sylvester space.
            if isa(x, 'nuga.CanonicalSubspace')
                y = nuga.SylvesterSubspace(obj.SymmetricSpaceBase, obj.Reverse * x.BasisMatrix, x.Weight, true);
            elseif isa(x, 'nuga.CanonicalSimilitude')
                y = obj.SymmetricSpaceBase.similitude(obj.Reverse * x.ReflectionVectorsMatrix, x.ScalingFactor);
            else
                y = obj.Reverse * nuga.converters.SymmetricToDiagonalConverter.asArray(x);
            end
        end
    end

    methods (Static, Hidden)
        function y = asArray(x)
            %ASARRAY np.asarray(x, dtype=float): a vector as a column, a matrix as is.
            y = double(x);
            if isvector(y)
                y = y(:);
            end
        end
    end
end
