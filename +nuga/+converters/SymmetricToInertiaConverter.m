classdef SymmetricToInertiaConverter < handle
    %SYMMETRICTOINERTIACONVERTER Congruence converter from a Sylvester space to its inertia form diag(+1, -1, 0).
    %   Port of SymmetricToInertiaConverter (converters/symmetric_to_inertia.py, C#
    %   Converters/SymmetricToInertiaConverter.cs): with M = V*L*V' and S = diag(1/sqrt|l|)
    %   (1 on null directions, |l| <= zeroTolerance), the reverse map is P = V*S and the
    %   forward map is inv(P) = inv(S)*V'. The inertia space is
    %   CanonicalQuadraticSpace.canonical(sign(l)) in eigh's (ascending) order.
    %
    %   c = nuga.converters.SymmetricToInertiaConverter(sylvesterSpace)          zero tolerance 1e-12
    %   c = nuga.converters.SymmetricToInertiaConverter(sylvesterSpace, zeroTolerance)

    properties (SetAccess = protected)
        SymmetricSpaceBase      % the Sylvester space
        InertiaSpaceBase        % nuga.CanonicalQuadraticSpace with entries +1, -1, 0
    end

    properties (SetAccess = protected, Hidden)
        Reverse                 % V*S
        Forward                 % inv(S)*V'
    end

    methods
        function obj = SymmetricToInertiaConverter(symmetricSpaceBase, zeroTolerance)
            %SYMMETRICTOINERTIACONVERTER Converter of any Sylvester space (zeroTolerance default 1e-12).
            if nargin < 2 || isempty(zeroTolerance)
                zeroTolerance = 1e-12;
            end
            obj.SymmetricSpaceBase = symmetricSpaceBase;
            n = symmetricSpaceBase.Dimensions;
            [eigenvalues, v] = nuga.kernels.Utils.eigh(double(symmetricSpaceBase.MetricMatrix));
            d = zeros(n, 1);
            s = ones(n, 1);
            sInv = ones(n, 1);
            for i = 1:numel(eigenvalues)
                lam = eigenvalues(i);
                if abs(lam) <= zeroTolerance
                    continue;
                end
                if lam > 0
                    d(i) = 1.0;
                else
                    d(i) = -1.0;
                end
                s(i) = 1.0 / sqrt(abs(lam));
                sInv(i) = sqrt(abs(lam));
            end
            obj.InertiaSpaceBase = nuga.CanonicalQuadraticSpace.canonical(d, symmetricSpaceBase.Tolerances);
            reverse = v;
            for j = 1:n
                if abs(s(j) - 1.0) >= 1e-15
                    reverse(:, j) = reverse(:, j) * s(j);
                end
            end
            forward = v.';
            for i = 1:n
                if abs(sInv(i) - 1.0) >= 1e-15
                    forward(i, :) = forward(i, :) * sInv(i);
                end
            end
            obj.Reverse = reverse;
            obj.Forward = forward;
        end

        function y = toInertia(obj, x)
            %TOINERTIA Sylvester subspace / similitude / coordinates to the inertia space.
            if isa(x, 'nuga.SylvesterSubspace')
                y = nuga.CanonicalSubspace(obj.InertiaSpaceBase, obj.Forward * x.BasisMatrix, x.Weight, false);
            elseif isa(x, 'nuga.SylvesterSimilitude')
                y = obj.InertiaSpaceBase.similitude(obj.Forward * x.ReflectionVectorsMatrix, x.ScalingFactor);
            else
                y = obj.Forward * nuga.converters.SymmetricToInertiaConverter.asArray(x);
            end
        end

        function y = toSymmetric(obj, x)
            %TOSYMMETRIC Inertia (canonical) subspace / similitude / coordinates back to the Sylvester space.
            if isa(x, 'nuga.CanonicalSubspace')
                y = nuga.SylvesterSubspace(obj.SymmetricSpaceBase, obj.Reverse * x.BasisMatrix, x.Weight, false);
            elseif isa(x, 'nuga.CanonicalSimilitude')
                y = obj.SymmetricSpaceBase.similitude(obj.Reverse * x.ReflectionVectorsMatrix, x.ScalingFactor);
            else
                y = obj.Reverse * nuga.converters.SymmetricToInertiaConverter.asArray(x);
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
