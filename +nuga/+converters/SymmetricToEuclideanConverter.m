classdef SymmetricToEuclideanConverter < handle
    %SYMMETRICTOEUCLIDEANCONVERTER Eigen-decomposition converter: Sylvester space with unit eigenvalues <-> Euclidean space.
    %   Port of SymmetricToEuclideanConverter (converters/symmetric_to_euclidean.py, C#
    %   Converters/SymmetricToEuclideanConverter.cs). With M = V*diag(l)*V' (all l = 1 within
    %   the equivalence tolerance) the forward map is V' and the reverse map V.
    %
    %   c = nuga.converters.SymmetricToEuclideanConverter(sylvesterSpace)
    %   c.toEuclidean(x), c.toSymmetric(x): x a vector, a matrix of column vectors, a
    %   subspace or a similitude of the source space.

    properties (SetAccess = protected)
        SymmetricSpaceBase      % the positive-definite Sylvester space
        EuclideanSpaceBase      % nuga.EuclideanQuadraticSpace of the same dimension and tolerances
    end

    properties (SetAccess = protected, Hidden)
        Reverse                 % V
        Forward                 % V'
    end

    methods
        function obj = SymmetricToEuclideanConverter(symmetricSpaceBase)
            %SYMMETRICTOEUCLIDEANCONVERTER Converter of a Sylvester space whose metric eigenvalues are all one.
            obj.SymmetricSpaceBase = symmetricSpaceBase;
            [eigenvalues, v] = nuga.kernels.Utils.eigh(double(symmetricSpaceBase.MetricMatrix));
            tol = symmetricSpaceBase.Tolerances.Equivalence;
            if ~all(abs(eigenvalues - 1.0) <= tol)
                error('nuga:RuntimeError', 'The metric is not Euclidean (all eigenvalues must be one).');
            end
            obj.Reverse = v;
            obj.Forward = v.';
            obj.EuclideanSpaceBase = nuga.EuclideanQuadraticSpace.euclidean( ...
                symmetricSpaceBase.Dimensions, symmetricSpaceBase.Tolerances);
        end

        function y = toEuclidean(obj, x)
            %TOEUCLIDEAN Sylvester subspace / similitude / coordinates to the Euclidean space.
            if isa(x, 'nuga.SylvesterSubspace')
                y = nuga.EuclideanSubspace(obj.EuclideanSpaceBase, obj.Forward * x.BasisMatrix, x.Weight, true);
            elseif isa(x, 'nuga.SylvesterSimilitude')
                y = obj.EuclideanSpaceBase.similitude(obj.Forward * x.ReflectionVectorsMatrix, x.ScalingFactor);
            else
                y = obj.Forward * nuga.converters.SymmetricToEuclideanConverter.asArray(x);
            end
        end

        function y = toSymmetric(obj, x)
            %TOSYMMETRIC Euclidean subspace / similitude / coordinates back to the Sylvester space.
            if isa(x, 'nuga.EuclideanSubspace')
                y = nuga.SylvesterSubspace(obj.SymmetricSpaceBase, obj.Reverse * x.BasisMatrix, x.Weight, true);
            elseif isa(x, 'nuga.EuclideanSimilitude')
                y = obj.SymmetricSpaceBase.similitude(obj.Reverse * x.ReflectionVectorsMatrix, x.ScalingFactor);
            else
                y = obj.Reverse * nuga.converters.SymmetricToEuclideanConverter.asArray(x);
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
