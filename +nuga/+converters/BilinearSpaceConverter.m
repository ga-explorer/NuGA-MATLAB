classdef BilinearSpaceConverter < handle
    %BILINEARSPACECONVERTER Linear change of coordinates between two Sylvester spaces.
    %   Port of BilinearSpaceConverter (converters/bilinear.py, C#
    %   Converters/BilinearSpaceConverter.cs). The forward map A (target x source) must be
    %   strictly invertible; IsIsometry is true when A'*M_target*A = M_source within
    %   Geometric * sqrt(n) (Frobenius norm).
    %
    %   c = nuga.converters.BilinearSpaceConverter(source, target, forwardMap)

    properties (SetAccess = protected)
        SourceSpaceBase         % source space
        TargetSpaceBase         % target space
        ForwardMap              % A
        ReverseMap              % inv(A)
        IsIsometry              % A'*M2*A = M1 (within tolerance)
    end

    methods
        function obj = BilinearSpaceConverter(source, target, forwardMap)
            %BILINEARSPACECONVERTER Converter with forward map A: source coordinates -> target coordinates.
            a = double(forwardMap);
            if source.Dimensions ~= size(a, 2) || target.Dimensions ~= size(a, 1)
                error('nuga:ValueError', 'Map dimensions must match the source and target space dimensions.');
            end
            obj.SourceSpaceBase = source;
            obj.TargetSpaceBase = target;
            obj.ForwardMap = a;
            if nuga.converters.BilinearSpaceConverter.isNumericallyDegenerate(a, source.Tolerances.Rank)
                error('nuga:ValueError', 'The forward map must be strictly invertible.');
            end
            obj.ReverseMap = inv(a);
            m1 = double(source.MetricMatrix);
            m2 = double(target.MetricMatrix);
            diff = a.' * m2 * a - m1;
            obj.IsIsometry = norm(diff, 'fro') < source.Tolerances.Geometric * sqrt(source.Dimensions);
        end

        % ---------------------------------------------------------------- vectors

        function y = toTarget(obj, x)
            %TOTARGET A*x for coordinates, or the mapped blade for a Sylvester subspace.
            if isa(x, 'nuga.SylvesterSubspace')
                y = obj.TargetSpaceBase.subspace(obj.ForwardMap * x.BasisMatrix, x.Weight, false);
                return;
            end
            y = obj.ForwardMap * nuga.converters.BilinearSpaceConverter.asArray(x);
        end

        function y = toSource(obj, x)
            %TOSOURCE inv(A)*x for coordinates, or the mapped blade for a Sylvester subspace.
            if isa(x, 'nuga.SylvesterSubspace')
                y = obj.SourceSpaceBase.subspace(obj.ReverseMap * x.BasisMatrix, x.Weight, false);
                return;
            end
            y = obj.ReverseMap * nuga.converters.BilinearSpaceConverter.asArray(x);
        end

        % -------------------------------------------------------- transformations

        function y = mapTransformationToTarget(obj, sourceTransformation)
            %MAPTRANSFORMATIONTOTARGET A*T*inv(A).
            y = obj.ForwardMap * double(sourceTransformation) * obj.ReverseMap;
        end

        function y = mapTransformationToSource(obj, targetTransformation)
            %MAPTRANSFORMATIONTOSOURCE inv(A)*T*A.
            y = obj.ReverseMap * double(targetTransformation) * obj.ForwardMap;
        end

        function s = toTargetSymmetricSimilarity(obj, sourceMap)
            %TOTARGETSYMMETRICSIMILARITY Similitude of the target space with the similarity matrix A*S*inv(A).
            target = obj.mapTransformationToTarget(sourceMap.getSimilarityMatrix());
            s = obj.TargetSpaceBase.similitudeFromSimilarityMatrix(target);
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

        function tf = isNumericallyDegenerate(m, tolerance)
            %ISNUMERICALLYDEGENERATE Smallest singular value <= tolerance * max(1, largest), or not square / empty.
            %   Math.NET-extension IsNumericallyDegenerate (module helper _is_numerically_degenerate).
            if ~ismatrix(m) || size(m, 1) ~= size(m, 2) || isempty(m)
                tf = true;
                return;
            end
            s = svd(m);
            tf = ~(s(end) > tolerance * max(1.0, s(1)));
        end
    end
end
