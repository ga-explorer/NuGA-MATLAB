classdef PolarDecomposition < handle
    %POLARDECOMPOSITION The parts of a map f = isometry * stretch.
    %   p = f.polarDecomposition()
    %
    %     outputStretch
    %
    %   Isometry is the nearest map that keeps all inner products. If the output space is smaller, it keeps those of the vectors
    %   orthogonal to the kernel. It is a reflection or rotoreflection if the determinant is negative. Stretch is the self-adjoint
    %   operator of the input space that acts first.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(2);
    %     p = nuga.outermorphisms.OperatorOutermorphism(s, [2 -1; 1 2]).polarDecomposition();
    %     p.Stretch.Matrix       % sqrt(5) times the identity
    %
    %   nuga.signals.PolarDecomposition is another class, for the transfer matrices of electric networks.
    %
    %   See also nuga.outermorphisms.Outermorphism, nuga.outermorphisms.OutermorphismSvd.

    properties (SetAccess = private)
        Outermorphism
        Isometry        % nuga.outermorphisms.Outermorphism
        Stretch         % nuga.outermorphisms.OperatorOutermorphism of the input space
    end

    methods
        function obj = PolarDecomposition(outermorphism, isometry, stretch)
            %POLARDECOMPOSITION PolarDecomposition(outermorphism, isometry, stretch).
            if nargin == 0, return; end
            obj.Outermorphism = outermorphism;
            obj.Isometry = isometry;
            obj.Stretch = stretch;
        end

        function p = outputStretch(obj)
            %OUTPUTSTRETCH The self-adjoint operator P of the output space with f = P * isometry.
            p = obj.Outermorphism.compose(obj.Isometry.adjoint());
        end
    end

    methods (Static, Hidden)
        function p = of(f)
            %OF The polar decomposition of an outermorphism.
            x = f.InputSpace; y = f.OutputSpace;
            create = @nuga.outermorphisms.Outermorphism.create;
            operator = @(A) nuga.outermorphisms.OperatorOutermorphism(x, A);
            if x.IsPositiveDefinite && y.IsPositiveDefinite
                d = f.singularValueDecomposition();
                inverse = [];
                if x.Dimensions == y.Dimensions, inverse = d.InputVectors * d.OutputRows; end
                p = nuga.outermorphisms.PolarDecomposition(f, create(x, y, d.OutputVectors * d.InputRows, inverse), ...
                    operator((d.InputVectors .* d.SingularValues.') * d.InputRows));
                return;
            end
            if x.IsDegenerate || y.IsDegenerate || ~f.IsInvertible
                error('nuga:ValueError', ['The polar decomposition needs positive definite metrics, or an invertible map and metrics ' ...
                    'that are not degenerate.']);
            end
            n = x.Dimensions;
            metricIn = double(x.MetricMatrix); inverseOut = double(y.MetricMatrixInverse);
            goal = 0.5 * (logDet(metricIn) + logDet(inverseOut));
            W = f.Matrix;
            scaled = true; last = Inf;
            for step = 1:100
                % Newton's method. The average of W and its inverse adjoint converges to the isometry.
                volume = logDet(W);
                if ~isfinite(volume), break; end
                factor = 1.0;
                if scaled, factor = exp((goal - volume) / n); end
                next = 0.5 * (factor * W + inverseOut * inv(W).' * metricIn / factor); %#ok<MINV>
                change = norm(next - W, 'fro') / max(norm(next, 'fro'), 1e-300);
                W = next;
                if ~isfinite(change), break; end
                if change <= 1e-15 * n || (change <= 1e-10 && change >= last)
                    inverse = double(x.MetricMatrixInverse) * W.' * double(y.MetricMatrix);
                    isometry = create(x, y, W, inverse);
                    stretch = operator(inverse * f.Matrix);
                    if isometry.isIsometry() && all(real(eig(stretch.Matrix)) > 0)
                        p = nuga.outermorphisms.PolarDecomposition(f, isometry, stretch);
                        return;
                    end
                    break;
                end
                % Near the solution the scaling only adds rounding errors.
                scaled = scaled && change > 1e-2;
                last = change;
            end
            error('nuga:ValueError', 'The map has no polar decomposition in this metric.');
        end
    end
end

function v = logDet(A)
%LOGDET The logarithm of the absolute value of the determinant.
[~, v] = nuga.kernels.Utils.slogdet(A);
end
