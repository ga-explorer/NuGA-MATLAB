classdef VectorFrame
    %VECTORFRAME An ordered list of vectors of a nuga.algebra.GeometricAlgebra.
    %   f = nuga.algebra.VectorFrame(vectors) for a Multivector with one vector in each column
    %   f = nuga.algebra.VectorFrame.fromMatrix(algebra, M) for the columns of a matrix
    %   f = nuga.algebra.VectorFrame.basis(algebra, n) for the first n basis vectors
    %
    %   Methods: vector, toMatrix, gramMatrix, euclideanAngles, isOrthonormal, blade, reciprocal,
    %   gramSchmidt, rotorsTo, hasSameHandedness, outermorphism.
    %
    %   Example
    %     ga = nuga.algebra.GeometricAlgebra.fromSignature(2, 1);
    %     f = nuga.algebra.VectorFrame.fromMatrix(ga, [1 1 0; 0 1 1; 0 0 1]);
    %     r = f.reciprocal();
    %     r.toMatrix().' * ga.metricMatrix() * f.toMatrix()        % the identity matrix
    %
    %   See also nuga.algebra.GramSchmidtFrame, nuga.algebra.Rotor.

    properties (SetAccess = private)
        Vectors         % Multivector with one vector in each column
    end

    properties (Dependent)
        Algebra         % the nuga.algebra.GeometricAlgebra
        Count           % number of vectors
    end

    methods
        function obj = VectorFrame(vectors)
            %VECTORFRAME VectorFrame(vectors), with a Multivector or a cell array of vectors.
            if iscell(vectors) && ~isempty(vectors)
                vectors = nuga.algebra.Multivector.stack(vectors);
            end
            if isempty(vectors) || vectors.Count == 0
                error('nuga:ValueError', 'A frame needs at least one vector.');
            end
            if ~vectors.isKVector(1)
                error('nuga:ValueError', 'A frame consists of vectors of one algebra.');
            end
            obj.Vectors = vectors;
        end

        function ga = get.Algebra(obj), ga = obj.Vectors.Algebra; end
        function n = get.Count(obj), n = obj.Vectors.Count; end

        function v = vector(obj, i)
            %VECTOR The vector number i.
            v = obj.Vectors.column(i);
        end

        function F = toMatrix(obj, n)
            %TOMATRIX The vectors as columns.
            if nargin < 2, n = []; end
            F = obj.Vectors.toVector(n);
        end

        function G = gramMatrix(obj)
            %GRAMMATRIX Inner products in the metric of the algebra.
            F = obj.toMatrix();
            G = F.' * obj.Algebra.metricMatrix(size(F, 1)) * F;
            G = 0.5 * (G + G.');
        end

        function A = euclideanAngles(obj)
            %EUCLIDEANANGLES Matrix of the Euclidean angles between the vectors, in radians.
            %   2 atan2(|a - b|, |a + b|) of the unit vectors keeps small angles accurate.
            Q = obj.toMatrix();
            Q = Q ./ sqrt(sum(Q .^ 2, 1));
            P = permute(Q, [1, 3, 2]);
            d = sqrt(sum((Q - P) .^ 2, 1));
            s = sqrt(sum((Q + P) .^ 2, 1));
            A = reshape(2.0 * atan2(d, s), obj.Count, obj.Count);
        end

        function tf = isOrthonormal(obj, tolerance)
            %ISORTHONORMAL True if the vectors are orthogonal and square to 1 or -1 in the metric.
            if nargin < 2, tolerance = 1e-10; end
            tf = all(all(abs(abs(obj.gramMatrix()) - eye(obj.Count)) <= tolerance));
        end

        function B = blade(obj)
            %BLADE The outer product of the vectors; zero if they are dependent.
            B = obj.Algebra.outerProduct(obj.Vectors);
        end

        function f = reciprocal(obj)
            %RECIPROCAL Vectors r_i in the span of the frame with r_i . f_j = delta_ij.
            F = obj.toMatrix();
            M = obj.Algebra.metricMatrix(size(F, 1));
            X = nuga.kernels.Linalg.reciprocalFrame(F, 1e-12, @(Q) nuga.algebra.VectorFrame.inverseGramProduct(Q, M));
            if isempty(X)
                error('nuga:ValueError', 'The frame is dependent or spans a degenerate subspace.');
            end
            f = nuga.algebra.VectorFrame.fromMatrix(obj.Algebra, X);
        end

        function g = gramSchmidt(obj)
            %GRAMSCHMIDT The nuga.algebra.GramSchmidtFrame of the vectors.
            g = nuga.algebra.GramSchmidtFrame(obj);
        end

        function sequence = rotorsTo(obj, target)
            %ROTORSTO Rotors that take this orthonormal frame to another one, vector by vector.
            sequence = nuga.algebra.Rotor.fromFrames(obj.Vectors, target.Vectors);
        end

        function tf = hasSameHandedness(obj, other)
            %HASSAMEHANDEDNESS True if the outer products of both frames have the same orientation.
            tf = det(obj.toMatrix()) * det(other.toMatrix()) > 0.0;
        end

        function f = outermorphism(obj)
            %OUTERMORPHISM The map that takes e_i to the vector number i.
            f = nuga.algebra.Outermorphism(obj.Algebra, obj.toMatrix());
        end
    end

    methods (Static)
        function f = fromMatrix(algebra, M)
            %FROMMATRIX One vector for each column.
            f = nuga.algebra.VectorFrame(nuga.algebra.GeometricAlgebra.fromSpace(algebra).vectors(M));
        end

        function f = basis(algebra, n)
            %BASIS The frame of the first n basis vectors.
            if nargin < 2, n = []; end
            algebra = nuga.algebra.GeometricAlgebra.fromSpace(algebra);
            f = nuga.algebra.VectorFrame(algebra.basisVector(1:algebra.sizeOrDefault(n)));
        end
    end

    methods (Static, Hidden)
        function X = inverseGramProduct(Q, M)
            %INVERSEGRAMPRODUCT Q (Q' M Q)^-1, or [] for a degenerate span.
            G = Q.' * M * Q;
            [V, D] = eig(0.5 * (G + G.'));
            d = diag(D).';
            X = [];
            if min(abs(d)) > 1e-12 * max([abs(M(:)); abs(d(:))])
                X = ((Q * V) ./ d) * V.';
            end
        end
    end
end
