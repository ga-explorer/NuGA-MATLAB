classdef QuadraticSubspaceRate
    %QUADRATICSUBSPACERATE The derivative of a blade w q_1 ^ ... ^ q_k along a curve of blades.
    %   RelativeWeightRate is rho = w'/w, and BasisRate is an n x k matrix N with Q' N = 0. The derivative of the blade is
    %   rho w q_1 ^ ... ^ q_k + w sum_j q_1 ^ ... ^ n_j ^ ... ^ q_k.
    %
    %   The part of a given basis rate inside the span is a change of volume or of basis. The change of volume is added to
    %   rho. Rates of the same blade can be added and multiplied by numbers.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     r = nuga.calculus.QuadraticSubspaceRate(s.vector(1, 0, 0), 0.5, [0; 2; 0]);
    %     r.moveBy(0.1)
    %
    %   See also nuga.calculus.SubspaceTangent, nuga.calculus.SpaceOperators.

    properties (SetAccess = private)
        Subspace             % the blade
        RelativeWeightRate   % rho = w'/w
        BasisRate            % N (n x k) with Q' N = 0
    end

    methods
        function obj = QuadraticSubspaceRate(subspace, relativeWeightRate, basisRate)
            %QUADRATICSUBSPACERATE QuadraticSubspaceRate(blade, rho, N). The defaults of rho and N are zero.
            Q = subspace.BasisMatrix;
            if nargin < 2, relativeWeightRate = 0; end
            if nargin < 3, basisRate = zeros(size(Q)); end
            if ~isequal(size(basisRate), size(Q))
                error('nuga:ValueError', 'The basis rate must have the size of the basis matrix.');
            end
            inside = Q.' * basisRate;
            obj.Subspace = subspace;
            obj.RelativeWeightRate = relativeWeightRate + trace(inside);
            obj.BasisRate = basisRate - Q * inside;
        end

        function r = plus(a, b)
            %PLUS The sum of two rates of the same blade.
            nuga.calculus.QuadraticSubspaceRate.same(a, b);
            r = a.with(a.RelativeWeightRate + b.RelativeWeightRate, a.BasisRate + b.BasisRate);
        end

        function r = minus(a, b), r = a + (-b); end
        function r = uminus(a), r = a * -1; end

        function r = mtimes(a, b)
            %MTIMES The rate times a number.
            if isa(b, 'nuga.calculus.QuadraticSubspaceRate'), [a, b] = deal(b, a); end
            r = a.with(a.RelativeWeightRate * b, a.BasisRate * b);
        end

        function r = mrdivide(a, b), r = a * (1 / b); end

        function s = innerProduct(a, b)
            %INNERPRODUCT rho_1 rho_2 plus the sum of the products of the entries of the basis rates.
            nuga.calculus.QuadraticSubspaceRate.same(a, b);
            s = a.RelativeWeightRate * b.RelativeWeightRate + sum(sum(a.BasisRate .* b.BasisRate));
        end

        function s = norm(a)
            %NORM The root of innerProduct(a, a).
            s = hypot(a.RelativeWeightRate, norm(a.BasisRate, 'fro'));
        end

        function y = moveBy(obj, t)
            %MOVEBY The blade after the time t on the standard curve: a uniform turn with an exponential weight.
            a = obj.Subspace;
            w = a.Weight * exp(obj.RelativeWeightRate * t);
            if isempty(obj.BasisRate), y = a.withWeight(w); return; end
            space = a.BaseSpace;
            y = space.subspace(obj.turnedBasis(t), w);
        end

        function c = coordinates(obj)
            %COORDINATES rho, then the entries of N in an orthonormal basis of the orthogonal complement.
            V = nuga.calculus.MatrixFunctions.complementBasis(obj.Subspace.BasisMatrix);
            c = [obj.RelativeWeightRate; reshape(V.' * obj.BasisRate, [], 1)];
        end

        function X = toMultivector(obj)
            %TOMULTIVECTOR The derivative as a nuga.algebra.Multivector.
            a = obj.Subspace;
            ga = nuga.algebra.GeometricAlgebra.fromSpace(a.BaseSpace);
            Q = a.BasisMatrix;
            X = blade(Q) * (obj.RelativeWeightRate * a.Weight);
            for j = 1:size(Q, 2)
                B = Q;
                B(:, j) = obj.BasisRate(:, j);
                X = X + blade(B) * a.Weight;
            end
            function b = blade(B)
                b = ga.scalar(1);
                for i = 1:size(B, 2), b = op(b, ga.vectors(B(:, i))); end
            end
        end
    end

    methods (Hidden)
        function r = with(obj, rho, N)
            %WITH A rate of the same blade, for a matrix N with Q' N = 0.
            r = obj;
            r.RelativeWeightRate = rho;
            r.BasisRate = N;
        end

        function [B, D] = turnedBasis(obj, t)
            %TURNEDBASIS The basis after the time t on the standard curve, and its velocity.
            [U, S, V] = svd(obj.BasisRate, 'econ');
            s = diag(S).';
            if size(V, 2) < size(V, 1), V = [V, null(V.')]; end
            start = obj.Subspace.BasisMatrix * V;
            B = start; D = zeros(size(B));
            m = numel(s);
            B(:, 1:m) = start(:, 1:m) .* cos(s * t) + U .* sin(s * t);
            D(:, 1:m) = U .* (s .* cos(s * t)) - start(:, 1:m) .* (s .* sin(s * t));
            B = B * V.'; D = D * V.';
        end
    end

    methods (Static, Hidden)
        function same(a, b)
            %SAME Check that two rates belong to the same blade.
            x = a.Subspace; y = b.Subspace;
            if ~(isequal(x.BasisMatrix, y.BasisMatrix) && x.Weight == y.Weight)
                error('nuga:ValueError', 'The rates belong to different blades.');
            end
        end
    end
end
