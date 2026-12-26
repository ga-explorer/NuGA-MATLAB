classdef SubspaceStates < nuga.filtering.StateSpace
    %SUBSPACESTATES Subspaces of one dimension in a space with a positive definite metric.
    %   s = nuga.filtering.SubspaceStates(space, dimension)
    %
    %     changeBivector changeCoordinates aligned
    %
    %   A change is a tangent bivector. Its coordinates are the angles from each vector of an orthonormal basis of the subspace to
    %   each vector of an orthonormal basis of the complement. The bases belong to the blade object, so two covariances can be
    %   compared only for the same blade.
    %
    %   Example
    %     e = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     s = nuga.filtering.SubspaceStates(e, 1);
    %     f = nuga.filtering.KalmanFilter(nuga.filtering.Gaussian(s, e.subspace([1; 0; 0]), 0.1));
    %     f.update(nuga.filtering.StateMeasurement(@(x) x, nuga.filtering.Gaussian(s, e.subspace([1; 0.1; 0]), 0.1)));
    %     f.Mean.BasisMatrix
    %
    %   See also nuga.calculus.Geodesics, nuga.filtering.SubspaceMotionStates.

    properties (SetAccess = private)
        Space
        SubspaceDimension
    end

    properties (Dependent)
        Dimension
    end

    properties (Access = private)
        Factor      % the coordinates Factor * x have the Euclidean metric
    end

    methods
        function obj = SubspaceStates(space, dimension)
            if nargin == 0, return; end
            if ~(dimension > 0 && dimension < space.Dimensions)
                error('nuga:ValueError', 'The subspace must have a dimension between 0 and the dimension of the space.');
            end
            obj.Space = space;
            obj.SubspaceDimension = dimension;
            obj.Factor = nuga.calculus.Geodesics.euclideanFactor(space);
        end

        function d = get.Dimension(obj), d = obj.SubspaceDimension * (obj.Space.Dimensions - obj.SubspaceDimension); end

        function x = check(obj, x)
            %CHECK The blade itself, which must have the dimension of the states.
            if x.Grade ~= obj.SubspaceDimension || x.Weight == 0
                error('nuga:ValueError', 'Expected a subspace of dimension %d.', obj.SubspaceDimension);
            end
        end

        function B = changeBivector(obj, x, change)
            %CHANGEBIVECTOR The tangent bivector at a blade with these coordinates.
            B = obj.directed(x, change, zeros(obj.Dimension, 0));
            B = B.Value;
        end

        function d = changeCoordinates(obj, x, bivector)
            %CHANGECOORDINATES The coordinates of the tangent part of a bivector at a blade.
            d = obj.readGenerators(x, obj.plainGenerator(bivector));
        end

        function y = aligned(obj, x, reference)
            %ALIGNED The blade, or the blade with rates, with the orientation of a reference blade.
            [Q, ~, s] = obj.bases(reference);
            y = x;
            if isa(x, 'nuga.calculus.SubspaceTangent'), x = x.Value; end
            [Q2, ~, s2] = obj.bases(x);
            if det(Q.' * Q2) * s * s2 < 0, y = -y; end
        end

        function y = moveBy(obj, x, change)
            %MOVEBY The end of the geodesic of a change.
            y = nuga.calculus.Geodesics.exponential(x, obj.changeBivector(x, change));
        end

        function d = difference(obj, x, y)
            %DIFFERENCE The coordinates of the geodesic from x to y.
            d = obj.changeCoordinates(x, nuga.calculus.Geodesics.logarithm(x, y));
        end

        function t = withRates(obj, x, rates)
            %WITHRATES The blade with its rates as a nuga.calculus.SubspaceTangent.
            Q = obj.bases(x);
            pages = @nuga.calculus.MatrixFunctions.pages;
            N = pages(@(w) w * Q, obj.generators(x, rates));
            if ~isempty(obj.Factor)
                % The basis is inv(F) Q T with the triangular matrix T of the change of basis.
                B = x.BasisMatrix; F = obj.Factor;
                T = Q.' * F * B;
                N = pages(@(m) F \ (m * T), N);
                N = pages(@(m) m - B * (B.' * m), N);
            end
            t = nuga.calculus.SubspaceTangent(x, zeros(1, size(rates, 2)), N);
        end

        function [x, rates] = readRates(obj, t)
            %READRATES The blade and the coordinates of its rates.
            if ~isa(t, 'nuga.calculus.SubspaceTangent'), x = t; rates = []; return; end
            x = t.Value;
            [~, N] = nuga.calculus.Geodesics.flatBasis(obj.Factor, t);
            [~, V] = obj.bases(x);
            rates = zeros(obj.Dimension, size(N, 3));
            for k = 1:size(rates, 2), rates(:, k) = reshape((V.' * N(:, :, k)).', [], 1); end
        end

        function J = moveDerivative(obj, x, change)
            %MOVEDERIVATIVE The derivative of the geodesic by the change, in the coordinates of moveBy(x, change).
            [~, J] = obj.readRates(nuga.calculus.Geodesics.exponential(x, obj.directed(x, change, eye(obj.Dimension))));
        end

        function J = moveDerivativeAt(obj, x, change, stop)
            %MOVEDERIVATIVEAT moveDerivative in the coordinates of another blade for the same subspace.
            J = obj.frameChange(obj.moveBy(x, change), stop) * obj.moveDerivative(x, change);
        end

        function J = startDerivative(obj, x, change)
            %STARTDERIVATIVE The derivative of the difference by its start.
            one = eye(obj.Dimension);
            B = nuga.calculus.Geodesics.logarithm(obj.withRates(x, one), obj.moveBy(x, change));
            J = obj.turnedRates(x, B, obj.generators(x, one));
        end
    end

    methods (Hidden)
        function [Q, V, s] = bases(obj, x)
            %BASES An orthonormal basis, one of the complement, and the sign of the orientation.
            [Q, ~, s] = nuga.calculus.Geodesics.flatBasis(obj.Factor, ...
                nuga.calculus.SubspaceTangent(x, zeros(1, 0), zeros([size(x.BasisMatrix), 0])));
            if nargout < 2, return; end
            [full, ~] = qr(Q);
            V = full(:, obj.SubspaceDimension + 1:end);
        end

        function W = generators(obj, x, rates)
            %GENERATORS The matrices of the tangent bivectors whose coordinates are the columns of a matrix, as pages.
            [Q, V] = obj.bases(x);
            n = size(Q, 1); k = size(Q, 2); p = size(rates, 2);
            W = zeros(n, n, p);
            for i = 1:p, W(:, :, i) = nuga.calculus.MatrixFunctions.twiceSkew(V * reshape(rates(:, i), k, n - k).' * Q.'); end
        end

        function rates = readGenerators(obj, x, W)
            %READGENERATORS The inverse of generators.
            [Q, V] = obj.bases(x);
            rates = zeros(obj.Dimension, size(W, 3));
            for i = 1:size(W, 3), rates(:, i) = reshape((V.' * W(:, :, i) * Q).', [], 1); end
        end

        function W = plainGenerator(obj, B)
            W = B.CoefficientsMatrix;
            if ~isempty(obj.Factor), W = obj.Factor * W * obj.Factor.'; end
        end

        function [W, dW] = generatorWithRates(obj, B, count)
            if isa(B, 'nuga.calculus.BivectorTangent')
                [W, dW] = nuga.calculus.Geodesics.flatGenerator(obj.Factor, B);
            else
                W = obj.plainGenerator(B); dW = zeros([size(W), count]);
            end
        end

        function B = directed(obj, x, change, rates)
            %DIRECTED A tangent bivector with rates.
            B = nuga.calculus.Geodesics.flatBivector(obj.Space, obj.Factor, obj.generators(x, change(:)), obj.generators(x, rates));
        end

        function J = frameChange(obj, x, y)
            %FRAMECHANGE The matrix that takes the coordinates at a blade x to those at another blade y of the same subspace.
            [Q, V] = obj.bases(x); [Q2, V2] = obj.bases(y);
            J = kron(V2.' * V, Q2.' * Q);
        end

        function rates = turnedRates(obj, x, B, turns)
            %TURNEDRATES The rates of a tangent bivector relative to the bases, which turn with the subspace.
            [W, dW] = obj.generatorWithRates(B, size(turns, 3));
            rates = obj.readGenerators(x, nuga.calculus.MatrixFunctions.pages(@(d, t) d - (t * W - W * t), dW, turns));
        end
    end
end
