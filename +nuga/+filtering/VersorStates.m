classdef VersorStates < nuga.filtering.StateSpace
    %VERSORSTATES The versors that are products of exponentials of some bivectors.
    %   s = nuga.filtering.VersorStates(space)
    %   s = nuga.filtering.VersorStates(space, generators, side)
    %
    %     changeBivector changeCoordinates changeVersor versorChange
    %     adjointMatrix commutatorMatrix withSide
    %
    %   generators is a cell array of bivectors or coefficient matrices. Their commutators must be combinations of them. Without a
    %   list, all bivectors of the space are generators. The error of a versor X acts on the side 'body', X * exp(d), or 'world',
    %   exp(d) * X. The default is 'body'.
    %
    %   Example
    %     s = nuga.filtering.VersorStates(nuga.EuclideanQuadraticSpace.euclidean(3));
    %     x = s.changeVersor([0.1; 0; 0.2]);
    %     s.versorChange(x)
    %
    %   See also nuga.filtering.MotorStates, nuga.filtering.Gaussian.

    properties (SetAccess = protected)
        Space
        Generators = {}     % the coefficient matrices
        Side = 'body'       % 'body' or 'world'
    end

    properties (Dependent)
        Dimension
    end

    properties (Access = private)
        Maps                % the maps of the generators as columns
        Inverse
        Structure           % the matrix of B -> [G_i, B] for each generator, as pages
    end

    methods
        function obj = VersorStates(space, generators, side)
            if nargin == 0, return; end
            n = space.Dimensions; M = space.getMetricMatrix();
            if nargin < 2 || isempty(generators)
                generators = {};
                for i = 1:n
                    for j = i + 1:n
                        B = zeros(n); B(i, j) = 1; B(j, i) = -1;
                        generators{end + 1} = B; %#ok<AGROW>
                    end
                end
            end
            if nargin > 2, obj.Side = nuga.filtering.VersorStates.checkedSide(side); end
            C = cellfun(@nuga.calculus.Tangent.matrixOf, generators(:).', 'UniformOutput', false);
            p = numel(C);
            obj.Space = space;
            obj.Generators = C;
            % The product of two null vectors moves no vector. It can appear in a commutator, so the maps are compared.
            obj.Maps = zeros(n * n, p);
            for k = 1:p, obj.Maps(:, k) = reshape(C{k} * M, [], 1); end
            if rank(obj.Maps) ~= p, error('nuga:ValueError', 'The generators must be independent.'); end
            obj.Inverse = pinv(obj.Maps);
            obj.Structure = zeros(p, p, p);
            for k = 1:p
                obj.Structure(:, :, k) = obj.readBivectors(cellfun(@(b) C{k} * M * b - b * M * C{k}, C, 'UniformOutput', false));
            end
        end

        function p = get.Dimension(obj), p = numel(obj.Generators); end

        function obj = withSide(obj, side)
            %WITHSIDE The same versors with the error on the side 'body' or 'world'.
            obj.Side = nuga.filtering.VersorStates.checkedSide(side);
        end

        function x = check(obj, x)
            %CHECK The state with a small number of reflections.
            %   A product of many versors becomes a product of a few reflections again, so that a filter does not become slower
            %   with each step.
            if x.Count > 6 * obj.Space.Dimensions, x = obj.Space.similitudeFromIsometryMatrix(x.getIsometryMatrix(), 1); end
        end

        % ------------------------------------------------------------- changes
        function B = changeBivector(obj, change)
            %CHANGEBIVECTOR The bivector with these coordinates in the generators.
            B = obj.Space.bivector(obj.combined(change));
        end

        function d = changeCoordinates(obj, bivector)
            %CHANGECOORDINATES The coordinates of a bivector in the generators.
            d = obj.readBivectors({nuga.calculus.Tangent.matrixOf(bivector)});
        end

        function x = changeVersor(obj, change)
            %CHANGEVERSOR The versor that is the exponential of the bivector of a change.
            B = obj.changeBivector(change);
            x = B.exp();
        end

        function d = versorChange(obj, versor, size)
            %VERSORCHANGE The coordinates of the logarithm of a versor, the inverse of changeVersor.
            %   size is the size of the numbers in the factors of the versor, 1 if it is not given.
            if nargin < 3, size = 1; end
            d = obj.readBivectors({nuga.calculus.Tangent.matrixOf(versor.getLogarithmBivector())}, 1e-12 * size);
        end

        function A = adjointMatrix(obj, versor)
            %ADJOINTMATRIX The matrix of B -> X B inv(X) on the coordinates.
            R = versor.getIsometryMatrix();
            A = obj.readBivectors(cellfun(@(C) R * C * R.', obj.Generators, 'UniformOutput', false));
        end

        function A = commutatorMatrix(obj, change)
            %COMMUTATORMATRIX The matrix of the commutator with a change on the coordinates.
            p = obj.Dimension;
            A = reshape(reshape(obj.Structure, p * p, p) * change(:), p, p);
        end

        % ------------------------------------------------------------- the state space
        function y = moveBy(obj, x, change)
            %MOVEBY The state after a change.
            step = obj.changeVersor(change);
            if obj.isBody(), y = x.compose(step); else, y = step.compose(x); end
        end

        function d = difference(obj, x, y)
            %DIFFERENCE The change from x to y.
            back = x.getInverse();
            % The rounding error of the product belongs to the size of its factors.
            largest = @(z) max(max(abs(z.getIsometryMatrix())));
            if obj.isBody(), z = back.compose(y); else, z = y.compose(back); end
            d = obj.versorChange(z, largest(x) * largest(y));
        end

        function t = withRates(obj, x, rates)
            %WITHRATES The versor with its rates as a nuga.calculus.SimilitudeTangent.
            if obj.isBody(), rates = obj.adjointMatrix(x) * rates; end
            p = size(rates, 2); n = obj.Space.Dimensions;
            B = zeros(n, n, p);
            for k = 1:p, B(:, :, k) = obj.combined(rates(:, k)); end
            t = nuga.calculus.SimilitudeTangent(x, zeros(1, p), B);
        end

        function [x, rates] = readRates(obj, t)
            %READRATES The versor and the coordinates of its rates.
            if ~isa(t, 'nuga.calculus.SimilitudeTangent'), x = t; rates = []; return; end
            if any(t.ScaleRates), error('nuga:ValueError', 'The scaling factor of the versor changes.'); end
            x = t.Value;
            rates = obj.readBivectors(arrayfun(@(k) t.BivectorRates(:, :, k), 1:size(t.BivectorRates, 3), 'UniformOutput', false));
            if obj.isBody(), rates = obj.adjointMatrix(x.getInverse()) * rates; end
        end

        function J = moveDerivative(obj, ~, change)
            %MOVEDERIVATIVE The derivative of the exponential map.
            A = obj.commutatorMatrix(change);
            if obj.isBody(), A = -A; end
            J = nuga.filtering.VersorStates.phi(A);
        end

        function J = startDerivative(obj, ~, change)
            %STARTDERIVATIVE The derivative of the difference by its start.
            A = obj.commutatorMatrix(change);
            if ~obj.isBody(), A = -A; end
            J = -inv(nuga.filtering.VersorStates.phi(A));
        end
    end

    methods (Access = private)
        function tf = isBody(obj), tf = strcmp(obj.Side, 'body'); end

        function B = combined(obj, change)
            B = zeros(obj.Space.Dimensions);
            for k = 1:numel(change), B = B + change(k) * obj.Generators{k}; end
        end

        function X = readBivectors(obj, list, rounding)
            %READBIVECTORS The coordinates of coefficient matrices as columns.
            if nargin < 3, rounding = 0; end
            M = obj.Space.getMetricMatrix();
            flat = zeros(numel(M), numel(list));
            for k = 1:numel(list), flat(:, k) = reshape(list{k} * M, [], 1); end
            X = obj.Inverse * flat;
            H = @nuga.filtering.Support.largest;
            if H(obj.Maps * X - flat) > 1e-8 * H(flat) + rounding
                error('nuga:ValueError', 'The bivector is not a combination of the generators.');
            end
        end
    end

    methods (Static, Hidden)
        function side = checkedSide(side)
            side = char(side);
            if ~any(strcmp(side, {'body', 'world'})), error('nuga:ValueError', 'The side of an error is ''body'' or ''world''.'); end
        end

        function F = phi(A)
            %PHI The function (exp(A) - 1) / A.
            n = size(A, 1);
            E = expm([A, eye(n); zeros(n, 2 * n)]);
            F = E(1:n, n + 1:end);
        end
    end
end
