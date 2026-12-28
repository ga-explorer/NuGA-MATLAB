classdef OutermorphismSvd < handle
    %OUTERMORPHISMSVD The singular value decomposition f(v_i) = s_i u_i of a map between two positive definite spaces.
    %   d = f.singularValueDecomposition()
    %
    %     conditionNumber largestGain smallestGain inputSubspace outputSubspace truncate pseudoinverse solve
    %
    %   The vectors v_i are orthonormal in the metric of the input space and the u_i in the one of the output space. The stretches
    %   s_i are in descending order. The unit k-blades that grow most are the ones of the first k vectors, and their factor is
    %   s_1 * ... * s_k.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(2);
    %     d = nuga.outermorphisms.OperatorOutermorphism(s, [2 1; 0 1]).singularValueDecomposition();
    %     d.largestGain(2)       % 2, the determinant
    %
    %   See also nuga.outermorphisms.Outermorphism, nuga.outermorphisms.PolarDecomposition.

    properties (SetAccess = private)
        Outermorphism
        SingularValues      % the stretches s_i as a column, from the largest to the smallest one
        InputVectors        % the matrix with the columns v_i
        OutputVectors       % the matrix with the columns u_i
    end

    properties (Dependent)
        Rank                % the number of stretches above the rank tolerance times the largest one
    end

    properties (SetAccess = private, Hidden)
        InputRows           % the products of these rows with a vector are its metric products with the v_i
        OutputRows
    end

    methods
        function obj = OutermorphismSvd(outermorphism)
            %OUTERMORPHISMSVD OutermorphismSvd(outermorphism).
            if nargin == 0, return; end
            [toIn, fromIn] = nuga.outermorphisms.Outermorphism.orthonormalCoordinates(outermorphism.InputSpace);
            [toOut, fromOut] = nuga.outermorphisms.Outermorphism.orthonormalCoordinates(outermorphism.OutputSpace);
            [U, s, W] = nuga.filtering.Support.thinSvd(toOut * outermorphism.Matrix * fromIn);
            V = fromIn * W;
            % The signs of a pair (u, v) are arbitrary. The largest number in each v is positive here.
            signs = ones(1, numel(s));
            [~, i] = max(abs(V), [], 1);
            signs(V(sub2ind(size(V), i, 1:numel(s))) < 0) = -1;
            obj.Outermorphism = outermorphism;
            obj.SingularValues = s;
            obj.InputVectors = V .* signs;
            obj.OutputVectors = (fromOut * U) .* signs;
            obj.InputRows = (W .* signs).' * toIn;
            obj.OutputRows = (U .* signs).' * toOut;
        end

        function r = get.Rank(obj)
            s = obj.SingularValues;
            r = sum(s > obj.Outermorphism.InputSpace.Tolerances.Rank * s(1));
        end

        function c = conditionNumber(obj, grade)
            %CONDITIONNUMBER The largest gain divided by the smallest one for k-blades (default 1). It is Inf if a k-blade maps to 0.
            if nargin < 2, grade = 1; end
            obj.checkGrade(grade);
            s = obj.SingularValues; n = numel(s);
            c = Inf;
            if grade > 0 && (n < size(obj.InputVectors, 1) || s(end) == 0), return; end
            % The common stretches cancel.
            k = min(grade, n - grade);
            c = prod(s(1:k) ./ s(n - k + 1:n));
        end

        function g = largestGain(obj, grade)
            %LARGESTGAIN The largest factor for the volume of a k-blade: a length for the grade 1 (default), an area for 2.
            if nargin < 2, grade = 1; end
            obj.checkGrade(grade);
            g = 0;
            if grade <= numel(obj.SingularValues), g = prod(obj.SingularValues(1:grade)); end
        end

        function g = smallestGain(obj, grade)
            %SMALLESTGAIN The smallest factor for the volume of a k-blade (default 1). It is 0 if a k-blade maps to 0.
            if nargin < 2, grade = 1; end
            obj.checkGrade(grade);
            s = obj.SingularValues;
            g = 0;
            if grade == 0 || numel(s) == size(obj.InputVectors, 1), g = prod(s(end - grade + 1:end)); end
        end

        function s = inputSubspace(obj, grade)
            %INPUTSUBSPACE The unit k-blade of the input space that grows most.
            obj.checkCount(grade);
            s = obj.Outermorphism.InputSpace.subspace(obj.InputVectors(:, 1:grade), 1.0, false);
        end

        function s = outputSubspace(obj, grade)
            %OUTPUTSUBSPACE The direction of the image of inputSubspace, as a unit blade.
            obj.checkCount(grade);
            s = obj.Outermorphism.OutputSpace.subspace(obj.OutputVectors(:, 1:grade), 1.0, false);
        end

        function f = truncate(obj, rank)
            %TRUNCATE The nearest map whose image has at most rank dimensions.
            obj.checkCount(rank);
            k = 1:rank;
            matrix = (obj.OutputVectors(:, k) .* obj.SingularValues(k).') * obj.InputRows(k, :);
            f = nuga.outermorphisms.Outermorphism.create(obj.Outermorphism.InputSpace, obj.Outermorphism.OutputSpace, matrix);
        end

        function f = pseudoinverse(obj, rank)
            %PSEUDOINVERSE See nuga.outermorphisms.Outermorphism.pseudoinverse.
            k = obj.Rank;
            if nargin > 1 && ~isempty(rank), obj.checkCount(rank); k = min(k, rank); end
            k = 1:k;
            matrix = (obj.InputVectors(:, k) ./ obj.SingularValues(k).') * obj.OutputRows(k, :);
            f = nuga.outermorphisms.Outermorphism.create(obj.Outermorphism.OutputSpace, obj.Outermorphism.InputSpace, matrix);
        end

        function x = solve(obj, y)
            %SOLVE See nuga.outermorphisms.Outermorphism.solveLeastSquares. y has one vector in each column.
            k = 1:obj.Rank;
            x = obj.InputVectors(:, k) * ((obj.OutputRows(k, :) * y) ./ obj.SingularValues(k));
        end
    end

    methods (Access = private)
        function checkGrade(obj, grade)
            if ~(grade >= 0 && grade <= size(obj.InputVectors, 1))
                error('nuga:ValueError', 'The grade must be between 0 and the dimension of the input space.');
            end
        end

        function checkCount(obj, count)
            if ~(count >= 1 && count <= numel(obj.SingularValues))
                error('nuga:ValueError', 'The number of dimensions must be between 1 and %d.', numel(obj.SingularValues));
            end
        end
    end
end
