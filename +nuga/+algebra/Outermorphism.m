classdef Outermorphism < nuga.algebra.LinearMap
    %OUTERMORPHISM Extension f(a ^ b) = f(a) ^ f(b) of a linear map on vectors.
    %   f = nuga.algebra.Outermorphism(algebra, M) uses a matrix M whose columns are the images
    %   of the basis vectors.
    %
    %   The images of all blades that occur are built grade by grade: the image of
    %   e_i1 ^ ... ^ e_ik is the image of its first k-1 factors, wedged with f(e_ik). All blades
    %   with the same last factor are handled in one product.
    %
    %   Example
    %     ga = nuga.algebra.GeometricAlgebra.euclidean(3);
    %     f = nuga.algebra.Outermorphism(ga, [2 1 0; 0 1 0; 0 0 3]);
    %     f * ga.pseudoscalar()          % 6 e123, the determinant
    %
    %   See also nuga.algebra.LinearMap, nuga.algebra.householderQr.

    properties (SetAccess = private)
        Matrix          % matrix of the map on vectors
    end

    methods
        function obj = Outermorphism(algebra, M)
            %OUTERMORPHISM Outermorphism(algebra, M).
            if nargin == 0, algebra = nuga.algebra.GeometricAlgebra(); M = []; end
            obj@nuga.algebra.LinearMap(algebra);
            M = double(M);
            if ~ismatrix(M)
                error('nuga:ValueError', 'The map of the vectors must be a matrix.');
            end
            obj.Algebra.checkIndices(size(M, 1) * ones(1, size(M, 1) > 0));
            obj.Matrix = M;
        end

        function M = toMatrix(obj, n)
            %TOMATRIX Matrix of the map on vectors; with n, its n x n part, padded with zeros.
            M = obj.Matrix;
            if nargin > 1 && ~isempty(n)
                n = obj.Algebra.sizeOrDefault(n);
                padded = zeros(max(n, size(M, 1)), max(n, size(M, 2)));
                padded(1:size(M, 1), 1:size(M, 2)) = M;
                if any(any(padded(n + 1:end, 1:n)))
                    error('nuga:ValueError', 'The images use more than %d basis vectors.', n);
                end
                M = padded(1:n, 1:n);
            end
        end

        function f = transpose(obj)
            %TRANSPOSE Outermorphism of the transposed matrix (the adjoint for a Euclidean metric).
            f = nuga.algebra.Outermorphism(obj.Algebra, obj.Matrix.');
        end

        function d = determinant(obj, n)
            %DETERMINANT The number d with f(I) = d I.
            if nargin < 2, n = []; end
            M = obj.toMatrix(n);
            if size(M, 1) ~= size(M, 2)
                error('nuga:ValueError', 'The determinant needs a square matrix.');
            end
            d = det(M);
        end

        function C = compoundMatrix(obj, grade, n)
            %COMPOUNDMATRIX Matrix of the map on k-vectors, with the basis blades in ascending order of their bit masks.
            if nargin < 3, n = []; end
            blades = nuga.algebra.Basis.bladesOfGrade(obj.Algebra.sizeOrDefault(n), grade);
            Y = obj.bladeImages(blades);
            [found, row] = ismember(Y.Blades, blades);
            C = zeros(numel(blades));
            C(row(found), :) = Y.Values(found, :);
        end
    end

    methods (Hidden)
        function Y = bladeImages(obj, blades)
            %BLADEIMAGES Images of the basis blades, by the wedge with the image of the highest factor.
            blades = blades(:);
            grade = nuga.algebra.Basis.gradeOf(blades);
            % All blades that are needed: every blade without its highest factors
            levels = cell(1, max([grade; 0]) + 1);
            heads = zeros(0, 1, 'uint64');
            for k = numel(levels) - 1:-1:0
                levels{k + 1} = unique([heads(:); blades(grade == k)]);
                heads = bitxor(levels{k + 1}, nuga.algebra.Outermorphism.highestBit(levels{k + 1}));
            end
            ga = obj.Algebra;
            Y = nuga.algebra.Multivector(ga, uint64(0), 1.0);           % the image of 1
            parts = {Y.column(ones(1, numel(levels{1})))};
            known = levels{1};
            for k = 1:numel(levels) - 1
                top = nuga.algebra.Outermorphism.highestBit(levels{k + 1});
                [~, column] = ismember(bitxor(levels{k + 1}, top), levels{k});
                images = cell(1, 0);
                order = zeros(0, 1);
                for bit = unique(top(:)).'
                    mine = find(top == bit);
                    i = nuga.algebra.GeometricAlgebra.bitLength(bit);
                    if i <= size(obj.Matrix, 2)
                        image = ga.vectors(obj.Matrix(:, i));
                    else
                        image = ga.zero();
                    end
                    images{end + 1} = parts{k}.column(column(mine)).op(image); %#ok<AGROW>
                    order = [order; mine(:)]; %#ok<AGROW>
                end
                back = zeros(1, numel(order));
                back(order) = 1:numel(order);
                parts{k + 1} = nuga.algebra.Multivector.stack(images).column(back); %#ok<AGROW>
                known = [known; levels{k + 1}]; %#ok<AGROW>
            end
            [~, column] = ismember(blades, known);
            Y = nuga.algebra.Multivector.stack(parts).column(column);
        end
    end

    methods (Static, Hidden)
        function top = highestBit(blades)
            %HIGHESTBIT Bit mask of the last factor of each blade.
            for shift = [1, 2, 4, 8, 16, 32]
                blades = bitor(blades, bitshift(blades, -shift));
            end
            top = bitxor(blades, bitshift(blades, -1));
        end
    end
end
